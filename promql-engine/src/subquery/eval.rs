//! The inner result of a subquery as raw series for the function over it.
//!
//! After `evalSubquery` in Go Prometheus (`promql/engine.go`),
//! which wraps the inner matrix as storage series, so that one loop reads
//! stored and computed samples. Here that loop is
//! [`SeriesEval`](crate::series_eval::SeriesEval), and its input needs an ID
//! per series and the chunks of an ID in a row, in time order.
//!
//! An inner result has no ID, and a series that crosses the store's blocks is
//! one row per block, with the rows of other series between them. An outer
//! window also reaches over the edges of those blocks, so every row leaves in
//! one block over all time. Nothing leaves before the inner result is
//! complete: any later batch may hold more of a series.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, RecordBatch, StringViewBuilder, StructArray, UInt64Array,
};
use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::catalog::Session;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::utils::memory::RecordBatchMemoryTracker;
use datafusion::common::{internal_err, DFSchema, DFSchemaRef, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{EmitTo, Expr, Extension, LogicalPlan, UserDefinedLogicalNodeCore};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr, PhysicalSortExpr};
use datafusion::physical_plan::aggregates::group_values::{new_group_values, GroupValues};
use datafusion::physical_plan::aggregates::order::GroupClustering;
use datafusion::physical_plan::execution_plan::{EmissionType, SchedulingType};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, Gauge, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, InputDistributionRequirements,
    Partitioning, PlanProperties,
};
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};
use futures::{stream, StreamExt, TryStreamExt};

use crate::drop_name::{DROP, DROP_NAME};
use crate::error::{EngineError, SeriesError};
use crate::series::{
    self, Block, SamplesBuilder, BLOCK_END, BLOCK_START, LABELS, SAMPLES, SERIES_ID,
};
use crate::series_eval::exec::samples_with_declared_fields;

#[cfg(test)]
mod tests;

/// Every outer step reads its window out of this block, as it does out of
/// the one block a scalar is planned in.
const ALL_TIME: Block = Block {
    start_ms: i64::MIN,
    end_ms: i64::MAX,
};

/// Bounds a batch built here as `SeriesEvalExec` bounds its own.
const BATCH_SAMPLES: usize = 1 << 20;

const CANONICAL: [&str; 4] = [LABELS, SAMPLES, BLOCK_START, BLOCK_END];

/// The canonical columns of `input` and the ID added to them, bound by name.
fn with_series_id(input: &Schema) -> Result<Schema> {
    let mut fields = CANONICAL
        .into_iter()
        .map(|name| input.field_with_name(name).cloned())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    fields.push(Field::new(SERIES_ID, DataType::UInt64, false));
    Ok(Schema::new_with_metadata(fields, input.metadata().clone()))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct EvalSubquery {
    input: LogicalPlan,
    schema: DFSchemaRef,
}

impl PartialOrd for EvalSubquery {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.input.partial_cmp(&other.input)
    }
}

impl EvalSubquery {
    pub(crate) fn try_new(input: LogicalPlan) -> Result<Self> {
        let schema = with_series_id(input.schema().as_arrow())?;
        Ok(Self {
            input,
            schema: Arc::new(DFSchema::try_from(schema)?),
        })
    }

    pub(crate) fn into_plan(self) -> LogicalPlan {
        LogicalPlan::Extension(Extension {
            node: Arc::new(self),
        })
    }
}

impl UserDefinedLogicalNodeCore for EvalSubquery {
    fn name(&self) -> &str {
        "EvalSubquery"
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        Vec::new()
    }
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "EvalSubquery")
    }
    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        if !exprs.is_empty() || inputs.len() != 1 {
            return internal_err!("EvalSubquery takes no expressions and exactly one input");
        }
        Self::try_new(inputs.swap_remove(0))
    }
    fn necessary_children_exprs(&self, _output_columns: &[usize]) -> Option<Vec<Vec<usize>>> {
        // All labels, whatever is read above: they are what tells two inner
        // series apart.
        let schema = self.input.schema();
        let columns = CANONICAL
            .into_iter()
            .map(|name| schema.index_of_column_by_name(None, name))
            .collect::<Option<Vec<_>>>()?;
        Some(vec![columns])
    }
}

#[derive(Debug)]
pub(crate) struct EvalSubqueryPlanner;

#[async_trait]
impl ExtensionPlanner for EvalSubqueryPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn datafusion::logical_expr::UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session: &dyn Session,
        _planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if node.as_any().downcast_ref::<EvalSubquery>().is_none() {
            return Ok(None);
        }
        let [input] = physical_inputs else {
            return internal_err!("EvalSubquery requires one physical input");
        };
        Ok(Some(Arc::new(EvalSubqueryExec::try_new(Arc::clone(
            input,
        ))?)))
    }
}

#[derive(Debug)]
pub(crate) struct EvalSubqueryExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl EvalSubqueryExec {
    pub(crate) fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let schema = Arc::new(with_series_id(&input.schema())?);
        let ordering = [PhysicalSortExpr::new_default(Arc::new(
            Column::new_with_schema(BLOCK_START, &schema)?,
        ))];
        let properties = PlanProperties::new(
            EquivalenceProperties::new_with_orderings(schema, [ordering]),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            input.properties().boundedness,
        )
        .with_scheduling_type(SchedulingType::Cooperative)
        .into();
        Ok(Self {
            input,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for EvalSubqueryExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EvalSubqueryExec")
    }
}

impl ExecutionPlan for EvalSubqueryExec {
    fn name(&self) -> &str {
        "EvalSubqueryExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        // The rows of one label set may sit in several partitions: an
        // operator below spreads them by block, or not by label at all.
        InputDistributionRequirements::new(vec![Distribution::SinglePartition])
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children.try_into().map_err(|_| {
            DataFusionError::Internal("EvalSubqueryExec takes exactly one child".into())
        })?;
        Ok(Arc::new(Self::try_new(input)?))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("EvalSubqueryExec has one partition, not {partition}");
        }
        let mut input = self.input.execute(0, Arc::clone(&context))?;
        let schema = self.schema();
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let memory = Memory {
            reservation: MemoryConsumer::new("EvalSubqueryExec")
                .register(&context.runtime_env().memory_pool),
            used: MetricBuilder::new(&self.metrics).mem_used(partition),
            peak: MetricBuilder::new(&self.metrics).gauge("peak_mem_used", partition),
        };
        let mut inner = Inner::try_new(&input.schema(), memory)?;
        let batch_size = context.session_config().batch_size().max(1);
        let batches = {
            let schema = Arc::clone(&schema);
            async move {
                while let Some(batch) = input.next().await.transpose()? {
                    let _timer = baseline.elapsed_compute().timer();
                    inner.push(batch)?;
                }
                drop(input);
                let timer = baseline.elapsed_compute().timer();
                let series = inner.into_series(schema, batch_size)?;
                timer.done();
                // Owned by the unfolding, so the memory goes back when the
                // last batch leaves, on an error, and when a reader stops.
                Ok::<_, DataFusionError>(stream::try_unfold(
                    (series, baseline),
                    |(mut series, baseline)| async move {
                        let timer = baseline.elapsed_compute().timer();
                        let batch = series.next_batch()?;
                        timer.done();
                        Ok(batch.map(|batch| {
                            baseline.record_output(batch.num_rows());
                            (batch, (series, baseline))
                        }))
                    },
                ))
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(batches).try_flatten(),
        )))
    }
}

/// What this operator holds of the query's pool.
struct Memory {
    reservation: MemoryReservation,
    used: Gauge,
    peak: Gauge,
}

impl Memory {
    fn resize(&self, bytes: usize) -> Result<()> {
        self.reservation.try_resize(bytes)?;
        self.used.set(bytes);
        self.peak.set_max(bytes);
        Ok(())
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        self.used.set(0);
    }
}

/// The samples of one batch of the inner result.
struct Held {
    /// Only the [`SAMPLES`] column: a series has a row per block, and its
    /// labels are kept once.
    samples: RecordBatch,
    /// What holding it adds to the memory held before it: an aggregation
    /// hands over slices of one allocation.
    bytes: usize,
    /// The series of each row, until the rows are put in order.
    series: Vec<u32>,
    rows_left: usize,
}

/// `DropName` of each series: that of its first sample.
struct Marks {
    column: usize,
    first: Vec<(i64, bool)>,
}

impl Marks {
    fn observe(&mut self, batch: &RecordBatch, series: &[usize]) {
        let marks = column(batch, LABELS).as_struct().column(self.column);
        let marks = marks.as_string_view();
        for (row, &series) in series.iter().enumerate() {
            let first_ms = samples_of(batch, row).0[0];
            // New series are not numbered in row order if their hashes collide.
            if self.first.len() <= series {
                self.first.resize(series + 1, (i64::MAX, false));
            }
            if first_ms < self.first[series].0 {
                self.first[series] = (first_ms, marks.value(row) == DROP);
            }
        }
    }
}

/// The inner result as it arrives, and which series each row belongs to.
struct Inner {
    batches: Vec<Held>,
    counted: RecordBatchMemoryTracker,
    batch_bytes: usize,
    rows: usize,
    /// The label columns two rows are compared by, `None` without any.
    ///
    /// Without [`DROP_NAME`]: Go Prometheus groups by `Metric`, which leaves
    /// out `DropName`, so the two sides of `rate(x[5m]) or x` are one series.
    labels: Option<Box<dyn GroupValues>>,
    compared: Vec<usize>,
    marks: Option<Marks>,
    series: Vec<usize>,
    memory: Memory,
}

impl Inner {
    fn try_new(input: &Schema, memory: Memory) -> Result<Self> {
        let DataType::Struct(fields) = input.field_with_name(LABELS)?.data_type() else {
            return internal_err!("EvalSubqueryExec needs canonical labels");
        };
        let compared: Vec<usize> = (0..fields.len())
            .filter(|&i| fields[i].name() != DROP_NAME)
            .collect();
        let labels = match compared.is_empty() {
            true => None,
            false => {
                let fields: Fields = compared.iter().map(|&i| Arc::clone(&fields[i])).collect();
                Some(new_group_values(
                    Arc::new(Schema::new(fields)),
                    &GroupClustering::None,
                )?)
            }
        };
        let marks = fields.find(DROP_NAME).map(|(column, _)| Marks {
            column,
            first: Vec::new(),
        });
        Ok(Self {
            batches: Vec::new(),
            counted: RecordBatchMemoryTracker::new(),
            batch_bytes: 0,
            rows: 0,
            labels,
            compared,
            marks,
            series: Vec::new(),
            memory,
        })
    }

    fn push(&mut self, batch: RecordBatch) -> Result<()> {
        // An inner block that answered none of a series' steps leaves a row
        // without samples, which has no place in time.
        let kept = series::drop_empty(&batch);
        if kept.num_rows() == 0 {
            return Ok(());
        }
        // Only what the batches before it do not hold already. A buffer may
        // move below, so the batch is counted again once it is held.
        let added = self.counted.count_batch_with_array_overhead(&kept);
        self.counted.uncount_batch_with_array_overhead(&kept);
        self.memory
            .resize(self.held() + added + largest_move(&kept))?;

        let columns = column(&kept, LABELS).as_struct().columns();
        let compared: Vec<ArrayRef> = self
            .compared
            .iter()
            .map(|&i| Arc::clone(&columns[i]))
            .collect();
        match &mut self.labels {
            Some(labels) => labels.intern(&compared, &mut self.series)?,
            None => {
                self.series.clear();
                self.series.resize(kept.num_rows(), 0);
            }
        }
        if let Some(marks) = &mut self.marks {
            marks.observe(&kept, &self.series);
        }
        let mut series = Vec::with_capacity(self.series.len());
        for &id in &self.series {
            series.push(index(id)?);
        }

        let samples = kept.project(&[kept.schema().index_of(SAMPLES)?])?;
        // A shared buffer does not shrink.
        drop((batch, kept));
        let samples = shrink(samples)?;
        let bytes = self.counted.count_batch_with_array_overhead(&samples);
        self.batch_bytes += bytes;
        self.rows += series.len();
        self.batches.push(Held {
            samples,
            bytes,
            rows_left: series.len(),
            series,
        });
        self.memory.resize(self.held())
    }

    fn held(&self) -> usize {
        let labels = self.labels.as_ref().map_or(0, |labels| labels.size());
        let marks = self.marks.as_ref().map_or(0, |m| m.first.capacity());
        self.batch_bytes
            + labels
            + marks * size_of::<(i64, bool)>()
            + self.batches.capacity() * size_of::<Held>()
            + self.rows * size_of::<u32>()
            + self.series.capacity() * size_of::<usize>()
    }

    fn into_series(mut self, schema: SchemaRef, batch_size: usize) -> Result<StorageSeries> {
        let series = self.labels.as_ref().map_or(1, |labels| labels.len());
        // A store that cuts no blocks answers with one row per series, and
        // then the batches are in order already.
        let order = match self.rows <= series {
            true => None,
            false => {
                let bytes = Order::bytes(series, self.rows);
                self.memory.resize(self.held() + bytes)?;
                Some(Order::new(series, self.rows, &mut self.batches)?)
            }
        };
        let labels = match &mut self.labels {
            Some(labels) => labels.emit(EmitTo::All)?,
            None => Vec::new(),
        };
        let out = StorageSeries {
            schema,
            batch_size,
            batches: self.batches,
            counted: self.counted,
            batch_bytes: self.batch_bytes,
            label_bytes: labels.iter().map(|c| c.get_array_memory_size()).sum(),
            labels,
            marks: self.marks,
            order,
            next_series: 0,
            next_row: 0,
            apart_until: 0,
            next_batch: 0,
            memory: self.memory,
        };
        out.memory.resize(out.held())?;
        Ok(out)
    }
}

/// `batch` without the capacity its builders left unused, which would be held
/// until the inner result is complete.
fn shrink(batch: RecordBatch) -> Result<RecordBatch> {
    let (schema, mut columns, _) = batch.into_parts();
    for column in &mut columns {
        column.shrink_to_fit();
    }
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// The room to shrink the samples of `batch`: the times and the values move
/// one after the other.
fn largest_move(batch: &RecordBatch) -> usize {
    let list = column(batch, SAMPLES).as_list::<i32>();
    let samples = list.values().len();
    let offsets = list.value_offsets();
    // A slice of a larger result shares its buffers, and those stay.
    match (offsets[offsets.len() - 1] - offsets[0]) as usize == samples {
        true => samples * size_of::<f64>(),
        false => 0,
    }
}

/// Rows are counted in millions, so their indices are kept small.
fn index(i: usize) -> Result<u32> {
    u32::try_from(i).map_err(|_| {
        DataFusionError::ResourcesExhausted("a subquery has more than 2^32 series or rows".into())
    })
}

/// The rows of the inner result, those of one series together and in time
/// order.
struct Order {
    /// `(batch, row)`.
    rows: Vec<(u32, u32)>,
    /// Where the rows of each series start, and the end of the last.
    starts: Vec<u32>,
}

impl Order {
    fn bytes(series: usize, rows: usize) -> usize {
        rows * size_of::<(u32, u32)>() + (series + 1) * size_of::<u32>()
    }

    /// Takes the series of the rows out of `batches`.
    fn new(series: usize, rows: usize, batches: &mut [Held]) -> Result<Self> {
        index(rows)?;
        index(batches.len())?;
        // Counted one place ahead, so that placing the rows of a series moves
        // its count from where they start to where they end.
        let mut starts = vec![0u32; series + 1];
        for &series in batches.iter().flat_map(|batch| &batch.series) {
            if let Some(count) = starts.get_mut(series as usize + 2) {
                *count += 1;
            }
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut order = vec![(0, 0); rows];
        for (batch, held) in batches.iter_mut().enumerate() {
            for (row, series) in std::mem::take(&mut held.series).into_iter().enumerate() {
                let next = &mut starts[series as usize + 1];
                order[*next as usize] = (batch as u32, row as u32);
                *next += 1;
            }
        }
        // The blocks of a series mostly arrive in time order.
        let first_ms = |&(batch, row): &(u32, u32)| {
            samples_of(&batches[batch as usize].samples, row as usize).0[0]
        };
        for ends in starts.windows(2) {
            let rows = &mut order[ends[0] as usize..ends[1] as usize];
            if !rows.is_sorted_by_key(first_ms) {
                rows.sort_by_cached_key(first_ms);
            }
        }
        Ok(Self {
            rows: order,
            starts,
        })
    }
}

/// The inner result as the function over it reads it. After `StorageSeries`
/// in Go Prometheus.
struct StorageSeries {
    schema: SchemaRef,
    batch_size: usize,
    batches: Vec<Held>,
    counted: RecordBatchMemoryTracker,
    batch_bytes: usize,
    /// The compared labels of each series.
    labels: Vec<ArrayRef>,
    label_bytes: usize,
    marks: Option<Marks>,
    /// `None` if every series is one row, so the batches can leave as they
    /// came.
    order: Option<Order>,
    next_series: usize,
    next_row: usize,
    /// The rows before this one are known to be chunks of their own.
    apart_until: usize,
    next_batch: usize,
    memory: Memory,
}

impl StorageSeries {
    fn held(&self) -> usize {
        let order = self.order.as_ref();
        let marks = self.marks.as_ref().map_or(0, |m| m.first.capacity());
        self.batch_bytes
            + self.label_bytes
            + marks * size_of::<(i64, bool)>()
            + self.batches.capacity() * size_of::<Held>()
            + order.map_or(0, |o| Order::bytes(o.starts.len() - 1, o.rows.len()))
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        match self.order.take() {
            None => self.next_as_it_came(),
            Some(order) => {
                let batch = self.next_regrouped(&order);
                self.order = Some(order);
                batch
            }
        }
    }

    /// No sample is copied. The charge ends as the batch leaves, because
    /// `SeriesEvalExec` charges the batch it reads.
    fn next_as_it_came(&mut self) -> Result<Option<RecordBatch>> {
        let Some(held) = self.batches.get_mut(self.next_batch) else {
            return Ok(None);
        };
        self.next_batch += 1;
        self.batch_bytes -= std::mem::take(&mut held.bytes);
        let ids = std::mem::take(&mut held.series);
        let ids = ids.into_iter().map(u64::from).collect();
        let left = RecordBatch::new_empty(held.samples.schema());
        let samples = std::mem::replace(&mut held.samples, left);
        let out = self.batch(Arc::clone(samples.column(0)), ids)?;
        self.memory.resize(self.held())?;
        Ok(Some(out))
    }

    /// The rows of a series lie in as many batches as it has blocks, so they
    /// are copied together, one bounded batch at a time. Slices would copy
    /// no sample, but every one is a batch of one row to the reader.
    fn next_regrouped(&mut self, order: &Order) -> Result<Option<RecordBatch>> {
        if self.next_row == order.rows.len() {
            return Ok(None);
        }
        let schema = Arc::clone(&self.schema);
        let DataType::List(sample_item) = schema.field(1).data_type() else {
            return internal_err!("EvalSubqueryExec needs canonical samples");
        };
        let mut samples = SamplesBuilder::default();
        let mut ids = Vec::new();
        let mut copied = 0;
        let mut read = Vec::new();
        while self.next_row < order.rows.len() && ids.len() < self.batch_size {
            let end = order.starts[self.next_series + 1] as usize;
            let chunk = self.chunk_rows(&order.rows[self.next_row..end]);
            let taken = &order.rows[self.next_row..self.next_row + chunk];
            let count = taken
                .iter()
                .map(|&row| self.samples_at(row).0.len())
                .sum::<usize>();
            if copied > 0 && copied + count > BATCH_SAMPLES {
                break;
            }
            if let &[row] = taken {
                let (ts, vs) = self.samples_at(row);
                samples.append_samples(ts, vs);
            } else {
                let spans: Vec<_> = taken.iter().map(|&row| self.samples_at(row)).collect();
                samples.merge(&spans).map_err(|e| match e {
                    SeriesError::Invalid(message) => {
                        DataFusionError::External(Box::new(EngineError::Query(message)))
                    }
                    SeriesError::Arrow(e) => e.into(),
                })?;
            }
            samples.finish_row();
            copied += count;
            ids.push(self.next_series as u64);
            for &(batch, _) in taken {
                let held = &mut self.batches[batch as usize];
                held.rows_left -= 1;
                if held.rows_left == 0 {
                    read.push(batch as usize);
                }
            }
            self.next_row += chunk;
            if self.next_row == end {
                self.next_series += 1;
            }
        }
        let samples = samples_with_declared_fields(samples.take_all(), sample_item)?;
        let batch = self.batch(Arc::new(samples), ids)?;
        // For a moment there are two copies of these rows.
        self.memory
            .resize(self.held() + batch.get_array_memory_size())?;
        for read in read {
            let held = &mut self.batches[read];
            self.batch_bytes -= self
                .counted
                .uncount_batch_with_array_overhead(&held.samples);
            held.samples = RecordBatch::new_empty(held.samples.schema());
        }
        self.memory.resize(self.held())?;
        Ok(Some(batch))
    }

    /// How many of `rows`, what is left of a series, make one chunk: one, or
    /// every row if they interleave. Blocks follow each other, but two inner
    /// series that lost their names need not, and a chunk may not start
    /// before the one ahead of it ends.
    fn chunk_rows(&mut self, rows: &[(u32, u32)]) -> usize {
        if self.next_row < self.apart_until {
            return 1;
        }
        let apart = rows
            .windows(2)
            .all(|pair| self.samples_at(pair[0]).0.last() < self.samples_at(pair[1]).0.first());
        match apart {
            true => {
                self.apart_until = self.next_row + rows.len();
                1
            }
            false => rows.len(),
        }
    }

    fn samples_at(&self, (batch, row): (u32, u32)) -> (&[i64], &[f64]) {
        samples_of(&self.batches[batch as usize].samples, row as usize)
    }

    fn batch(&self, samples: ArrayRef, ids: Vec<u64>) -> Result<RecordBatch> {
        let [start, end] = ALL_TIME.columns(ids.len());
        let labels = Arc::new(self.labels_of(&ids)?);
        let ids = Arc::new(UInt64Array::from(ids));
        Ok(RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![labels, samples, start, end, ids],
        )?)
    }

    /// Copied, because a view of the labels would charge the reader for those
    /// of every series.
    fn labels_of(&self, ids: &[u64]) -> Result<StructArray> {
        let DataType::Struct(fields) = self.schema.field(0).data_type() else {
            return internal_err!("EvalSubqueryExec needs canonical labels");
        };
        if fields.is_empty() {
            return Ok(StructArray::new_empty_fields(ids.len(), None));
        }
        let mut compared = self.labels.iter();
        let columns = fields.iter().map(|field| {
            let mut out = StringViewBuilder::with_capacity(ids.len());
            match &self.marks {
                Some(marks) if field.name() == DROP_NAME => {
                    for &id in ids {
                        out.append_value(if marks.first[id as usize].1 { DROP } else { "" });
                    }
                }
                _ => {
                    let values = compared.next().expect("a label per field").as_string_view();
                    for &id in ids {
                        out.append_value(values.value(id as usize));
                    }
                }
            }
            Arc::new(out.finish()) as ArrayRef
        });
        let columns = columns.collect();
        Ok(StructArray::try_new(fields.clone(), columns, None)?)
    }
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> &'a ArrayRef {
    batch.column_by_name(name).expect("bound inner column")
}

fn samples_of(batch: &RecordBatch, row: usize) -> (&[i64], &[f64]) {
    let samples = column(batch, SAMPLES).as_list::<i32>();
    let offsets = samples.value_offsets();
    let (from, to) = (offsets[row] as usize, offsets[row + 1] as usize);
    let (ts, vs) = series::sample_slices(samples.values().as_struct());
    (&ts[from..to], &vs[from..to])
}
