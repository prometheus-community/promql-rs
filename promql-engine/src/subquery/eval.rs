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
use datafusion::logical_expr::{Expr, Extension, LogicalPlan, UserDefinedLogicalNodeCore};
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

use crate::drop_name::DROP_NAME;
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

/// One row of the inner result.
struct Row {
    series: usize,
    first_ms: i64,
    batch: usize,
    row: usize,
}

/// The inner result as it arrives, and which series each row belongs to.
struct Inner {
    /// Each batch with what holding it adds to the memory held before it: an
    /// aggregation hands over slices of one allocation.
    batches: Vec<(RecordBatch, usize)>,
    counted: RecordBatchMemoryTracker,
    batch_bytes: usize,
    rows: Vec<Row>,
    /// The label columns two rows are compared by, `None` without any.
    ///
    /// Without [`DROP_NAME`]: Go Prometheus groups by `Metric`, which leaves
    /// out `DropName`, so the two sides of `rate(x[5m]) or x` are one series.
    labels: Option<Box<dyn GroupValues>>,
    compared: Vec<usize>,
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
        Ok(Self {
            batches: Vec::new(),
            counted: RecordBatchMemoryTracker::new(),
            batch_bytes: 0,
            rows: Vec::new(),
            labels,
            compared,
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
        // A shared buffer does not shrink.
        drop(batch);
        let batch = self.shrink(kept)?;
        let columns = column(&batch, LABELS).as_struct().columns();
        let compared: Vec<ArrayRef> = self
            .compared
            .iter()
            .map(|&i| Arc::clone(&columns[i]))
            .collect();
        match &mut self.labels {
            Some(labels) => labels.intern(&compared, &mut self.series)?,
            None => {
                self.series.clear();
                self.series.resize(batch.num_rows(), 0);
            }
        }
        let at = self.batches.len();
        self.rows
            .extend(self.series.iter().enumerate().map(|(row, &series)| Row {
                series,
                first_ms: samples_of(&batch, row).0[0],
                batch: at,
                row,
            }));
        let bytes = self.counted.count_batch_with_array_overhead(&batch);
        self.batch_bytes += bytes;
        self.batches.push((batch, bytes));
        self.memory.resize(self.held())
    }

    fn held(&self) -> usize {
        let labels = self.labels.as_ref().map_or(0, |labels| labels.size());
        self.batch_bytes
            + labels
            + self.rows.capacity() * size_of::<Row>()
            + self.series.capacity() * size_of::<usize>()
    }

    /// `batch` without the capacity its builders left unused, which would be
    /// held until the inner result is complete.
    fn shrink(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        // Only what the batches before it do not hold already. A buffer may
        // move below, so the batch is counted again once it is held.
        let added = self.counted.count_batch_with_array_overhead(&batch);
        self.counted.uncount_batch_with_array_overhead(&batch);
        self.memory
            .resize(self.held() + added + largest_move(&batch))?;
        let (schema, mut columns, _) = batch.into_parts();
        for column in &mut columns {
            column.shrink_to_fit();
        }
        Ok(RecordBatch::try_new(schema, columns)?)
    }

    fn into_series(self, schema: SchemaRef, batch_size: usize) -> Result<StorageSeries> {
        let series = self.labels.as_ref().map_or(1, |labels| labels.len());
        let Self {
            batches,
            mut rows,
            memory,
            ..
        } = self;
        // A store that cuts no blocks answers with one row per series, and
        // then the batches are in order already.
        let in_order = rows.len() <= series;
        if !in_order {
            rows.sort_unstable_by_key(|row| (row.series, row.first_ms));
        }
        let out = StorageSeries {
            schema,
            batch_size,
            batches,
            in_order,
            rows,
            next_row: 0,
            apart_until: 0,
            next_batch: 0,
            memory,
        };
        out.memory.resize(out.held())?;
        Ok(out)
    }
}

/// The room for the largest buffer of `batch` that shrinking may copy: one
/// moves at a time.
fn largest_move(batch: &RecordBatch) -> usize {
    let list = column(batch, SAMPLES).as_list::<i32>();
    let samples = list.values().len();
    let offsets = list.value_offsets();
    if (offsets[offsets.len() - 1] - offsets[0]) as usize != samples {
        // A slice of a larger result shares its buffers, and those stay.
        return 0;
    }
    let strings = column(batch, LABELS)
        .as_struct()
        .columns()
        .iter()
        .filter_map(|column| column.as_string_view_opt())
        .flat_map(|column| column.data_buffers().iter())
        .map(|buffer| buffer.len())
        .max();
    (samples * size_of::<f64>())
        .max(batch.num_rows() * size_of::<u128>())
        .max(strings.unwrap_or(0))
}

/// The rows of the inner result, those of one series together and in time
/// order. After `StorageSeries` in Go Prometheus.
struct StorageSeries {
    schema: SchemaRef,
    batch_size: usize,
    batches: Vec<(RecordBatch, usize)>,
    /// Every series is one row, so the batches can leave as they came.
    in_order: bool,
    rows: Vec<Row>,
    next_row: usize,
    /// The rows before this one are known to be chunks of their own.
    apart_until: usize,
    next_batch: usize,
    memory: Memory,
}

impl StorageSeries {
    fn held(&self) -> usize {
        self.batches.iter().map(|(_, bytes)| bytes).sum::<usize>()
            + self.rows.capacity() * size_of::<Row>()
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if self.next_row == self.rows.len() {
            return Ok(None);
        }
        match self.in_order {
            true => self.next_as_it_came(),
            false => self.next_regrouped(),
        }
        .map(Some)
    }

    /// No sample is copied. The charge ends as the batch leaves, because
    /// `SeriesEvalExec` charges the batch it reads.
    fn next_as_it_came(&mut self) -> Result<RecordBatch> {
        let (batch, bytes) = &mut self.batches[self.next_batch];
        *bytes = 0;
        let batch = std::mem::replace(batch, RecordBatch::new_empty(batch.schema()));
        self.next_batch += 1;
        let rows = self.next_row..self.next_row + batch.num_rows();
        self.next_row = rows.end;
        let ids = self.rows[rows].iter().map(|row| row.series as u64);
        let out = self.batch(
            Arc::clone(column(&batch, LABELS)),
            Arc::clone(column(&batch, SAMPLES)),
            ids.collect(),
        )?;
        self.memory.resize(self.held())?;
        Ok(out)
    }

    /// The rows of a series lie in as many batches as it has blocks, so they
    /// are copied together, one bounded batch at a time. Slices would copy
    /// no sample, but every one is a batch of one row to the reader.
    fn next_regrouped(&mut self) -> Result<RecordBatch> {
        let schema = Arc::clone(&self.schema);
        let (DataType::Struct(fields), DataType::List(sample_item)) =
            (schema.field(0).data_type(), schema.field(1).data_type())
        else {
            return internal_err!("EvalSubqueryExec needs canonical labels and samples");
        };
        let mut labels: Vec<_> = fields.iter().map(|_| StringViewBuilder::new()).collect();
        let mut samples = SamplesBuilder::default();
        let mut ids = Vec::new();
        let mut copied = 0;
        while self.next_row < self.rows.len() && ids.len() < self.batch_size {
            let taken = self.next_row..self.next_row + self.chunk_rows();
            let count = self.rows[taken.clone()]
                .iter()
                .map(|row| self.samples_at(row).0.len())
                .sum::<usize>();
            if copied > 0 && copied + count > BATCH_SAMPLES {
                break;
            }
            let first = &self.rows[taken.start];
            if taken.len() == 1 {
                let (ts, vs) = self.samples_at(first);
                samples.append_samples(ts, vs);
            } else {
                let spans: Vec<_> = self.rows[taken.clone()]
                    .iter()
                    .map(|row| self.samples_at(row))
                    .collect();
                samples.merge(&spans).map_err(|e| match e {
                    SeriesError::Invalid(message) => {
                        DataFusionError::External(Box::new(EngineError::Query(message)))
                    }
                    SeriesError::Arrow(e) => e.into(),
                })?;
            }
            samples.finish_row();
            copied += count;
            let columns = column(&self.batches[first.batch].0, LABELS)
                .as_struct()
                .columns();
            for (builder, values) in labels.iter_mut().zip(columns) {
                builder.append_value(values.as_string_view().value(first.row));
            }
            ids.push(first.series as u64);
            self.next_row = taken.end;
        }
        let rows = ids.len();
        let labels = match fields.is_empty() {
            true => StructArray::new_empty_fields(rows, None),
            false => {
                let columns = labels
                    .iter_mut()
                    .map(|builder| Arc::new(builder.finish()) as ArrayRef)
                    .collect();
                StructArray::try_new(fields.clone(), columns, None)?
            }
        };
        let samples = samples_with_declared_fields(samples.take_all(), sample_item)?;
        let batch = self.batch(Arc::new(labels), Arc::new(samples), ids)?;
        // The inner rows are all still here, so for a moment there are two
        // copies of these.
        let held = self.held();
        self.memory.resize(held + batch.get_array_memory_size())?;
        self.memory.resize(held)?;
        Ok(batch)
    }

    /// How many rows from the next one on make one chunk: one, or every row
    /// of a series whose rows interleave. Blocks follow each other, but two
    /// inner series that lost their names need not, and a chunk may not
    /// start before the one ahead of it ends.
    fn chunk_rows(&mut self) -> usize {
        if self.next_row < self.apart_until {
            return 1;
        }
        let series = self.rows[self.next_row..]
            .chunk_by(|a, b| a.series == b.series)
            .next()
            .expect("a row is left");
        let apart = series
            .windows(2)
            .all(|pair| self.samples_at(&pair[0]).0.last() < Some(&pair[1].first_ms));
        let rows = series.len();
        match apart {
            true => {
                self.apart_until = self.next_row + rows;
                1
            }
            false => rows,
        }
    }

    fn samples_at(&self, row: &Row) -> (&[i64], &[f64]) {
        samples_of(&self.batches[row.batch].0, row.row)
    }

    fn batch(&self, labels: ArrayRef, samples: ArrayRef, ids: Vec<u64>) -> Result<RecordBatch> {
        let [start, end] = ALL_TIME.columns(ids.len());
        let ids = Arc::new(UInt64Array::from(ids));
        Ok(RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![labels, samples, start, end, ids],
        )?)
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
