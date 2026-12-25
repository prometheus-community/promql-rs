//! The operators between two vectors, as build and probe: upstream's
//! `VectorBinop`, `VectorAnd`, `VectorOr` and `VectorUnless`
//! (`promql/engine.go` at ccdfcea8) over whole series instead of one
//! step at a time.
//!
//! # Build and probe
//!
//! Matching pairs a left series with a right one when their labels agree
//! on the match signature. Upstream finds the pairs a step at a time by
//! putting one side in a map keyed by signature and walking the other.
//! This is that, once for the whole range: one operand is the *build*
//! side, drained first into what it put at each step of each signature,
//! and the other, *probe* side then streams through it.
//!
//! A probe row is a chunk of one series, and it leaves as a chunk of one
//! output series: its samples are never folded with the series' other
//! chunks, and its labels are never copied out of Arrow. Grouping both
//! operands by signature in one aggregation would find the same pairs,
//! but only by holding every series of both sides, labels owned and
//! samples spread over the whole grid, until its group is complete. For
//! `group_left` against an info metric that is one side of a handful of
//! series and another of everything.
//!
//! [`pairing`] is the arithmetic and comparison operators, [`sets`] is
//! `and`, `or` and `unless`; this module is the plan around them.
//!
//! # What the plan has to guarantee
//!
//! Matching is local to a signature, so the inputs are co-partitioned
//! by it. VectorBinop also needs to know whether the whole probe vector
//! is empty at a step; partitions merge that information at end of stream.
//! Two probe series that reach one
//! output label set at different steps leave as two rows, which the
//! result contract allows (`docs/engine.md`).

use std::cmp::Ordering;
use std::fmt;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, DFSchema, DFSchemaRef, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::functions::core::expr_fn::get_field;
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{
    col, Expr, Extension, LogicalPlan, UserDefinedLogicalNode, UserDefinedLogicalNodeCore,
};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{apply_expression_roots, EmissionType};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
    InputDistributionRequirements, Partitioning, PlanProperties, ReplaceChildrenOptions,
};
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};
use futures::StreamExt;

use self::pairing::{Checks, Pairing};
use self::sets::Sets;
use super::{literal, Matching, Op, LHS, RHS};
use crate::aggregate::Grid;
use crate::plan::RangeQuery;
use crate::series::{self, LABELS, SAMPLES};

mod pairing;
mod rows;
mod sets;

const NAME: &str = "VectorBinop";

/// The upstream function an operator ports, which is the name a plan
/// shows it under.
fn upstream(op: Op) -> &'static str {
    match op {
        Op::And => "VectorAnd",
        Op::Or => "VectorOr",
        Op::Unless => "VectorUnless",
        _ => NAME,
    }
}

/// Two operands, each `(labels, samples)` with the labels widened to
/// `names`, and the operator between them. One node for all of them;
/// [`upstream`] is the name a plan shows.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct VectorBinop {
    lhs: LogicalPlan,
    rhs: LogicalPlan,
    op: Op,
    return_bool: bool,
    drop_metadata: bool,
    matching: Matching,
    /// The label columns of both inputs and of the output.
    names: Vec<String>,
    grid: Grid,
    schema: DFSchemaRef,
}

impl PartialOrd for VectorBinop {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // As `SeriesEval`: the semantic fields, not the derived schema.
        // A matching has no order of its own, and its spelling does.
        let key = |node: &Self| {
            (
                node.op,
                node.return_bool,
                node.drop_metadata,
                node.matching.literal(),
            )
        };
        (&self.lhs, &self.rhs, key(self), &self.names, self.grid).partial_cmp(&(
            &other.lhs,
            &other.rhs,
            key(other),
            &other.names,
            other.grid,
        ))
    }
}

impl VectorBinop {
    pub(crate) fn try_new(
        [lhs, rhs]: [LogicalPlan; 2],
        op: Op,
        return_bool: bool,
        delayed_name_removal: bool,
        matching: Matching,
        names: Vec<String>,
        range: &RangeQuery,
    ) -> Result<Self> {
        for input in [&lhs, &rhs] {
            for column in [LABELS, SAMPLES] {
                input.schema().field_with_unqualified_name(column)?;
            }
        }
        Ok(Self {
            schema: Arc::new(DFSchema::try_from(series::schema(&names).as_ref().clone())?),
            grid: Grid::new(upstream(op), range.start_ms, range.end_ms, range.step_ms)?,
            lhs,
            rhs,
            op,
            return_bool,
            // resultMetric drops arithmetic metadata immediately. A delayed
            // bool comparison still needs it for group uniqueness checks.
            drop_metadata: op.changes_metric_schema() || (return_bool && !delayed_name_removal),
            matching,
            names,
        })
    }

    pub(crate) fn into_plan(self) -> LogicalPlan {
        LogicalPlan::Extension(Extension {
            node: Arc::new(self),
        })
    }
}

impl UserDefinedLogicalNodeCore for VectorBinop {
    fn name(&self) -> &str {
        upstream(self.op)
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.lhs, &self.rhs]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        Vec::new()
    }
    /// The operator as the query spelled it, so a plan reads back as
    /// PromQL.
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let spelling = spelling(self.op, self.return_bool, &self.matching);
        write!(f, "{}: {spelling}", upstream(self.op))
    }
    fn with_exprs_and_inputs(&self, exprs: Vec<Expr>, inputs: Vec<LogicalPlan>) -> Result<Self> {
        let Ok([lhs, rhs]) = <[LogicalPlan; 2]>::try_from(inputs) else {
            return internal_err!("{NAME} takes exactly two inputs");
        };
        if !exprs.is_empty() {
            return internal_err!("{NAME} takes no expressions");
        }
        Ok(Self {
            lhs,
            rhs,
            ..self.clone()
        })
    }
    // The default keeps every column of both inputs and lets no filter
    // or limit through: a row here is half of a pair, not a result.
}

fn spelling(op: Op, return_bool: bool, matching: &Matching) -> String {
    let (op, matching) = (literal(op, return_bool), matching.literal());
    match matching.is_empty() {
        true => op.to_string(),
        false => format!("{op} {matching}"),
    }
}

#[derive(Debug)]
pub(crate) struct VectorBinopPlanner;

#[async_trait]
impl ExtensionPlanner for VectorBinopPlanner {
    async fn plan_extension(
        &self,
        planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(node) = node.as_any().downcast_ref::<VectorBinop>() else {
            return Ok(None);
        };
        let ([lhs_logical, rhs_logical], [lhs, rhs]) = (logical_inputs, physical_inputs) else {
            return internal_err!("{NAME} requires two logical and two physical inputs");
        };
        let config = Config::new(
            node.op,
            node.return_bool,
            node.drop_metadata,
            node.matching.clone(),
            node.names.clone(),
            node.grid,
        );
        // The signature, as an expression over each input, is what the
        // two sides are co-partitioned by.
        let keys = |input: &LogicalPlan| {
            config
                .signature
                .iter()
                .map(|&column| {
                    planner.create_physical_expr(
                        &get_field(col(LABELS), config.names[column].as_str()),
                        input.schema(),
                        session,
                        planning_ctx,
                    )
                })
                .collect::<Result<Vec<_>>>()
        };
        let keys = [keys(lhs_logical)?, keys(rhs_logical)?];
        Ok(Some(Arc::new(VectorBinopExec::try_new(
            Arc::clone(lhs),
            Arc::clone(rhs),
            keys,
            Arc::new(config),
        )?)))
    }
}

/// The operator and its match signature, decided once per query.
#[derive(Debug)]
struct Config {
    op: Op,
    return_bool: bool,
    drop_metadata: bool,
    matching: Matching,
    grid: Grid,
    /// The label columns, in the order both inputs and the output carry
    /// them.
    names: Vec<String>,
    /// The columns of the match signature.
    signature: Vec<usize>,
}

impl Config {
    fn new(
        op: Op,
        return_bool: bool,
        drop_metadata: bool,
        matching: Matching,
        names: Vec<String>,
        grid: Grid,
    ) -> Self {
        let signature = (0..names.len())
            .filter(|&column| matching.in_signature(&names[column]))
            .collect();
        Self {
            op,
            return_bool,
            drop_metadata,
            matching,
            grid,
            names,
            signature,
        }
    }

    /// Which input is drained first. For the operators that pair two
    /// values it is the side holding at most one series per match
    /// group; [`sets`] says why `or` builds the left.
    fn build_side(&self) -> usize {
        match self.op {
            Op::Or => LHS,
            Op::And | Op::Unless => RHS,
            _ => self.matching.one_side(),
        }
    }

    fn schema(&self) -> SchemaRef {
        series::schema(&self.names)
    }

    fn matcher(self: &Arc<Self>, checks: &Arc<Mutex<Checks>>) -> Box<dyn Matcher> {
        match self.op.is_set() {
            true => Box::new(Sets::new(Arc::clone(self), self.schema())),
            false => Box::new(Pairing::new(Arc::clone(self), Arc::clone(checks))),
        }
    }
}

/// What one partition does with its two inputs, in the order the
/// stream calls it: every build batch, [`Matcher::built`], every probe
/// batch, [`Matcher::finish`].
trait Matcher: Send {
    /// One batch of the build side, and what can already be answered.
    fn build(&mut self, batch: RecordBatch) -> Result<Option<RecordBatch>>;
    /// Even an empty build must drain the probe: a nested expression
    /// can report an error only at the end of its stream.
    fn built(&mut self) -> Result<()> {
        Ok(())
    }
    fn probe(&mut self, batch: &RecordBatch) -> Result<Option<RecordBatch>>;
    /// The probe side is exhausted: what could not be answered before,
    /// or the failure the query ends on.
    fn finish(&mut self) -> Result<Option<RecordBatch>>;
    /// The heap bytes held, for the memory reservation.
    fn size(&self) -> usize;
}

/// The children are the operands as written, left then right,
/// whichever of them is the build side.
#[derive(Debug)]
pub(crate) struct VectorBinopExec {
    children: [Arc<dyn ExecutionPlan>; 2],
    /// The signature as an expression over each child.
    keys: [Vec<Arc<dyn PhysicalExpr>>; 2],
    config: Arc<Config>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    // A fresh reduction per execution, via reset_plan_states/replace_children.
    checks: Arc<Mutex<Checks>>,
}

impl VectorBinopExec {
    fn try_new(
        lhs: Arc<dyn ExecutionPlan>,
        rhs: Arc<dyn ExecutionPlan>,
        keys: [Vec<Arc<dyn PhysicalExpr>>; 2],
        config: Arc<Config>,
    ) -> Result<Self> {
        let children = [lhs, rhs];
        let probe = children[1 - config.build_side()].properties();
        let checks = Checks::new(probe.partitioning.partition_count());
        let properties = PlanProperties::new(
            EquivalenceProperties::new(config.schema()),
            Partitioning::UnknownPartitioning(probe.partitioning.partition_count()),
            // Nothing leaves before the build side is drained, and
            // everything after that leaves as it is probed.
            EmissionType::Incremental,
            probe.boundedness,
        )
        .into();
        Ok(Self {
            children,
            keys,
            config,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            checks: Arc::new(Mutex::new(checks)),
        })
    }
}

impl DisplayAs for VectorBinopExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let config = &self.config;
        let side = match config.build_side() {
            LHS => "left",
            _ => "right",
        };
        let spelling = spelling(config.op, config.return_bool, &config.matching);
        write!(f, "{}Exec: {spelling}, build={side}", upstream(config.op))
    }
}

impl ExecutionPlan for VectorBinopExec {
    fn name(&self) -> &str {
        "VectorBinopExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.children.iter().collect()
    }
    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        // A match group in one partition is what makes every check on
        // it local. `on()` has one group and no key to hash.
        let [lhs, rhs] = &self.keys;
        if lhs.is_empty() {
            return InputDistributionRequirements::new(vec![
                Distribution::SinglePartition,
                Distribution::SinglePartition,
            ]);
        }
        InputDistributionRequirements::co_partitioned(vec![
            Distribution::KeyPartitioned(lhs.clone()),
            Distribution::KeyPartitioned(rhs.clone()),
        ])
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(self.keys.iter().flatten(), f)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions {
                children_properties: ChildrenPropertiesMode::Recompute,
            },
        )
    }
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Ok([lhs, rhs]) = <[Arc<dyn ExecutionPlan>; 2]>::try_from(children) else {
            return internal_err!("VectorBinopExec takes exactly two children");
        };
        Ok(Arc::new(Self::try_new(
            lhs,
            rhs,
            self.keys.clone(),
            Arc::clone(&self.config),
        )?))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let partitions =
            |child: &Arc<dyn ExecutionPlan>| child.properties().partitioning.partition_count();
        let [lhs, rhs] = &self.children;
        if partitions(lhs) != partitions(rhs) {
            return internal_err!(
                "VectorBinopExec: {} left partitions against {} right ones",
                partitions(lhs),
                partitions(rhs)
            );
        }
        let build = self.config.build_side();
        let run = Run {
            matcher: self.config.matcher(&self.checks),
            phase: Phase::Build,
            build: self.children[build].execute(partition, Arc::clone(&context))?,
            probe: self.children[1 - build].execute(partition, Arc::clone(&context))?,
            reservation: MemoryConsumer::new(format!("VectorBinopExec[{partition}]"))
                .register(&context.runtime_env().memory_pool),
            baseline: BaselineMetrics::new(&self.metrics, partition),
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            futures::stream::try_unfold(run, Run::next),
        )))
    }
}

enum Phase {
    Build,
    Probe,
    Done,
}

/// One partition's stream: the build side drained into the
/// [`Matcher`], then the probe side answered batch by batch.
struct Run {
    matcher: Box<dyn Matcher>,
    phase: Phase,
    build: SendableRecordBatchStream,
    probe: SendableRecordBatchStream,
    reservation: MemoryReservation,
    baseline: BaselineMetrics,
}

impl Run {
    async fn next(mut self) -> Result<Option<(RecordBatch, Self)>> {
        loop {
            let out = match self.phase {
                Phase::Build => match self.build.next().await {
                    Some(batch) => self.timed(|matcher| matcher.build(batch?))?,
                    None => {
                        self.timed(|matcher| matcher.built())?;
                        self.phase = Phase::Probe;
                        None
                    }
                },
                Phase::Probe => match self.probe.next().await {
                    Some(batch) => self.timed(|matcher| matcher.probe(&batch?))?,
                    None => {
                        self.phase = Phase::Done;
                        self.timed(|matcher| matcher.finish())?
                    }
                },
                Phase::Done => return Ok(None),
            };
            self.reservation.try_resize(self.matcher.size())?;
            if let Some(out) = out {
                self.baseline.record_output(out.num_rows());
                return Ok(Some((out, self)));
            }
        }
    }

    fn timed<T>(&mut self, work: impl FnOnce(&mut dyn Matcher) -> Result<T>) -> Result<T> {
        let _timer = self.baseline.elapsed_compute().timer();
        work(self.matcher.as_mut())
    }
}

/// What the tests of [`pairing`] and [`sets`] share: an operand written
/// out as rows, and an answer read back as them.
#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{
        Array, ArrayRef, AsArray, Float64Array, ListArray, StringViewBuilder, StructArray,
        TimestampMillisecondArray,
    };
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::matcher::METRIC_NAME;

    /// Sorted, as the canonical struct sorts them.
    pub(super) const NAMES: [&str; 4] = [METRIC_NAME, "path", "pod", "zone"];

    /// One chunk row: its labels in [`NAMES`]' order, then its samples.
    pub(super) type Row<'a> = ([&'a str; 4], &'a [(i64, f64)]);

    /// One output row, read the same way.
    pub(super) type Out = (Vec<String>, Vec<(i64, f64)>);

    impl Config {
        /// Over [`NAMES`] and four steps, 10s apart.
        pub(super) fn for_test(op: Op, return_bool: bool, matching: Matching) -> Self {
            let names = NAMES.iter().map(|n| n.to_string()).collect();
            let grid = Grid::new(upstream(op), 0, 30_000, 10_000).unwrap();
            Self::new(
                op,
                return_bool,
                op.changes_metric_schema(),
                matching,
                names,
                grid,
            )
        }
    }

    /// One operand as the planner hands it over: `(labels, samples)`.
    pub(super) fn side(rows: &[Row]) -> RecordBatch {
        let names: Vec<String> = NAMES.iter().map(|n| n.to_string()).collect();
        let DataType::Struct(fields) = series::labels_type(&names) else {
            unreachable!("a labels type is a struct")
        };
        let columns = (0..NAMES.len())
            .map(|column| {
                let mut builder = StringViewBuilder::new();
                for (labels, _) in rows {
                    builder.append_value(labels[column]);
                }
                Arc::new(builder.finish()) as ArrayRef
            })
            .collect();
        let labels = StructArray::try_new_with_length(fields, columns, None, rows.len()).unwrap();
        let mut offsets = vec![0i32];
        let (mut timestamps, mut values) = (Vec::new(), Vec::new());
        for (_, samples) in rows {
            for &(t, v) in *samples {
                timestamps.push(t);
                values.push(v);
            }
            offsets.push(timestamps.len() as i32);
        }
        let samples = ListArray::new(
            series::sample_item(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(StructArray::new(
                series::sample_fields(),
                vec![
                    Arc::new(TimestampMillisecondArray::from(timestamps)),
                    Arc::new(Float64Array::from(values)),
                ],
                None,
            )),
            None,
        );
        let schema = Schema::new(vec![
            Field::new(LABELS, labels.data_type().clone(), false),
            Field::new(SAMPLES, samples.data_type().clone(), false),
        ]);
        RecordBatch::try_new(Arc::new(schema), vec![Arc::new(labels), Arc::new(samples)]).unwrap()
    }

    pub(super) fn rows_of(batch: &RecordBatch) -> Vec<Out> {
        let labels = batch.column(0).as_struct();
        let samples = batch.column(1).as_list::<i32>();
        (0..batch.num_rows())
            .map(|row| {
                let labels = labels
                    .columns()
                    .iter()
                    .map(|c| c.as_string_view().value(row).to_string())
                    .collect();
                let entries = samples.value(row);
                let (timestamps, values) = series::sample_slices(entries.as_struct());
                let samples = timestamps.iter().copied().zip(values.iter().copied());
                (labels, samples.collect())
            })
            .collect()
    }

    pub(super) fn out(labels: [&str; 4], samples: &[(i64, f64)]) -> Out {
        (
            labels.iter().map(|l| l.to_string()).collect(),
            samples.to_vec(),
        )
    }

    #[test]
    fn grid_errors_name_the_set_operator() {
        let input = LogicalPlan::EmptyRelation(datafusion::logical_expr::EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::try_from(series::schema(&[]).as_ref().clone()).unwrap()),
        });
        for op in [Op::And, Op::Or, Op::Unless] {
            let node = VectorBinop::try_new(
                [input.clone(), input.clone()],
                op,
                false,
                false,
                Matching::default(),
                vec![],
                &RangeQuery::new(0, 10_000, 10_000),
            )
            .unwrap();
            let error = node.grid.runs(&[1], |_, _, _| {}).unwrap_err();
            assert!(error.to_string().contains(upstream(op)), "{error}");
        }
    }

    /// A plan names each operator after the upstream function it ports.
    #[test]
    fn an_operator_is_named_for_the_function_it_ports() {
        assert_eq!(upstream(Op::Mul), "VectorBinop");
        assert_eq!(upstream(Op::Gtr), "VectorBinop");
        assert_eq!(upstream(Op::And), "VectorAnd");
        assert_eq!(upstream(Op::Or), "VectorOr");
        assert_eq!(upstream(Op::Unless), "VectorUnless");
    }

    /// `or` answers with its left operand as it reads it, so that is
    /// the side it builds; the other two filter the left.
    #[test]
    fn a_set_operator_builds_the_side_it_only_asks_about() {
        let side = |op| Config::for_test(op, false, Matching::default()).build_side();
        assert_eq!(side(Op::Or), LHS);
        assert_eq!(side(Op::And), RHS);
        assert_eq!(side(Op::Unless), RHS);
    }
}
