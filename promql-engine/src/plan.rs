//! From a parsed expression to a DataFusion [`LogicalPlan`].
//!
//! The planner walks the expression tree once, bottom up. Every node
//! yields a plan in the canonical schema plus the label names that schema
//! carries — the next node up needs those to decide its own labels.
//! Whatever is not planned is [`EngineError::Unsupported`], **named**: the
//! differential suite counts those by feature, so a precise name is how
//! progress becomes a number rather than "red".
//!
//! Selector and range evaluation share a typed logical boundary; everything
//! above it is stock DataFusion with one of this crate's functions in it:
//!
//! ```text
//! sum by (pod) (rate(http_requests_total[5m]))
//!
//! Projection: promql_labels('pod', __group__pod) AS labels, samples, block_start, block_end
//!   Aggregate: groupBy=[block_start, block_end, get_field(labels, 'pod') AS __group__pod],
//!              aggr=[promql_aggregate(floats, 'sum') AS floats]
//!     Projection: promql_labels(…without __name__) AS labels, samples, block_start, block_end
//!       SeriesEval: rate(floats[5m], …) per series per block
//!         TableScan: selector_0        ← SelectorTable over SeriesSource::select
//! ```
//!
//! SeriesEval lowers directly to the sole ID-contiguous evaluator, producing
//! canonical evaluated rows without exposing store IDs. Every upper group
//! key leads with the block so an aggregation holds partials for one block.
//! Each node projects back to canonical column order, because everything
//! above reads the shape by position through [`series::validate`].
//!
//! The `__group__` prefix on a group key keeps a label named `labels`
//! or `floats` from colliding with the engine's own columns; see
//! [`labels::group_exprs`]. [`labels::regroup`] restores the bare name.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use datafusion::catalog::Session;
use datafusion::common::{Column, ScalarValue};
use datafusion::datasource::{provider_as_source, MemTable};
use datafusion::functions::core::expr_fn::get_field;
use datafusion::functions::string::expr_fn::concat_ws;
use datafusion::logical_expr::{col, lit, LogicalPlan, LogicalPlanBuilder};
use promql_parser::ast::{
    AggregateExpr, AtModifier, BinaryExpr, Call, Expr, MatrixSelector, UnaryExpr,
    VectorMatchCardinality, VectorSelector,
};
use promql_parser::token::ItemType;

use crate::absent;
use crate::aggregate::{self, Op};
use crate::binary;
use crate::binary::histograms::Operator;
use crate::buffer::Kernel;
use crate::drop_name::{self, Reads, DROP_NAME};
use crate::elementwise;
use crate::error::EngineError;
use crate::histogram::HISTOGRAMS;
use crate::histogram_agg;
use crate::histogram_classic::{self, BUCKET_LABEL};
use crate::histogram_fn::{self, Map, ToFloat};
use crate::labels;
use crate::matcher::{effective_matchers, METRIC_NAME};
use crate::matrix;
use crate::params::{step_count, Params, Reach};
use crate::range::{Boundary, Func, RangeOp};
use crate::relabel;
use crate::selector;
use crate::series::{Block, Series, BLOCK_END, BLOCK_START, FLOATS, LABELS};
use crate::series_eval::SeriesEval;
use crate::sort;
use crate::source::{Grouping, SelectHints, SelectorTable, SeriesSource};
use crate::to_scalar;
use crate::value_type::{value_type, ValueType};
use crate::{scalar, series};

const CLEANUP_STAGE: &str = "cleanup";

/// Whether the result order is the root sort's, read through the cleanup
/// [`Planner::cleanup`] stacks over it.
pub(crate) fn result_is_sorted(plan: &LogicalPlan) -> bool {
    let below_cleanup = match plan {
        LogicalPlan::Projection(projection) => match projection.input.as_ref() {
            LogicalPlan::SubqueryAlias(alias)
                if alias
                    .alias
                    .table()
                    .starts_with(&format!("{CLEANUP_STAGE}_")) =>
            {
                alias.input.as_ref()
            }
            _ => plan,
        },
        _ => plan,
    };
    matches!(below_cleanup, LogicalPlan::Sort(_))
}

/// The range a query is evaluated over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeQuery {
    pub start_ms: i64,
    pub end_ms: i64,
    pub step_ms: i64,
    /// Prometheus's `--query.lookback-delta`, 5m by default.
    pub lookback_ms: i64,
}

impl RangeQuery {
    pub const DEFAULT_LOOKBACK: Duration = Duration::from_secs(5 * 60);

    pub fn new(start_ms: i64, end_ms: i64, step_ms: i64) -> Self {
        Self {
            start_ms,
            end_ms,
            step_ms,
            lookback_ms: millis(Self::DEFAULT_LOOKBACK),
        }
    }
}

/// Timestamps stay i64 milliseconds (Prometheus convention); this is the
/// one point where a `Duration` constant crosses into that world.
fn millis(d: Duration) -> i64 {
    i64::try_from(d.as_millis()).expect("duration exceeds i64 millis")
}

/// Checks the caller's range and returns it with the lookback resolved.
///
/// The bound on `start_ms`, `end_ms` and `lookback_ms` is what keeps the
/// kernels' `step - offset_ms - window_ms` (`selector.rs`, `buffer.rs`,
/// `range.rs`) and `select_range` inside an `i64`: a step lies in
/// `[start, end]` or is the `@` time, and each of the three terms is at most
/// `MAX_TIME_MS`, so the sum stays below `3 * MAX_TIME_MS < i64::MAX`. An
/// anchored or smoothed read start (`extended.rs`) subtracts the lookback
/// as a fourth term, and `4 * MAX_TIME_MS` still fits. The
/// per-selector `@`, offset and range checks use the same bound, so the
/// terms compose. The kernels saturate or wrap rather than fail, which
/// would turn an out-of-range query into an empty result.
fn validate(query: &RangeQuery) -> Result<RangeQuery, EngineError> {
    if query.step_ms <= 0 {
        return Err(EngineError::Query(format!(
            "step must be positive, got {}ms",
            query.step_ms
        )));
    }
    // Without this the failure surfaces as a store ordering error, which
    // blames the store for the caller's mistake.
    if query.start_ms > query.end_ms {
        return Err(EngineError::Query(format!(
            "end {}ms is before start {}ms",
            query.end_ms, query.start_ms
        )));
    }
    check_time_bound("the start", query.start_ms)?;
    check_time_bound("the end", query.end_ms)?;
    let mut query = *query;
    // Ports `Engine.NewRangeQuery` (`engine.go`): `lookbackDelta <= 0`
    // takes the engine's value, which is 5m unless configured (`NewEngine`
    // replaces 0 with `defaultLookbackDelta`). Zero would otherwise
    // give every selector an empty window and no rows.
    if query.lookback_ms <= 0 {
        query.lookback_ms = millis(RangeQuery::DEFAULT_LOOKBACK);
    }
    check_time_bound("the lookback", query.lookback_ms)?;
    Ok(query)
}

/// Plan `expr` as `NewRangeQuery` (`promql/engine.go` at 83962c35)
/// would run it: a value per step, so only a scalar or an instant vector
/// has a plan.
pub async fn plan(
    state: &dyn Session,
    source: &dyn SeriesSource,
    expr: &Expr,
    query: &RangeQuery,
    delayed_name_removal: bool,
) -> Result<LogicalPlan, EngineError> {
    // Every query comes through here, so this covers a `RangeQuery` built
    // as a struct literal as well as through `new`.
    let query = &validate(query)?;
    check_expr(expr)?;
    // `NewRangeQuery` refuses every expression type but these two. A
    // string and a range vector are answered only by an instant query,
    // which [`crate::Engine::instant_query_async`] gives them without
    // the grid this plan is built over.
    let typ = value_type(expr);
    if !matches!(typ, ValueType::Scalar | ValueType::Vector) {
        return Err(EngineError::Query(format!(
            "invalid expression type \"{}\" for range query, must be Scalar or instant Vector",
            typ.as_str()
        )));
    }
    plan_grid(state, source, expr, query, delayed_name_removal).await
}

/// Plan `expr` as `execEvalStmt` runs an instant query: a range of one
/// step whose answer is read as the expression's own type, so a range
/// selector is planned here and refused by [`plan`].
pub async fn plan_instant(
    state: &dyn Session,
    source: &dyn SeriesSource,
    expr: &Expr,
    at_ms: i64,
    delayed_name_removal: bool,
) -> Result<LogicalPlan, EngineError> {
    // The step is nominal: `Grid::new` wants it positive, and with equal
    // bounds nothing reads it but the hint the store hears.
    let query = &validate(&RangeQuery::new(at_ms, at_ms, 1))?;
    check_expr(expr)?;
    plan_grid(state, source, expr, query, delayed_name_removal).await
}

async fn plan_grid(
    state: &dyn Session,
    source: &dyn SeriesSource,
    expr: &Expr,
    query: &RangeQuery,
    delayed_name_removal: bool,
) -> Result<LogicalPlan, EngineError> {
    // `aggregate::Grid` checks the same constant; this half exists so
    // the user gets a query error naming the limit.
    let steps = step_count(query.start_ms, query.end_ms, query.step_ms);
    if steps > aggregate::MAX_STEPS as i128 {
        return Err(EngineError::Query(format!(
            "{}..{} every {}ms is {steps} steps, more than the {} this engine allows",
            query.start_ms,
            query.end_ms,
            query.step_ms,
            aggregate::MAX_STEPS
        )));
    }
    let mut planner = Planner {
        state,
        source,
        query,
        root: unwrap_arg(expr),
        selectors: 0,
        stages: 0,
        delayed_name_removal,
    };
    let planned = match range_selector(expr) {
        Some(ms) => planner.matrix(ms).await?,
        None => {
            let above = Above {
                reads: Some(Reads::default()),
                ..Above::default()
            };
            planner.expr(expr, above).await?
        }
    };
    planner.cleanup(planned)
}

/// The parse-time rules upstream holds an expression to before any of
/// it runs, for the ones our parser does not.
///
/// A whole-tree walk, as upstream's `checkAST` is, and for the same
/// reason: `1 > 1` is rejected wherever it sits, not only at the top.
/// These are `Query` errors — Prometheus refuses the query too, so the
/// engine is answering rather than admitting a gap — and they must come
/// before planning, or the scalar fold would quietly answer one of them.
fn check_expr(expr: &Expr) -> Result<(), EngineError> {
    match expr {
        Expr::Binary(b) => {
            // Down first: upstream's `checkAST` recurses before it
            // checks the node it is on, so `(1 > 1) and up` is refused
            // for the inner comparison and not for the outer operator.
            check_expr(&b.lhs)?;
            check_expr(&b.rhs)?;
            check_binary(b)
        }
        Expr::Aggregate(a) => {
            if let Some(param) = &a.param {
                check_expr(param)?;
            }
            check_expr(&a.expr)
        }
        Expr::Call(c) => c.args.iter().try_for_each(check_expr),
        Expr::MatrixSelector(ms) => check_expr(&ms.vector_selector),
        Expr::Subquery(s) => check_expr(&s.expr),
        Expr::Paren(p) => check_expr(&p.expr),
        Expr::Unary(u) => check_expr(&u.expr),
        Expr::StepInvariant(e) => check_expr(e),
        Expr::VectorSelector(_)
        | Expr::NumberLiteral(_)
        | Expr::StringLiteral(_)
        | Expr::Duration(_) => Ok(()),
    }
}

/// Upstream's `checkAST` arm for a binary expression
/// (`promql/parser/parse.go:760-828` at 83962c35), in its order and its
/// words.
///
/// The `bool` rule is here because the operators need it: a comparison
/// between two scalars folds to a 1 or a 0 either way, so without the
/// rule `1 > 1` would be answered rather than refused. The
/// `instant-query` branch adds the same rule for the same reason, and
/// the merge collapses the two into one.
fn check_binary(b: &BinaryExpr) -> Result<(), EngineError> {
    let (lhs, rhs) = (value_type(&b.lhs), value_type(&b.rhs));
    // In `parser/parse.go`'s own order (`:775` onwards at 83962c35), so
    // that a query breaking two of these is refused for the same one
    // Prometheus names.
    if b.return_bool && !is_comparison(b.op) {
        return Err(EngineError::Query(
            "bool modifier can only be used on comparison operators".into(),
        ));
    }
    // `1 > 1` is not a filter — there is nothing to filter — so upstream
    // makes the author write `bool` and say which of the two they meant.
    if is_comparison(b.op) && !b.return_bool && lhs == ValueType::Scalar && rhs == ValueType::Scalar
    {
        return Err(EngineError::Query(
            "comparisons between scalars must use BOOL modifier".into(),
        ));
    }
    if let Some(matching) = &b.vector_matching {
        // A label cannot both pick the match and be copied across it.
        if let Some(both) = matching
            .include
            .iter()
            .find(|name| matching.on && matching.matching_labels.contains(name))
        {
            return Err(EngineError::Query(format!(
                "label \"{both}\" must not occur in ON and GROUP clause at once"
            )));
        }
    }
    for side in [lhs, rhs] {
        if !matches!(side, ValueType::Scalar | ValueType::Vector) {
            return Err(EngineError::Query(
                "binary expression must contain only scalar and instant vector types".into(),
            ));
        }
    }
    // One switch upstream (`:805-824`), so the two arms are exclusive:
    // a modifier is only checked against the operator once both sides
    // are known to be vectors.
    let vectors = lhs == ValueType::Vector && rhs == ValueType::Vector;
    match &b.vector_matching {
        Some(matching) if !vectors => {
            // A scalar has no labels to match on. Only the named labels
            // are refused: upstream quietly throws the whole modifier
            // away otherwise, `group_left()` on a scalar included.
            if !matching.matching_labels.is_empty() {
                return Err(EngineError::Query(
                    "vector matching only allowed between instant vectors".into(),
                ));
            }
            if has_fill(matching) {
                return Err(EngineError::Query(
                    "filling in missing series only allowed between instant vectors".into(),
                ));
            }
        }
        // A set operator is many-to-many and nothing else: there is no
        // "one" side for `group_x` to copy a label off.
        Some(matching)
            if is_set(b.op)
                && matches!(
                    matching.card,
                    VectorMatchCardinality::ManyToOne | VectorMatchCardinality::OneToMany
                ) =>
        {
            return Err(EngineError::Query(format!(
                "no grouping allowed for \"{}\" operation",
                b.op
            )));
        }
        // Nothing to fill: a set operator never reads a value, so a
        // stand-in for a missing one has nothing to say.
        Some(matching) if is_set(b.op) && has_fill(matching) => {
            return Err(EngineError::Query(
                "filling in missing series not allowed for set operators".into(),
            ));
        }
        _ => {}
    }
    // A set operator is defined over signatures, and a scalar has no
    // labels to take one from.
    if is_set(b.op) && !vectors {
        return Err(EngineError::Query(format!(
            "set operator \"{}\" not allowed in binary scalar expression",
            b.op
        )));
    }
    Ok(())
}

/// The operators upstream's `IsComparisonOperator` answers for.
fn is_comparison(op: promql_parser::token::ItemType) -> bool {
    use promql_parser::token::ItemType::*;
    matches!(op, EqlC | Neq | Gtr | Lss | Gte | Lte)
}

fn has_fill(matching: &promql_parser::ast::VectorMatching) -> bool {
    matching.fill_values.lhs.is_some() || matching.fill_values.rhs.is_some()
}

/// The operators upstream's `IsSetOperator` answers for.
fn is_set(op: promql_parser::token::ItemType) -> bool {
    use promql_parser::token::ItemType::*;
    matches!(op, Land | Lor | Lunless)
}

/// The name both binary shapes give the node they add, so a plan reads
/// the same whichever side the scalar was on. Not the operator's own
/// spelling: `+_0` as a relation alias is a name nothing else in the
/// plan text would survive being asked to parse.
const BINARY_STAGE: &str = "binary";

/// The column a match group's output series arrive in, before `Unnest`
/// makes a row of each. Not a group alias and not a label name:
/// `labels::group_exprs` prefixes every key it makes, so nothing it
/// produces can be spelled this way.
const PAIRS: &str = "__pairs__";

/// What `Unnest` calls one field of an opened struct.
fn pair_column(field: &str) -> Column {
    Column::new_unqualified(format!("{PAIRS}.{field}"))
}

/// The operator a binary expression is, or the feature that stands in
/// the way of planning it.
///
/// Everything named here is a gap rather than a mistake — Prometheus
/// answers all of it — so each gets its own name: what the differential
/// suite counts is how many evaluations wait on which feature.
fn binary_op(b: &BinaryExpr) -> Result<(binary::Op, bool, binary::Matching), EngineError> {
    let op = binary::Op::from_token(b.op)
        .ok_or_else(|| EngineError::Unsupported(format!("the {} operator", b.op)))?;
    Ok((op, b.return_bool, matching_of(b)))
}

/// The matching modifiers of a binary expression between two vectors.
fn matching_of(b: &BinaryExpr) -> binary::Matching {
    let mut out = binary::Matching::default();
    if let Some(matching) = &b.vector_matching {
        out.card = match matching.card {
            VectorMatchCardinality::OneToOne => binary::Card::OneToOne,
            VectorMatchCardinality::ManyToOne => binary::Card::ManyToOne,
            VectorMatchCardinality::OneToMany => binary::Card::OneToMany,
            // Upstream rewrites a set operator's `CardOneToOne` to
            // `CardManyToMany` while parsing (`parser/parse.go:783` at
            // 83962c35) and this crate's parser does not, so nothing
            // reaches here spelling it -- but if it ever does, it means
            // the same thing `and` already means: every series on both
            // sides, which is the card a set operator plans with.
            VectorMatchCardinality::ManyToMany => binary::Card::OneToOne,
        };
        out.fill_lhs = matching.fill_values.lhs;
        out.fill_rhs = matching.fill_values.rhs;
        out.on = matching.on;
        out.labels = sorted(&matching.matching_labels);
        out.include = sorted(&matching.include);
    }
    out
}

/// Label names as the engine holds them everywhere: sorted and unique,
/// so that two spellings of one modifier plan to one plan.
fn sorted(names: &[String]) -> Vec<String> {
    let mut out = names.to_vec();
    out.sort();
    out.dedup();
    out
}

/// The step grid alone, for the expressions that are a function of the
/// step and nothing else.
fn grid_of(query: &RangeQuery) -> Params {
    Params {
        start_ms: query.start_ms,
        end_ms: query.end_ms,
        step_ms: query.step_ms,
        window_ms: 0,
        offset_ms: 0,
        at_ms: None,
        reach: Reach::NONE,
    }
}

/// A planned subexpression: the plan, the label names in its schema, and
/// which sample types its series can hold.
struct Planned {
    plan: LogicalPlan,
    /// All rows carry DropName without a per-row flag.
    marked: bool,
    label_names: Vec<String>,
    /// Whether a sample of this vector can be a float. False only below a
    /// store that selected no `floats` column, through the operators that
    /// answer a histogram with a histogram. `histogram_quantile` reads it
    /// to know no classic bucket can be among its input.
    floats: bool,
    /// Whether the plan has a `histograms` column. A plan without one
    /// carries nothing for native histograms, and every operator that
    /// reads only floats plans as it did before they existed.
    histograms: bool,
}

impl Planned {
    /// A vector of floats: what every expression was before histograms,
    /// and what most still are.
    fn floats(plan: LogicalPlan, label_names: Vec<String>) -> Self {
        Self {
            marked: false,
            plan,
            label_names,
            floats: true,
            histograms: false,
        }
    }

    /// `floats` with a float for every histogram merged in, the vector
    /// an operator sees that asks only whether a sample is there: `count`,
    /// `group` and `absent`. `labels` and the block pass through.
    fn with_histograms_as(self, value: f64) -> Result<Self, EngineError> {
        if !self.histograms {
            return Ok(self);
        }
        let plan = LogicalPlanBuilder::from(self.plan)
            .project(vec![
                col(LABELS),
                histogram_fn::merge(
                    col(FLOATS),
                    histogram_fn::to_floats(col(HISTOGRAMS), ToFloat::Constant(value)),
                )
                .alias(FLOATS),
                col(BLOCK_START),
                col(BLOCK_END),
            ])?
            .build()?;
        Ok(Self {
            plan,
            floats: true,
            histograms: false,
            ..self
        })
    }
}

struct Planner<'a> {
    state: &'a dyn Session,
    source: &'a dyn SeriesSource,
    query: &'a RangeQuery,
    /// The whole query, parentheses unwrapped.
    root: &'a Expr,
    /// Selectors seen so far; each becomes its own table `selector_N`.
    selectors: usize,
    /// Named nodes built so far — a folded table, an operator's alias.
    /// One counter for both, so no two names in one plan can collide.
    stages: usize,
    /// [`crate::EngineOptions::delayed_name_removal`].
    delayed_name_removal: bool,
}

type Planning<'f> = Pin<Box<dyn Future<Output = Result<Planned, EngineError>> + Send + 'f>>;

/// What stands directly above a selector, which is all the store gets
/// told about the query beyond its matchers and its range.
#[derive(Debug, Clone, Copy, Default)]
struct Above<'a> {
    /// The enclosing function or aggregation's PromQL name.
    func: Option<&'a str>,
    /// The nearest enclosing aggregation's labels, carried through the
    /// calls that map each series to one series and keep its labels.
    /// `func` stays the node nearest the selector, so under `rate` the
    /// store hears `func=rate` with the `by` of the `sum` above it.
    grouping: Option<&'a Grouping>,
    /// What the operators above read of a name-dropping call's metadata,
    /// carried as far as `grouping` is, plus through vector operators.
    reads: Option<Reads>,
}

impl Planner<'_> {
    /// What a marking call may keep: `reads`, or nothing at all where
    /// removal is not delayed, so the call drops the metadata at once.
    fn reads(&self, reads: Option<Reads>) -> Option<Reads> {
        match self.delayed_name_removal {
            true => reads,
            false => Some(Reads::default()),
        }
    }

    fn is_root_call(&self, call: &Call) -> bool {
        matches!(self.root, Expr::Call(root) if std::ptr::eq(root, call))
    }

    /// Upstream's `cleanupMetricLabels`, run once over the result. Above a
    /// root sort, as upstream sorts on the names it has not dropped yet;
    /// [`result_is_sorted`] looks through it.
    fn cleanup(&mut self, planned: Planned) -> Result<LogicalPlan, EngineError> {
        if !planned.marked && !drop_name::has_mark(&planned.label_names) {
            return Ok(planned.plan);
        }
        let stage = self.stage(CLEANUP_STAGE);
        Ok(LogicalPlanBuilder::from(planned.plan)
            .alias(stage)?
            .project(canonical(
                drop_name::cleanup(planned.marked).alias(LABELS),
                planned.histograms,
            ))?
            .build()?)
    }

    /// A name nothing else in this plan has, for a node the planner
    /// invents rather than one the store named.
    fn stage(&mut self, what: &str) -> String {
        let n = self.stages;
        self.stages += 1;
        format!("{what}_{n}")
    }

    /// The one unlabelled series a scalar expression is, over the grid.
    ///
    /// Upstream's `funcVector` hands back `Sample{Metric:
    /// labels.Labels{}, F: …}` (`promql/functions.go:2028-2034` at
    /// 83962c35), the scalar's value with an empty label set.
    ///
    /// Nothing here reads a series, so the values are folded while
    /// planning (`value` is [`crate::scalar::fold`] over an expression,
    /// or a function of the step alone) and the plan is the table
    /// holding them: no store is asked, and no kernel runs. The table is
    /// numbered because a query can hold more than one of them —
    /// `vector(1) + vector(2)`, once binary operators land — and two
    /// scans of the same name in one plan are one scan.
    fn scalar_series(
        &mut self,
        value: impl Fn(i64) -> Result<f64, EngineError>,
    ) -> Result<LogicalPlan, EngineError> {
        let mut timestamps = Vec::new();
        let mut values = Vec::new();
        for ts in grid_of(self.query).steps() {
            values.push(value(ts)?);
            timestamps.push(ts);
        }

        let series = Series::new(&[], timestamps, values)?;
        // One block over the whole grid: the series is complete here, and
        // an aggregate above groups by block, so a split would only hand it
        // partials to fold back together.
        let block = Block {
            start_ms: i64::MIN,
            end_ms: i64::MAX,
        };
        let batch = series::encode(&[], &[series], block)?;
        let table = MemTable::try_new(batch.schema(), vec![vec![batch]])?;
        // Not `selector_N`: nothing was selected, and a plan text that
        // said so would be misleading.
        let name = self.stage("scalar");
        Ok(LogicalPlanBuilder::scan(name, provider_as_source(Arc::new(table)), None)?.build()?)
    }

    /// Plan one node. `above` is what the store will be told sits over
    /// the selector this subtree bottoms out in.
    fn expr<'f>(&'f mut self, expr: &'f Expr, above: Above<'f>) -> Planning<'f> {
        Box::pin(async move {
            match expr {
                Expr::VectorSelector(vs) => self.selector(vs, above, selector::Pick::Value).await,
                Expr::Paren(p) => self.expr(&p.expr, above).await,
                Expr::Aggregate(a) => self.aggregate(a).await,
                Expr::Call(c) => self.call(c, above).await,
                Expr::Binary(b) => self.binary(expr, b, above.reads).await,
                Expr::Unary(u) => self.unary(expr, u, above).await,
                // A number is a scalar, and a scalar is one unlabelled
                // series over the grid, as `time()` is. A sign over a
                // number is a scalar-typed unary, which `unary` folds.
                Expr::NumberLiteral(_) => Ok(Planned {
                    marked: false,
                    plan: self.scalar_series(|ts| scalar::fold(expr, ts))?,
                    label_names: Vec::new(),
                    floats: true,
                    histograms: false,
                }),
                other => Err(EngineError::Unsupported(describe(other))),
            }
        })
    }

    /// The store's hints for one selector: the scan range and the window
    /// it must honour, and whatever else may let it read less.
    ///
    /// `range_ms` is the `[5m]` of a range selector, absent for an
    /// instant one. `step_ms` is always the step the caller passed: this
    /// engine has one entry point, so a query whose bounds happen to be
    /// equal is a one-step range query, not an instant one, and guessing
    /// otherwise would withhold a grid the store can still align to.
    fn hints(&self, params: &Params, range_ms: Option<i64>, above: Above) -> SelectHints {
        let (start_ms, end_ms) = params.select_range();
        SelectHints {
            start_ms,
            end_ms,
            // An anchored or smoothed step reads past its window, and
            // the store must reach back far enough at every block for it.
            window_ms: params.read_ms(),
            step_ms: Some(self.query.step_ms),
            range_ms,
            func: above.func.map(str::to_string),
            grouping: above.grouping.cloned(),
            shard: None,
        }
    }

    /// Ask the store for `vs` under `hints` and start a plan on the
    /// resulting table.
    async fn scan(
        &mut self,
        vs: &VectorSelector,
        hints: SelectHints,
    ) -> Result<(LogicalPlanBuilder, Vec<String>), EngineError> {
        reject_unsupported_modifiers(vs)?;
        let table = SelectorTable::try_new(
            self.state,
            self.source,
            &vs.name,
            &effective_matchers(vs),
            hints,
        )
        .await?;
        let label_names = table.label_names();
        let index = self.selectors;
        self.selectors += 1;
        let builder = LogicalPlanBuilder::scan(
            format!("selector_{index}"),
            provider_as_source(Arc::new(table)),
            None,
        )?;
        Ok((builder, label_names))
    }

    /// `pick` is the value, except under `timestamp(x)`, where the
    /// selector itself answers with each sample's time: see
    /// [`Planner::timestamp`].
    async fn selector(
        &mut self,
        vs: &VectorSelector,
        above: Above<'_>,
        pick: selector::Pick,
    ) -> Result<Planned, EngineError> {
        // `smoothSeries` reads a lookback either side of each step, which
        // is the lookback window plus one more past its end. Under
        // `timestamp(x smoothed)` upstream's
        // `rangeEvalTimestampFunctionOverVectorSelector` ignores the
        // modifier and picks as ever; `anchored` changes nothing without
        // a range, in `getTimeRangesForSelector` or in `eval`.
        let (kernel, reach) = if vs.smoothed && pick == selector::Pick::Value {
            let reach = Reach {
                before_ms: 0,
                after_ms: self.query.lookback_ms,
            };
            (Kernel::Range(RangeOp::Smooth), reach)
        } else {
            (Kernel::Selector(pick), Reach::NONE)
        };
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms: self.query.lookback_ms,
            offset_ms: offset_ms(vs)?,
            at_ms: resolve_at(vs, self.query),
            reach,
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        let hints = self.hints(&params, None, above);
        let (builder, label_names) = self.scan(vs, hints).await?;
        let source = builder.build()?;
        let floats = pick == selector::Pick::Timestamp || has_column(&source, FLOATS);
        let eval = SeriesEval::try_new(source, kernel, params)?.into_plan();
        let histograms = has_column(&eval, HISTOGRAMS);
        let builder = LogicalPlanBuilder::from(eval);
        let (labels_expr, label_names, marked) = match pick {
            selector::Pick::Value => (col(LABELS), label_names, false),
            // `funcTimestamp` emits with `DropName`.
            selector::Pick::Timestamp => {
                let (expr, names, marked) = drop_name::mark(&label_names, self.reads(above.reads));
                (expr.alias(LABELS), names, marked)
            }
        };
        let plan = builder
            .project(canonical(labels_expr, histograms))?
            .build()?;
        Ok(Planned {
            marked,
            plan,
            label_names,
            floats,
            histograms,
        })
    }

    /// `timestamp(v)`, which upstream evaluates two ways (the `Call` arm
    /// of `eval`, `promql/engine.go` at 83962c35). Over a bare vector
    /// selector, parentheses and all,
    /// `rangeEvalTimestampFunctionOverVectorSelector` reads each picked
    /// sample's own time. Over anything else the vector's samples carry
    /// the step they were evaluated at, and `funcTimestamp` reads that;
    /// `timestamp(abs(x))` is the step, where `timestamp(x)` is not.
    async fn timestamp(&mut self, call: &Call, above: Above<'_>) -> Result<Planned, EngineError> {
        match unwrap_arg(&call.args[0]) {
            Expr::VectorSelector(vs) => {
                self.selector(
                    vs,
                    Above {
                        func: Some("timestamp"),
                        ..above
                    },
                    selector::Pick::Timestamp,
                )
                .await
            }
            _ => {
                self.elementwise(call, elementwise::Func::Timestamp, above)
                    .await
            }
        }
    }

    /// One function call, sent to the operator its shape calls for.
    ///
    /// The arity and argument types are settled first, in upstream's
    /// words: a call this engine cannot plan and a call Prometheus would
    /// not accept are different answers, and only the second is the
    /// user's mistake.
    async fn call(&mut self, call: &Call, above: Above<'_>) -> Result<Planned, EngineError> {
        crate::function::check_call(call)?;
        let name = call.func.name.as_str();
        if name == "vector" {
            return Ok(Planned {
                marked: false,
                plan: self.scalar_series(|ts| scalar::fold(&call.args[0], ts))?,
                label_names: Vec::new(),
                floats: true,
                histograms: false,
            });
        }
        if name == "absent" {
            // `absent` reads which series exist, not their labels, so no
            // `by` above it describes what the store should read.
            let above = Above {
                func: Some(name),
                grouping: None,
                reads: Some(Reads::default()),
            };
            let input = self.expr(&call.args[0], above).await?;
            return self.absent(&call.args[0], input);
        }
        if name == "absent_over_time" {
            // Not a safe function for either modifier, which upstream
            // checks before it evaluates any matrix argument.
            check_range_modifiers(call)?;
            let input = self
                .range_over(
                    call,
                    RangeOp::Func(Func::PresentOverTime),
                    name,
                    Above {
                        reads: Some(Reads::default()),
                        ..Above::default()
                    },
                )
                .await?;
            return self.absent(&call.args[0], input);
        }
        if name == "scalar" {
            return self.scalar_of(&call.args[0]).await;
        }
        // `time()` and `pi()` are a value per step and nothing else, the
        // table `scalar_series` builds, which the result then reads as a
        // scalar.
        let returns_scalar =
            crate::function::signature(name).is_some_and(|s| s.return_type == ValueType::Scalar);
        if returns_scalar {
            return Ok(Planned {
                marked: false,
                plan: self.scalar_series(|ts| scalar::call(call, ts))?,
                label_names: Vec::new(),
                floats: true,
                histograms: false,
            });
        }
        if name == "timestamp" {
            return self.timestamp(call, above).await;
        }
        if let Some(what) = ToFloat::parse(name) {
            return self
                .histogram_function(name, &call.args[0], what, above)
                .await;
        }
        if name == "histogram_quantile" {
            let q = self.constant(&call.args[0], "the histogram_quantile function")?;
            return self
                .histogram_function(name, &call.args[1], ToFloat::Quantile(q), above)
                .await;
        }
        if name == "histogram_fraction" {
            let what = "the histogram_fraction function";
            let lower = self.constant(&call.args[0], what)?;
            let upper = self.constant(&call.args[1], what)?;
            return self
                .histogram_function(name, &call.args[2], ToFloat::Fraction(lower, upper), above)
                .await;
        }
        if let Some(func) = elementwise::Func::parse(name) {
            return self.elementwise(call, func, above).await;
        }
        if let Some(func) = sort::Func::parse(name) {
            return self.sort(call, func).await;
        }
        if let Some(func) = relabel::Func::parse(name) {
            return self.relabel(call, func).await;
        }
        self.range_function(call, above).await
    }

    /// A function of each histogram: `histogram_count` and its family
    /// (`simpleHistogramFunc`), which read native histograms alone, and
    /// `histogram_quantile` and `histogram_fraction`, which read native
    /// and classic ones. The name is dropped either way.
    ///
    /// A native histogram is one sample, so its float is computed where
    /// the sample is, row by row. A classic histogram is the float series
    /// that differ only in `le`, so a vector that can hold one is grouped
    /// by every other label instead ([`histogram_classic`]), native
    /// histograms and all: the grouping is what sees a label set that is
    /// both at once, which upstream answers nothing for.
    async fn histogram_function(
        &mut self,
        name: &str,
        vector: &Expr,
        what: ToFloat,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        let classic = match what {
            ToFloat::Quantile(q) => Some(histogram_classic::Func::Quantile(q)),
            ToFloat::Fraction(lower, upper) => {
                Some(histogram_classic::Func::Fraction(lower, upper))
            }
            _ => None,
        };
        // The classic signature reads metadata even if nothing above the
        // function does. Do not prune it from e.g. rate(x_bucket[5m]).
        let input = self
            .expr(
                vector,
                Above {
                    func: Some(name),
                    reads: if classic.is_some() { None } else { above.reads },
                    ..above
                },
            )
            .await?;
        // A float without `le` is not a bucket, and a vector without
        // floats holds none.
        let classic =
            classic.filter(|_| input.floats && input.label_names.iter().any(|n| n == BUCKET_LABEL));
        let Some(classic) = classic else {
            let (labels_expr, label_names, marked) =
                drop_name::mark(&input.label_names, self.reads(above.reads));
            let floats = match input.histograms {
                true => histogram_fn::to_floats(col(HISTOGRAMS), what),
                // No histogram can be among the input, so every series
                // answers nothing: its floats less themselves.
                false => histogram_fn::without(col(FLOATS), col(FLOATS)),
            };
            let stage = self.stage(name);
            let plan = LogicalPlanBuilder::from(input.plan)
                .alias(stage)?
                .project(vec![
                    labels_expr.alias(LABELS),
                    floats.alias(FLOATS),
                    col(BLOCK_START),
                    col(BLOCK_END),
                ])?
                .build()?;
            return Ok(Planned {
                marked,
                ..Planned::floats(plan, label_names)
            });
        };

        // `signatureToMetricWithBuckets` groups before `DropReserved`.
        // DropName is bookkeeping, not part of that signature.
        let keys: Vec<String> = input
            .label_names
            .iter()
            .filter(|n| *n != BUCKET_LABEL && *n != DROP_NAME)
            .cloned()
            .collect();
        let (_, answered, marked) = drop_name::mark(&keys, self.reads(above.reads));
        let mut group = vec![col(BLOCK_START), col(BLOCK_END)];
        group.extend(labels::group_exprs(&keys));
        let histograms = match input.histograms {
            true => col(HISTOGRAMS),
            false => histogram_fn::no_histograms(),
        };
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                group,
                vec![histogram_classic::call(
                    col(FLOATS),
                    histograms,
                    get_field(col(LABELS), BUCKET_LABEL),
                    classic,
                )
                .alias(FLOATS)],
            )?
            .project(canonical(labels::regroup(&answered).alias(LABELS), false))?
            .build()?;
        Ok(Planned {
            marked,
            ..Planned::floats(plan, answered)
        })
    }

    /// `scalar(v)`: upstream's `funcScalar` over the instant vector `arg`,
    /// one unlabelled series with a sample at every step.
    ///
    /// Planned like [`Planner::absent`], with no group key so that it
    /// answers when `arg` reached no rows at all, and the row is stamped
    /// with the whole grid as a scalar's is. The store is not told a `by`:
    /// `scalar` reads which series exist and what they say, not their
    /// labels. What comes out still cannot be an operand of another
    /// operator, since those fold their scalars while planning.
    async fn scalar_of(&mut self, arg: &Expr) -> Result<Planned, EngineError> {
        let input = self
            .expr(
                arg,
                Above {
                    func: Some("scalar"),
                    ..Above::default()
                },
            )
            .await?;
        // `funcScalar` passes over histogram elements: it reads the one
        // float among them, which is what reading `floats` alone does.
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                Vec::<datafusion::logical_expr::Expr>::new(),
                vec![to_scalar::call(
                    col(FLOATS),
                    self.query.start_ms,
                    self.query.end_ms,
                    self.query.step_ms,
                )
                .alias(FLOATS)],
            )?
            .project(whole_grid(
                labels::call(Vec::new()).alias(LABELS),
                col(FLOATS),
            ))?
            .build()?;
        Ok(Planned {
            plan,
            marked: false,
            label_names: Vec::new(),
            floats: true,
            histograms: false,
        })
    }

    /// `absent(v)` and `absent_over_time(x[5m])`: the one series over the
    /// steps `input` reached none of, under the labels upstream reads off
    /// the argument expression rather than off any series.
    ///
    /// The aggregate has no group key, not even the block: that is what
    /// makes it answer when `input` has no rows at all, and the block it
    /// stamps is the whole grid, as a scalar's is. The store partitions
    /// meet in the Final it plans, which merges one presence set per
    /// partition. Where every step was answered the row leaves with no
    /// samples, and the output drops it as it drops any other empty
    /// series.
    fn absent(&mut self, arg: &Expr, input: Planned) -> Result<Planned, EngineError> {
        // A series is present where it has a sample of either type.
        let input = input.with_histograms_as(1.0)?;
        let pairs = absent::labels_for(arg);
        let label_names = pairs.iter().map(|(n, _)| n.clone()).collect();
        let labels_expr = labels::call(pairs.into_iter().map(|(n, v)| (n, lit(v))).collect());
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                Vec::<datafusion::logical_expr::Expr>::new(),
                vec![absent::call(
                    col(FLOATS),
                    self.query.start_ms,
                    self.query.end_ms,
                    self.query.step_ms,
                )
                .alias(FLOATS)],
            )?
            .project(whole_grid(labels_expr.alias(LABELS), col(FLOATS)))?
            .build()?;
        Ok(Planned::floats(plan, label_names))
    }

    /// A function applied to one sample at a time: `abs(x)` and its
    /// family. The vector is the first argument and the rest are
    /// scalars, already checked to be scalars by [`crate::function`].
    async fn elementwise(
        &mut self,
        call: &Call,
        func: elementwise::Func,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        let mut args = Vec::new();
        for arg in call.args.iter().skip(1) {
            args.push(self.constant(arg, &format!("the {} function", func.as_str()))?);
        }
        let input = match call.args.first() {
            // Upstream's `extractFuncFromPath` tells the store the
            // innermost call it sits under, which for `abs(x)` is this
            // one.
            Some(vector) => {
                self.expr(
                    vector,
                    Above {
                        func: Some(func.as_str()),
                        ..above
                    },
                )
                .await?
            }
            // `dateWrapper` with no vector reads the evaluation time as
            // one unlabelled sample, which is what `vector(time())` is;
            // `time.Unix(enh.Ts/1000, 0)` and `int64(float64(Ts)/1000)`
            // both truncate toward zero, so the one kernel serves both
            // forms. Only that family reaches here without a vector:
            // `check_call` has held every other call to its arity.
            None => Planned {
                marked: false,
                plan: self.scalar_series(|ts| Ok(scalar::time(ts)))?,
                label_names: Vec::new(),
                floats: true,
                histograms: false,
            },
        };
        let (labels_expr, label_names, marked) = drop_name::mark_if(
            func.drops_metric_name(),
            &input.label_names,
            input.marked,
            self.reads(above.reads),
        );
        // A name of its own for what this function reads. Without it the
        // projection below can be merged into the one under it, and the
        // merged node would hold both the input's qualified `labels` and
        // this one's plain `labels` — the same column under two names,
        // which DataFusion resolves as ambiguous.
        let stage = self.stage(func.as_str());
        let mut floats = elementwise::call(
            col(FLOATS),
            func,
            args.first().copied(),
            args.get(1).copied(),
        );
        // `funcTimestamp` reads `el.T` of every element, a histogram's
        // too. Every other function here is `simpleFloatFunc` or a
        // sibling that passes over an element with a histogram, which
        // is what not reading the column does.
        if func == elementwise::Func::Timestamp && input.histograms {
            floats = histogram_fn::merge(
                floats,
                histogram_fn::to_floats(col(HISTOGRAMS), ToFloat::Timestamp),
            );
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(vec![
                labels_expr.alias(LABELS),
                floats.alias(FLOATS),
                col(BLOCK_START),
                col(BLOCK_END),
            ])?
            .build()?;
        Ok(Planned {
            marked,
            ..Planned::floats(plan, label_names)
        })
    }

    /// `label_replace` and `label_join`: upstream's `evalLabelReplace`
    /// and `evalLabelJoin` (`promql/functions.go` at 83962c35). Both
    /// rebuild `labels` with a computed destination; "" deletes it.
    async fn relabel(&mut self, call: &Call, func: relabel::Func) -> Result<Planned, EngineError> {
        let name = call.func.name.as_str();
        let mut strings = Vec::with_capacity(call.args.len() - 1);
        for arg in &call.args[1..] {
            strings.push(string_literal(arg).ok_or_else(|| {
                EngineError::Unsupported(format!("the {name} function over {}", describe(arg)))
            })?);
        }
        enum Value<'s> {
            Replace {
                replacement: &'s str,
                src: &'s str,
                regex: regex::Regex,
            },
            Join {
                separator: &'s str,
                sources: &'s [&'s str],
            },
        }
        // Checked in upstream's order and before the input is planned, as
        // upstream panics before `ev.eval` reads a series.
        let invalid = |what: &str, label: &str| {
            EngineError::Query(format!("invalid {what} label name in {name}(): {label}"))
        };
        let (dst, value) = match (func, &strings[..]) {
            (relabel::Func::Replace, &[dst, replacement, src, regex]) => (
                dst,
                Value::Replace {
                    replacement,
                    src,
                    regex: relabel::compile(regex)?,
                },
            ),
            (relabel::Func::Join, [dst, separator, sources @ ..]) => {
                if let Some(src) = sources.iter().find(|source| source.is_empty()) {
                    return Err(invalid("source", src));
                }
                (*dst, Value::Join { separator, sources })
            }
            _ => unreachable!("check_call holds {name} to its arity"),
        };
        if dst.is_empty() {
            return Err(invalid("destination", dst));
        }

        // No `by` reaches the store: the call can create the label a `by`
        // names, and the store would group by a label the series lack.
        let input = self
            .expr(
                &call.args[0],
                Above {
                    func: Some(name),
                    ..Above::default()
                },
            )
            .await?;
        let read = |label: &str| labels::field(&input.label_names, label);
        // Writing `__name__` keeps it: `DropName = false`, but for
        // `label_replace` only on the rows its regex matched.
        let rewrites_mark =
            dst == METRIC_NAME && (input.marked || drop_name::has_mark(&input.label_names));
        let mark_value = match (&value, rewrites_mark) {
            (Value::Replace { src, regex, .. }, true) => Some(relabel::call(
                read(src),
                drop_name::value(&input.label_names, input.marked),
                regex.clone(),
                "",
            )),
            _ => None,
        };
        let dst_value = match value {
            Value::Replace {
                replacement,
                src,
                regex,
            } => relabel::call(read(src), read(dst), regex, replacement),
            // `concat_ws` wants a value to join; `strings.Join` of nothing
            // is "".
            Value::Join { sources: [], .. } => lit(""),
            Value::Join { separator, sources } => concat_ws(
                lit(separator),
                sources.iter().map(|source| read(source)).collect(),
            ),
        };
        let mut label_names = input.label_names.clone();
        label_names.push(dst.to_string());
        if rewrites_mark {
            label_names.retain(|n| n != DROP_NAME);
        }
        if mark_value.is_some() {
            label_names.push(DROP_NAME.to_string());
        }
        label_names.sort();
        label_names.dedup();
        let marked = input.marked && !rewrites_mark;
        let labels_expr = labels::call(
            label_names
                .iter()
                .map(|label| {
                    let value = match (label.as_str(), &mark_value) {
                        (name, _) if name == dst => dst_value.clone(),
                        (DROP_NAME, Some(mark)) => mark.clone(),
                        (name, _) => read(name),
                    };
                    (label.clone(), value)
                })
                .collect(),
        );
        // Upstream's `mergeSeriesWithSameLabelset` runs here and errors on
        // a collision with shared timestamps; this engine defers it to
        // `labelset::finalize`, so `count` above a collision counts both.
        let stage = self.stage(name);
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(canonical(labels_expr.alias(LABELS), input.histograms))?
            .build()?;
        Ok(Planned {
            plan,
            label_names,
            marked,
            ..input
        })
    }

    /// `-x` and `+x`: upstream's `UnaryExpr` arm of `eval`
    /// (`promql/engine.go`). Minus negates every sample and drops the
    /// metric name; plus returns its operand untouched, name included,
    /// because upstream's loop only runs for `SUB`. A scalar operand is a
    /// value per step and folds like any other scalar. `above` passes
    /// through: the sign changes no sample's selection, so the store is
    /// told what sits over the operator.
    async fn unary(
        &mut self,
        expr: &Expr,
        u: &UnaryExpr,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        if value_type(&u.expr) == ValueType::Scalar {
            return Ok(Planned {
                marked: false,
                plan: self.scalar_series(|ts| scalar::fold(expr, ts))?,
                label_names: Vec::new(),
                floats: true,
                histograms: false,
            });
        }
        match u.op {
            ItemType::Add => self.expr(&u.expr, above).await,
            ItemType::Sub => {
                let input = self.expr(&u.expr, above).await?;
                self.negate(input, above.reads)
            }
            op => Err(EngineError::Unsupported(format!("the unary {op} operator"))),
        }
    }

    /// `elementwise`'s projection with [`elementwise::Func::Neg`] and no
    /// arguments, over an already planned vector.
    fn negate(&mut self, input: Planned, reads: Option<Reads>) -> Result<Planned, EngineError> {
        let func = elementwise::Func::Neg;
        let (labels_expr, label_names, marked) =
            drop_name::mark(&input.label_names, self.reads(reads));
        // Named for the reason `elementwise` names its stage.
        let stage = self.stage(func.as_str());
        let mut columns = vec![
            labels_expr.alias(LABELS),
            elementwise::call(col(FLOATS), func, None, None).alias(FLOATS),
            col(BLOCK_START),
            col(BLOCK_END),
        ];
        // `mat[i].Histograms[j].H.Mul(-1)`, in the same `UnaryExpr` arm.
        if input.histograms {
            columns.push(histogram_fn::map(col(HISTOGRAMS), Map::Mul(-1.0)).alias(HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(columns)?
            .build()?;
        Ok(Planned {
            plan,
            label_names,
            marked,
            floats: input.floats,
            histograms: input.histograms,
        })
    }

    /// One binary operator, sent to the shape its operand types call
    /// for. `expr` is `b` again, for the scalar fold that needs the
    /// whole node.
    async fn binary(
        &mut self,
        expr: &Expr,
        b: &BinaryExpr,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        if matches!(b.op, ItemType::TrimUpper | ItemType::TrimLower) {
            return self.trim(b, reads).await;
        }
        let (op, return_bool, matching) = binary_op(b)?;
        match (value_type(&b.lhs), value_type(&b.rhs)) {
            (ValueType::Vector, ValueType::Scalar) => {
                self.vector_scalar(&b.lhs, &b.rhs, op, return_bool, false, reads)
                    .await
            }
            (ValueType::Scalar, ValueType::Vector) => {
                self.vector_scalar(&b.rhs, &b.lhs, op, return_bool, true, reads)
                    .await
            }
            (ValueType::Vector, ValueType::Vector) => {
                self.vector_vector(b, Operator::Op(op, return_bool), matching, reads)
                    .await
            }
            // Two scalars are a value per step and nothing else, which
            // is the table [`Planner::scalar_series`] already builds.
            _ => Ok(Planned {
                marked: false,
                plan: self.scalar_series(|ts| scalar::fold(expr, ts))?,
                label_names: Vec::new(),
                floats: true,
                histograms: false,
            }),
        }
    }

    /// The histogram trim operators, `h </ x` and `h >/ x`
    /// (`TRIM_UPPER` and `TRIM_LOWER` in `vectorElemBinop`): a histogram
    /// on the left and a float on the right is the histogram without the
    /// observations above or at-and-below it, and every other pairing of
    /// types is left out of the result. They are not in
    /// `changesMetricSchema`, so the name stays.
    ///
    /// Against a scalar the trim is a function of each histogram. Between
    /// two vectors it is one more operator of the histogram pairing.
    async fn trim(&mut self, b: &BinaryExpr, reads: Option<Reads>) -> Result<Planned, EngineError> {
        let what = format!("the {} operator", b.op);
        match (value_type(&b.lhs), value_type(&b.rhs)) {
            (ValueType::Vector, ValueType::Scalar) => {}
            (ValueType::Vector, ValueType::Vector) => {
                let operator = match b.op {
                    ItemType::TrimUpper => Operator::TrimUpper,
                    _ => Operator::TrimLower,
                };
                return self.vector_vector(b, operator, matching_of(b), reads).await;
            }
            // A scalar on the left has no histogram to trim. What
            // upstream answers such a query with is not settled here.
            _ => {
                return Err(EngineError::Unsupported(format!(
                    "{what} with a scalar on the left"
                )))
            }
        }
        let x = self.constant(&b.rhs, &what)?;
        let input = self.expr(&b.lhs, Above::default()).await?;
        // Rebuilt for the reason `vector_scalar` rebuilds its labels.
        let (labels_expr, label_names) = labels::keep(&input.label_names, |_| true);
        let mut columns = vec![
            labels_expr.alias(LABELS),
            // A float trimmed is no sample: the floats less themselves.
            histogram_fn::without(col(FLOATS), col(FLOATS)).alias(FLOATS),
            col(BLOCK_START),
            col(BLOCK_END),
        ];
        if input.histograms {
            let by = match b.op {
                ItemType::TrimUpper => Map::TrimUpper(x),
                _ => Map::TrimLower(x),
            };
            columns.push(histogram_fn::map(col(HISTOGRAMS), by).alias(HISTOGRAMS));
        }
        let stage = self.stage(BINARY_STAGE);
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(columns)?
            .build()?;
        Ok(Planned {
            plan,
            label_names,
            marked: input.marked,
            floats: false,
            histograms: input.histograms,
        })
    }

    /// A vector against a scalar: upstream's `VectorscalarBinop`, which
    /// writes the value back into the sample it read. That is
    /// [`Planner::elementwise`]'s shape with the scalar folded in, so it
    /// is that kernel that runs — a comparison included, which answers
    /// for some samples and drops the rest.
    async fn vector_scalar(
        &mut self,
        vector: &Expr,
        scalar: &Expr,
        op: binary::Op,
        return_bool: bool,
        swap: bool,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        let what = format!("the {} operator", op.as_str());
        let value = self.constant(scalar, &what)?;
        let above = Above {
            reads,
            ..Above::default()
        };
        let input = self.expr(vector, above).await?;
        // Rebuilt even when every label survives. Passing `col(LABELS)`
        // through keeps the input's own qualifier on the output field,
        // so the stage answers with `binary_0.labels` where every other
        // stage answers with `labels`; the next operator up then unions
        // two branches that disagree about the name and DataFusion
        // calls it ambiguous. A computed struct is unqualified.
        // `VectorscalarBinop` marks rather than drops, unlike `VectorBinop`.
        let (labels_expr, label_names, marked) = drop_name::mark_if(
            op.drops_metric_name(return_bool),
            &input.label_names,
            input.marked,
            self.reads(reads),
        );
        // The scalar goes in the slot that says which side it was on;
        // see `elementwise::Func::bind`.
        let (a, b) = if swap {
            (None, Some(value))
        } else {
            (Some(value), None)
        };
        // Named for the same reason `elementwise` names its stage.
        let stage = self.stage(BINARY_STAGE);
        let mut columns = vec![
            labels_expr.alias(LABELS),
            elementwise::call(
                col(FLOATS),
                elementwise::Func::Binary { op, return_bool },
                a,
                b,
            )
            .alias(FLOATS),
            col(BLOCK_START),
            col(BLOCK_END),
        ];
        // `vectorElemBinop` with a histogram on one side and a float on
        // the other: a histogram times a scalar, either way round, and a
        // histogram over a scalar are histograms. Every other operator
        // leaves the element out, which is what dropping the column does.
        let scaled = match (op, swap) {
            (binary::Op::Mul, _) => Some(Map::Mul(value)),
            (binary::Op::Div, false) => Some(Map::Div(value)),
            _ => None,
        }
        .filter(|_| input.histograms);
        if let Some(by) = scaled {
            columns.push(histogram_fn::map(col(HISTOGRAMS), by).alias(HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(columns)?
            .build()?;
        Ok(Planned {
            plan,
            label_names,
            floats: input.floats,
            histograms: scaled.is_some(),
            marked,
        })
    }

    /// Two vectors, matched on the signature the modifiers name.
    ///
    /// Both sides are widened to one label schema and unioned, so a
    /// single `Aggregate` over the match signature is the pairing;
    /// [`crate::binary`] says why a grouping is the right node and why
    /// it answers with a list of series rather than one.
    async fn vector_vector(
        &mut self,
        b: &BinaryExpr,
        operator: Operator,
        matching: binary::Matching,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        // Arithmetic drops the operands' metadata itself
        // (`changesMetricSchema`), so it reads only what it matches on.
        // A set operator hands rows back as they came, so what is read
        // above reads its operands too; `and` and `unless` hand back none
        // of the right-hand side's. A comparison keeps its operands' marks
        // (`DropName: returnBool`), so the result reads all of them.
        let (op, return_bool) = operator.rules();
        let signature = Reads::kept_by(&matching.labels, matching.on);
        let (lhs_reads, rhs_reads) = match op {
            binary::Op::Or => (
                reads.map(|r| r.or(signature)),
                reads.map(|r| r.or(signature)),
            ),
            binary::Op::And | binary::Op::Unless => {
                (reads.map(|r| r.or(signature)), Some(signature))
            }
            op if op.changes_metric_schema() => {
                let read = Some(signature.or(Reads::named(&matching.include)));
                (read, read)
            }
            _ => (None, None),
        };
        let side = |reads| Above {
            reads,
            ..Above::default()
        };
        let lhs = self.expr(&b.lhs, side(lhs_reads)).await?;
        let rhs = self.expr(&b.rhs, side(rhs_reads)).await?;
        // The `on` labels join the schema even where neither side
        // carries them: a label both sides lack is the empty string on
        // both, which is a match, and the grouping needs a column to
        // say so.
        let mut names: Vec<String> = lhs
            .label_names
            .iter()
            .chain(rhs.label_names.iter())
            .chain(matching.labels.iter().filter(|_| matching.on))
            .cloned()
            .collect();
        // A set operator hands back each side's rows with their own
        // `DropName`, so sides that differ need it per row. Any other
        // operator answers `DropName: returnBool` for every row.
        let (marked, per_row) = match op.is_set() {
            true if lhs.marked == rhs.marked && !drop_name::has_mark(&names) => (lhs.marked, false),
            true => (false, drop_name::has_metadata(&names)),
            false => (
                self.delayed_name_removal && return_bool && drop_name::has_metadata(&names),
                false,
            ),
        };
        names.retain(|n| n != DROP_NAME);
        if per_row {
            names.push(DROP_NAME.to_string());
        }
        names.sort();
        names.dedup();

        // Upstream's `signatureFunc`: `on` names the whole signature,
        // `ignoring` takes its labels and the metadata labels out of it.
        let keys: Vec<String> = match matching.on {
            true => matching.labels.clone(),
            false => names
                .iter()
                .filter(|n| {
                    !drop_name::is_metadata(n) && *n != DROP_NAME && !matching.labels.contains(n)
                })
                .cloned()
                .collect(),
        };

        // A trim computes on histograms alone, so it pairs where they
        // are paired whether or not either side has any.
        if lhs.histograms || rhs.histograms || !matches!(operator, Operator::Op(..)) {
            let plan =
                self.vector_vector_histograms(lhs, rhs, &names, &keys, operator, matching)?;
            return Ok(Planned {
                plan,
                label_names: names,
                marked,
                floats: true,
                histograms: true,
            });
        }
        let left = self.operand(lhs, &names, false, false)?;
        let right = self.operand(rhs, &names, true, false)?;
        let plan = LogicalPlanBuilder::from(left)
            .union(right)?
            .aggregate(
                labels::group_exprs(&keys),
                vec![binary::call(
                    col(FLOATS),
                    col(binary::SIDE),
                    col(LABELS),
                    op,
                    return_bool,
                    &matching,
                    self.query.start_ms,
                    self.query.end_ms,
                    self.query.step_ms,
                    self.delayed_name_removal,
                )
                .alias(PAIRS)],
            )?
            // Twice: the first turns the list into one row per output
            // series, the second opens the struct that row holds into
            // its own columns. Reaching into it with `get_field`
            // instead lets a projection pushdown float the read back
            // under the `Unnest`, where the column is still a list.
            .unnest_column(Column::new_unqualified(PAIRS))?
            .unnest_column(Column::new_unqualified(PAIRS))?
            .project(whole_grid(
                binary::unnested_udf()
                    .call(vec![col(pair_column(binary::PAIR_LABELS))])
                    .alias(LABELS),
                binary::unnested_udf()
                    .call(vec![col(pair_column(binary::PAIR_FLOATS))])
                    .alias(FLOATS),
            ))?
            .build()?;
        // The aggregation builds the result labels itself, in the
        // schema both sides were widened to; which of them a given
        // query leaves empty everywhere is upstream's `resultMetric`
        // to decide, not the planner's.
        Ok(Planned {
            plan,
            label_names: names,
            marked,
            floats: true,
            histograms: false,
        })
    }

    /// [`Planner::vector_vector`] where an operand has a `histograms`
    /// column: the same union and the same grouping by the match
    /// signature, paired by [`binary::histograms`], whose arithmetic knows
    /// both sample types. An operand without the column brings an empty
    /// list, so the two branches of the union agree.
    fn vector_vector_histograms(
        &mut self,
        lhs: Planned,
        rhs: Planned,
        names: &[String],
        keys: &[String],
        operator: Operator,
        matching: binary::Matching,
    ) -> Result<LogicalPlan, EngineError> {
        let left = self.operand(lhs, names, false, true)?;
        let right = self.operand(rhs, names, true, true)?;
        let unnested = |field| binary::unnested_udf().call(vec![col(pair_column(field))]);
        let mut columns = whole_grid(
            unnested(binary::PAIR_LABELS).alias(LABELS),
            unnested(binary::PAIR_FLOATS).alias(FLOATS),
        );
        columns.push(unnested(binary::histograms::PAIR_HISTOGRAMS).alias(HISTOGRAMS));
        let plan = LogicalPlanBuilder::from(left)
            .union(right)?
            .aggregate(
                labels::group_exprs(keys),
                vec![binary::histograms::call(
                    col(FLOATS),
                    col(HISTOGRAMS),
                    col(binary::SIDE),
                    col(LABELS),
                    operator,
                    &matching,
                    self.delayed_name_removal,
                )
                .alias(PAIRS)],
            )?
            // Twice, for the reason `vector_vector` unnests twice.
            .unnest_column(Column::new_unqualified(PAIRS))?
            .unnest_column(Column::new_unqualified(PAIRS))?
            .project(columns)?
            .build()?;
        Ok(plan)
    }

    /// One operand in the shape the union takes: the shared label
    /// schema, the samples, and which side it is.
    fn operand(
        &mut self,
        operand: Planned,
        names: &[String],
        is_rhs: bool,
        histograms: bool,
    ) -> Result<LogicalPlan, EngineError> {
        let stage = self.stage(BINARY_STAGE);
        let mut columns = vec![
            labels::widen(&operand.label_names, names, operand.marked).alias(LABELS),
            col(FLOATS),
            lit(is_rhs).alias(binary::SIDE),
        ];
        if histograms {
            // The column itself goes bare, for the reason `canonical`
            // leaves `labels` bare.
            columns.push(match operand.histograms {
                true => col(HISTOGRAMS),
                false => histogram_fn::no_histograms().alias(HISTOGRAMS),
            });
        }
        Ok(LogicalPlanBuilder::from(operand.plan)
            .alias(stage)?
            .project(columns)?
            .build()?)
    }

    /// A scalar argument as the one number the whole plan will use.
    ///
    /// Upstream evaluates a function's scalar arguments at every step,
    /// so `clamp_max(x, time())` narrows as the query walks forward.
    /// Here they are folded while planning, which only holds for an
    /// argument that does not move; one that does is named as the gap it
    /// is rather than silently taken at its first value.
    fn constant(&self, expr: &Expr, what: &str) -> Result<f64, EngineError> {
        let mut folded: Option<f64> = None;
        for ts in grid_of(self.query).steps() {
            let v = scalar::fold(expr, ts)?;
            match folded {
                Some(first) if first.to_bits() != v.to_bits() => {
                    return Err(EngineError::Unsupported(format!(
                        "{what} with a scalar argument that changes between steps"
                    )))
                }
                _ => folded = Some(v),
            }
        }
        // An empty grid cannot happen: the step check above has already
        // refused a non-positive step, and start..=end always holds one
        // step.
        folded.ok_or_else(|| EngineError::Query("the query has no steps".into()))
    }

    /// One of the four ordering functions over an instant vector.
    ///
    /// The result of a range query is a matrix, which Prometheus sorts by
    /// label set regardless, so these are inert there — `funcSort` only
    /// ever sees the one-step vector. Equal bounds is how the one entry
    /// point this engine has spells an instant query.
    async fn sort(&mut self, call: &Call, func: sort::Func) -> Result<Planned, EngineError> {
        let name = func.as_str();
        let (vector, args) = call.args.split_first().ok_or_else(|| {
            EngineError::Query(format!("{name} expects a vector argument, got none"))
        })?;
        let mut labels = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Expr::StringLiteral(s) => labels.push(s.val.clone()),
                other => {
                    return Err(EngineError::Query(format!(
                        "{name} expects label names as string literals, got {}",
                        describe(other)
                    )))
                }
            }
        }

        let input = self
            .expr(
                vector,
                Above {
                    func: Some(name),
                    ..Above::default()
                },
            )
            .await?;
        // `funcSort` and `funcSortDesc` order `filterFloats(v)`: a
        // histogram element is not in the result, at any step.
        let input = if func.by_label() || !input.histograms {
            input
        } else {
            Planned {
                plan: LogicalPlanBuilder::from(input.plan)
                    .project(canonical(col(LABELS), false))?
                    .build()?,
                floats: true,
                histograms: false,
                ..input
            }
        };
        if self.query.start_ms != self.query.end_ms || !self.is_root_call(call) {
            return Ok(input);
        }
        let keys = sort::exprs(func, &labels, &input.label_names);
        let plan = LogicalPlanBuilder::from(input.plan).sort(keys)?.build()?;
        Ok(Planned { plan, ..input })
    }

    /// A function of one range selector: `rate(x[5m])` and its family, plus
    /// the two-argument members with a step-invariant scalar (`predict_linear`
    /// and `quantile_over_time`).
    ///
    /// This call is what stands directly over the selector, so of `above`
    /// only the enclosing `by` reaches the store.
    async fn range_function(
        &mut self,
        call: &Call,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        // Before the function is resolved: `deriv(foo[3m] smoothed)` is
        // an invalid query whether or not this engine has `deriv`.
        check_range_modifiers(call)?;
        let name = call.func.name.as_str();
        if name == "predict_linear" {
            // Prometheus evaluates this scalar alongside the matrix. This
            // engine's scalar planning contract currently accepts only a
            // step-invariant value; keep that limitation explicit instead
            // of silently projecting with the first step's horizon.
            let seconds = self.constant(&call.args[1], "the predict_linear function")?;
            return self
                .range_over(call, RangeOp::predict_linear(seconds), name, above)
                .await;
        }
        if name == "quantile_over_time" {
            let phi = self.constant(&call.args[0], "the quantile_over_time function")?;
            return self
                .range_over(call, RangeOp::quantile_over_time(phi), name, above)
                .await;
        }
        let func = Func::parse(name)
            .ok_or_else(|| EngineError::Unsupported(format!("the {name} function")))?;
        self.range_over(call, RangeOp::Func(func), name, above)
            .await
    }

    /// `op` over the one range selector `call` takes, told to the store
    /// as `name`: the function the user wrote, which is not always the
    /// kernel that answers it. `absent_over_time` runs `present_over_time`
    /// below its complement, and the store should still hear the name
    /// whose samples it may skip.
    async fn range_over(
        &mut self,
        call: &Call,
        op: RangeOp,
        name: &str,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        let (ms, vs) = match (call.args.as_slice(), &op) {
            // `check_call` has fixed the arity before planning. Keeping the
            // two shapes distinct here makes it impossible for a future
            // two-argument range function to have its scalar ignored.
            ([arg], RangeOp::Func(_))
            | ([arg, _], RangeOp::PredictLinear(_))
            | ([_, arg], RangeOp::QuantileOverTime(_)) => match unwrap_arg(arg) {
                Expr::MatrixSelector(ms) => match ms.vector_selector.as_ref() {
                    Expr::VectorSelector(vs) => (ms, vs),
                    other => {
                        return Err(EngineError::Unsupported(format!(
                            "a range selector over {}",
                            describe(other)
                        )))
                    }
                },
                Expr::Subquery(_) => return Err(EngineError::Unsupported("a subquery".into())),
                other => {
                    return Err(EngineError::Unsupported(format!(
                        "the {name} function over {}",
                        describe(other)
                    )))
                }
            },
            // Unreachable for calls that passed `check_call`; retain a
            // query error rather than letting an internal pairing mistake
            // turn into an omitted vector.
            _ => {
                let expected = match op {
                    RangeOp::PredictLinear(_) => "exactly two arguments",
                    RangeOp::QuantileOverTime(_) => "exactly two arguments",
                    _ => "exactly one argument",
                };
                return Err(EngineError::Query(format!(
                    "{name} expects {expected}, got {}",
                    call.args.len()
                )));
            }
        };
        if ms.range_expr.is_some() {
            return Err(EngineError::Unsupported(
                "a range given as a duration expression".into(),
            ));
        }

        let boundary = boundary_of(vs);
        let op = match (op, boundary) {
            (op, None) => op,
            (RangeOp::Func(func), Some(boundary)) => RangeOp::Bounded(func, boundary),
            // `check_range_modifiers` has refused every other pairing.
            (op, Some(boundary)) => {
                return Err(EngineError::Query(format!(
                    "{} modifier cannot be used with {op:?}",
                    boundary.as_str()
                )))
            }
        };
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms: duration_ms("the range", ms.range_secs)?,
            offset_ms: offset_ms(vs)?,
            at_ms: resolve_at(vs, self.query),
            reach: range_reach(boundary, self.query.lookback_ms),
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        check_time_bound("the range", params.window_ms)?;
        // The range op decides which samples the store may skip. The
        // aggregation's `by` still travels as `grouping`, because a range
        // kernel keeps each series' labels and so the labels it names are
        // the ones read off these series. It does not license merging
        // them: two counters merged below `rate` break reset detection.
        let hints = self.hints(
            &params,
            Some(params.window_ms),
            Above {
                func: Some(name),
                ..above
            },
        );
        let (builder, input_names) = self.scan(vs, hints).await?;
        let drops_metric_name = op.drops_metric_name();
        let kernel = Kernel::Range(op);
        let source = builder.build()?;
        // A function that answers histograms with histograms has no float
        // to give where the store selected none.
        let floats = has_column(&source, FLOATS) || !kernel.emits_histograms();
        let eval = SeriesEval::try_new(source, kernel, params)?.into_plan();
        let histograms = has_column(&eval, HISTOGRAMS);
        let builder = LogicalPlanBuilder::from(eval);
        if !drops_metric_name {
            return Ok(Planned {
                plan: builder
                    .project(canonical(col(LABELS), histograms))?
                    .build()?,
                label_names: input_names,
                marked: false,
                floats,
                histograms,
            });
        }
        let (labels_expr, label_names, marked) =
            drop_name::mark(&input_names, self.reads(above.reads));
        let plan = builder
            .project(canonical(labels_expr.alias(LABELS), histograms))?
            .build()?;
        Ok(Planned {
            marked,
            plan,
            label_names,
            floats,
            histograms,
        })
    }

    /// A range selector as the whole of an instant query: upstream's
    /// `matrixSelector` (`promql/engine.go` at 83962c35), which hands back
    /// each series' samples in the window ending at the evaluation time
    /// less the offset, or at the `@` time less it.
    ///
    /// Only an instant query reaches here, and only at the root: a range
    /// selector anywhere else is the argument of a function that reads
    /// it, planned by `range_over`, and `matrixSelector` itself panics
    /// when the evaluation has more than one step.
    async fn matrix(&mut self, ms: &MatrixSelector) -> Result<Planned, EngineError> {
        let Expr::VectorSelector(vs) = ms.vector_selector.as_ref() else {
            return Err(EngineError::Unsupported(format!(
                "a range selector over {}",
                describe(&ms.vector_selector)
            )));
        };
        if ms.range_expr.is_some() {
            return Err(EngineError::Unsupported(
                "a range given as a duration expression".into(),
            ));
        }
        debug_assert_eq!(self.query.start_ms, self.query.end_ms);
        let boundary = boundary_of(vs);
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms: duration_ms("the range", ms.range_secs)?,
            offset_ms: offset_ms(vs)?,
            at_ms: resolve_at(vs, self.query),
            reach: range_reach(boundary, self.query.lookback_ms),
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        check_time_bound("the range", params.window_ms)?;
        // Told to the store as any range selector is, so that it reaches
        // back by the range at the block it cuts. There is no function
        // above the selector to name.
        let hints = self.hints(&params, Some(params.window_ms), Above::default());
        let (builder, label_names) = self.scan(vs, hints).await?;
        if let Some(boundary) = boundary {
            // `extendFloats` reads the samples just outside the window,
            // which may lie in another chunk: unlike the filter below it
            // folds the series' chunks in order, as a range function does.
            let kernel = Kernel::Range(RangeOp::Extend(boundary));
            let eval = SeriesEval::try_new(builder.build()?, kernel, params)?.into_plan();
            let plan = LogicalPlanBuilder::from(eval)
                .project(canonical(col(LABELS), false))?
                .build()?;
            return Ok(Planned {
                plan,
                label_names,
                marked: false,
                floats: true,
                histograms: false,
            });
        }
        let maxt = params.at_ms.unwrap_or(params.start_ms) - params.offset_ms;
        let window = matrix::Window {
            mint: maxt - params.window_ms,
            maxt,
        };
        let source = builder.build()?;
        let (floats, histograms) = (has_column(&source, FLOATS), has_column(&source, HISTOGRAMS));
        let mut columns = vec![
            col(LABELS),
            // A store of only histograms has no floats column, and the
            // result always does: an empty list per row, here the counts
            // of no histograms.
            match floats {
                true => matrix::call(col(FLOATS), window),
                false => histogram_fn::to_floats(
                    histogram_fn::without(col(HISTOGRAMS), col(HISTOGRAMS)),
                    ToFloat::Count,
                ),
            }
            .alias(FLOATS),
            col(BLOCK_START),
            col(BLOCK_END),
        ];
        if histograms {
            columns.push(matrix::call(col(HISTOGRAMS), window).alias(HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(source).project(columns)?.build()?;
        Ok(Planned {
            marked: false,
            plan,
            label_names,
            floats,
            histograms,
        })
    }

    async fn aggregate(&mut self, agg: &AggregateExpr) -> Result<Planned, EngineError> {
        let op = Op::from_token(agg.op)
            .ok_or_else(|| EngineError::Unsupported(format!("the {} aggregation", agg.op)))?;
        if agg.param.is_some() {
            return Err(EngineError::Unsupported(format!(
                "the {} aggregation with a parameter",
                agg.op
            )));
        }
        // `without` names what to drop, so it says nothing about which
        // labels a store may stop reading; only `by` does, and upstream's
        // `extractGroupsFromPath` hints on that alone.
        let grouping = (!agg.without).then(|| Grouping {
            labels: agg.grouping.clone(),
            by: true,
        });
        let input = self
            .expr(
                &agg.expr,
                Above {
                    func: Some(op.as_str()),
                    grouping: grouping.as_ref(),
                    // Every aggregation planned here answers with its group
                    // labels only.
                    reads: Some(Reads::kept_by(&agg.grouping, !agg.without)),
                },
            )
            .await?;

        let keys = labels::group_keys(&input.label_names, &agg.grouping, agg.without);
        // The block leads the key, so each group is one block's partials
        // and leaves when the block does.
        let mut group = vec![col(BLOCK_START), col(BLOCK_END)];
        group.extend(labels::group_exprs(&keys));
        let floats = |samples: datafusion::logical_expr::Expr, op: Op| {
            aggregate::call(
                samples,
                op,
                self.query.start_ms,
                self.query.end_ms,
                self.query.step_ms,
            )
        };
        let keeps_metadata = drop_name::has_metadata(&keys);
        let marked = keeps_metadata && input.marked;
        let mut label_names = keys;
        let mut aggregates = vec![floats(col(FLOATS), op).alias(FLOATS)];
        if keeps_metadata && drop_name::has_mark(&input.label_names) {
            aggregates.push(
                drop_name::any_marked(input.histograms && matches!(op, Op::Sum | Op::Avg))
                    .alias(labels::group_alias(DROP_NAME)),
            );
            label_names = drop_name::with_mark(&label_names);
        }
        let histogram_op = match op {
            Op::Sum => Some(histogram_agg::Op::Sum),
            Op::Avg => Some(histogram_agg::Op::Avg),
            _ => None,
        }
        .filter(|_| input.histograms);
        let Some(histogram_op) = histogram_op else {
            // `count` and `group` take a histogram element as one more
            // element. `min`, `max`, `stddev` and `stdvar` pass over it,
            // which is what reading `floats` alone does.
            let input = match op {
                Op::Count | Op::Group => input.with_histograms_as(1.0)?,
                _ => input,
            };
            let plan = LogicalPlanBuilder::from(input.plan)
                .aggregate(group, aggregates)?
                .project(canonical(
                    labels::regroup(&label_names).alias(LABELS),
                    false,
                ))?
                .build()?;
            return Ok(Planned {
                marked,
                ..Planned::floats(plan, label_names)
            });
        };
        // `sum` and `avg` add floats to floats and histograms to
        // histograms, and a group holding both at a step answers nothing
        // there (`hasFloat && hasHistogram`). The two sums run side by
        // side in one grouping. The third aggregate marks the steps a
        // group held a histogram at all: the histogram sum cannot say,
        // since it also answers nothing where its histograms would not
        // add, and the float sum must still give way there.
        let held = "__histogram_held";
        aggregates.extend([
            histogram_agg::call(col(HISTOGRAMS), histogram_op).alias(HISTOGRAMS),
            floats(
                histogram_fn::to_floats(col(HISTOGRAMS), ToFloat::Constant(1.0)),
                Op::Group,
            )
            .alias(held),
        ]);
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(group, aggregates)?
            .project(vec![
                labels::regroup(&label_names).alias(LABELS),
                histogram_fn::without(col(FLOATS), col(held)).alias(FLOATS),
                col(BLOCK_START),
                col(BLOCK_END),
                histogram_fn::without(col(HISTOGRAMS), col(FLOATS)).alias(HISTOGRAMS),
            ])?
            .build()?;
        Ok(Planned {
            plan,
            label_names,
            marked,
            floats: input.floats,
            histograms: true,
        })
    }
}

/// The canonical columns with the one block [`Planner::scalar_series`]
/// uses too. Two operands' edges need not agree, since a selector's offset
/// moves them, so the pairing groups by the match signature alone and
/// holds the whole grid; grouping by block as well would split a pair
/// whose sides fall in different blocks and drop it.
fn whole_grid(
    labels: datafusion::logical_expr::Expr,
    samples: datafusion::logical_expr::Expr,
) -> Vec<datafusion::logical_expr::Expr> {
    let edge = |ms: i64| lit(ScalarValue::TimestampMillisecond(Some(ms), None));
    vec![
        labels,
        samples,
        edge(i64::MIN).alias(BLOCK_START),
        edge(i64::MAX).alias(BLOCK_END),
    ]
}

/// The canonical columns in order, `labels` being that column as given:
/// a computed label set arrives aliased, the column itself bare, since
/// aliasing `labels` to its own name leaves the optimizer two columns
/// of that name to choose from.
fn canonical(
    labels: datafusion::logical_expr::Expr,
    histograms: bool,
) -> Vec<datafusion::logical_expr::Expr> {
    let mut columns = vec![labels, col(FLOATS), col(BLOCK_START), col(BLOCK_END)];
    if histograms {
        columns.push(col(HISTOGRAMS));
    }
    columns
}

fn has_column(plan: &LogicalPlan, name: &str) -> bool {
    plan.schema().has_column_with_unqualified_name(name)
}

fn offset_ms(vs: &VectorSelector) -> Result<i64, EngineError> {
    duration_ms("the offset", vs.original_offset_secs)
}

/// A range or offset given as float seconds. Non-finite or `i64`-sized
/// input is a query error rather than the clamped value `as i64` gives.
fn duration_ms(what: &str, secs: f64) -> Result<i64, EngineError> {
    promql_common::model::secs_to_millis(secs)
        .ok_or_else(|| EngineError::Query(format!("{what} {secs}s is out of range")))
}

/// The widest `@` timestamp, offset or range this engine will plan.
///
/// Three of these terms meet in one `i64` where `select_range` subtracts
/// the window and the offset, so the bound is a quarter of the range.
/// Prometheus catches a non-finite or `int64`-sized `@` while parsing
/// (`setTimestamp` in `parser.go`, ported in `promql-parser`); this bound
/// is the narrower one this engine's arithmetic needs on top of that.
const MAX_TIME_MS: i64 = i64::MAX / 4;

/// One term of the scan-range arithmetic, named for the message.
fn check_time_bound(what: &str, ms: i64) -> Result<(), EngineError> {
    if (-MAX_TIME_MS..=MAX_TIME_MS).contains(&ms) {
        return Ok(());
    }
    Err(EngineError::Query(format!(
        "{what} {ms}ms is out of range, the limit is {MAX_TIME_MS}ms"
    )))
}

/// The `@` and the offset of one selector, rejected here rather than in
/// the kernel: `select_range` and the kernels below it saturate rather
/// than panic, which would answer an absurd query with an empty result.
fn check_selector_bounds(at_ms: Option<i64>, offset_ms: i64) -> Result<(), EngineError> {
    if let Some(at) = at_ms {
        check_time_bound("the @ modifier timestamp", at)?;
    }
    check_time_bound("the offset", offset_ms)
}

/// The `@` modifier's timestamp, with `start()`/`end()` resolved against
/// the query. Upstream does this in `preprocessExpr`; our parser leaves it
/// to the engine.
fn resolve_at(vs: &VectorSelector, query: &RangeQuery) -> Option<i64> {
    match (vs.timestamp, vs.start_or_end) {
        (Some(ts), _) => Some(ts),
        (None, Some(AtModifier::Start)) => Some(query.start_ms),
        (None, Some(AtModifier::End)) => Some(query.end_ms),
        (None, None) => None,
    }
}

/// Upstream's `AnchoredSafeFunctions` / `SmoothedSafeFunctions` gate
/// (engine.go). Both modifiers hand the function samples from outside
/// the window, so only the functions that reduce a window to a
/// difference between its ends may see them.
///
/// Sorted, because upstream sorts the map keys into the message and the
/// corpus asserts on the text.
fn check_range_modifiers(call: &Call) -> Result<(), EngineError> {
    const ANCHORED_SAFE: [&str; 5] = ["changes", "delta", "increase", "rate", "resets"];
    const SMOOTHED_SAFE: [&str; 3] = ["delta", "increase", "rate"];

    let Some(vs) = call.args.iter().find_map(|a| match unwrap_arg(a) {
        Expr::MatrixSelector(ms) => match ms.vector_selector.as_ref() {
            Expr::VectorSelector(vs) => Some(vs),
            _ => None,
        },
        _ => None,
    }) else {
        return Ok(());
    };
    // Upstream's `switch` tries anchored first; the parser has already
    // rejected a selector carrying both.
    let (modifier, safe) = if vs.anchored {
        ("anchored", &ANCHORED_SAFE[..])
    } else if vs.smoothed {
        ("smoothed", &SMOOTHED_SAFE[..])
    } else {
        return Ok(());
    };
    let name = call.func.name.as_str();
    if safe.contains(&name) {
        return Ok(());
    }
    Err(EngineError::Query(format!(
        "{modifier} modifier can only be used with: {} - not with {name}",
        safe.join(", ")
    )))
}

/// The modifier on a range selector. The parser has refused a selector
/// carrying both.
fn boundary_of(vs: &VectorSelector) -> Option<Boundary> {
    if vs.anchored {
        Some(Boundary::Anchored)
    } else if vs.smoothed {
        Some(Boundary::Smoothed)
    } else {
        None
    }
}

/// How far outside its range a range selector reads, from the matrix loop
/// of `evalCall` and from `matrixSelector` (`promql/engine.go` at
/// ccdfcea8): `anchored` one lookback before the window for the sample
/// it anchors on, `smoothed` one each side for the samples it
/// interpolates between.
fn range_reach(boundary: Option<Boundary>, lookback_ms: i64) -> Reach {
    match boundary {
        None => Reach::NONE,
        Some(Boundary::Anchored) => Reach {
            before_ms: lookback_ms,
            after_ms: 0,
        },
        Some(Boundary::Smoothed) => Reach {
            before_ms: lookback_ms,
            after_ms: lookback_ms,
        },
    }
}

fn reject_unsupported_modifiers(vs: &VectorSelector) -> Result<(), EngineError> {
    if vs.original_offset_expr.is_some() {
        return Err(EngineError::Unsupported(
            "an offset given as a duration expression".into(),
        ));
    }
    if vs.skip_histogram_buckets {
        return Err(EngineError::Unsupported(
            "the __ignore_histogram_buckets__ modifier".into(),
        ));
    }
    Ok(())
}

/// What upstream's `evalCall` does to every argument before it reads it:
/// `unwrapParenExpr`, then `unwrapStepInvariantExpr`. `rate((x[5m]))` is
/// `rate(x[5m])`, and `timestamp((x))` reads a bare selector.
fn unwrap_arg(mut arg: &Expr) -> &Expr {
    loop {
        arg = match arg {
            Expr::Paren(p) => &p.expr,
            Expr::StepInvariant(e) => e,
            _ => return arg,
        };
    }
}

/// The range selector a whole query is, however parenthesised: the one
/// expression an instant query answers that is not a value per step.
fn range_selector(expr: &Expr) -> Option<&MatrixSelector> {
    match unwrap_arg(expr) {
        Expr::MatrixSelector(ms) => Some(ms),
        _ => None,
    }
}

/// The text of a query that is nothing but a string literal, however
/// parenthesised. Upstream evaluates `("Foo")` to the string `Foo` as it
/// does `"Foo"`: `ParenExpr` is transparent in `eval`.
pub fn string_literal(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::StringLiteral(s) => Some(&s.val),
        Expr::Paren(p) => string_literal(&p.expr),
        _ => None,
    }
}

/// A name for what an expression is, for the "not supported yet" message.
/// Singular noun phrases, because the message is "{this} is not supported
/// yet". Aggregations and functions are named individually so the count
/// per feature is a roadmap.
pub fn describe(expr: &Expr) -> String {
    match expr {
        Expr::Aggregate(a) => format!("the {} aggregation", a.op),
        Expr::Call(c) => format!("the {} function", c.func.name),
        Expr::Binary(_) => "a binary operator".into(),
        Expr::MatrixSelector(_) => "a range selector".into(),
        Expr::Subquery(_) => "a subquery".into(),
        Expr::NumberLiteral(_) | Expr::Duration(_) => "a scalar literal".into(),
        Expr::StringLiteral(_) => "a string literal".into(),
        Expr::Paren(_) => "a parenthesized expression".into(),
        Expr::Unary(_) => "a unary operator".into(),
        Expr::StepInvariant(_) => "a step-invariant expression".into(),
        Expr::VectorSelector(_) => "a vector selector".into(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use datafusion::prelude::SessionContext;
    use promql_parser::ast::{Expr, LabelMatcher};

    use super::*;
    use crate::memory::MemorySeriesSource;

    /// A store that keeps what it was asked, so a test can read the
    /// hints the planner built.
    #[derive(Debug, Default)]
    struct Recorder {
        inner: MemorySeriesSource,
        seen: Mutex<Vec<SelectHints>>,
    }

    #[async_trait]
    impl SeriesSource for Recorder {
        async fn select(
            &self,
            state: &dyn Session,
            matchers: &[LabelMatcher],
            hints: SelectHints,
        ) -> datafusion::error::Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
            self.seen.lock().unwrap().push(hints.clone());
            self.inner.select(state, matchers, hints).await
        }
    }

    /// The hints one query's selectors reach the store with.
    async fn hints_of(query: &str, range: RangeQuery) -> Vec<SelectHints> {
        let ctx = SessionContext::new();
        let source = Recorder::default();
        let expr: Expr = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_extended_range_selectors(true),
        )
        .parse_expr(query)
        .expect("query parses");
        plan(&ctx.state(), &source, &expr, &range, true)
            .await
            .expect("query plans");
        source.seen.into_inner().unwrap()
    }

    /// `getTimeRangesForSelector` at ccdfcea8: `anchored` reaches back a
    /// lookback further, `smoothed` a lookback further on both sides, and
    /// a smoothed instant selector a lookback forward. The store is told
    /// to reach back by everything a step reads.
    #[tokio::test]
    async fn anchored_and_smoothed_widen_what_the_store_is_asked_for() {
        let range = RangeQuery {
            lookback_ms: 60_000,
            ..RangeQuery::new(600_000, 1_200_000, 30_000)
        };
        let span = |h: &SelectHints| (h.start_ms, h.end_ms, h.window_ms, h.range_ms);
        let plain = hints_of("rate(x[5m])", range).await;
        assert_eq!(
            span(&plain[0]),
            (300_000, 1_200_000, 300_000, Some(300_000))
        );
        let anchored = hints_of("rate(x[5m] anchored)", range).await;
        assert_eq!(
            span(&anchored[0]),
            (240_000, 1_200_000, 360_000, Some(300_000))
        );
        let smoothed = hints_of("increase(x[5m] smoothed)", range).await;
        assert_eq!(
            span(&smoothed[0]),
            (240_000, 1_260_000, 420_000, Some(300_000))
        );
        let selector = hints_of("x smoothed", range).await;
        assert_eq!(span(&selector[0]), (540_000, 1_260_000, 120_000, None));
        // A bare range selector is an instant query's, at the default 5m
        // lookback.
        let ctx = SessionContext::new();
        let source = Recorder::default();
        let expr = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_extended_range_selectors(true),
        )
        .parse_expr("x[5m] smoothed")
        .expect("query parses");
        plan_instant(&ctx.state(), &source, &expr, 600_000, true)
            .await
            .expect("query plans");
        let matrix = source.seen.into_inner().unwrap();
        assert_eq!(span(&matrix[0]), (0, 900_000, 900_000, Some(300_000)));
        // `timestamp` reads a smoothed selector as a plain one.
        let timestamp = hints_of("timestamp(x smoothed)", range).await;
        assert_eq!(span(&timestamp[0]), (540_000, 1_200_000, 60_000, None));
    }

    /// `absent_over_time` is planned on a path of its own, which must
    /// still refuse the modifiers as upstream's `evalCall` does.
    #[tokio::test]
    async fn absent_over_time_refuses_anchored_and_smoothed() {
        let ctx = SessionContext::new();
        let source = MemorySeriesSource::default();
        let parser = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_extended_range_selectors(true),
        );
        for (query, modifier) in [
            ("absent_over_time(x[5m] anchored)", "anchored"),
            ("absent_over_time(x[5m] smoothed)", "smoothed"),
        ] {
            let expr = parser.parse_expr(query).expect("query parses");
            let err = plan(
                &ctx.state(),
                &source,
                &expr,
                &RangeQuery::new(0, 0, 1000),
                true,
            )
            .await
            .expect_err(query);
            assert!(
                matches!(&err, EngineError::Query(m)
                    if m.starts_with(&format!("{modifier} modifier can only be used with"))
                        && m.ends_with("not with absent_over_time")),
                "{query}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn the_store_hears_the_step_the_window_and_what_is_above_the_selector() {
        let range = RangeQuery::new(0, 600_000, 30_000);

        let hints = hints_of("sum by (pod)(rate(x[5m]))", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].step_ms, Some(30_000));
        assert_eq!(hints[0].range_ms, Some(300_000));
        // `rate` stands between the aggregation and the selector, so it
        // is the function the store is told about; the grouping two
        // levels up still reaches it, as metadata.
        assert_eq!(hints[0].func.as_deref(), Some("rate"));
        assert_eq!(
            hints[0].grouping,
            Some(Grouping {
                labels: vec!["pod".to_string()],
                by: true,
            })
        );

        // A plain selector has no window and nothing above it.
        let hints = hints_of("x", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].step_ms, Some(30_000));
        assert_eq!(hints[0].range_ms, None);
        assert_eq!(hints[0].func, None);
        assert_eq!(hints[0].grouping, None);

        // Directly under a `by` aggregation, that is what it hears.
        let hints = hints_of("sum by (pod)(x)", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("sum"));
        assert_eq!(
            hints[0].grouping,
            Some(Grouping {
                labels: vec!["pod".to_string()],
                by: true,
            })
        );

        // `without` names what to drop, which is no help to a store.
        let hints = hints_of("count without (pod)(x)", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("count"));
        assert_eq!(hints[0].grouping, None);

        // Equal bounds are a one-step range query, not an instant one:
        // the step is still the grid the caller asked for.
        let one_step = RangeQuery::new(600_000, 600_000, 30_000);
        let hints = hints_of("x", one_step).await;
        assert_eq!(hints[0].step_ms, Some(30_000));
    }

    /// `grouping` reaches through calls that keep each series' labels and
    /// stops where the `by` would name labels the selector does not carry.
    /// `func` stays the node nearest the selector throughout.
    #[tokio::test]
    async fn the_store_hears_the_by_of_the_aggregation_over_label_keeping_calls() {
        let range = RangeQuery::new(0, 600_000, 30_000);
        let by = |labels: &[&str]| {
            Some(Grouping {
                labels: labels.iter().map(|l| l.to_string()).collect(),
                by: true,
            })
        };

        for query in [
            "sum by (pod)(rate(x[5m]))",
            "sum by (pod)(abs(rate(x[5m])))",
            // A sign neither adds a node to `func` nor ends the `by`.
            "sum by (pod)(-rate(x[5m]))",
            "sum by (pod)(+rate(x[5m]))",
        ] {
            let hints = hints_of(query, range).await;
            assert_eq!(hints[0].func.as_deref(), Some("rate"), "{query}");
            assert_eq!(hints[0].grouping, by(&["pod"]), "{query}");
        }

        let hints = hints_of("sum by (pod)(timestamp(x))", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("timestamp"));
        assert_eq!(hints[0].grouping, by(&["pod"]));
        let hints = hints_of("sum by (pod)(timestamp(abs(x)))", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("abs"));
        assert_eq!(hints[0].grouping, by(&["pod"]));

        // An ungrouped aggregation says so: it reads no label.
        let hints = hints_of("sum(rate(x[5m]))", range).await;
        assert_eq!(hints[0].grouping, by(&[]));

        // `without` names what to drop, not what to read.
        let hints = hints_of("count without (pod)(rate(x[5m]))", range).await;
        assert_eq!(hints[0].grouping, None);

        // A nested aggregation starts its own grouping.
        let hints = hints_of("sum by (a)(max by (a, b)(rate(x[5m])))", range).await;
        assert_eq!(hints[0].grouping, by(&["a", "b"]));

        // Vector matching reads labels the `by` does not name.
        let hints = hints_of("sum by (pod)(rate(x[5m]) * on() group_left y)", range).await;
        assert_eq!(hints.len(), 2);
        assert!(hints.iter().all(|h| h.grouping.is_none()));

        for query in [
            "sum by (pod)(absent(x))",
            "sum by (pod)(absent_over_time(x[5m]))",
            "sum by (pod)(sort(x))",
            "rate(x[5m])",
        ] {
            let hints = hints_of(query, range).await;
            assert_eq!(hints[0].grouping, None, "{query}");
        }
    }

    /// Plan `query` against an empty store: every guard here runs before
    /// the store is asked for anything, and each node carries its own
    /// functions, so none need registering.
    async fn plan_of(query: &str, range: RangeQuery) -> Result<LogicalPlan, EngineError> {
        let ctx = SessionContext::new();
        let source = MemorySeriesSource::default();
        // `limitk` and `limit_ratio` are experimental aggregators, and the
        // guards below are about planning them, not about whether they parse.
        let expr: Expr = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_experimental_functions(true),
        )
        .parse_expr(query)
        .expect("query parses");
        plan(&ctx.state(), &source, &expr, &range, true).await
    }

    #[tokio::test]
    async fn a_query_with_more_steps_than_the_cap_is_a_query_error() {
        let range = RangeQuery::new(0, 1000 * 24 * 60 * 60 * 1000, 1);
        let err = plan_of("up", range).await.unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
        let message = err.to_string();
        assert!(
            message.contains(&aggregate::MAX_STEPS.to_string()),
            "the message names the limit: {message}"
        );
    }

    #[tokio::test]
    async fn a_query_at_the_step_cap_is_planned() {
        let end = aggregate::MAX_STEPS as i64 - 1;
        assert!(plan_of("up", RangeQuery::new(0, end, 1)).await.is_ok());
        assert!(plan_of("up", RangeQuery::new(0, end + 1, 1)).await.is_err());
    }

    #[tokio::test]
    async fn an_at_modifier_out_of_range_is_a_query_error() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        // Past `MAX_TIME_MS` but inside `i64` milliseconds, so the parser
        // accepts it; `1e30` never gets this far.
        let err = plan_of("up @ -4e15", range).await.unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
        assert!(err.to_string().contains("@ modifier"), "{err}");

        let err = plan_of("rate(up[5m] @ 4e15)", range).await.unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
        assert!(err.to_string().contains("@ modifier"), "{err}");
    }

    #[tokio::test]
    async fn an_at_modifier_at_a_real_timestamp_is_planned() {
        let range = RangeQuery::new(1_600_000_000_000, 1_600_000_060_000, 30_000);
        assert!(plan_of("up @ 1600000000", range).await.is_ok());
        assert!(plan_of("up @ start()", range).await.is_ok());
        assert!(plan_of("up offset 5m", range).await.is_ok());
    }

    #[test]
    fn a_term_the_scan_range_cannot_hold_is_rejected() {
        assert!(check_selector_bounds(None, 0).is_ok());
        assert!(check_selector_bounds(Some(0), 0).is_ok());
        assert!(check_selector_bounds(Some(MAX_TIME_MS), -MAX_TIME_MS).is_ok());

        assert!(check_selector_bounds(Some(i64::MIN), 0).is_err());
        assert!(check_selector_bounds(Some(i64::MAX), 0).is_err());
        assert!(check_selector_bounds(None, i64::MAX).is_err());
        assert!(check_time_bound("the range", i64::MAX).is_err());

        let message = check_selector_bounds(Some(i64::MIN), 0)
            .unwrap_err()
            .to_string();
        assert!(message.contains("@ modifier timestamp"), "{message}");
        assert!(message.contains(&MAX_TIME_MS.to_string()), "{message}");
    }

    /// `year()` has no series to read, so no store is asked: the
    /// evaluation time comes from the grid the planner already holds.
    /// `time()` at the top of a query is the scalar table and nothing
    /// else. `scalar(up)` is typed the same but reads a series, so the
    /// store is asked, and an operand that needs the data is not a
    /// constant the folds can take, which is still the gap it was.
    #[tokio::test]
    async fn a_scalar_returning_call_is_the_scalar_table() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        assert!(hints_of("time()", range).await.is_empty());
        assert!(hints_of("pi()", range).await.is_empty());
        let hints = hints_of("scalar(up)", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].func.as_deref(), Some("scalar"));
        assert_eq!(hints[0].grouping, None);
        for query in ["scalar(up) + 1", "abs(x) + scalar(up)"] {
            let err = plan_of(query, range).await.unwrap_err();
            assert!(
                matches!(&err, EngineError::Unsupported(f) if f == "the scalar function"),
                "{query}: {err}"
            );
        }
    }

    /// The store hears `timestamp` only when the selector is what it
    /// reads; through another function it hears that function, since
    /// the time then comes from the step and not from the store.
    #[tokio::test]
    async fn timestamp_reaches_the_store_only_over_a_bare_selector() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in ["timestamp(x)", "timestamp(((x)))"] {
            let hints = hints_of(query, range).await;
            assert_eq!(hints.len(), 1, "{query}");
            assert_eq!(hints[0].func.as_deref(), Some("timestamp"), "{query}");
        }
        let hints = hints_of("timestamp(abs(x))", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("abs"));
    }

    #[tokio::test]
    async fn a_date_function_without_a_vector_asks_no_store() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        assert!(hints_of("year()", range).await.is_empty());
        let hints = hints_of("year(up)", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].func.as_deref(), Some("year"));
    }

    #[tokio::test]
    async fn every_supported_aggregation_plans() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for op in [
            "sum", "avg", "count", "min", "max", "group", "stddev", "stdvar",
        ] {
            let query = format!("{op} by (pod) (up)");
            assert!(plan_of(&query, range).await.is_ok(), "{query}");
        }
        for op in [
            "topk",
            "bottomk",
            "quantile",
            "count_values",
            "limitk",
            "limit_ratio",
        ] {
            let query = format!("{op}(1, up)");
            let err = plan_of(&query, range).await.unwrap_err();
            assert!(matches!(err, EngineError::Unsupported(_)), "{query}: {err}");
            assert!(err.to_string().contains(op), "{query}: {err}");
        }
    }

    /// Upstream's parser refuses `1 > 1` because it cannot mean the
    /// filter a comparison usually is. Ours accepts it, so the rule is
    /// held here, in upstream's words.
    #[tokio::test]
    async fn a_comparison_between_scalars_needs_the_bool_modifier() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in ["1 > 1", "(1 > 1)", "time() <= 100", "2 * (1 == 1)"] {
            let err = plan_of(query, range).await.unwrap_err();
            assert_eq!(
                err.to_string(),
                "comparisons between scalars must use BOOL modifier",
                "{query}"
            );
            assert!(matches!(err, EngineError::Query(_)), "{query}: {err}");
        }

        // With the modifier, or with a vector on either side, the
        // comparison is a query the engine answers.
        assert!(plan_of("1 > bool 1", range).await.is_ok());
        assert!(plan_of("up > 1", range).await.is_ok());
        assert!(plan_of("up and up", range).await.is_ok());
    }

    /// The rest of upstream's binary arm, in upstream's words, and in
    /// the order the walk reaches them.
    #[tokio::test]
    async fn the_parse_time_rules_are_upstreams_and_the_inner_one_wins() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        let fails = |query: &'static str| async move {
            plan_of(query, range).await.unwrap_err().to_string()
        };

        assert_eq!(
            fails("up + bool 1").await,
            "bool modifier can only be used on comparison operators"
        );
        // A scalar operand has no labels to match on -- but only the
        // named ones are refused, as upstream refuses them.
        assert_eq!(
            fails("up + on(pod) 1").await,
            "vector matching only allowed between instant vectors"
        );
        assert!(plan_of("up + on() 1", range).await.is_ok());
        // Both operands are vectors, so this reaches the other arm.
        assert_eq!(
            fails("up and on(pod) group_left() up").await,
            r#"no grouping allowed for "and" operation"#
        );
        assert_eq!(
            fails("up and 1").await,
            r#"set operator "and" not allowed in binary scalar expression"#
        );
        // The walk goes down before it checks the node it is on, so the
        // comparison inside is what the query is refused for.
        assert_eq!(
            fails("(1 > 1) and up").await,
            "comparisons between scalars must use BOOL modifier"
        );
    }

    /// A string or a range vector as an operand is a query error, not a
    /// gap: no operator upstream has ever taken one.
    #[tokio::test]
    async fn a_binary_operand_must_be_a_scalar_or_an_instant_vector() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in [r#""foo" + 1"#, r#"1 + "foo""#, "foo[5m] + 1", "1 + foo[5m]"] {
            let err = plan_of(query, range).await.unwrap_err();
            assert_eq!(
                err.to_string(),
                "binary expression must contain only scalar and instant vector types",
                "{query}"
            );
            assert!(matches!(err, EngineError::Query(_)), "{query}: {err}");
        }
    }

    #[tokio::test]
    async fn a_step_that_is_not_positive_is_a_query_error() {
        let err = plan_of("up", RangeQuery::new(0, 60_000, 0))
            .await
            .unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
    }
}
