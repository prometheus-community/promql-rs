//! The engine: parse, plan, execute.
//!
//! Owns a DataFusion [`SessionContext`] with the PromQL functions
//! registered. A DataFusion query is async end to end; callers that are
//! not — the conformance harness runs plain closures — construct the
//! engine with [`Engine::blocking`], which adds a Tokio runtime to block
//! on. An engine built with [`Engine::new`] has none and is safe to hold
//! and drop inside someone else's runtime.
//!
//! A range query hands back Arrow batches in the canonical schema
//! ([`crate::series`]), not decoded [`Series`](crate::Series): this is a
//! DataFusion engine, and Arrow in, Arrow out lets a caller stay on
//! `RecordBatch` end to end instead of paying to materialize Rust values
//! it may only re-encode. Applied before the batches come back are
//! `labelset::finalize`: empty rows are dropped, duplicate labels checked
//! through borrowed samples and ordinary results organized by label set.
//! Explicit root instant sorts retain their result order.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::RecordBatch;
use datafusion::error::DataFusionError;
use datafusion::execution::SessionStateBuilder;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::{self, ExecutionPlan};
use datafusion::prelude::{SessionConfig, SessionContext};

use promql_parser::ast::Expr;
use promql_parser::{Parser, ParserOptions};

use crate::error::{EngineError, QueryPhase};
use crate::labelset;
pub use crate::plan::RangeQuery;
use crate::series;
use crate::source::SeriesSource;
use crate::value_type::{value_type, ValueType};
use crate::{absent, aggregate, binary, elementwise, labels, matrix, sort, to_scalar};

mod deadline;

use deadline::Deadline;

/// The knobs of Prometheus's `promql.EngineOpts` that this engine honours,
/// one field each, under a name that follows upstream's.
///
/// `Default` is a stock Prometheus: every experimental option off. A new
/// option goes here with its upstream default, so `Engine::new` keeps
/// behaving as it did and a caller opts in by name:
/// `EngineOptions::new().with_parser_options(ParserOptions::all())`.
/// [`Self::timeout`] is the exception: `--query.timeout` defaults to 2m there.
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct EngineOptions {
    /// What the engine's parser accepts. Every query path parses with
    /// these, so an experimental construct is refused with upstream's
    /// message unless its gate is on here.
    pub parser: ParserOptions,
    /// DataFusion tuning, separate from Prometheus options.
    pub execution: ExecutionOptions,
    /// Upstream's `EnableDelayedNameRemoval`, off unless Prometheus runs
    /// with `--enable-feature=promql-delayed-name-removal`. Off, an
    /// operator that drops `__name__` drops it and `__type__` and
    /// `__unit__` at once, so `abs(x) and on(__name__) x` matches nothing.
    pub delayed_name_removal: bool,
    /// `Timeout` in Go Prometheus: how long one call may take, over parsing,
    /// planning and execution together. Past it the call drops its work and
    /// returns [`EngineError::Timeout`].
    ///
    /// Unset is no limit. Zero is a deadline that has already passed: every
    /// query is refused, as with `--query.timeout=0s` in Go Prometheus.
    ///
    /// Every method that plans or executes takes its own deadline when it
    /// starts. [`Engine::prepare_async`] and each [`Engine::execute_async`]
    /// are separate calls: the time a caller holds a prepared query counts for
    /// neither. [`Engine::parse`] has no deadline, nor does a plan that the
    /// caller runs through DataFusion.
    ///
    /// The deadline is seen when the query yields to Tokio or a phase ends, so
    /// code that does neither can run past it: one large sort, or matching the
    /// series of two vectors, as in `x * on() group_left sum(x)`. A task on
    /// another thread stops at its next yield, which can be after the call
    /// returns.
    ///
    /// When set, the `*_async` methods need a Tokio runtime with a timer
    /// (`enable_time` or `enable_all` on its builder), and panic without one.
    pub timeout: Option<Duration>,
}

impl EngineOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_parser_options(mut self, parser: ParserOptions) -> Self {
        self.parser = parser;
        self
    }

    pub fn with_execution_options(mut self, execution: ExecutionOptions) -> Self {
        self.execution = execution;
        self
    }

    pub fn with_delayed_name_removal(mut self, delayed_name_removal: bool) -> Self {
        self.delayed_name_removal = delayed_name_removal;
        self
    }

    /// Set [`Self::timeout`], which then needs a Tokio runtime with a timer.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }
}

/// Per-query execution settings. Unset fields retain their DataFusion defaults.
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct ExecutionOptions {
    /// Target number of partitions for query execution.
    pub target_partitions: Option<NonZeroUsize>,
    /// Target rows per DataFusion record batch.
    pub target_batch_size: Option<NonZeroUsize>,
}

impl ExecutionOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_target_partitions(mut self, partitions: NonZeroUsize) -> Self {
        self.target_partitions = Some(partitions);
        self
    }

    pub fn with_batch_size(mut self, batch_size: NonZeroUsize) -> Self {
        self.target_batch_size = Some(batch_size);
        self
    }
}

/// What an instant query answers with: the type its expression has, as
/// Prometheus's `parser.Value`. `Vector` and `Matrix` stay Arrow batches in
/// the canonical schema ([`crate::series`]); a scalar and a string are not
/// series, so they come back as plain values.
///
/// A `Vector` row holds one sample, stamped with the evaluation time. A
/// `Matrix` row holds the samples of a range selector under their own
/// timestamps, one row per chunk, so a label set may span several rows
/// that [`series::coalesce`] joins.
#[derive(Debug, Clone)]
pub enum InstantResult {
    Vector(Vec<RecordBatch>),
    Matrix(Vec<RecordBatch>),
    Scalar(f64),
    String(String),
}

pub struct Engine {
    ctx: SessionContext,
    rt: Option<tokio::runtime::Runtime>,
    options: EngineOptions,
}

/// A planned PromQL query, including the semantics needed to finalize its result.
///
/// Preparation selects from the source once per selector. Each
/// [`Engine::execute_async`] resets a separate execution tree, including protected
/// source-owned plans, so this value can be executed repeatedly or concurrently.
/// Source operators must implement DataFusion's execution-state reset contract.
#[derive(Debug)]
pub struct PreparedQuery {
    physical_plan: Arc<dyn ExecutionPlan>,
    result_order: ResultOrder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResultOrder {
    LabelSet,
    Preserve,
}

impl PreparedQuery {
    /// The optimized physical template, for diagnostics or raw streaming.
    ///
    /// Raw execution bypasses PromQL result finalization. Callers using DataFusion
    /// directly must reset execution state with `reset_plan_states` before each
    /// execution, including the first; cloning the Arc does not reset exchanges.
    /// [`Engine::execute_async`] does this automatically. Its execution metrics
    /// belong to the reset tree, not to this template.
    pub fn physical_plan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.physical_plan
    }
}

/// A failure out of DataFusion as the caller should read it.
///
/// A UDAF has no way to fail but a `DataFusionError`, so the matching
/// errors [`crate::binary`] raises arrive looking exactly like a bug in
/// this crate. They are neither: Prometheus refuses the same query with
/// the same words, so they are an answer. Named one by one rather than
/// lifting every execution error, which would turn the next real bug
/// into a query result.
fn lift(error: DataFusionError) -> EngineError {
    match error.find_root() {
        DataFusionError::Execution(message) if binary::is_matching_error(message) => {
            EngineError::Query(message.clone())
        }
        _ => EngineError::from(error),
    }
}

impl Engine {
    /// An engine for async callers, with stock Prometheus's options. Use the
    /// `*_async` methods.
    pub fn new() -> Self {
        Self::with_options(EngineOptions::default())
    }

    /// [`Self::new`] under `options`.
    pub fn with_options(options: EngineOptions) -> Self {
        // Raw chunks stay in the store's partitions; evaluation requests no
        // shuffle. Upper aggregations may hash their completed series rows.
        // Byte-range scan splitting could cut through a source identity.
        let mut config = SessionConfig::new()
            .with_round_robin_repartition(false)
            .with_repartition_file_scans(false)
            .with_repartition_aggregations(true);
        // Do not rehash an already satisfied upper-aggregation distribution
        // merely to reach the session's target partition count.
        config.options_mut().optimizer.subset_repartition_threshold = 1;
        if let Some(partitions) = options.execution.target_partitions {
            config = config.with_target_partitions(partitions.get());
        }
        if let Some(batch_size) = options.execution.target_batch_size {
            config = config.with_batch_size(batch_size.get());
        }
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_config(config)
            .with_query_planner(Arc::new(crate::series_eval::SeriesEvalQueryPlanner))
            .with_optimizer_rule(Arc::new(labels::SimplifyLabelFields))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_udf(labels::udf());
        ctx.register_udaf(aggregate::udaf());
        ctx.register_udaf(absent::udaf());
        ctx.register_udaf(to_scalar::udaf());
        ctx.register_udf(elementwise::udf());
        ctx.register_udf(matrix::udf());
        ctx.register_udaf(binary::udaf());
        ctx.register_udf(binary::unnested_udf());
        ctx.register_udf(sort::Natural::udf());
        ctx.register_udf(sort::Set::udf());
        Self {
            ctx,
            rt: None,
            options,
        }
    }

    /// An engine with its own runtime, for synchronous callers. The blocking
    /// methods refuse to run from inside a Tokio runtime; async callers use
    /// the `*_async` methods.
    pub fn blocking() -> Result<Self, EngineError> {
        Self::blocking_with_options(EngineOptions::default())
    }

    /// [`Self::blocking`] under `options`.
    pub fn blocking_with_options(options: EngineOptions) -> Result<Self, EngineError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(EngineError::RuntimeBuild)?;
        // Not `..Self::new()`: struct update cannot move out of a Drop type.
        let mut engine = Self::with_options(options);
        engine.rt = Some(rt);
        Ok(engine)
    }

    /// Plan a query without running it, for inspection.
    ///
    /// Like every `*_async` method, this must run on a Tokio runtime:
    /// DataFusion spawns onto it once a plan has more than one partition, and
    /// panics ("no reactor running") under any other executor.
    pub async fn plan_async(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        range: &RangeQuery,
    ) -> Result<LogicalPlan, EngineError> {
        let deadline = self.deadline();
        let expr = self.parse_by(deadline, query)?;
        deadline
            .bound(QueryPhase::Plan, self.plan_range(source, &expr, range))
            .await
    }

    /// [`Self::plan_async`] over an expression [`Self::parse`] returned,
    /// which the caller may have changed in between.
    pub async fn plan_expr_async(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        range: &RangeQuery,
    ) -> Result<LogicalPlan, EngineError> {
        self.deadline_for_expr()?
            .bound(QueryPhase::Plan, self.plan_range(source, expr, range))
            .await
    }

    async fn plan_range(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        range: &RangeQuery,
    ) -> Result<LogicalPlan, EngineError> {
        crate::plan::plan(
            &self.ctx.state(),
            source,
            expr,
            range,
            self.options.delayed_name_removal,
        )
        .await
    }

    /// Plan an instant query without running it, for inspection. Like
    /// every `*_async` method, this must run on a Tokio runtime.
    pub async fn plan_instant_async(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        at_ms: i64,
    ) -> Result<LogicalPlan, EngineError> {
        let deadline = self.deadline();
        let expr = self.parse_by(deadline, query)?;
        deadline
            .bound(QueryPhase::Plan, self.plan_instant(source, &expr, at_ms))
            .await
    }

    /// [`Self::plan_instant_async`] over a parsed expression, see
    /// [`Self::plan_expr_async`].
    pub async fn plan_instant_expr_async(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        at_ms: i64,
    ) -> Result<LogicalPlan, EngineError> {
        self.deadline_for_expr()?
            .bound(QueryPhase::Plan, self.plan_instant(source, expr, at_ms))
            .await
    }

    async fn plan_instant(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        at_ms: i64,
    ) -> Result<LogicalPlan, EngineError> {
        crate::plan::plan_instant(
            &self.ctx.state(),
            source,
            expr,
            at_ms,
            self.options.delayed_name_removal,
        )
        .await
    }

    /// Parse a query with this engine's parser options, as every method
    /// taking a query string does. The `*_expr_async` methods take the
    /// result, for a caller that rewrites the expression before planning it.
    pub fn parse(&self, query: &str) -> Result<Expr, EngineError> {
        Parser::new(self.options.parser)
            .parse_expr(query)
            .map_err(EngineError::Parse)
    }

    fn deadline(&self) -> Deadline {
        Deadline::after(self.options.timeout)
    }

    /// The deadline of a call that has nothing to parse, refused if it has
    /// already passed as [`Self::parse_by`] refuses it.
    fn deadline_for_expr(&self) -> Result<Deadline, EngineError> {
        let deadline = self.deadline();
        deadline.check(QueryPhase::Parse)?;
        Ok(deadline)
    }

    /// [`Self::parse`], then the deadline. A query that does not parse is
    /// reported as such even past it: Go Prometheus parses in
    /// `NewRangeQuery`, before the timeout starts.
    fn parse_by(&self, deadline: Deadline, query: &str) -> Result<Expr, EngineError> {
        let expr = self.parse(query)?;
        deadline.check(QueryPhase::Parse)?;
        Ok(expr)
    }

    /// Prepare a range query without executing it or losing its result-order policy.
    ///
    /// Selects once per selector; executing the prepared query does not select or
    /// plan again. Matrix label ordering follows Prometheus's `Engine.execEvalStmt`
    /// (83962c35); a one-step grid retains the direct logical-root sort policy.
    /// Must run on a Tokio runtime, see [`Self::plan_async`].
    pub async fn prepare_async(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        range: &RangeQuery,
    ) -> Result<PreparedQuery, EngineError> {
        let deadline = self.deadline();
        let expr = self.parse_by(deadline, query)?;
        self.prepare_by(deadline, source, &expr, range).await
    }

    /// [`Self::prepare_async`] over a parsed expression, see
    /// [`Self::plan_expr_async`].
    pub async fn prepare_expr_async(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        range: &RangeQuery,
    ) -> Result<PreparedQuery, EngineError> {
        self.prepare_by(self.deadline_for_expr()?, source, expr, range)
            .await
    }

    async fn prepare_by(
        &self,
        deadline: Deadline,
        source: &dyn SeriesSource,
        expr: &Expr,
        range: &RangeQuery,
    ) -> Result<PreparedQuery, EngineError> {
        let work = async {
            self.prepare_plan(self.plan_range(source, expr, range).await?)
                .await
        };
        deadline.bound(QueryPhase::Plan, work).await
    }

    // Both public query paths capture ordering before optimization and execute
    // through the same reset/finalization boundary, including raw instant matrices.
    async fn prepare_plan(&self, plan: LogicalPlan) -> Result<PreparedQuery, EngineError> {
        // Prometheus Engine.execEvalStmt (83962c35) label-orders matrices,
        // while explicit instant sorts can order vectors. Preserve the existing
        // direct logical-root policy before optimization: a sort below a
        // projection or aggregate is internal work, not a result-order promise.
        let result_order = if crate::plan::result_is_sorted(&plan) {
            ResultOrder::Preserve
        } else {
            ResultOrder::LabelSet
        };
        Ok(PreparedQuery {
            physical_plan: self.lower(plan).await?,
            result_order,
        })
    }

    async fn lower(&self, plan: LogicalPlan) -> Result<Arc<dyn ExecutionPlan>, EngineError> {
        let exec = self
            .ctx
            .execute_logical_plan(plan)
            .await?
            .create_physical_plan()
            .await?;
        Ok(exec)
    }

    /// Evaluate a range query. Batches are in the canonical schema
    /// ([`crate::series`]) with empty series already dropped, series in
    /// Prometheus's label-set order unless a root instant ordering function set it; call
    /// [`crate::series::decode`] to get [`Series`](crate::Series) instead.
    ///
    /// Must run on a Tokio runtime, see [`Self::plan_async`]. A single-partition
    /// store hides the requirement; a multi-partition one panics without it.
    pub async fn range_query_async(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        range: &RangeQuery,
    ) -> Result<Vec<RecordBatch>, EngineError> {
        let deadline = self.deadline();
        let expr = self.parse_by(deadline, query)?;
        self.range_query_by(deadline, source, &expr, range).await
    }

    /// [`Self::range_query_async`] over a parsed expression, see
    /// [`Self::plan_expr_async`].
    pub async fn range_query_expr_async(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        range: &RangeQuery,
    ) -> Result<Vec<RecordBatch>, EngineError> {
        self.range_query_by(self.deadline_for_expr()?, source, expr, range)
            .await
    }

    async fn range_query_by(
        &self,
        deadline: Deadline,
        source: &dyn SeriesSource,
        expr: &Expr,
        range: &RangeQuery,
    ) -> Result<Vec<RecordBatch>, EngineError> {
        let prepared = self.prepare_by(deadline, source, expr, range).await?;
        self.execute_by(deadline, &prepared).await
    }

    /// Evaluate a query at one instant and answer with the type the
    /// *expression* has: `execEvalStmt` (`promql/engine.go` at 83962c35)
    /// runs an instant query as a range evaluation of one step and then
    /// reads the matrix back by `Expr.Type()`. The result of the
    /// evaluation cannot say which it was, since `scalar(x)` and `sum(x)`
    /// both come back as one series with no labels, which is why the type
    /// comes from [`value_type`] before anything runs.
    ///
    /// A string is not a series, so it has no place in the engine's
    /// batches and is answered without a plan. Like the range query, this
    /// must run on a Tokio runtime, see [`Self::plan_async`].
    pub async fn instant_query_async(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        at_ms: i64,
    ) -> Result<InstantResult, EngineError> {
        let deadline = self.deadline();
        let expr = self.parse_by(deadline, query)?;
        self.instant_query_by(deadline, source, &expr, at_ms).await
    }

    /// [`Self::instant_query_async`] over a parsed expression, see
    /// [`Self::plan_expr_async`].
    pub async fn instant_query_expr_async(
        &self,
        source: &dyn SeriesSource,
        expr: &Expr,
        at_ms: i64,
    ) -> Result<InstantResult, EngineError> {
        self.instant_query_by(self.deadline_for_expr()?, source, expr, at_ms)
            .await
    }

    async fn instant_query_by(
        &self,
        deadline: Deadline,
        source: &dyn SeriesSource,
        expr: &Expr,
        at_ms: i64,
    ) -> Result<InstantResult, EngineError> {
        if let Some(s) = crate::plan::string_literal(expr) {
            return Ok(InstantResult::String(s.to_owned()));
        }
        let work = async {
            self.prepare_plan(self.plan_instant(source, expr, at_ms).await?)
                .await
        };
        let prepared = deadline.bound(QueryPhase::Plan, work).await?;
        let batches = self.execute_by(deadline, &prepared).await?;
        match value_type(expr) {
            ValueType::Vector => Ok(InstantResult::Vector(batches)),
            ValueType::Matrix => Ok(InstantResult::Matrix(batches)),
            // `Scalar{V: mat[0].Floats[0].F}`: a scalar is planned as one
            // unlabelled series with a sample at every step, so the one
            // step has one sample. Anything else is a planner bug and is
            // said so rather than answered as a number.
            ValueType::Scalar => {
                let decoded = series::decode(&batches)?;
                match decoded.as_slice() {
                    [only] if only.values().len() == 1 => {
                        Ok(InstantResult::Scalar(only.values()[0]))
                    }
                    other => Err(EngineError::Schema(format!(
                        "a scalar query produced {} series instead of one sample",
                        other.len()
                    ))),
                }
            }
            ValueType::String => Err(EngineError::Schema(
                "a string query that is not a literal reached the planner".into(),
            )),
        }
    }

    /// [`Self::instant_query_async`], blocking on the engine's own runtime,
    /// under the refusal [`Self::range_query`] makes.
    pub fn instant_query(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        at_ms: i64,
    ) -> Result<InstantResult, EngineError> {
        self.outside_runtime("instant_query")?
            .block_on(self.instant_query_async(source, query, at_ms))
    }

    /// Execute a prepared query with [`Self::range_query_async`]'s finalization.
    ///
    /// Each call resets a separate execution tree before collecting, even on the
    /// first execution. Repeated or concurrent calls and a call after cancellation
    /// do not reuse consumed exchange channels, including source-owned exchanges.
    /// Source operators must honor DataFusion's `reset_state` contract.
    ///
    /// Explicit instant-query root sorts retain their order; other results are
    /// sorted by Prometheus label-set order. Must run on a Tokio runtime.
    pub async fn execute_async(
        &self,
        prepared: &PreparedQuery,
    ) -> Result<Vec<RecordBatch>, EngineError> {
        self.execute_by(self.deadline(), prepared).await
    }

    async fn execute_by(
        &self,
        deadline: Deadline,
        prepared: &PreparedQuery,
    ) -> Result<Vec<RecordBatch>, EngineError> {
        let work = async {
            // Never execute the template: resetting only after collection would
            // miss cancellation and let concurrent executions share exchange state.
            // SeriesSetExec::reset_state also resets its protected source subtree.
            let exec = reset_plan_states(Arc::clone(prepared.physical_plan())).map_err(lift)?;
            let batches = physical_plan::collect(exec, self.ctx.task_ctx())
                .await
                .map_err(lift)?;
            // Inside the deadline: it sorts the whole result.
            labelset::finalize(&batches, prepared.result_order == ResultOrder::Preserve)
        };
        deadline.bound(QueryPhase::Execute, work).await
    }

    /// [`Self::range_query_async`], blocking on the engine's own runtime.
    ///
    /// Refused with [`EngineError::Runtime`] on any thread that has a Tokio
    /// runtime context, `spawn_blocking` threads included, where blocking
    /// would be legal but Tokio gives no public way to tell them apart. Use
    /// `range_query_async` or a plain thread there.
    pub fn range_query(
        &self,
        source: &dyn SeriesSource,
        query: &str,
        range: &RangeQuery,
    ) -> Result<Vec<RecordBatch>, EngineError> {
        self.outside_runtime("range_query")?
            .block_on(self.range_query_async(source, query, range))
    }

    /// The runtime a blocking method runs on, unless this thread is
    /// already inside one.
    fn outside_runtime(&self, method: &str) -> Result<&tokio::runtime::Runtime, EngineError> {
        // `block_on` panics inside a runtime, on a worker thread of either
        // flavor; an error lets the caller find the `*_async` method instead.
        if tokio::runtime::Handle::try_current().is_ok() {
            return Err(EngineError::Runtime(format!(
                "{method} blocks and cannot run inside a Tokio runtime, spawn_blocking threads \
                 included; use {method}_async or a plain thread"
            )));
        }
        self.runtime()
    }

    fn runtime(&self) -> Result<&tokio::runtime::Runtime, EngineError> {
        self.rt.as_ref().ok_or_else(|| {
            EngineError::Runtime(
                "this engine has no runtime; build it with Engine::blocking() or use the *_async methods".into(),
            )
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // A plain drop of a `Runtime` waits for its blocking workers, which
        // Tokio forbids inside another runtime (an engine held in axum state
        // is dropped there at shutdown). Detaching avoids the panic but
        // abandons in-flight `spawn_blocking` tasks, so it is the fallback
        // for that case only: a sync caller keeps the waiting shutdown.
        if let Some(rt) = self.rt.take() {
            if tokio::runtime::Handle::try_current().is_ok() {
                rt.shutdown_background();
            } else {
                drop(rt);
            }
        }
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod lifecycle;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use datafusion::catalog::Session;
    use promql_parser::ast::LabelMatcher;
    use promql_parser::token::ItemType;

    use super::*;
    use crate::{series, MemorySeriesSource, SelectHints, Series};

    #[test]
    fn execution_options_configure_the_session() {
        let execution = ExecutionOptions::new()
            .with_target_partitions(NonZeroUsize::new(3).unwrap())
            .with_batch_size(NonZeroUsize::new(17).unwrap());
        let engine = Engine::with_options(EngineOptions::new().with_execution_options(execution));
        let config = engine.ctx.copied_config();
        assert_eq!(config.target_partitions(), 3);
        assert_eq!(config.batch_size(), 17);
    }

    #[derive(Debug)]
    struct CountedSource {
        inner: MemorySeriesSource,
        selections: AtomicUsize,
    }

    #[async_trait]
    impl SeriesSource for CountedSource {
        async fn select(
            &self,
            state: &dyn Session,
            matchers: &[LabelMatcher],
            hints: SelectHints,
        ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
            self.selections.fetch_add(1, Ordering::Relaxed);
            self.inner.select(state, matchers, hints).await
        }
    }

    /// The `*_expr_async` methods plan the expression they are given, so a
    /// caller can change it between [`Engine::parse`] and planning.
    #[tokio::test]
    async fn an_expression_changed_after_parsing_is_the_one_that_runs() {
        let source = MemorySeriesSource::try_new(
            [("a", 1.0), ("b", 2.0)]
                .into_iter()
                .map(|(pod, value)| {
                    Series::new(&[("__name__", "x"), ("pod", pod)], vec![0], vec![value]).unwrap()
                })
                .collect(),
        )
        .unwrap();
        let engine = Engine::new();
        let mut expr = engine.parse("min(x)").unwrap();
        let Expr::Aggregate(agg) = &mut expr else {
            panic!("min(x) parses as an aggregation");
        };
        agg.op = ItemType::Max;

        let value = |batches: &[RecordBatch]| series::decode(batches).unwrap()[0].values()[0];
        let range = RangeQuery::new(0, 0, 1);
        let ranged = engine
            .range_query_expr_async(&source, &expr, &range)
            .await
            .unwrap();
        assert_eq!(value(&ranged), 2.0);
        let prepared = engine
            .prepare_expr_async(&source, &expr, &range)
            .await
            .unwrap();
        assert_eq!(value(&engine.execute_async(&prepared).await.unwrap()), 2.0);
        let InstantResult::Vector(instant) = engine
            .instant_query_expr_async(&source, &expr, 0)
            .await
            .unwrap()
        else {
            panic!("max(x) answers with an instant vector");
        };
        assert_eq!(value(&instant), 2.0);
    }

    #[tokio::test]
    async fn collector_preserves_explicit_instant_order_but_label_orders_matrices() {
        let source = MemorySeriesSource::try_new(
            [("cpu20", 1.0), ("cpu3", 2.0), ("cpu100", 3.0)]
                .into_iter()
                .map(|(pod, value)| {
                    Series::new(&[("__name__", "x"), ("pod", pod)], vec![0], vec![value]).unwrap()
                })
                .collect(),
        )
        .unwrap()
        .partitions(NonZeroUsize::new(3).unwrap())
        .rows_per_batch(NonZeroUsize::new(1).unwrap());
        let engine =
            Engine::with_options(EngineOptions::new().with_parser_options(ParserOptions::all()));
        for (query, instant_pods, root_sort) in [
            ("x", ["cpu100", "cpu20", "cpu3"], false),
            ("sum by (pod) (x)", ["cpu100", "cpu20", "cpu3"], false),
            ("sort(x)", ["cpu20", "cpu3", "cpu100"], true),
            ("(sort(x))", ["cpu20", "cpu3", "cpu100"], true),
            ("sort_desc(x)", ["cpu100", "cpu3", "cpu20"], true),
            (
                "sort_by_label(x, \"pod\")",
                ["cpu3", "cpu20", "cpu100"],
                true,
            ),
            (
                "sort_by_label_desc(x, \"pod\")",
                ["cpu100", "cpu20", "cpu3"],
                true,
            ),
            ("abs(sort(x))", ["cpu100", "cpu20", "cpu3"], false),
            ("abs((sort_desc(x)))", ["cpu100", "cpu20", "cpu3"], false),
            ("sum by (pod) (sort(x))", ["cpu100", "cpu20", "cpu3"], false),
            (
                "sum by (pod) (abs(sort_desc(x)))",
                ["cpu100", "cpu20", "cpu3"],
                false,
            ),
        ] {
            let InstantResult::Vector(batches) =
                engine.instant_query_async(&source, query, 0).await.unwrap()
            else {
                panic!("{query} must answer with an instant vector");
            };
            let rows = series::decode(&batches).unwrap();
            let pods: Vec<_> = rows.iter().map(|row| row.label("pod")).collect();
            assert_eq!(pods, instant_pods, "typed instant: {query}");

            for range in [RangeQuery::new(0, 0, 1), RangeQuery::new(0, 2, 1)] {
                let prepared = engine.prepare_async(&source, query, &range).await.unwrap();
                assert_eq!(
                    prepared.result_order,
                    if root_sort && range.start_ms == range.end_ms {
                        ResultOrder::Preserve
                    } else {
                        ResultOrder::LabelSet
                    },
                    "{query}, {range:?}"
                );
                let planned = engine.execute_async(&prepared).await.unwrap();
                let direct = engine
                    .range_query_async(&source, query, &range)
                    .await
                    .unwrap();
                for result in [planned, direct] {
                    let rows = series::decode(&result).unwrap();
                    let pods: Vec<_> = rows.iter().map(|row| row.label("pod")).collect();
                    let expected = if range.start_ms == range.end_ms {
                        instant_pods
                    } else {
                        ["cpu100", "cpu20", "cpu3"]
                    };
                    assert_eq!(pods, expected, "{query}, {range:?}");
                }
            }
        }
    }

    #[tokio::test]
    async fn inspected_plan_execution_finalizes_results_without_selecting_again() {
        let source = CountedSource {
            inner: MemorySeriesSource::try_new(
                [("cpu20", 1.0), ("cpu3", 2.0), ("cpu100", 3.0)]
                    .into_iter()
                    .map(|(pod, value)| {
                        Series::new(&[("__name__", "x"), ("pod", pod)], vec![0], vec![value])
                            .unwrap()
                    })
                    .collect(),
            )
            .unwrap()
            .partitions(NonZeroUsize::new(3).unwrap())
            .rows_per_batch(NonZeroUsize::new(1).unwrap()),
            selections: AtomicUsize::new(0),
        };
        let engine =
            Engine::with_options(EngineOptions::new().with_parser_options(ParserOptions::all()));
        for range in [RangeQuery::new(0, 0, 1), RangeQuery::new(0, 2, 1)] {
            for query in [
                "x",
                "sum by (pod) (x)",
                "sort(x)",
                "sort_desc(x)",
                "sort_by_label(x, \"pod\")",
                "sort_by_label_desc(x, \"pod\")",
            ] {
                let expected = engine
                    .range_query_async(&source, query, &range)
                    .await
                    .unwrap();
                let prepared = engine.prepare_async(&source, query, &range).await.unwrap();
                let before = source.selections.load(Ordering::Relaxed);
                let actual = engine.execute_async(&prepared).await.unwrap();
                assert_eq!(source.selections.load(Ordering::Relaxed), before, "{query}");
                let rows = |batches: &[RecordBatch]| {
                    series::decode(batches)
                        .unwrap()
                        .into_iter()
                        .map(|row| {
                            (
                                row.labels()
                                    .map(|(n, v)| (n.to_string(), v.to_string()))
                                    .collect::<Vec<_>>(),
                                row.timestamps().to_vec(),
                                row.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            )
                        })
                        .collect::<Vec<_>>()
                };
                assert_eq!(rows(&actual), rows(&expected), "{query}, {range:?}");
            }
        }
    }

    /// Ported from Prometheus `TestQuantileInterpolationPreservesExactValues`
    /// (`promql/functions_test.go:179-298` at `ccdfcea8`): verifies bit-exact
    /// `quantile_over_time` results across subnormals, signed zeros, infinities,
    /// NaNs, and extreme finite floats through the full `Engine` pipeline.
    #[tokio::test]
    async fn quantile_over_time_preserves_exact_ieee754_values() {
        let smallest_subnormal = f64::from_bits(1);
        let smallest_normal = f64::MIN_POSITIVE;
        let largest_subnormal = smallest_normal.next_down();
        let max_float = f64::MAX;
        let previous_max_float = max_float.next_down();

        let cases: &[(&str, [f64; 2], f64, bool)] = &[
            (
                "smallest positive subnormal",
                [smallest_subnormal, smallest_subnormal],
                smallest_subnormal,
                true,
            ),
            (
                "three positive subnormal units",
                [f64::from_bits(3), f64::from_bits(3)],
                f64::from_bits(3),
                true,
            ),
            (
                "smallest negative subnormal",
                [-smallest_subnormal, -smallest_subnormal],
                -smallest_subnormal,
                true,
            ),
            (
                "three negative subnormal units",
                [-f64::from_bits(3), -f64::from_bits(3)],
                -f64::from_bits(3),
                true,
            ),
            (
                "largest positive subnormal",
                [largest_subnormal, largest_subnormal],
                largest_subnormal,
                true,
            ),
            (
                "largest negative subnormal",
                [-largest_subnormal, -largest_subnormal],
                -largest_subnormal,
                true,
            ),
            (
                "smallest positive normal",
                [smallest_normal, smallest_normal],
                smallest_normal,
                true,
            ),
            (
                "smallest negative normal",
                [-smallest_normal, -smallest_normal],
                -smallest_normal,
                true,
            ),
            ("ordinary normal", [3.0, 3.0], 3.0, true),
            ("positive zero", [0.0, 0.0], 0.0, true),
            ("negative zero", [-0.0, -0.0], -0.0, true),
            ("mixed signed zero", [-0.0, 0.0], 0.0, false),
            (
                "equal positive infinity",
                [f64::INFINITY, f64::INFINITY],
                f64::INFINITY,
                false,
            ),
            (
                "equal negative infinity",
                [f64::NEG_INFINITY, f64::NEG_INFINITY],
                f64::NEG_INFINITY,
                false,
            ),
            (
                "mixed infinities",
                [f64::NEG_INFINITY, f64::INFINITY],
                f64::NAN,
                false,
            ),
            ("equal NaNs", [f64::NAN, f64::NAN], f64::NAN, false),
            ("NaN and finite value", [f64::NAN, 1.0], f64::NAN, false),
            (
                "opposite finite extremes",
                [-max_float, max_float],
                0.0,
                false,
            ),
            (
                "adjacent finite values near maximum",
                [previous_max_float, max_float],
                previous_max_float,
                false,
            ),
        ];

        let series: Vec<Series> = cases
            .iter()
            .map(|&(name, values, _, constant)| {
                let scope = if constant { "constants" } else { "controls" };
                Series::new(
                    &[
                        ("__name__", "quantile_range"),
                        ("case", name),
                        ("scope", scope),
                    ],
                    vec![0, 1_000],
                    values.to_vec(),
                )
                .unwrap()
            })
            .collect();
        let source = MemorySeriesSource::try_new(series).unwrap();
        let engine = Engine::new();

        let check = |batches: &[RecordBatch], expected: &[(&str, f64)], query: &str| {
            let rows = series::decode(batches).unwrap();
            assert_eq!(rows.len(), expected.len(), "{query}");
            for &(case_name, want) in expected {
                let row = rows
                    .iter()
                    .find(|r| r.label("case") == case_name)
                    .unwrap_or_else(|| panic!("{query}: missing case {case_name:?}"));
                assert_eq!(row.values().len(), 1, "{query} ({case_name})");
                let got = row.values()[0];
                if want.is_nan() {
                    assert!(
                        got.is_nan(),
                        "{query} ({case_name}): expected NaN, got {got}"
                    );
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{query} ({case_name}): got {got} ({:#x}), want {want} ({:#x})",
                        got.to_bits(),
                        want.to_bits(),
                    );
                }
            }
        };

        let all_expected: Vec<(&str, f64)> = cases.iter().map(|&(n, _, w, _)| (n, w)).collect();
        let const_expected: Vec<(&str, f64)> = cases
            .iter()
            .filter(|&&(_, _, _, c)| c)
            .map(|&(n, _, w, _)| (n, w))
            .collect();

        let query = r#"quantile_over_time(0.2, quantile_range{case="ordinary normal"}[2s])"#;
        let out = engine
            .range_query_async(&source, query, &RangeQuery::new(1_000, 1_000, 1_000))
            .await
            .unwrap();
        check(&out, &[("ordinary normal", 3.0)], query);

        for q in ["0.25", "0.5", "0.75"] {
            let query =
                format!(r#"quantile_over_time({q}, quantile_range{{scope="constants"}}[2s])"#);
            let out = engine
                .range_query_async(&source, &query, &RangeQuery::new(1_000, 1_000, 1_000))
                .await
                .unwrap();
            check(&out, &const_expected, &query);
        }

        let query = "quantile_over_time(0.5, quantile_range[2s])";
        let out = engine
            .range_query_async(&source, query, &RangeQuery::new(1_000, 1_000, 1_000))
            .await
            .unwrap();
        check(&out, &all_expected, query);

        for (q, want) in [
            ("NaN", f64::NAN),
            ("-1", f64::NEG_INFINITY),
            ("2", f64::INFINITY),
        ] {
            let query = format!(
                r#"quantile_over_time({q}, quantile_range{{case="smallest positive subnormal"}}[2s])"#
            );
            let out = engine
                .range_query_async(&source, &query, &RangeQuery::new(1_000, 1_000, 1_000))
                .await
                .unwrap();
            check(&out, &[("smallest positive subnormal", want)], &query);
        }
    }

    /// Composed PromQL queries exercising `quantile_over_time` inside an
    /// aggregation (`sum by`), binary subtraction, `@` modifier, and `offset`.
    #[tokio::test]
    async fn quantile_over_time_in_composed_promql_queries() {
        let source = MemorySeriesSource::try_new(vec![
            Series::new(
                &[("__name__", "latency"), ("job", "api"), ("pod", "a")],
                vec![0, 30_000, 60_000, 90_000, 120_000],
                vec![10.0, 20.0, 30.0, 40.0, 50.0],
            )
            .unwrap(),
            Series::new(
                &[("__name__", "latency"), ("job", "api"), ("pod", "b")],
                vec![0, 30_000, 60_000, 90_000, 120_000],
                vec![1.0, 2.0, 3.0, 4.0, 5.0],
            )
            .unwrap(),
        ])
        .unwrap();
        let engine = Engine::new();

        // 1. Aggregation over quantile_over_time (verifies __name__ drop and `by` grouping).
        let out = engine
            .range_query_async(
                &source,
                "sum by (job) (quantile_over_time(0.5, latency[1m]))",
                &RangeQuery::new(60_000, 120_000, 60_000),
            )
            .await
            .unwrap();
        let rows = series::decode(&out).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].label("job"), "api");
        // At 60s window (0, 60s]: [20, 30] -> 25 and [2, 3] -> 2.5 => sum 27.5
        // At 120s window (60s, 120s]: [40, 50] -> 45 and [4, 5] -> 4.5 => sum 49.5
        assert_eq!(rows[0].timestamps(), &[60_000, 120_000]);
        assert_eq!(rows[0].values(), &[27.5, 49.5]);

        // 2. `@` pins the window across every step of a range query.
        let out = engine
            .range_query_async(
                &source,
                r#"quantile_over_time(0.5, latency{pod="a"}[1m] @ 60)"#,
                &RangeQuery::new(60_000, 120_000, 30_000),
            )
            .await
            .unwrap();
        let rows = series::decode(&out).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].timestamps(), &[60_000, 90_000, 120_000]);
        assert_eq!(rows[0].values(), &[25.0, 25.0, 25.0]);

        // 3. `offset` shifts the sliding window back by 1m.
        let out = engine
            .range_query_async(
                &source,
                r#"quantile_over_time(0.5, latency{pod="a"}[1m] offset 1m)"#,
                &RangeQuery::new(120_000, 120_000, 30_000),
            )
            .await
            .unwrap();
        let rows = series::decode(&out).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].values(), &[25.0]);

        // 4. Binary operator over two quantile_over_time calls (inter-quantile spread).
        let out = engine
            .range_query_async(
                &source,
                r#"quantile_over_time(1, latency{pod="a"}[2m]) - quantile_over_time(0, latency{pod="a"}[2m])"#,
                &RangeQuery::new(120_000, 120_000, 30_000),
            )
            .await
            .unwrap();
        let rows = series::decode(&out).unwrap();
        assert_eq!(rows.len(), 1);
        // Window (0, 120s]: [20, 30, 40, 50] => max 50 - min 20 = 30
        assert_eq!(rows[0].values(), &[30.0]);
    }
}
