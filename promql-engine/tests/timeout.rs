//! `EngineOptions::timeout`: one deadline per call, and nothing left running
//! that yields. Work that holds its thread can outlive the call.
//!
//! Most tests run on Tokio's paused clock, which moves only when every task
//! waits, so the deadline falls in the same place however slow the machine is.
//! The others need a sleep to last at least as long as it says. Where the work
//! before the sleep must beat the deadline, it gets 500ms.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::DataFusionError;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{
    collect_partitioned, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
};
use futures::StreamExt;
use promql_engine::{
    series, Engine, EngineError, EngineOptions, InstantResult, MemorySeriesSource, QueryPhase,
    RangeQuery, SelectHints, Series, SeriesSource,
};
use promql_parser::ast::LabelMatcher;
use tokio::sync::mpsc;

const RANGE: RangeQuery = RangeQuery {
    start_ms: 0,
    end_ms: 0,
    step_ms: 1,
    lookback_ms: 300_000,
};
const PARTITIONS: usize = 2;

const fn secs(secs: u64) -> Duration {
    Duration::from_secs(secs)
}

#[derive(Debug, Clone, Copy)]
enum Delay {
    /// Yields to the runtime, as a remote store does.
    Wait(Duration),
    /// Holds the thread, as a long computation does.
    Block(Duration),
}

impl Delay {
    async fn pass(self) {
        match self {
            Delay::Wait(d) => tokio::time::sleep(d).await,
            Delay::Block(d) => std::thread::sleep(d),
        }
    }
}

/// Two series in two partitions, behind a delay in `select` and another in
/// each partition's stream.
#[derive(Debug)]
struct Slow {
    data: MemorySeriesSource,
    select: Delay,
    read: Delay,
    selections: AtomicUsize,
    started: Arc<AtomicUsize>,
    dropped: mpsc::UnboundedSender<()>,
}

/// Returns the source and a channel that gets a message for each of its
/// streams that is dropped.
fn slow(select: Delay, read: Delay) -> (Slow, mpsc::UnboundedReceiver<()>) {
    let series = [("a", 1.0), ("b", 2.0)].map(|(pod, value)| {
        Series::new(&[("__name__", "x"), ("pod", pod)], vec![0], vec![value]).unwrap()
    });
    let data = MemorySeriesSource::try_new(series.into())
        .unwrap()
        .partitions(NonZeroUsize::new(PARTITIONS).unwrap());
    let (dropped, drops) = mpsc::unbounded_channel();
    let source = Slow {
        data,
        select,
        read,
        selections: AtomicUsize::new(0),
        started: Arc::default(),
        dropped,
    };
    (source, drops)
}

#[async_trait]
impl SeriesSource for Slow {
    async fn select(
        &self,
        state: &dyn Session,
        matchers: &[LabelMatcher],
        hints: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        self.selections.fetch_add(1, Ordering::SeqCst);
        self.select.pass().await;
        let data = self.data.select(state, matchers, hints).await?;
        let schema = data.schema();
        let partitions = collect_partitioned(data, state.task_ctx()).await?;
        assert_eq!(partitions.len(), PARTITIONS);
        let streams = partitions
            .into_iter()
            .map(|batches| {
                Arc::new(SlowPartition {
                    schema: schema.clone(),
                    batches,
                    read: self.read,
                    started: self.started.clone(),
                    dropped: self.dropped.clone(),
                }) as Arc<dyn PartitionStream>
            })
            .collect();
        let plan = StreamingTableExec::try_new(schema, streams, None, [], false, None)?;
        Ok(Arc::new(plan))
    }
}

#[derive(Debug)]
struct SlowPartition {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    read: Delay,
    started: Arc<AtomicUsize>,
    dropped: mpsc::UnboundedSender<()>,
}

struct OnDrop(mpsc::UnboundedSender<()>);

impl Drop for OnDrop {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

impl PartitionStream for SlowPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        let (read, started) = (self.read, self.started.clone());
        let guard = OnDrop(self.dropped.clone());
        let batches = self.batches.clone();
        let stream = futures::stream::once(async move {
            started.fetch_add(1, Ordering::SeqCst);
            read.pass().await;
            futures::stream::iter(batches).map(Ok)
        })
        .flatten()
        .inspect(move |_| {
            let _held_by_the_stream = &guard;
        });
        Box::pin(RecordBatchStreamAdapter::new(self.schema.clone(), stream))
    }
}

fn engine(timeout: Duration) -> Engine {
    Engine::with_options(EngineOptions::new().with_timeout(timeout))
}

fn phase<T: std::fmt::Debug>(result: Result<T, EngineError>) -> QueryPhase {
    match result {
        Err(EngineError::Timeout(phase)) => phase,
        other => panic!("expected a timeout, got {other:?}"),
    }
}

fn values(batches: &[RecordBatch]) -> Vec<f64> {
    let rows = series::decode(batches).unwrap();
    rows.iter().flat_map(|row| row.values().to_vec()).collect()
}

/// Every stream the query started is dropped, none by finishing. On the paused
/// clock the wait ends at once if a stream is still held.
async fn assert_stopped(source: &Slow, drops: &mut mpsc::UnboundedReceiver<()>) {
    assert_eq!(source.started.load(Ordering::SeqCst), PARTITIONS);
    for _ in 0..PARTITIONS {
        tokio::time::timeout(secs(10), drops.recv())
            .await
            .expect("a stream outlived its query");
    }
}

#[tokio::test(start_paused = true)]
async fn a_query_past_its_deadline_fails_and_its_tasks_stop() {
    let (source, mut drops) = slow(Delay::Wait(secs(1)), Delay::Wait(secs(1_000_000)));
    let start = tokio::time::Instant::now();
    let result = engine(secs(10))
        .range_query_async(&source, "x", &RANGE)
        .await;
    // Tokio's timer rounds up to a millisecond.
    let took = start.elapsed();
    assert!(took >= secs(10) && took < secs(11), "{took:?}");
    assert_eq!(phase(result), QueryPhase::Execute);
    assert_stopped(&source, &mut drops).await;
}

#[tokio::test(start_paused = true)]
async fn the_default_has_no_limit() {
    assert_eq!(EngineOptions::default().timeout, None);
    let year = Delay::Wait(secs(365 * 24 * 3600));
    let (source, _drops) = slow(year, year);
    let batches = Engine::new()
        .range_query_async(&source, "x", &RANGE)
        .await
        .unwrap();
    assert_eq!(values(&batches), [1.0, 2.0]);
}

#[tokio::test(start_paused = true)]
async fn a_query_within_its_deadline_answers() {
    let (source, _drops) = slow(Delay::Wait(secs(4)), Delay::Wait(secs(4)));
    // The longest `Duration` is past what the clock can hold.
    for timeout in [secs(10), Duration::MAX] {
        let engine = engine(timeout);
        let batches = engine
            .range_query_async(&source, "x", &RANGE)
            .await
            .unwrap();
        assert_eq!(values(&batches), [1.0, 2.0], "{timeout:?}");
        let InstantResult::Vector(batches) =
            engine.instant_query_async(&source, "x", 0).await.unwrap()
        else {
            panic!("x answers with an instant vector");
        };
        assert_eq!(values(&batches), [1.0, 2.0], "{timeout:?}");
    }
}

/// Neither phase takes ten seconds and both together do, so a deadline taken
/// again for execution would let these queries through.
#[tokio::test(start_paused = true)]
async fn planning_and_execution_share_the_deadline() {
    let (source, _drops) = slow(Delay::Wait(secs(6)), Delay::Wait(secs(6)));
    let engine = engine(secs(10));
    let expr = engine.parse("x").unwrap();
    let execute = QueryPhase::Execute;
    let range = engine.range_query_async(&source, "x", &RANGE).await;
    assert_eq!(phase(range), execute);
    let range = engine.range_query_expr_async(&source, &expr, &RANGE).await;
    assert_eq!(phase(range), execute);
    let instant = engine.instant_query_async(&source, "x", 0).await;
    assert_eq!(phase(instant), execute);
    let instant = engine.instant_query_expr_async(&source, &expr, 0).await;
    assert_eq!(phase(instant), execute);
}

#[tokio::test(start_paused = true)]
async fn preparing_and_each_execution_have_their_own_deadline() {
    let engine = engine(secs(10));
    let (source, _drops) = slow(Delay::Wait(secs(6)), Delay::Wait(secs(6)));
    let prepared = engine.prepare_async(&source, "x", &RANGE).await.unwrap();
    for _ in 0..2 {
        tokio::time::sleep(secs(60)).await;
        let batches = engine.execute_async(&prepared).await.unwrap();
        assert_eq!(values(&batches), [1.0, 2.0]);
    }

    let (source, mut drops) = slow(Delay::Wait(secs(6)), Delay::Wait(secs(20)));
    let prepared = engine.prepare_async(&source, "x", &RANGE).await.unwrap();
    let result = engine.execute_async(&prepared).await;
    assert_eq!(phase(result), QueryPhase::Execute);
    assert_stopped(&source, &mut drops).await;
    // The timeout leaves the prepared query as good as new.
    let unlimited = Engine::new();
    let batches = unlimited.execute_async(&prepared).await.unwrap();
    assert_eq!(values(&batches), [1.0, 2.0]);
}

/// All methods that plan report `want`.
async fn plan_every_way(engine: &Engine, source: &Slow, want: QueryPhase) {
    let expr = engine.parse("x").unwrap();
    let r = &RANGE;
    assert_eq!(phase(engine.plan_async(source, "x", r).await), want);
    assert_eq!(phase(engine.plan_expr_async(source, &expr, r).await), want);
    let got = engine.plan_instant_async(source, "x", 0).await;
    assert_eq!(phase(got), want);
    let got = engine.plan_instant_expr_async(source, &expr, 0).await;
    assert_eq!(phase(got), want);
    assert_eq!(phase(engine.prepare_async(source, "x", r).await), want);
    let got = engine.prepare_expr_async(source, &expr, r).await;
    assert_eq!(phase(got), want);
    let got = engine.range_query_async(source, "x", r).await;
    assert_eq!(phase(got), want);
    let got = engine.range_query_expr_async(source, &expr, r).await;
    assert_eq!(phase(got), want);
    let got = engine.instant_query_async(source, "x", 0).await;
    assert_eq!(phase(got), want);
    let got = engine.instant_query_expr_async(source, &expr, 0).await;
    assert_eq!(phase(got), want);
}

#[tokio::test(start_paused = true)]
async fn a_store_that_waits_in_select_times_out_in_planning() {
    let (source, _drops) = slow(Delay::Wait(secs(1_000_000)), Delay::Wait(secs(0)));
    plan_every_way(&engine(secs(10)), &source, QueryPhase::Plan).await;
    assert_eq!(source.started.load(Ordering::SeqCst), 0);
}

/// On the paused clock the deadline is exactly now.
#[tokio::test(start_paused = true)]
async fn zero_has_already_passed() {
    let engine = engine(Duration::ZERO);
    let (source, _drops) = slow(Delay::Wait(secs(0)), Delay::Wait(secs(0)));
    plan_every_way(&engine, &source, QueryPhase::Parse).await;
    assert_eq!(source.selections.load(Ordering::SeqCst), 0);

    // A string needs no plan, and is a query all the same.
    let string = engine.instant_query_async(&source, "'s'", 0).await;
    assert_eq!(phase(string), QueryPhase::Parse);
    let string = engine.parse("'s'").unwrap();
    let string = engine.instant_query_expr_async(&source, &string, 0).await;
    assert_eq!(phase(string), QueryPhase::Parse);

    let prepared = Engine::new()
        .prepare_async(&source, "x", &RANGE)
        .await
        .unwrap();
    let result = engine.execute_async(&prepared).await;
    assert_eq!(phase(result), QueryPhase::Execute);
    assert_eq!(source.started.load(Ordering::SeqCst), 0);

    // Go Prometheus parses before its timeout starts.
    let invalid = engine.range_query_async(&source, "x{", &RANGE).await;
    assert!(matches!(invalid, Err(EngineError::Parse(_))), "{invalid:?}");
}

/// Work that never yields is over before the timer is read, and is late all
/// the same.
#[tokio::test]
async fn a_phase_that_never_yields_is_refused_when_it_ends() {
    let (now, late) = (
        Delay::Wait(secs(0)),
        Delay::Block(Duration::from_millis(50)),
    );
    let engine = engine(Duration::from_millis(20));
    let (source, _drops) = slow(late, now);
    let expr = engine.parse("x").unwrap();
    let result = engine.plan_expr_async(&source, &expr, &RANGE).await;
    assert_eq!(phase(result), QueryPhase::Plan);

    let (source, _drops) = slow(now, late);
    let prepared = Engine::new()
        .prepare_async(&source, "x", &RANGE)
        .await
        .unwrap();
    let result = engine.execute_async(&prepared).await;
    assert_eq!(phase(result), QueryPhase::Execute);
}

/// `finalize` finds the duplicate label set, and sorts the whole result. Late,
/// its error is kept because it runs inside the deadline.
#[tokio::test]
async fn the_final_checks_are_inside_the_deadline() {
    let (mut source, _drops) = slow(
        Delay::Wait(secs(0)),
        Delay::Block(Duration::from_millis(50)),
    );
    let series =
        ["x", "y"].map(|name| Series::new(&[("__name__", name)], vec![0], vec![1.0]).unwrap());
    source.data = MemorySeriesSource::try_new(series.into())
        .unwrap()
        .partitions(NonZeroUsize::new(PARTITIONS).unwrap());
    let prepared = Engine::new()
        .prepare_async(&source, r#"-{__name__=~"x|y"}"#, &RANGE)
        .await
        .unwrap();
    let engine = engine(Duration::from_millis(20));
    let result = engine.execute_async(&prepared).await;
    assert!(
        matches!(&result, Err(EngineError::Query(m)) if m.contains("same labelset")),
        "{result:?}"
    );
}

/// Fails in `select`, once the deadline has passed.
#[derive(Debug)]
struct Broken;

#[async_trait]
impl SeriesSource for Broken {
    async fn select(
        &self,
        _: &dyn Session,
        _: &[LabelMatcher],
        _: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        Delay::Block(Duration::from_millis(600)).pass().await;
        Err(DataFusionError::Execution("store broke".into()))
    }
}

#[tokio::test]
async fn an_error_from_late_work_is_kept() {
    let engine = engine(Duration::from_millis(500));
    let result = engine.range_query_async(&Broken, "x", &RANGE).await;
    assert!(
        matches!(&result, Err(EngineError::DataFusion(e)) if e.to_string().contains("store broke")),
        "{result:?}"
    );
}

/// Answers `select` at once and holds the thread when the physical optimizer
/// offers its plan a projection.
#[derive(Debug)]
struct SlowToOptimize(MemorySeriesSource);

#[async_trait]
impl SeriesSource for SlowToOptimize {
    async fn select(
        &self,
        state: &dyn Session,
        matchers: &[LabelMatcher],
        hints: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        let input = self.0.select(state, matchers, hints).await?;
        Ok(Arc::new(SlowToOptimizeExec(input)))
    }
}

#[derive(Debug)]
struct SlowToOptimizeExec(Arc<dyn ExecutionPlan>);

impl DisplayAs for SlowToOptimizeExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SlowToOptimizeExec")
    }
}

impl ExecutionPlan for SlowToOptimizeExec {
    fn name(&self) -> &str {
        "SlowToOptimizeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.0.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        _: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn try_swapping_with_projection(
        &self,
        _: &ProjectionExec,
    ) -> datafusion::error::Result<Option<Arc<dyn ExecutionPlan>>> {
        std::thread::sleep(Duration::from_millis(600));
        Ok(None)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        self.0.execute(partition, context)
    }
}

/// Logical planning ends well within the deadline here. `plan_expr_async`
/// stops there, and shows that the time goes to physical planning.
#[tokio::test]
async fn physical_planning_counts_as_planning() {
    let series = Series::new(&[("__name__", "x")], vec![0], vec![1.0]).unwrap();
    let source = SlowToOptimize(MemorySeriesSource::try_new(vec![series]).unwrap());
    let engine = engine(Duration::from_millis(500));
    let expr = engine.parse("count(x)").unwrap();
    let logical = engine.plan_expr_async(&source, &expr, &RANGE).await;
    assert!(logical.is_ok(), "{logical:?}");
    let prepared = engine.prepare_expr_async(&source, &expr, &RANGE).await;
    assert_eq!(phase(prepared.map(|_| ())), QueryPhase::Plan);
    let instant = engine.instant_query_expr_async(&source, &expr, 0).await;
    assert_eq!(phase(instant), QueryPhase::Plan);
}

#[test]
fn the_blocking_methods_take_the_deadline_too() {
    let blocking = |timeout| {
        Engine::blocking_with_options(EngineOptions::new().with_timeout(timeout)).unwrap()
    };
    // The engine's own runtime has the timer that ends these. Its clock is the
    // real one, so the store answers in the end: a broken timeout fails the
    // test instead of hanging it.
    let engine = blocking(Duration::from_millis(100));
    let (source, _drops) = slow(Delay::Wait(secs(0)), Delay::Wait(secs(10)));
    phase(engine.range_query(&source, "x", &RANGE));
    phase(engine.instant_query(&source, "x", 0));

    let engine = blocking(Duration::ZERO);
    let range = engine.range_query(&source, "x", &RANGE);
    assert_eq!(phase(range), QueryPhase::Parse);
    let instant = engine.instant_query(&source, "x", 0);
    assert_eq!(phase(instant), QueryPhase::Parse);

    let engine = blocking(secs(3600));
    let (source, _drops) = slow(Delay::Block(secs(0)), Delay::Block(secs(0)));
    let batches = engine.range_query(&source, "x", &RANGE).unwrap();
    assert_eq!(values(&batches), [1.0, 2.0]);
}

/// Tokio panics on a timer in a runtime built without one. An engine with no
/// timeout has always worked there.
#[test]
fn no_timeout_needs_no_timer() {
    let (source, _drops) = slow(Delay::Block(secs(0)), Delay::Block(secs(0)));
    let engine = Engine::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let batches = runtime.block_on(engine.range_query_async(&source, "x", &RANGE));
    assert_eq!(values(&batches.unwrap()), [1.0, 2.0]);
}

#[test]
fn the_error_reads_as_in_go_prometheus() {
    let text = |phase| EngineError::Timeout(phase).to_string();
    // The arguments of `contextDone` in promql/engine.go: `env` until the
    // evaluation begins, "expression evaluation" from there on.
    let evaluation = "query timed out in expression evaluation";
    assert_eq!(
        text(QueryPhase::Parse),
        "query timed out in query execution"
    );
    assert_eq!(text(QueryPhase::Plan), evaluation);
    assert_eq!(text(QueryPhase::Execute), evaluation);
}
