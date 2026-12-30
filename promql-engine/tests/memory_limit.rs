//! The runtime a caller gives an engine is the one its queries run in.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use datafusion::error::{DataFusionError, Result};
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
};
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use promql_engine::{
    Engine, EngineError, EngineOptions, ExecutionOptions, MemorySeriesSource, RangeQuery, Series,
};

fn source() -> MemorySeriesSource {
    let series = (0..2000).map(|i| {
        let pod = i.to_string();
        let ts: Vec<i64> = (0..60).map(|t| t * 15_000).collect();
        let vs = vec![1.0; ts.len()];
        Series::new(&[("__name__", "x"), ("pod", &pod)], ts, vs).unwrap()
    });
    MemorySeriesSource::try_new(series.collect()).unwrap()
}

/// A limited pool that remembers the most it held.
#[derive(Debug)]
struct PeakPool {
    pool: GreedyMemoryPool,
    peak: AtomicUsize,
}

impl fmt::Display for PeakPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

impl MemoryPool for PeakPool {
    fn name(&self) -> &str {
        "peak"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.pool.grow(reservation, additional);
        self.peak.fetch_max(self.reserved(), Ordering::Relaxed);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.pool.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.pool.try_grow(reservation, additional)?;
        self.peak.fetch_max(self.reserved(), Ordering::Relaxed);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.pool.reserved()
    }
}

fn runtime_with_pool(pool: Arc<dyn MemoryPool>) -> Arc<RuntimeEnv> {
    let no_files = DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled);
    RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .with_disk_manager_builder(no_files)
        .build_arc()
        .unwrap()
}

fn runtime(limit: usize) -> Arc<RuntimeEnv> {
    runtime_with_pool(Arc::new(GreedyMemoryPool::new(limit)))
}

fn engine(runtime: &Arc<RuntimeEnv>) -> Engine {
    let execution = ExecutionOptions::new().with_runtime_env(Arc::clone(runtime));
    Engine::blocking_with_options(EngineOptions::new().with_execution_options(execution)).unwrap()
}

fn assert_resources_exhausted(error: EngineError) {
    let EngineError::DataFusion(error) = error else {
        panic!("{error}");
    };
    assert!(
        matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)),
        "{error}"
    );
}

const QUERY: &str = "sum by (pod) (rate(x[1m]))";

fn range() -> RangeQuery {
    RangeQuery::new(0, 900_000, 15_000)
}

#[test]
fn a_query_over_the_memory_limit_fails_and_gives_its_memory_back() {
    let source = source();
    // Measure the query's own peak first so the limit tracks actual
    // reservations rather than pinning a hard-coded byte count.
    let measure = Arc::new(PeakPool {
        pool: GreedyMemoryPool::new(usize::MAX),
        peak: AtomicUsize::new(0),
    });
    let unbounded = engine(&runtime_with_pool(Arc::clone(&measure) as _));
    unbounded.range_query(&source, QUERY, &range()).unwrap();
    let full_peak = measure.peak.load(Ordering::Relaxed);
    assert!(full_peak > 0, "expected the query to reserve memory");
    assert_eq!(measure.reserved(), 0);

    // Half of the peak would refuse the input batch, and leave next to
    // nothing to give back.
    let limit = full_peak / 4 * 3;
    let pool = Arc::new(PeakPool {
        pool: GreedyMemoryPool::new(limit),
        peak: AtomicUsize::new(0),
    });
    let engine = engine(&runtime_with_pool(Arc::clone(&pool) as _));
    for _ in 0..2 {
        let error = engine.range_query(&source, QUERY, &range()).unwrap_err();
        assert_resources_exhausted(error);
        let peak = pool.peak.swap(0, Ordering::Relaxed);
        assert!(
            peak > limit / 2,
            "held only {peak} before failure (limit {limit}, full peak {full_peak})"
        );
        assert_eq!(pool.reserved(), 0);
    }
    // A query that fits still runs.
    let answer = engine.range_query(&source, r#"rate(x{pod="1"}[1m])"#, &range());
    assert_eq!(
        answer.unwrap().iter().map(|b| b.num_rows()).sum::<usize>(),
        1
    );
}

#[test]
fn engines_with_one_runtime_share_its_limit() {
    let source = source();
    let shared = runtime(64 << 20);
    let (one, two) = (engine(&shared), engine(&shared));
    one.range_query(&source, QUERY, &range()).unwrap();
    two.range_query(&source, QUERY, &range()).unwrap();
    // What somebody else holds is not left for either of them.
    let held = MemoryConsumer::new("held").register(&shared.memory_pool);
    held.try_grow((64 << 20) - (64 << 10)).unwrap();
    for engine in [&one, &two] {
        let error = engine.range_query(&source, QUERY, &range()).unwrap_err();
        assert_resources_exhausted(error);
    }
}

#[tokio::test]
async fn every_kind_of_query_has_the_limit() {
    let source = source();
    let small = ExecutionOptions::new().with_runtime_env(runtime(64 << 10));
    let engine = Engine::with_options(EngineOptions::new().with_execution_options(small));
    let range = range();
    let answer = engine.range_query_async(&source, QUERY, &range).await;
    assert_resources_exhausted(answer.unwrap_err());
    let answer = engine.instant_query_async(&source, QUERY, 900_000).await;
    assert_resources_exhausted(answer.unwrap_err());
    let prepared = engine.prepare_async(&source, QUERY, &range).await.unwrap();
    assert_resources_exhausted(engine.execute_async(&prepared).await.unwrap_err());
}

/// Counts the selections made in a session with `runtime`, and the others.
#[derive(Debug)]
struct SeesRuntime {
    inner: MemorySeriesSource,
    runtime: Arc<RuntimeEnv>,
    same: AtomicUsize,
    other: AtomicUsize,
}

#[async_trait::async_trait]
impl promql_engine::SeriesSource for SeesRuntime {
    async fn select(
        &self,
        state: &dyn datafusion::catalog::Session,
        matchers: &[promql_parser::ast::LabelMatcher],
        hints: promql_engine::SelectHints,
    ) -> Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
        let seen = match Arc::ptr_eq(state.runtime_env(), &self.runtime) {
            true => &self.same,
            false => &self.other,
        };
        seen.fetch_add(1, Ordering::Relaxed);
        self.inner.select(state, matchers, hints).await
    }
}

/// A source can look its object store up in the runtime.
#[tokio::test]
async fn a_source_selects_in_the_runtime_of_the_caller() {
    let runtime = runtime(64 << 20);
    let engine = {
        let execution = ExecutionOptions::new().with_runtime_env(Arc::clone(&runtime));
        Engine::with_options(EngineOptions::new().with_execution_options(execution))
    };
    let source = SeesRuntime {
        inner: source(),
        runtime,
        same: AtomicUsize::new(0),
        other: AtomicUsize::new(0),
    };
    let range = range();
    let answer = engine.range_query_async(&source, QUERY, &range).await;
    answer.unwrap();
    let answer = engine.instant_query_async(&source, QUERY, 900_000).await;
    answer.unwrap();
    engine.prepare_async(&source, QUERY, &range).await.unwrap();
    let seen = [&source.same, &source.other].map(|n| n.load(Ordering::Relaxed));
    assert_eq!(seen, [3, 0]);
}
