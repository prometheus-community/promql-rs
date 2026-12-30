//! The grid each subquery is planned on, read from what its selectors ask
//! the store for. Only unit tests plan a subquery; `tests/subquery.rs` checks
//! that the engine itself refuses one first. A query that plans still ends in
//! that refusal here.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::{
    Engine, EngineError, EngineOptions, Grouping, MemorySeriesSource, RangeQuery, SelectHints,
    SeriesSource,
};
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::physical_plan::ExecutionPlan;
use promql_parser::ast::LabelMatcher;

/// The start, the end and the step, in ms. The end need not be a step. As a
/// query's range, a step of 0 is an instant query.
type Grid = (i64, i64, i64);

/// A query, its range, and the grid each selector in it is evaluated on.
type Case = (&'static str, Grid, &'static [(&'static str, Grid)]);

fn instant(at_ms: i64) -> Grid {
    (at_ms, at_ms, 0)
}

/// A store that keeps what each metric's selector asked it for.
#[derive(Debug, Default)]
struct Recorder {
    inner: MemorySeriesSource,
    seen: Mutex<Vec<(String, SelectHints)>>,
}

#[async_trait]
impl SeriesSource for Recorder {
    async fn select(
        &self,
        state: &dyn Session,
        matchers: &[LabelMatcher],
        hints: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        let name = matchers
            .iter()
            .find(|m| m.name == "__name__")
            .expect("every selector here has a metric name");
        self.seen
            .lock()
            .unwrap()
            .push((name.value.clone(), hints.clone()));
        self.inner.select(state, matchers, hints).await
    }
}

/// Plans `query` and hands back the refusal with what the store was asked
/// for on the way to it.
async fn plan(
    options: EngineOptions,
    query: &str,
    (start_ms, end_ms, step_ms): Grid,
) -> (EngineError, Vec<(String, SelectHints)>) {
    let engine = Engine::with_options(options);
    let source = Recorder::default();
    let planned = match step_ms {
        0 => engine.plan_instant_async(&source, query, start_ms).await,
        _ => {
            let range = RangeQuery::new(start_ms, end_ms, step_ms);
            engine.plan_async(&source, query, &range).await
        }
    };
    let err = planned.expect_err("a subquery is not evaluated yet");
    (err, source.seen.into_inner().unwrap())
}

fn is_the_refusal(err: &EngineError) -> bool {
    matches!(err, EngineError::Unsupported(what) if what == "a subquery")
}

/// The times a selector is evaluated at, less its offset.
fn evaluated(hints: &SelectHints) -> Grid {
    (
        hints.start_ms + hints.window_ms,
        hints.end_ms,
        hints.step_ms.expect("every selector has a step"),
    )
}

/// The expected grids were printed by Go Prometheus from `runSubquery`, not
/// worked out by hand.
#[tokio::test]
async fn every_grid_is_the_one_go_prometheus_evaluates() {
    // The steps are 1000s, 1150s and 1300s: the end is not one of them.
    const RANGE: Grid = (1_000_000, 1_400_000, 150_000);
    let cases: [Case; 11] = [
        // The window leaves out its own start, 5m.
        (
            "max_over_time(a[5m:1m])",
            instant(600_000),
            &[("a", (360_000, 600_000, 60_000))],
        ),
        // Steps are multiples of 1m, not counted from the window's start at
        // 5m30s. The end stays where the window ends.
        (
            "max_over_time(a[5m:1m])",
            instant(630_000),
            &[("a", (360_000, 630_000, 60_000))],
        ),
        // No multiple of 1m is between 1m and 1m30s.
        ("max_over_time(a[30s:1m])", instant(90_000), &[]),
        // Division rounds toward zero, so up for a negative time.
        (
            "max_over_time(a[2m:1m])",
            instant(-90_000),
            &[("a", (-180_000, -90_000, 60_000))],
        ),
        // Ends at the last outer step less the offset, 1300s - 13s.
        (
            "max_over_time(a[7m:45s] offset 13s)",
            RANGE,
            &[("a", (585_000, 1_287_000, 45_000))],
        ),
        // The offset moves `@` too.
        (
            "max_over_time(a[7m:45s] @ 333 offset 20s)",
            RANGE,
            &[("a", (-90_000, 313_000, 45_000))],
        ),
        // `end()` is the end of the query, not its last step.
        (
            "max_over_time(a[7m:45s] @ end() offset -20s)",
            RANGE,
            &[("a", (1_035_000, 1_420_000, 45_000))],
        ),
        // The inner subquery follows the steps of the outer one, the last of
        // them at 1210s.
        (
            "max_over_time((a + max_over_time(b[5m:40s]))[17m:110s])",
            RANGE,
            &[
                ("a", (0, 1_300_000, 110_000)),
                ("b", (-280_000, 1_210_000, 40_000)),
            ],
        ),
        // `start()` and `end()` are the query's at any depth: on a subquery,
        // on a selector and on a range selector.
        (
            "max_over_time((a + max_over_time(b[5m:40s] @ end()))[17m:110s] offset 90s)",
            RANGE,
            &[
                ("a", (0, 1_210_000, 110_000)),
                ("b", (1_120_000, 1_400_000, 40_000)),
            ],
        ),
        (
            "max_over_time((a offset 1m + b @ 500 + c @ start() + d @ end())[17m:110s] offset 90s)",
            RANGE,
            &[
                ("a", (-60_000, 1_150_000, 110_000)),
                ("b", (500_000, 500_000, 110_000)),
                ("c", (1_000_000, 1_000_000, 110_000)),
                ("d", (1_400_000, 1_400_000, 110_000)),
            ],
        ),
        (
            "max_over_time(rate(a[5m] @ start())[17m:110s])",
            RANGE,
            &[("a", (1_000_000, 1_000_000, 110_000))],
        ),
    ];
    for (query, range, want) in cases {
        let (err, seen) = plan(EngineOptions::new(), query, range).await;
        assert!(is_the_refusal(&err), "{query}: {err}");
        let got: Vec<_> = seen
            .iter()
            .map(|(name, hints)| (name.as_str(), evaluated(hints)))
            .collect();
        assert_eq!(got, want, "{query} at {range:?}");
    }
}

/// The function is the nearest one above the selector, and a subquery in
/// between does not hide it.
///
/// Go Prometheus asks for 1..600000 here. It adds up the ranges without
/// aligning them to the grid, so it reads samples that no step uses.
#[tokio::test]
async fn the_store_is_told_the_function_and_only_the_range_the_steps_read() {
    let at = instant(600_000);
    let (_, seen) = plan(EngineOptions::new(), "max_over_time(a[5m:1m])", at).await;
    let hints = &seen[0].1;
    assert_eq!(hints.func.as_deref(), Some("max_over_time"));
    assert_eq!((hints.start_ms, hints.end_ms), (60_000, 600_000));

    let query = "max_over_time(rate(a[5m])[5m:1m])";
    let (_, seen) = plan(EngineOptions::new(), query, at).await;
    assert_eq!(seen[0].1.func.as_deref(), Some("rate"));
}

/// At `offset -4m` the outer grid starts at the query's start, and Go
/// Prometheus then moves `b` by that offset, to end at -140s: see
/// `resolve_at`. At `offset -3m` it ends at 100s, as it does here for both.
#[tokio::test]
async fn an_at_inside_a_subquery_does_not_move_with_the_offset_outside() {
    for offset in ["-3m", "-4m"] {
        let query =
            format!("max_over_time((a + max_over_time(b[5m:1m] @ 100))[5m:1m] offset {offset})");
        let (_, seen) = plan(EngineOptions::new(), &query, instant(600_000)).await;
        assert_eq!(
            evaluated(&seen[1].1),
            (-180_000, 100_000, 60_000),
            "{query}"
        );
    }
}

/// The grids are what Go Prometheus evaluates with `NoStepSubqueryIntervalFn`
/// at the same interval.
#[tokio::test]
async fn the_default_step_is_the_option_and_a_written_step_wins() {
    let at = instant(615_000);
    let options = || EngineOptions::new().with_no_step_subquery_interval(Duration::from_secs(25));
    let (_, seen) = plan(options(), "max_over_time(a[5m:])", at).await;
    assert_eq!(evaluated(&seen[0].1), (325_000, 615_000, 25_000));
    let (_, seen) = plan(options(), "max_over_time(a[5m:1m])", at).await;
    assert_eq!(evaluated(&seen[0].1), (360_000, 615_000, 60_000));
    // Unset, it is 1m.
    let (_, seen) = plan(EngineOptions::new(), "max_over_time(a[5m:])", at).await;
    assert_eq!(evaluated(&seen[0].1), (360_000, 615_000, 60_000));
}

/// Each entry point hands the option to the planner by itself.
#[tokio::test]
async fn every_entry_point_plans_with_the_option() {
    let options = EngineOptions::new().with_no_step_subquery_interval(Duration::from_secs(25));
    let engine = Engine::with_options(options);
    let source = Recorder::default();
    let query = "max_over_time(a[5m:])";
    let range = RangeQuery::new(600_000, 600_000, 1);
    let at = 600_000;
    let errors = [
        engine.plan_async(&source, query, &range).await.err(),
        engine.plan_instant_async(&source, query, at).await.err(),
        engine.prepare_async(&source, query, &range).await.err(),
        engine.range_query_async(&source, query, &range).await.err(),
        engine.instant_query_async(&source, query, at).await.err(),
    ];
    assert!(errors.iter().flatten().all(is_the_refusal), "{errors:?}");
    let seen = source.seen.into_inner().unwrap();
    let steps: Vec<_> = seen.iter().map(|(_, hints)| hints.step_ms).collect();
    assert_eq!(steps, [Some(25_000); 5]);
}

/// `runSubquery` gives its child evaluator the lookback of the query.
#[tokio::test]
async fn a_selector_inside_a_subquery_keeps_the_lookback_of_the_query() {
    let source = Recorder::default();
    let mut range = RangeQuery::new(600_000, 1_200_000, 60_000);
    range.lookback_ms = 120_000;
    let engine = Engine::new();
    let planned = engine.plan_async(&source, "max_over_time(a[5m:1m])", &range);
    assert!(is_the_refusal(&planned.await.unwrap_err()));
    assert_eq!(source.seen.into_inner().unwrap()[0].1.window_ms, 120_000);
}

/// A `by` reads the labels of the series below the subquery, as it does
/// through any function that keeps each series' labels.
#[tokio::test]
async fn the_by_above_a_subquery_reaches_the_store() {
    let query = "sum by (pod) (max_over_time(a[5m:1m]))";
    let (_, seen) = plan(EngineOptions::new(), query, instant(600_000)).await;
    let by_pod = Grouping::new(vec!["pod".into()], true);
    assert_eq!(seen[0].1.grouping, Some(by_pod));
}

/// Go Prometheus fails the sub-millisecond steps with `integer divide by
/// zero`, and wraps where the bounds are.
#[tokio::test]
async fn a_grid_the_engine_cannot_walk_is_a_query_error() {
    let default = Duration::from_secs(60);
    for (query, interval, says) in [
        ("max_over_time(a[30d:1ms])", default, "the subquery: "),
        // Folded while planning, one sample per step.
        (
            "max_over_time(vector(1)[30d:1ms])",
            default,
            "more than the 1000000",
        ),
        (
            "max_over_time(a[5m:0.0001])",
            default,
            "the subquery step must be positive",
        ),
        (
            "max_over_time(a[5m:])",
            Duration::ZERO,
            "the subquery step must be positive",
        ),
        ("max_over_time(a[5m:])", Duration::MAX, "the subquery step"),
        (
            "max_over_time(a[5m:1m] @ 4e15)",
            default,
            "the @ modifier timestamp",
        ),
        // Each term is inside the bound and the sum is not.
        (
            "max_over_time(a[5m:1m] @ 2305843009213693 offset -290y)",
            default,
            "the start of the subquery",
        ),
        (
            "max_over_time(a[290y:1y] @ 2305843009213693 offset -1y)",
            default,
            "the end of the subquery",
        ),
        (
            "max_over_time(a[290y:1y] @ -2305843009213693)",
            default,
            "the start of the subquery",
        ),
    ] {
        let options = EngineOptions::new().with_no_step_subquery_interval(interval);
        let (err, seen) = plan(options, query, instant(600_000)).await;
        assert!(
            matches!(&err, EngineError::Query(m) if m.contains(says)),
            "{query}: {err}"
        );
        assert!(seen.is_empty(), "{query}: refused after asking the store");
    }
}

/// What is wrong inside a subquery is said, unless its grid has no step:
/// `eval` then returns before it reaches the inner expression.
#[tokio::test]
async fn a_mistake_inside_a_subquery_is_reported() {
    let query = r#"max_over_time(label_replace(a, "", "", "", "")[30s:1m])"#;
    let (err, _) = plan(EngineOptions::new(), query, instant(60_000)).await;
    assert!(
        matches!(&err, EngineError::Query(m) if m.contains("invalid destination label name")),
        "{err}"
    );
    let (err, _) = plan(EngineOptions::new(), query, instant(90_000)).await;
    assert!(is_the_refusal(&err), "{err}");
}
