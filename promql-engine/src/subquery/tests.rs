//! The grid each subquery is planned on, read from what its selectors ask
//! the store for. Only unit tests plan a subquery; `tests/subquery.rs` checks
//! that the engine itself refuses one first. Every query here ends in that
//! refusal too.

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

/// Printed by the engine of Go Prometheus at ccdfcea8, not worked out by hand.
///
/// The generator ran each query through `NewInstantQuery` or `NewRangeQuery`
/// with `NoStepSubqueryIntervalFn` at 1m, over a storage that recorded its
/// `SelectHints`. One print was added to `runSubquery`, after its call to
/// `setOffsetForAtModifier`, of the child evaluator's grid and of the
/// `Offset` each selector directly on that grid is evaluated with.
///
/// A query's line is `start end step query`, with step 0 for an instant
/// query. A selector's line is `name first..last/step select lo..hi func`:
/// the first and last time it is evaluated at, less its offset, then the
/// `SelectHints` range and function. `empty` is a grid with no step.
const GO_GRIDS: &str = "
600000 600000 0 max_over_time(a[5m:1m])
  a 360000..600000/60000 select 1..600000 max_over_time
630000 630000 0 max_over_time(a[5m:1m])
  a 360000..630000/60000 select 30001..630000 max_over_time
90000 90000 0 max_over_time(a[30s:1m])
  a empty
120000 120000 0 max_over_time(a[1m:1m])
  a 120000..120000/60000 select -239999..120000 max_over_time
-90000 -90000 0 max_over_time(a[2m:1m])
  a -180000..-90000/60000 select -509999..-90000 max_over_time
-60000 -60000 0 max_over_time(a[1m:1m])
  a -60000..-60000/60000 select -419999..-60000 max_over_time
30000 30000 0 max_over_time(a[2m30s:1m])
  a -60000..30000/60000 select -419999..30000 max_over_time
40000 40000 0 max_over_time(a[1m:25s])
  a 0..40000/25000 select -319999..40000 max_over_time
0 400000 90000 max_over_time(a[5m:1m])
  a -240000..360000/60000 select -599999..400000 max_over_time
1000000 1400000 150000 max_over_time(a[7m:45s] offset 13s)
  a 585000..1287000/45000 select 267001..1387000 max_over_time
1000000 1400000 150000 max_over_time(a[7m:45s] offset -13s)
  a 630000..1313000/45000 select 293001..1413000 max_over_time
600000 600000 0 max_over_time(a[5m:])
  a 360000..600000/60000 select 1..600000 max_over_time
1000000 1400000 150000 max_over_time(a[7m:45s] @ 333)
  a -45000..333000/45000 select -386999..333000 max_over_time
1000000 1400000 150000 max_over_time(a[7m:45s] @ 333 offset 20s)
  a -90000..313000/45000 select -406999..313000 max_over_time
1000000 1400000 150000 max_over_time(a[7m:45s] @ start())
  a 585000..1000000/45000 select 280001..1000000 max_over_time
1000000 1400000 150000 max_over_time(a[7m:45s] @ end() offset -20s)
  a 1035000..1420000/45000 select 700001..1420000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time(b[5m:40s]))[17m:110s])
  a 0..1300000/110000 select -319999..1400000 -
  b -280000..1210000/40000 select -619999..1400000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time(b[5m:40s] offset 7s))[17m:110s] offset 90s)
  a 0..1210000/110000 select -409999..1310000 -
  b -280000..1203000/40000 select -716999..1303000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time(b[5m:40s] @ end()))[17m:110s] offset 90s)
  a 0..1210000/110000 select -409999..1310000 -
  b 1120000..1400000/40000 select 800001..1400000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time(b[5m:40s] offset 7s))[17m:110s] @ start())
  a 0..1000000/110000 select -319999..1000000 -
  b -280000..983000/40000 select -626999..993000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time((b + max_over_time(c[90s:7s] offset 3s))[5m:40s] offset -7s))[17m:110s] offset 90s)
  a 0..1210000/110000 select -409999..1310000 -
  b -280000..1217000/40000 select -702999..1317000 -
  c -371000..1197000/7000 select -795999..1314000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time((b + max_over_time(c[90s:7s] offset 3s))[5m:40s] @ 200))[17m:110s] offset 90s)
  a 0..1210000/110000 select -409999..1310000 -
  b -80000..200000/40000 select -399999..200000 -
  c -168000..197000/7000 select -492999..197000 max_over_time
-400000 100000 70000 max_over_time((a + max_over_time(b[5m:40s]))[3m:110s])
  a -550000..90000/110000 select -879999..100000 -
  b -840000..0/40000 select -1179999..100000 max_over_time
1000000 1400000 150000 max_over_time((a offset 1m + b @ 500 + c @ start() + d @ end())[17m:110s] offset 90s)
  a -60000..1150000/110000 select -469999..1250000 -
  b 500000..500000/110000 select 200001..500000 -
  c 1000000..1000000/110000 select 700001..1000000 -
  d 1400000..1400000/110000 select 1100001..1400000 -
1000000 1400000 150000 max_over_time(rate(a[5m])[17m:110s] offset 90s)
  a 0..1210000/110000 select -409999..1310000 rate
1000000 1400000 150000 sum by (pod) (max_over_time(a[17m:110s]))
  a 0..1300000/110000 select -319999..1400000 max_over_time
1000000 1400000 150000 max_over_time((a + max_over_time(b[5m:]))[17m:110s])
  a 0..1300000/110000 select -319999..1400000 -
  b -240000..1210000/60000 select -619999..1400000 max_over_time
1000000 1400000 150000 max_over_time(rate(a[5m] @ start())[17m:110s])
  a 1000000..1000000/110000 select 700001..1000000 rate
1000000 1400000 150000 max_over_time((a + max_over_time(rate(b[5m] @ end())[5m:40s]))[17m:110s] offset 90s)
  a 0..1210000/110000 select -409999..1310000 -
  b 1400000..1400000/40000 select 1100001..1400000 rate
600000 600000 0 max_over_time(rate(a[5m] @ 100)[17m:110s] offset 90s)
  a 100000..100000/110000 select -199999..100000 rate
-1000000 -400000 150000 max_over_time((a + max_over_time(b[5m:40s] offset -7s))[17m:110s] offset 90s)
  a -2090000..-490000/110000 select -2409999..-490000 -
  b -2360000..-543000/40000 select -2702999..-483000 max_over_time
";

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
/// for on the way to it. `step_ms` 0 is an instant query.
async fn plan(
    options: EngineOptions,
    query: &str,
    (start_ms, end_ms, step_ms): (i64, i64, i64),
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

/// The times a selector is evaluated at, as `GO_GRIDS` spells them.
fn evaluated(hints: &SelectHints) -> String {
    format!(
        "{}..{}/{}",
        hints.start_ms + hints.window_ms,
        hints.end_ms,
        hints.step_ms.expect("every selector has a step"),
    )
}

fn numbers<const N: usize>(text: &str, separator: &str) -> [i64; N] {
    text.split(separator)
        .map(|n| n.parse().expect("a number"))
        .collect::<Vec<_>>()
        .try_into()
        .expect("as many numbers as the format has")
}

#[tokio::test]
async fn every_grid_is_the_one_go_evaluates() {
    let lines: Vec<&str> = GO_GRIDS.trim().lines().collect();
    let mut queries = 0;
    for case in lines.chunk_by(|_, next| next.starts_with("  ")) {
        let (query, selectors) = case.split_first().unwrap();
        let at = query.match_indices(' ').nth(2).unwrap().0;
        let [start, end, step] = numbers(&query[..at], " ");
        let (err, seen) = plan(EngineOptions::new(), &query[at + 1..], (start, end, step)).await;
        assert!(is_the_refusal(&err), "{query}: {err}");

        let mut asked = seen.iter();
        for line in selectors {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let [name, grid, "select", select, func] = fields[..] else {
                assert_eq!(fields[1..], ["empty"], "{query}: {line}");
                continue;
            };
            let (asked_name, hints) = asked.next().unwrap_or_else(|| panic!("{query}: {name}"));
            assert_eq!(asked_name, name, "{query}");
            assert_eq!(evaluated(hints), grid, "{query}: {name}");
            assert_eq!(hints.func.as_deref().unwrap_or("-"), func, "{query}");
            // Go adds up the ranges and offsets on the way down without
            // aligning to any grid, so it may ask for more. It must never
            // ask for less. Its range starts 1ms later, past the sample the
            // open window start leaves out.
            let [lo, hi] = numbers(select, "..");
            assert!(
                lo - 1 <= hints.start_ms && hints.end_ms <= hi,
                "{query}: {name} asks for {}..{}, Go for {lo}..{hi}",
                hints.start_ms,
                hints.end_ms
            );
        }
        assert!(asked.next().is_none(), "{query}: a selector Go has not");
        queries += 1;
    }
    assert_eq!(queries, 31, "the table was read to its end");
}

/// Go moves `b` to end at -140s here, by the outer subquery's offset, since
/// the outer grid starts at the query's start: see `resolve_at`. At
/// `offset -3m` it ends at 100s, as it does here for both.
#[tokio::test]
async fn an_at_inside_a_subquery_does_not_move_with_the_offset_outside() {
    for offset in ["-3m", "-4m"] {
        let query =
            format!("max_over_time((a + max_over_time(b[5m:1m] @ 100))[5m:1m] offset {offset})");
        let (_, seen) = plan(EngineOptions::new(), &query, (600_000, 600_000, 0)).await;
        assert_eq!(evaluated(&seen[1].1), "-180000..100000/60000", "{query}");
    }
}

/// The 25s grid is Go's too, from the generator of `GO_GRIDS` with
/// `NoStepSubqueryIntervalFn` at 25s.
#[tokio::test]
async fn the_default_step_is_the_option_and_a_written_step_wins() {
    let at = (615_000, 615_000, 0);
    let options = || EngineOptions::new().with_no_step_subquery_interval(Duration::from_secs(25));
    let (_, seen) = plan(options(), "max_over_time(a[5m:])", at).await;
    assert_eq!(evaluated(&seen[0].1), "325000..615000/25000");
    let (_, seen) = plan(options(), "max_over_time(a[5m:1m])", at).await;
    assert_eq!(evaluated(&seen[0].1), "360000..615000/60000");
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
    let (_, seen) = plan(EngineOptions::new(), query, (600_000, 600_000, 0)).await;
    let by_pod = Grouping::new(vec!["pod".into()], true);
    assert_eq!(seen[0].1.grouping, Some(by_pod));
}

/// Go fails the sub-millisecond steps with `integer divide by zero`, and
/// wraps where the bounds are.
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
        let (err, seen) = plan(options, query, (600_000, 600_000, 0)).await;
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
    let (err, _) = plan(EngineOptions::new(), query, (60_000, 60_000, 0)).await;
    assert!(
        matches!(&err, EngineError::Query(m) if m.contains("invalid destination label name")),
        "{err}"
    );
    let (err, _) = plan(EngineOptions::new(), query, (90_000, 90_000, 0)).await;
    assert!(is_the_refusal(&err), "{err}");
}
