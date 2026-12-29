//! What a function over a subquery answers, and what is still refused.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::physical_plan::ExecutionPlan;
use promql_engine::series::{coalesce, decode, Series};
use promql_engine::{
    Engine, EngineError, EngineOptions, InstantResult, MemorySeriesSource, RangeQuery, SelectHints,
    SeriesSource,
};
use promql_parser::ast::LabelMatcher;

/// One sample every 30s from 0. `a{pod="y"}` stops at a stale marker and
/// starts again lower, and `c` fills the gap.
const SERIES: [&str; 5] = [
    r#"a{pod="x"} 0+10x40"#,
    r#"a{pod="y"} 0+5x10 stale _x5 3+7x20"#,
    r#"b{pod="x"} 4 1 NaN 8 _x9 2+1x20"#,
    r#"b{pod="y"} _x20 1+0x20"#,
    r#"c{pod="y"} _x11 1+1x5 stale"#,
];

/// The start, the end and the step of a query, in ms. A step of 0 is an
/// instant query.
type Grid = (i64, i64, i64);

/// A series of an answer: its labels, and its samples as `(ms, value)`.
type Row = (
    &'static [(&'static str, &'static str)],
    &'static [(i64, f64)],
);

fn instant(at_ms: i64) -> Grid {
    (at_ms, at_ms, 0)
}

/// The shapes a store may hand the series over in. No answer depends on it.
fn stores() -> Vec<MemorySeriesSource> {
    let series: Vec<_> = SERIES
        .iter()
        .map(|line| promql_parser::parse_series_desc(line).expect("series line parses"))
        .collect();
    let whole = || MemorySeriesSource::from_descriptions(&series, 30.0);
    let cut = |block_ms, chunk_ms, partitions| {
        whole()
            .blocks(NonZeroU64::new(block_ms).unwrap())
            .chunked(chunk_ms)
            .partitions(NonZeroUsize::new(partitions).unwrap())
            .rows_per_batch(NonZeroUsize::new(2).unwrap())
    };
    vec![whole(), cut(300_000, 120_000, 1), cut(70_000, 60_000, 3)]
}

/// The series `query` answers with, sorted by their labels.
async fn answer(
    source: &dyn SeriesSource,
    query: &str,
    (start_ms, end_ms, step_ms): Grid,
    delayed_name_removal: bool,
) -> Result<Vec<Series>, EngineError> {
    let engine =
        Engine::with_options(EngineOptions::new().with_delayed_name_removal(delayed_name_removal));
    let batches = match step_ms {
        0 => match engine.instant_query_async(source, query, start_ms).await? {
            InstantResult::Vector(batches) => batches,
            other => panic!("{query}: {other:?}"),
        },
        _ => {
            let range = RangeQuery::new(start_ms, end_ms, step_ms);
            engine.range_query_async(source, query, &range).await?
        }
    };
    // A result cut into blocks has a row per block.
    Ok(coalesce(decode(&batches).unwrap()).unwrap())
}

fn assert_is(series: &[Series], want: &[Row], query: &str) {
    let got: Vec<(Vec<_>, Vec<_>)> = series
        .iter()
        .map(|series| {
            let times = series.timestamps().iter().copied();
            let samples = times.zip(series.values().iter().copied());
            (series.labels().collect(), samples.collect())
        })
        .collect();
    let want: Vec<_> = want
        .iter()
        .map(|(labels, samples)| (labels.to_vec(), samples.to_vec()))
        .collect();
    assert_eq!(got, want, "{query}");
}

/// The expected answers were printed by Go Prometheus, not worked out by hand.
#[tokio::test]
async fn every_answer_is_the_one_go_prometheus_gives() {
    const RANGE: Grid = (330_000, 1_050_000, 360_000);
    let cases: [(&str, Grid, &[Row]); 5] = [
        // The offset moves the window and not the times of the answer. The
        // windows of two outer steps do not touch, so no step of one may be
        // counted in the other.
        (
            "sum_over_time(a[4m:90s] offset 1m)",
            RANGE,
            &[
                (
                    &[("pod", "x")],
                    &[(330_000, 180.), (690_000, 540.), (1_050_000, 900.)],
                ),
                (
                    &[("pod", "y")],
                    &[(330_000, 90.), (690_000, 41.), (1_050_000, 282.)],
                ),
            ],
        ),
        // The name `rate` drops stays dropped above a function that keeps
        // names.
        (
            "last_over_time(rate(a[1m])[4m:90s])",
            RANGE,
            &[
                (
                    &[("pod", "x")],
                    &[
                        (330_000, 0.3333333333333333),
                        (690_000, 0.3333333333333333),
                        (1_050_000, 0.3333333333333333),
                    ],
                ),
                (
                    &[("pod", "y")],
                    &[
                        (330_000, 0.16666666666666666),
                        (690_000, 0.23333333333333334),
                        (1_050_000, 0.23333333333333334),
                    ],
                ),
            ],
        ),
        // `or` gives each pod a series that drops its name and one that keeps
        // it. The two are one series to the function, their times interleave,
        // and the first sample, from `b`, decides that the name stays.
        (
            "last_over_time((rate(b[1m]) or b)[9m:1m])",
            RANGE,
            &[
                (
                    &[("__name__", "b"), ("pod", "x")],
                    &[
                        (330_000, 8.),
                        (690_000, 0.03333333333333333),
                        (1_050_000, 22.),
                    ],
                ),
                (
                    &[("__name__", "b"), ("pod", "y")],
                    &[(690_000, 0.), (1_050_000, 0.)],
                ),
            ],
        ),
        // The same with the rate first in time, so the name goes. The rows
        // of a series do not arrive in time order.
        (
            "last_over_time((rate(b[1m] offset -5m) or b)[3m:1m])",
            RANGE,
            &[
                (
                    &[("pod", "x")],
                    &[
                        (330_000, 0.03333333333333333),
                        (690_000, 0.03333333333333333),
                        (1_050_000, 22.),
                    ],
                ),
                (&[("pod", "y")], &[(690_000, 0.), (1_050_000, 1.)]),
            ],
        ),
        // Inner series that differ only in the name stay apart, though
        // `count` does not read it. The inner subquery is on the grid of the
        // one around it, and the function above is back on the outer grid.
        (
            r#"count(max_over_time(max_over_time({__name__=~"a|b"}[2m:30s] offset 30s)[3m:1m] @ end()))"#,
            RANGE,
            &[(&[], &[(330_000, 4.), (690_000, 4.), (1_050_000, 4.)])],
        ),
    ];
    for (query, range, want) in cases {
        for source in stores() {
            let series = answer(&source, query, range, true).await;
            assert_is(&series.unwrap(), want, query);
        }
    }
}

/// `-a` and `-b` have no name left to tell their series apart.
#[tokio::test]
async fn one_label_set_twice_inside_a_subquery_is_an_error() {
    let query = r#"count_over_time((-{__name__=~"a|b"})[2m:1m])"#;
    for source in stores() {
        let error = answer(&source, query, instant(690_000), false).await;
        assert!(
            matches!(&error, Err(EngineError::Query(message))
                if message == "vector cannot contain metrics with the same labelset"),
            "{error:?}"
        );
    }
}

#[derive(Debug)]
struct Untouched;

#[async_trait]
impl SeriesSource for Untouched {
    async fn select(
        &self,
        _state: &dyn Session,
        matchers: &[LabelMatcher],
        _hints: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        panic!("the store was asked for {matchers:?}");
    }
}

/// At 1m30s no multiple of 1m is in the last 30s. The inner expression is
/// not evaluated, and what reads the function still answers.
#[tokio::test]
async fn a_subquery_without_a_step_is_an_empty_vector() {
    let cases: [(&str, &[Row]); 5] = [
        ("max_over_time(a[30s:1m])", &[]),
        ("max_over_time(max_over_time(a[30s:1m])[10s:90s])", &[]),
        ("sum(max_over_time(a[30s:1m]))", &[]),
        (
            "absent(max_over_time(a[30s:1m]))",
            &[(&[], &[(90_000, 1.)])],
        ),
        (
            "max_over_time(a[30s:1m]) or vector(7)",
            &[(&[], &[(90_000, 7.)])],
        ),
    ];
    for (query, want) in cases {
        for delayed in [false, true] {
            let series = answer(&Untouched, query, instant(90_000), delayed).await;
            assert_is(&series.unwrap(), want, query);
        }
    }
}

#[tokio::test]
async fn what_is_still_unsupported_is_named_before_the_store_is_asked() {
    let engine = Engine::new();
    for (query, what) in [
        ("a[5m:1m]", "a subquery as the whole query"),
        (
            "absent_over_time(a[5m:1m])",
            "the absent_over_time function over a subquery",
        ),
        (
            "quantile_over_time(time(), a[5m:1m])",
            "the quantile_over_time function with a scalar argument that changes between steps",
        ),
    ] {
        // Only an instant query may be a range vector as a whole.
        let answer = if query.starts_with("a[") {
            let answer = engine.instant_query_async(&Untouched, query, 600_000);
            answer.await.err()
        } else {
            let range = RangeQuery::new(600_000, 1_200_000, 60_000);
            let answer = engine.range_query_async(&Untouched, query, &range);
            answer.await.err()
        };
        assert!(
            matches!(&answer, Some(EngineError::Unsupported(named)) if named == what),
            "{query}: {answer:?}"
        );
    }
}
