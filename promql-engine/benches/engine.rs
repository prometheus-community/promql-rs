//! End-to-end benchmarks: parse, plan, execute, and collect a query,
//! DataFusion included.
//!
//! `EngineHistogram` runs native histogram queries end to end, and
//! `EngineHistogramFloats` the float path of a mixed selection.
//! `EngineQuery` times the queries of `queries.toml`, one per evaluation path
//! in the engine, over the streaming source of `support/scale.rs` at any series
//! count, range and step, next to a `source=drain` baseline of that source
//! alone. Flags pick what runs; see `USAGE` below, or pass `-h`. The rest
//! cover what one query shape cannot: `EngineInstantQuery` times full
//! `instant_query` dispatch and `InstantResult` finalization across all four
//! result arms. `EnginePlan` isolates parsing and logical planning (including
//! the store's `select`) from execution, while `EngineExplain` formats
//! prebuilt logical and physical plans without planning.
//! `EngineExecutePreplanned` resets physical templates over preconstructed
//! selected batches and drains DataFusion outputs without planning or API
//! result collection. `EngineFocused*` covers adverse scaling shapes (see
//! `benches/README.md`). All raw executions reset plan state before each run.
//!
//! Recommended CLI invocation, through the `bench-engine` task of `mise.toml`:
//! ```sh
//! mise run bench-engine                                   # every query at 10k series
//! mise run bench-engine rate,sum_by_job --series 100k,2M  # two queries, larger
//! ```
//!
//! or in full, which also reaches the other suites:
//! ```sh
//! mise run bench -p promql-engine --bench engine -- -- -query rate -series 10k -range 24h -step 5m -bench . -benchtime 1x -count 6 -cpu 4 -benchmem | tee ${bench}.txt
//! ```
//!
//! An `EngineQuery` iteration takes a second or more at 100k series and
//! minutes at 2M; a run whose first iteration outlasts `-benchtime` stops
//! there, so a duration still bounds the large shapes.

use std::hint::black_box;
use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};

use benchfmt::{BenchConfig, ProcessAlloc, Suite};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::{execute_stream, ExecutionPlan};
use futures::StreamExt;
use promql_engine::{
    explain_physical_plan, explain_plan, Engine, EngineOptions, InstantResult, MemorySeriesSource,
    RangeQuery, Series, SeriesIdEncoding, SeriesSource,
};
#[path = "support/native.rs"]
mod native;
use promql_parser::ParserOptions;

#[path = "support/focused.rs"]
mod focused;
#[path = "support/generated.rs"]
mod generated;
#[path = "support/scale.rs"]
mod scale;

#[global_allocator]
static ALLOC: ProcessAlloc = ProcessAlloc::new();

const SCRAPE_MS: i64 = 15_000;
const STEP_MS: i64 = 30_000;
const HOUR_MS: i64 = 60 * 60_000;
const SAMPLE_BYTES: u64 = 16;

/// Cardinality and length of a synthetic source.
#[derive(Clone, Copy)]
struct Shape {
    series: usize,
    samples: usize,
}

const SHAPES: [Shape; 3] = [
    Shape {
        series: 100,
        samples: 1_000,
    },
    Shape {
        series: 1_000,
        samples: 1_000,
    },
    Shape {
        series: 10_000,
        samples: 300,
    },
];

impl Shape {
    fn id(&self) -> String {
        format!("{}x{}", self.series, self.samples)
    }

    fn end_ms(&self) -> i64 {
        (self.samples as i64 - 1) * SCRAPE_MS
    }

    fn bytes(&self) -> u64 {
        (self.series * self.samples) as u64 * SAMPLE_BYTES
    }
}

/// Counters named `http_requests_total` with `pod`, `route`, and `code`
/// labels, scraped every 15s, resetting every 1000 samples.
fn synthetic_memory(shape: &Shape) -> MemorySeriesSource {
    let all = (0..shape.series)
        .map(|i| {
            let pod = format!("nginx-{i}");
            let route = format!("/{}", i % 8);
            let code = if i % 16 == 0 { "500" } else { "200" };
            let labels = [
                ("__name__", "http_requests_total"),
                ("code", code),
                ("pod", pod.as_str()),
                ("route", route.as_str()),
            ];
            let mut v = 0.0;
            let (ts, vs): (Vec<i64>, Vec<f64>) = (0..shape.samples)
                .map(|j| {
                    if j % 1000 == 0 {
                        v = 0.0;
                    }
                    v += 1.0 + ((i + j) % 7) as f64;
                    (j as i64 * SCRAPE_MS, v)
                })
                .unzip();
            Series::new(&labels, ts, vs).unwrap()
        })
        .collect();
    let source = MemorySeriesSource::try_new(all).unwrap();
    // PROMQL_BENCH_PARTS=n spreads the series over n store partitions.
    match std::env::var("PROMQL_BENCH_PARTS") {
        Ok(n) => source.partitions(n.parse().expect("PROMQL_BENCH_PARTS is a count")),
        Err(_) => source,
    }
}

fn shared_source(index: usize) -> &'static Arc<dyn SeriesSource> {
    static SOURCES: [OnceLock<Arc<dyn SeriesSource>>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    SOURCES[index].get_or_init(|| Arc::new(synthetic_memory(&SHAPES[index])))
}

fn blocking_engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        Engine::blocking_with_options(
            EngineOptions::new()
                .with_parser_options(ParserOptions::all())
                .with_delayed_name_removal(true),
        )
        .unwrap()
    })
}

fn async_engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        Engine::with_options(
            EngineOptions::new()
                .with_parser_options(ParserOptions::all())
                .with_delayed_name_removal(true),
        )
    })
}

fn current_thread_rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    })
}

fn task_ctx() -> &'static Arc<TaskContext> {
    static CTX: OnceLock<Arc<TaskContext>> = OnceLock::new();
    CTX.get_or_init(|| Arc::new(TaskContext::default()))
}

/// The queries, from a bare selector to the SLO recording-rule shape.
///
/// The two `sort` shapes only do work in the `instant` half of the
/// matrix below: a range result is never reordered, so their `range_1h`
/// numbers are the plain selector's plus the planner's.
///
/// The `anchored` and `smoothed` cases add the modifier to a plain case on
/// the same data: `rate_5m_anchored` to `rate_5m`, `selector_smoothed` to
/// `selector`, and `increase_5m_smoothed` to `rate_5m`, which folds the
/// same windows. Under the default 5m lookback the anchored range reads
/// 10m, the smoothed range 15m and the smoothed selector 10m. They come
/// last because other suites index this list.
const QUERIES: [(&str, &str); 10] = [
    ("selector", "http_requests_total"),
    ("sum", "sum(http_requests_total)"),
    ("sum_by_route", "sum by (route) (http_requests_total)"),
    ("rate_5m", "rate(http_requests_total[5m])"),
    (
        "sum_by_route_increase_5m",
        "sum by (route) (increase(http_requests_total[5m]))",
    ),
    ("sort", "sort(http_requests_total)"),
    (
        "sort_by_label_pod",
        r#"sort_by_label(http_requests_total, "pod")"#,
    ),
    ("rate_5m_anchored", "rate(http_requests_total[5m] anchored)"),
    (
        "increase_5m_smoothed",
        "increase(http_requests_total[5m] smoothed)",
    ),
    ("selector_smoothed", "http_requests_total smoothed"),
];

/// Parsing and logical planning alone, including the store's `select`.
fn register_plan<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    let (qname, q) = QUERIES[4];
    for (idx, shape) in SHAPES.iter().copied().enumerate() {
        let end = shape.end_ms();
        let range = RangeQuery::new(end - HOUR_MS, end, STEP_MS);
        suite = suite.bench(
            format!(
                "EnginePlan/query={qname}/range=range_1h/shape={}",
                shape.id()
            ),
            move |b| {
                let engine = async_engine();
                let rt = current_thread_rt();
                let source = shared_source(idx);
                b.report_allocs();
                while b.keep_running() {
                    black_box(
                        rt.block_on(engine.plan_async(source.as_ref(), black_box(q), &range))
                            .unwrap(),
                    );
                }
            },
        );
    }
    // A rewrite over a marking call plans the mark too.
    let idx = 2usize;
    let shape = SHAPES[idx];
    let end = shape.end_ms();
    let range = RangeQuery::new(end - HOUR_MS, end, STEP_MS);
    suite = suite.bench(
        format!(
            "EnginePlan/query=label_replace_rate_5m/range=range_1h/shape={}",
            shape.id()
        ),
        move |b| {
            let engine = async_engine();
            let rt = current_thread_rt();
            let source = shared_source(idx);
            let q = r#"label_replace(rate(http_requests_total[5m]), "metric", "$1", "__name__", "(.+)")"#;
            b.report_allocs();
            while b.keep_running() {
                black_box(
                    rt.block_on(engine.plan_async(source.as_ref(), black_box(q), &range))
                        .unwrap(),
                );
            }
        },
    );
    suite
}

/// An ID-encoding comparison, not an isolated executor speedup: source
/// selection and final API collection are timed as in `EngineQuery`.
fn register_contiguous<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    static CONTIGUOUS_SOURCES: [OnceLock<MemorySeriesSource>; 2] =
        [OnceLock::new(), OnceLock::new()];
    let shape = SHAPES[2];
    let end = shape.end_ms();
    let range = RangeQuery::new(end - HOUR_MS, end, STEP_MS);
    for (eidx, (encoding, id)) in [
        ("uint64", SeriesIdEncoding::UInt64),
        ("binary16", SeriesIdEncoding::FixedSizeBinary),
    ]
    .into_iter()
    .enumerate()
    {
        for (qname, query) in [QUERIES[0], QUERIES[3], QUERIES[4]] {
            suite = suite.bench(
                format!(
                    "EngineContiguous/id={encoding}/query={qname}/range=range_1h/shape={}",
                    shape.id()
                ),
                move |b| {
                    let engine = blocking_engine();
                    let source = CONTIGUOUS_SOURCES[eidx].get_or_init(|| {
                        synthetic_memory(&shape)
                            .chunked(150_000)
                            .blocks(NonZeroU64::new(900_000).unwrap())
                            .with_ids(id)
                    });
                    b.set_bytes(shape.bytes());
                    b.report_allocs();
                    while b.keep_running() {
                        black_box(
                            engine
                                .range_query(source, black_box(query), &range)
                                .unwrap(),
                        );
                    }
                },
            );
        }
    }
    suite
}

/// Isolate real plan execution, including stream creation and Arrow output
/// construction but not source selection/repacking or API result collection.
fn register_execute_preplanned<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    static PREPLANNED_SOURCES: [OnceLock<MemorySeriesSource>; 2] =
        [OnceLock::new(), OnceLock::new()];
    let shape = SHAPES[2];
    let at = shape.end_ms() + SCRAPE_MS;
    let instant = RangeQuery::new(at, at, STEP_MS);
    let range = RangeQuery::new(at - 30 * STEP_MS, at, STEP_MS);
    for (eidx, (encoding, id)) in [
        ("uint64", SeriesIdEncoding::UInt64),
        ("binary16", SeriesIdEncoding::FixedSizeBinary),
    ]
    .into_iter()
    .enumerate()
    {
        for (qname, query, rname, rq) in [
            ("selector", "http_requests_total", "one_step_tail", instant),
            (
                "timestamp",
                "timestamp(http_requests_total)",
                "one_step_tail",
                instant,
            ),
            (
                "rate_5m",
                "rate(http_requests_total[5m])",
                "31_steps_tail",
                range,
            ),
            (
                "min_5m",
                "min_over_time(http_requests_total[5m])",
                "31_steps_tail",
                range,
            ),
        ] {
            suite = suite.bench(
                format!(
                    "EngineExecutePreplanned/id={encoding}/query={qname}/range={rname}/shape={}",
                    shape.id()
                ),
                move |b| {
                    let engine = async_engine();
                    let rt = current_thread_rt();
                    let ctx = task_ctx();
                    let mut plan_opt = None;
                    let plan = plan_opt.get_or_insert_with(|| {
                        let source = PREPLANNED_SOURCES[eidx]
                            .get_or_init(|| synthetic_memory(&shape).chunked(45_000).with_ids(id));
                        rt.block_on(engine.prepare_async(source, query, &rq))
                            .unwrap()
                            .physical_plan()
                            .clone()
                    });
                    b.report_allocs();
                    while b.keep_running() {
                        drain(rt, black_box(plan), ctx);
                    }
                },
            );
        }
    }
    suite
}

/// Raw execution always gets a reset tree, including the first iteration;
/// an Arc clone alone does not reset DataFusion exchanges.
fn drain(rt: &tokio::runtime::Runtime, plan: &Arc<dyn ExecutionPlan>, ctx: &Arc<TaskContext>) {
    rt.block_on(async {
        let plan = reset_plan_states(plan.clone()).unwrap();
        let mut stream = execute_stream(plan, ctx.clone()).unwrap();
        while let Some(batch) = stream.next().await {
            black_box(batch.unwrap());
        }
    });
}

fn points(batches: &[datafusion::arrow::array::RecordBatch]) -> usize {
    use datafusion::arrow::array::AsArray;
    batches
        .iter()
        .map(|batch| {
            let samples = batch
                .column_by_name(promql_engine::series::FLOATS)
                .unwrap()
                .as_list::<i32>();
            (samples.offsets()[batch.num_rows()] - samples.offsets()[0]) as usize
        })
        .sum()
}

/// Scaling comparisons. API collection and raw drain are deliberately
/// separate boundaries; the former retains the answer, the latter does not.
fn register_focused<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    use generated::{ChunkProbe, Generated, Shape as GenShape};

    let mut source_opt = None;
    suite = suite.bench(
        "EngineFocusedPrepare/case=grouped_wide/series=4096",
        move |b| {
            let engine = async_engine();
            let rt = current_thread_rt();
            let source = source_opt.get_or_insert_with(|| focused::wide_source(4096, true, false));
            let query = "sum by(label_00)(sum_over_time(http_requests_total[5m]))";
            let range = focused::instant();
            {
                let prepared = rt
                    .block_on(engine.prepare_async(source.as_ref(), query, &range))
                    .unwrap();
                let out = rt.block_on(engine.execute_async(&prepared)).unwrap();
                let rows = promql_engine::series::decode(&out).unwrap();
                assert_eq!(rows.len(), 128);
                assert_eq!(points(&out), 128);
                // Label-sorted groups sum 32 IDs: g, g + 128, ..., g + 31 * 128.
                for (group, row) in rows.iter().enumerate() {
                    assert_eq!(row.values(), &[(32 * group + 63_488) as f64]);
                }
            }
            b.report_allocs();
            while b.keep_running() {
                black_box(
                    rt.block_on(engine.prepare_async(source.as_ref(), black_box(query), &range))
                        .unwrap(),
                );
            }
        },
    );

    for count in [1024usize, 16384] {
        for shuffled in [false, true] {
            let name = if shuffled {
                "shuffled_wide"
            } else {
                "ordered_wide"
            };
            suite = suite.bench(
                format!("EngineFocusedCollect/case={name}/series={count}"),
                move |b| {
                    let engine = async_engine();
                    let rt = current_thread_rt();
                    let mut prep_opt = None;
                    let prepared = prep_opt.get_or_insert_with(|| {
                        let source = focused::wide_source(count, shuffled, false);
                        let prepared = rt
                            .block_on(engine.prepare_async(
                                source.as_ref(),
                                focused::SELECTOR,
                                &focused::instant(),
                            ))
                            .unwrap();
                        let out = rt.block_on(engine.execute_async(&prepared)).unwrap();
                        assert_eq!(points(&out), count);
                        prepared
                    });
                    b.report_allocs();
                    while b.keep_running() {
                        black_box(
                            rt.block_on(engine.execute_async(black_box(prepared)))
                                .unwrap(),
                        );
                    }
                },
            );
        }
    }

    let wide_count = 16384usize;
    suite = suite
        .bench(
            format!("EngineFocusedCollect/case=empty_stale_wide/series={wide_count}"),
            move |b| {
                let engine = async_engine();
                let rt = current_thread_rt();
                let mut prep_opt = None;
                let empty = prep_opt.get_or_insert_with(|| {
                    let source = focused::wide_source(wide_count, true, true);
                    let empty = rt
                        .block_on(engine.prepare_async(
                            source.as_ref(),
                            focused::SELECTOR,
                            &focused::instant(),
                        ))
                        .unwrap();
                    assert_eq!(
                        points(&rt.block_on(engine.execute_async(&empty)).unwrap()),
                        0
                    );
                    empty
                });
                b.report_allocs();
                while b.keep_running() {
                    black_box(rt.block_on(engine.execute_async(black_box(empty))).unwrap());
                }
            },
        )
        .bench(
            format!("EngineFocusedDrain/case=shuffled_wide/series={wide_count}"),
            move |b| {
                let engine = async_engine();
                let rt = current_thread_rt();
                let ctx = task_ctx();
                let mut plan_opt = None;
                let plan = plan_opt.get_or_insert_with(|| {
                    let source = focused::wide_source(wide_count, true, false);
                    rt.block_on(engine.prepare_async(
                        source.as_ref(),
                        focused::SELECTOR,
                        &focused::instant(),
                    ))
                    .unwrap()
                    .physical_plan()
                    .clone()
                });
                b.report_allocs();
                while b.keep_running() {
                    drain(rt, black_box(plan), ctx);
                }
            },
        );

    for (groups, blocks) in [(512usize, 8usize), (4096, 24)] {
        suite = suite.bench(
            format!("EngineFocusedSparse/query=sum/shape={groups}groups_{blocks}blocks"),
            move |b| {
                let engine = async_engine();
                let rt = current_thread_rt();
                let ctx = task_ctx();
                let mut plan_opt = None;
                let plan = plan_opt.get_or_insert_with(|| {
                    let source = focused::sparse_source(groups, blocks);
                    let prepared = rt
                        .block_on(engine.prepare_async(
                            source.as_ref(),
                            focused::SPARSE_SUM,
                            &focused::sparse_range(blocks),
                        ))
                        .unwrap();
                    let out = rt.block_on(engine.execute_async(&prepared)).unwrap();
                    assert_eq!(points(&out), groups * blocks);
                    prepared.physical_plan().clone()
                });
                b.report_allocs();
                while b.keep_running() {
                    drain(rt, black_box(plan), ctx);
                }
            },
        );
    }

    for (name, probe) in [
        ("whole", ChunkProbe::Whole),
        ("second", ChunkProbe::Second),
        ("stale", ChunkProbe::Stale),
    ] {
        suite = suite.bench(
            format!("EngineFocusedStreaming/probe={name}/shape=4x131072"),
            move |b| {
                let engine = async_engine();
                let rt = current_thread_rt();
                let ctx = task_ctx();
                let mut plan_opt = None;
                let plan = plan_opt.get_or_insert_with(|| {
                    let source = Generated::streamed_with_ids(
                        GenShape {
                            series: 4,
                            samples: 131072,
                            scrape_ms: 1000,
                            chunk: None,
                            rows_per_batch: 1,
                        },
                        SeriesIdEncoding::UInt64,
                    )
                    .chunk_probe(probe);
                    let range = RangeQuery::new(0, 60_000, 1000);
                    let prepared = rt
                        .block_on(engine.prepare_async(&source, focused::RATE, &range))
                        .unwrap();
                    assert_eq!(
                        points(&rt.block_on(engine.execute_async(&prepared)).unwrap()),
                        4 * 60
                    );
                    prepared.physical_plan().clone()
                });
                b.set_bytes((4 * 131072) as u64 * SAMPLE_BYTES);
                b.report_allocs();
                while b.keep_running() {
                    drain(rt, black_box(plan), ctx);
                }
            },
        );
    }

    for count in [1024usize, 8192] {
        suite = suite.bench(
            format!("EngineFocusedChurn/query=rate_32steps/series={count}"),
            move |b| {
                let engine = async_engine();
                let rt = current_thread_rt();
                let ctx = task_ctx();
                let mut plan_opt = None;
                let plan = plan_opt.get_or_insert_with(|| {
                    let source = Generated::resident(GenShape {
                        series: count,
                        samples: 32,
                        scrape_ms: 1000,
                        chunk: Some(4),
                        rows_per_batch: 1024,
                    });
                    let range = RangeQuery::new(0, 31_000, 1000);
                    let prepared = rt
                        .block_on(engine.prepare_async(&source, focused::RATE, &range))
                        .unwrap();
                    assert_eq!(
                        points(&rt.block_on(engine.execute_async(&prepared)).unwrap()),
                        count * 31
                    );
                    prepared.physical_plan().clone()
                });
                b.report_allocs();
                while b.keep_running() {
                    drain(rt, black_box(plan), ctx);
                }
            },
        );
    }
    suite
}

/// End-to-end `instant_query` coverage across all four `InstantResult` arms
/// that `range_query` does not exercise directly: vector, raw matrix selector,
/// scalar extraction, string literal, `absent` (hit and miss), and root
/// instant sorts.
fn register_instant_query<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    let idx = 1usize;
    let shape = SHAPES[idx];
    let at_ms = shape.end_ms();
    for (kind, query) in [
        ("vector_selector", "http_requests_total"),
        ("matrix_5m", "http_requests_total[5m]"),
        ("scalar_sum", "scalar(sum(http_requests_total))"),
        ("string_literal", r#""promql-rs""#),
        ("absent_hit", r#"absent(nonexistent_metric{job="api"})"#),
        ("absent_miss", r#"absent(http_requests_total{code="200"})"#),
        ("sort_desc", "sort_desc(http_requests_total)"),
        (
            "sort_by_label_desc",
            r#"sort_by_label_desc(http_requests_total, "route", "pod")"#,
        ),
    ] {
        let mut checked = false;
        suite = suite.bench(
            format!("EngineInstantQuery/kind={kind}/shape={}", shape.id()),
            move |b| {
                let engine = blocking_engine();
                let source = shared_source(idx);
                if !checked {
                    match (
                        kind,
                        engine.instant_query(source.as_ref(), query, at_ms).unwrap(),
                    ) {
                        (
                            "vector_selector" | "sort_desc" | "sort_by_label_desc",
                            InstantResult::Vector(batches),
                        ) => assert_eq!(points(&batches), shape.series),
                        ("matrix_5m", InstantResult::Matrix(batches)) => {
                            assert!(points(&batches) > shape.series);
                        }
                        ("scalar_sum", InstantResult::Scalar(v)) => {
                            assert!(v.is_finite() && v > 0.0);
                        }
                        ("string_literal", InstantResult::String(s)) => {
                            assert_eq!(s, "promql-rs");
                        }
                        ("absent_hit", InstantResult::Vector(batches)) => {
                            assert_eq!(points(&batches), 1);
                        }
                        ("absent_miss", InstantResult::Vector(batches)) => {
                            assert_eq!(points(&batches), 0);
                        }
                        (_, other) => panic!("unexpected result for {kind}: {other:?}"),
                    }
                    checked = true;
                }
                b.report_allocs();
                while b.keep_running() {
                    let res: InstantResult = engine
                        .instant_query(source.as_ref(), black_box(query), at_ms)
                        .unwrap();
                    black_box(res);
                }
            },
        );
    }
    suite
}

/// Logical and physical plan explain rendering (`explain_plan` and
/// `explain_physical_plan`) on prebuilt plans so formatting and expression
/// folding cost is isolated from planning.
fn register_explain<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    let idx = 1usize;
    let shape = SHAPES[idx];
    let end = shape.end_ms();
    let range = RangeQuery::new(end - HOUR_MS, end, STEP_MS);
    for (qname, query) in [
        ("rate_sum", "sum by (route) (rate(http_requests_total[5m]))"),
        (
            "group_left",
            "http_requests_total / on(route) group_left() sum by (route) (http_requests_total)",
        ),
    ] {
        let mut plan_opt = None;
        let mut exec_opt = None;
        suite = suite
            .bench(
                format!(
                    "EngineExplain/level=logical/query={qname}/shape={}",
                    shape.id()
                ),
                move |b| {
                    let engine = async_engine();
                    let rt = current_thread_rt();
                    let plan = plan_opt.get_or_insert_with(|| {
                        let source = shared_source(idx);
                        let plan = rt
                            .block_on(engine.plan_async(source.as_ref(), query, &range))
                            .unwrap();
                        assert!(explain_plan(&plan).contains("SeriesEval:"));
                        plan
                    });
                    b.report_allocs();
                    while b.keep_running() {
                        black_box(explain_plan(black_box(plan)));
                    }
                },
            )
            .bench(
                format!(
                    "EngineExplain/level=physical/query={qname}/shape={}",
                    shape.id()
                ),
                move |b| {
                    let engine = async_engine();
                    let rt = current_thread_rt();
                    let exec = exec_opt.get_or_insert_with(|| {
                        let source = shared_source(idx);
                        let exec = rt
                            .block_on(engine.prepare_async(source.as_ref(), query, &range))
                            .unwrap()
                            .physical_plan()
                            .clone();
                        let rendered = explain_physical_plan(exec.as_ref());
                        assert!(
                            rendered.contains("SeriesEvalExec:")
                                && rendered.contains("SeriesSetExec:")
                        );
                        exec
                    });
                    b.report_allocs();
                    while b.keep_running() {
                        black_box(explain_physical_plan(black_box(exec.as_ref())));
                    }
                },
            );
    }
    suite
}

const HISTOGRAM_SHAPE: Shape = Shape {
    series: native::SERIES,
    samples: native::SAMPLES,
};
// Scalars and bucket counts, excluding spans and list offsets.
const HISTOGRAM_BYTES: u64 = 45 + 8 * native::BUCKETS as u64;

/// `http_requests_total` float counters, one per pod. With
/// `one_histogram`, one more series of that name is a native histogram,
/// which is all it takes for a selection of the metric to have a
/// `histograms` column. Its one sample is the first scrape, before
/// anything the benchmarked hour reads, so the series itself costs
/// nothing and what is timed is the floats.
fn float_source(one_histogram: bool) -> MemorySeriesSource {
    let shape = HISTOGRAM_SHAPE;
    let timestamps: Vec<i64> = (0..shape.samples).map(|j| j as i64 * SCRAPE_MS).collect();
    let mut all: Vec<Series> = (0..shape.series)
        .map(|i| {
            let (pod, route) = native::labels(i);
            let labels = [
                ("__name__", "http_requests_total"),
                ("pod", pod.as_str()),
                ("route", route.as_str()),
            ];
            let values = (0..shape.samples)
                .map(|j| ((j + 1) * (1 + i % 7)) as f64)
                .collect();
            Series::new(&labels, timestamps.clone(), values).unwrap()
        })
        .collect();
    if one_histogram {
        let labels = [("__name__", "http_requests_total"), ("pod", "a-histogram")];
        all.push(native::series(&labels, 0, 1));
    }
    MemorySeriesSource::try_new(all).unwrap()
}

fn shared_histogram_source() -> &'static Arc<dyn SeriesSource> {
    static SOURCE: OnceLock<Arc<dyn SeriesSource>> = OnceLock::new();
    SOURCE.get_or_init(|| Arc::new(native::source()))
}

fn shared_float_source(one_histogram: bool) -> &'static Arc<dyn SeriesSource> {
    static SOURCES: [OnceLock<Arc<dyn SeriesSource>>; 2] = [OnceLock::new(), OnceLock::new()];
    SOURCES[usize::from(one_histogram)].get_or_init(|| Arc::new(float_source(one_histogram)))
}

/// Native histograms through every layer that knows them, over the last
/// hour of data at 30s: the selector, the range kernel, the histogram
/// functions, the aggregation and the pairing.
///
/// `EngineHistogramFloats` is the float path beside them: one query over
/// the same float series, in a store of floats alone and in one where one
/// more series of the metric is a histogram, so that the selection has a
/// `histograms` column. The difference is what a float series pays for
/// sharing a selection with histograms.
fn register_histograms<'a>(mut suite: Suite<'a>) -> Suite<'a> {
    let shape = HISTOGRAM_SHAPE;
    let range = native::range();
    let id = format!("{}x{}x{}", shape.series, shape.samples, native::BUCKETS);
    let bytes = (shape.series * shape.samples) as u64 * HISTOGRAM_BYTES;
    for (qname, q) in [
        ("selector", "http_request_duration_seconds"),
        (
            "quantile",
            "histogram_quantile(0.9, http_request_duration_seconds)",
        ),
        (
            "fraction",
            "histogram_fraction(0.75, 1.5, http_request_duration_seconds)",
        ),
        ("stddev", "histogram_stddev(http_request_duration_seconds)"),
        (
            "sum_by_route",
            "sum by (route) (http_request_duration_seconds)",
        ),
        ("resets_5m", "resets(http_request_duration_seconds[5m])"),
        ("rate_5m", "rate(http_request_duration_seconds[5m])"),
        (
            "count_rate_5m",
            "histogram_count(rate(http_request_duration_seconds[5m]))",
        ),
        (
            "quantile_rate_5m",
            "histogram_quantile(0.9, rate(http_request_duration_seconds[5m]))",
        ),
        (
            "sum_by_route_rate_5m",
            "sum by (route) (rate(http_request_duration_seconds[5m]))",
        ),
        (
            "quantile_sum_by_route_rate_5m",
            "histogram_quantile(0.9, sum by (route) (rate(http_request_duration_seconds[5m])))",
        ),
        (
            "vector_vector",
            "http_request_duration_seconds + http_request_duration_seconds",
        ),
    ] {
        suite = suite.bench(
            format!("EngineHistogram/query={qname}/shape={id}"),
            move |b| {
                let engine = blocking_engine();
                let source = shared_histogram_source();
                // An empty histogram result can otherwise look like a speedup.
                {
                    use datafusion::arrow::array::AsArray;
                    let result = engine.range_query(source.as_ref(), q, &range).unwrap();
                    let histograms: usize = result
                        .iter()
                        .filter_map(|batch| {
                            batch.column_by_name(promql_engine::histogram::HISTOGRAMS)
                        })
                        .map(|column| {
                            let list = column.as_list::<i32>();
                            let offsets = list.value_offsets();
                            (offsets[offsets.len() - 1] - offsets[0]) as usize
                        })
                        .sum();
                    let rows = if qname.contains("sum_by_route") {
                        native::ROUTES
                    } else {
                        shape.series
                    };
                    let steps = ((range.end_ms - range.start_ms) / range.step_ms + 1) as usize;
                    let expected = rows * steps;
                    let counts = if matches!(
                        qname,
                        "selector"
                            | "rate_5m"
                            | "sum_by_route"
                            | "sum_by_route_rate_5m"
                            | "vector_vector"
                    ) {
                        (0, expected)
                    } else {
                        (expected, 0)
                    };
                    assert_eq!((points(&result), histograms), counts, "{qname}");
                }
                b.set_bytes(bytes);
                b.report_allocs();
                while b.keep_running() {
                    black_box(
                        engine
                            .range_query(source.as_ref(), black_box(q), &range)
                            .unwrap(),
                    );
                }
            },
        );
    }
    let float_bytes = (shape.series * shape.samples) as u64 * SAMPLE_BYTES;
    for (name, one_histogram) in [("floats", false), ("floats_and_one_histogram", true)] {
        for (qname, q) in [
            ("selector", "http_requests_total"),
            ("rate_5m", "rate(http_requests_total[5m])"),
            (
                "sum_by_route_rate_5m",
                "sum by (route) (rate(http_requests_total[5m]))",
            ),
        ] {
            suite = suite.bench(
                format!(
                    "EngineHistogramFloats/query={qname}/store={name}/shape={}",
                    shape.id()
                ),
                move |b| {
                    let engine = blocking_engine();
                    let source = shared_float_source(one_histogram);
                    b.set_bytes(float_bytes);
                    b.report_allocs();
                    while b.keep_running() {
                        black_box(
                            engine
                                .range_query(source.as_ref(), black_box(q), &range)
                                .unwrap(),
                        );
                    }
                },
            );
        }
    }
    suite
}

/// Every query of `queries.toml` (or of `-query`) at every `-series` count,
/// over one `-range` at one `-step`.
///
/// Input comes from `support/scale.rs`, which builds every shared buffer
/// before the timed loop and only slices it per batch. A query case prepares
/// (including the select) and drains the physical plan on a runtime of `-cpu`
/// workers over `-cpu` source partitions; result finalization is skipped, which
/// costs little next to evaluation for every entry of the catalog. Each
/// series count's `source=drain` case pulls every batch of a `[5m]` select, in
/// parallel per partition, and counts rows: the generator's own cost, to read
/// next to each query's.
///
/// `MB/s` counts 16 bytes per sample the query's selects hand over, counted
/// in a first untimed run, so a binary query's two selects both count. Each
/// run of a query case prints a `# … peak pool` comment line, which
/// `benchstat` ignores: the high water of DataFusion memory reservations, not
/// RSS. benchfmt writes the result line after the run returns, so the comment
/// comes just above the result it belongs to, and a duration `-benchtime`
/// prints one more per calibration pass.
///
/// `-cpu` sets the width of everything a query case runs on: source
/// partitions, runtime workers, and DataFusion's planning and execution
/// partitions. Like GOMAXPROCS in Go, so the `-N` suffix names what ran; left
/// to the host, two machines would report the same name for different plans.
fn register_queries<'a>(mut suite: Suite<'a>, flags: &Flags, width: usize) -> Suite<'a> {
    use datafusion::execution::memory_pool::{MemoryPool, MemoryReservation};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use promql_engine::{ExecutionOptions, SelectHints};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Unbounded, like DataFusion's default pool, but remembering its peak.
    #[derive(Debug, Default)]
    struct PeakPool {
        used: AtomicUsize,
        peak: AtomicUsize,
    }

    impl std::fmt::Display for PeakPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakPool")
        }
    }

    impl MemoryPool for PeakPool {
        fn name(&self) -> &str {
            "peak"
        }
        fn grow(&self, _: &MemoryReservation, additional: usize) {
            let now = self.used.fetch_add(additional, Ordering::Relaxed) + additional;
            self.peak.fetch_max(now, Ordering::Relaxed);
        }
        fn shrink(&self, _: &MemoryReservation, shrink: usize) {
            self.used.fetch_sub(shrink, Ordering::Relaxed);
        }
        fn try_grow(&self, r: &MemoryReservation, additional: usize) -> DFResult<()> {
            self.grow(r, additional);
            Ok(())
        }
        fn reserved(&self) -> usize {
            self.used.load(Ordering::Relaxed)
        }
    }
    type DFResult<T> = datafusion::error::Result<T>;

    // `width` is one value per process, so the first call fixes these.
    fn rt(width: usize) -> &'static tokio::runtime::Runtime {
        static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
        RT.get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(width)
                .enable_all()
                .build()
                .unwrap()
        })
    }

    fn tracked_ctx(width: usize) -> (Arc<TaskContext>, Arc<PeakPool>) {
        let pool = Arc::new(PeakPool::default());
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build_arc()
            .unwrap();
        // Execution reads the batch size and partition count from here, not
        // from the engine that planned the query.
        let config = SessionConfig::new().with_target_partitions(width);
        let ctx = TaskContext::default()
            .with_session_config(config)
            .with_runtime(runtime);
        (Arc::new(ctx), pool)
    }

    /// `async_engine` plans upper aggregations as wide as the host has
    /// cores; this one plans them `width` wide.
    fn engine(width: usize) -> &'static Engine {
        static ENGINE: OnceLock<Engine> = OnceLock::new();
        ENGINE.get_or_init(|| {
            Engine::with_options(
                EngineOptions::new()
                    .with_parser_options(ParserOptions::all())
                    .with_delayed_name_removal(true)
                    .with_execution_options(
                        ExecutionOptions::new()
                            .with_target_partitions(std::num::NonZeroUsize::new(width).unwrap()),
                    ),
            )
        })
    }

    const MINUTE_MS: i64 = 60_000;
    let (rname, range_ms) = flags.range.clone();
    let (stname, step_ms) = flags.step.clone();
    // `range / step` steps ending at `range`, so a 5m window over a 5m step
    // selects from 0.
    let range = RangeQuery::new(step_ms, range_ms, step_ms);
    // Templates for every select of every series count; about 425 MB for
    // each distinct select over 24h.
    let library: &'static Arc<scale::Library> =
        Box::leak(Box::new(scale::Library::new(64, 2 * HOUR_MS)));

    for (sname, series) in flags.series.clone() {
        let cell: &'static OnceLock<scale::Scale> = Box::leak(Box::new(OnceLock::new()));
        let source = move || cell.get_or_init(|| scale::Scale::new(library, series, width));
        let dims = format!("series={sname}/range={rname}/step={stname}");
        for (qname, query) in flags.queries.clone() {
            let name = format!("EngineQuery/query={qname}/{dims}");
            let mut bytes = None;
            suite = suite.bench(name.clone(), move |b| {
                let engine = engine(width);
                let rt = rt(width);
                let source = source();
                let run = |ctx: &Arc<TaskContext>| -> Vec<datafusion::arrow::array::RecordBatch> {
                    rt.block_on(async {
                        let prepared = engine.prepare_async(source, &query, &range).await.unwrap();
                        let plan = reset_plan_states(prepared.physical_plan().clone()).unwrap();
                        datafusion::physical_plan::collect(plan, ctx.clone())
                            .await
                            .unwrap()
                    })
                };
                // The first run builds the templates this query's selects
                // need, outside the timed loop, and fails a query that
                // answers nothing before it is timed doing so.
                let bytes = *bytes.get_or_insert_with(|| {
                    let before = source.emitted();
                    let out = rt
                        .block_on(engine.range_query_async(source, &query, &range))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    assert!(points(&out) > 0, "{name}: no result");
                    (source.emitted() - before) * SAMPLE_BYTES
                });
                let (ctx, pool) = tracked_ctx(width);
                b.set_bytes(bytes);
                b.report_allocs();
                while b.keep_running() {
                    black_box(run(black_box(&ctx)));
                }
                println!(
                    "# {name} peak pool {:.1} MiB",
                    pool.peak.load(Ordering::Relaxed) as f64 / (1 << 20) as f64
                );
            });
        }

        let name = format!("EngineQuery/source=drain/{dims}");
        let state = SessionContext::new().state();
        let hints = SelectHints::range(0, range_ms).with_window_ms(5 * MINUTE_MS);
        let mut checked = false;
        suite = suite.bench(name, move |b| {
            let rt = rt(width);
            let source = source();
            let ctx = task_ctx();
            let drain = || -> u64 {
                rt.block_on(async {
                    let plan = source.select(&state, &[], hints.clone()).await.unwrap();
                    let tasks: Vec<_> = (0..plan.properties().partitioning.partition_count())
                        .map(|p| {
                            let mut stream = plan.execute(p, ctx.clone()).unwrap();
                            tokio::spawn(async move {
                                let mut rows = 0u64;
                                while let Some(batch) = stream.next().await {
                                    rows += batch.unwrap().num_rows() as u64;
                                }
                                rows
                            })
                        })
                        .collect();
                    let mut rows = 0;
                    for task in tasks {
                        rows += task.await.unwrap();
                    }
                    rows
                })
            };
            let (rows, samples) = source.totals(&hints);
            if !checked {
                assert_eq!(drain(), rows);
                checked = true;
            }
            b.set_bytes(samples * SAMPLE_BYTES);
            b.report_allocs();
            while b.keep_running() {
                black_box(drain());
            }
        });
    }
    suite
}

/// One entry of `queries.toml`; `kernel` and `covers` are for
/// `tests/bench_queries.rs` and readers.
#[derive(serde::Deserialize)]
struct Entry {
    name: String,
    expr: String,
}

fn catalog() -> Vec<Entry> {
    #[derive(serde::Deserialize)]
    struct Catalog {
        query: Vec<Entry>,
    }
    toml::from_str::<Catalog>(include_str!("queries.toml"))
        .expect("benches/queries.toml parses")
        .query
}

const USAGE: &str = "\
EngineQuery flags, given next to benchfmt's:
  -query a,b,name=expr  entries of benches/queries.toml by name, or a named
                        expression; every entry when absent
  -series 10,10k,2M     series counts (default 10k)
  -range 24h            query range (default 24h)
  -step 5m              query step (default 5m)";

/// What `EngineQuery` runs. `main` takes these flags out of the arguments
/// before benchfmt parses the rest, because benchfmt rejects flags it does
/// not know.
struct Flags {
    queries: Vec<(String, String)>,
    series: Vec<(String, usize)>,
    range: (String, i64),
    step: (String, i64),
}

impl Flags {
    fn take(args: Vec<String>) -> Result<(Self, Vec<String>), String> {
        let (mut query, mut series, mut range, mut step) = (None, None, None, None);
        let mut rest = Vec::new();
        let mut it = args.into_iter();
        while let Some(arg) = it.next() {
            let (flag, inline) = match arg.split_once('=') {
                Some((f, v)) if f.starts_with('-') => (f.to_owned(), Some(v.to_owned())),
                _ => (arg.clone(), None),
            };
            let slot = match flag.trim_start_matches('-') {
                "query" if flag.starts_with('-') => &mut query,
                "series" if flag.starts_with('-') => &mut series,
                "range" if flag.starts_with('-') => &mut range,
                "step" if flag.starts_with('-') => &mut step,
                _ => {
                    rest.push(arg);
                    continue;
                }
            };
            *slot = Some(match inline {
                Some(v) => v,
                None => it.next().ok_or_else(|| format!("{flag} needs a value"))?,
            });
        }

        let catalog = catalog();
        let queries = match query {
            None => catalog.into_iter().map(|q| (q.name, q.expr)).collect(),
            Some(list) => split_top(&list)
                .into_iter()
                .map(|item| match item.split_once('=') {
                    Some((name, expr))
                        if !name.is_empty()
                            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') =>
                    {
                        Ok((name.to_owned(), expr.to_owned()))
                    }
                    _ => catalog
                        .iter()
                        .find(|q| q.name == item)
                        .map(|q| (q.name.clone(), q.expr.clone()))
                        .ok_or_else(|| {
                            let names: Vec<_> = catalog.iter().map(|q| q.name.as_str()).collect();
                            format!(
                                "-query: {item:?} is neither an entry of benches/queries.toml \
                                 nor name=expr; the entries are {}",
                                names.join(", ")
                            )
                        }),
                })
                .collect::<Result<_, _>>()?,
        };
        let series = series
            .as_deref()
            .unwrap_or("10k")
            .split(',')
            .map(|s| {
                let n = count(s.trim()).ok_or_else(|| format!("-series: bad count {s:?}"))?;
                Ok((short(n), n))
            })
            .collect::<Result<_, String>>()?;
        let duration = |flag: &str, v: Option<String>, default: &str| {
            let v = v.unwrap_or_else(|| default.to_owned());
            let ms = duration_ms(&v).ok_or_else(|| format!("{flag}: bad duration {v:?}"))?;
            Ok::<_, String>((v, ms))
        };
        let range = duration("-range", range, "24h")?;
        let step = duration("-step", step, "5m")?;
        if range.1 < step.1 || range.1 % step.1 != 0 {
            return Err(format!(
                "-range {} is not a multiple of -step {}",
                range.0, step.0
            ));
        }
        Ok((
            Self {
                queries,
                series,
                range,
                step,
            },
            rest,
        ))
    }
}

/// Splits on commas outside parentheses, brackets, braces and quotes, so a
/// named expression may carry its own commas.
fn split_top(s: &str) -> Vec<&str> {
    let (mut out, mut depth, mut quote, mut start) = (Vec::new(), 0i32, None, 0);
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'' | '`') => quote = Some(c),
            (None, '(' | '[' | '{') => depth += 1,
            (None, ')' | ']' | '}') => depth -= 1,
            (None, ',') if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out
}

/// `10`, `10k`, `2M`.
fn count(s: &str) -> Option<usize> {
    let (digits, scale) = match s.as_bytes().last()? {
        b'k' => (&s[..s.len() - 1], 1_000),
        b'M' => (&s[..s.len() - 1], 1_000_000),
        _ => (s, 1),
    };
    digits
        .parse::<usize>()
        .ok()?
        .checked_mul(scale)
        .filter(|&n| n > 0)
}

/// The inverse of [`count`], so `10000` and `10k` name the same case.
fn short(n: usize) -> String {
    match n {
        n if n % 1_000_000 == 0 => format!("{}M", n / 1_000_000),
        n if n % 1_000 == 0 => format!("{}k", n / 1_000),
        n => n.to_string(),
    }
}

/// `30s`, `5m`, `24h`, `7d`.
fn duration_ms(s: &str) -> Option<i64> {
    let split = s.find(|c: char| !c.is_ascii_digit())?;
    let unit = match &s[split..] {
        "ms" => 1,
        "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        _ => return None,
    };
    s[..split]
        .parse::<i64>()
        .ok()?
        .checked_mul(unit)
        .filter(|&ms| ms > 0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "-h" | "--help" | "-test.h"))
    {
        eprintln!("{USAGE}\n");
    }
    let (flags, rest) = Flags::take(args).unwrap_or_else(|e| {
        eprintln!("{e}\n\n{USAGE}");
        std::process::exit(2);
    });
    let config = BenchConfig::from_args(rest).unwrap_or_else(|e| {
        eprintln!("benchfmt argument error: {e}");
        std::process::exit(2);
    });
    let width = config.cpu_procs;
    let mut suite = Suite::with_config("promql_engine/engine", config).with_alloc(&ALLOC);
    suite = register_queries(suite, &flags, width);
    suite = register_instant_query(suite);
    suite = register_plan(suite);
    suite = register_explain(suite);
    suite = register_contiguous(suite);
    suite = register_execute_preplanned(suite);
    suite = register_focused(suite);
    suite = register_histograms(suite);
    suite.run();
}
