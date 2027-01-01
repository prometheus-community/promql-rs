//! The benchmark's lazy source must obey the same chunk contract as real stores.
use datafusion::arrow::array::{FixedSizeBinaryArray, UInt64Array};
use datafusion::physical_plan::collect;
use datafusion::prelude::SessionContext;
use promql_engine::series::{self, SERIES_ID};
use promql_engine::{Engine, RangeQuery, SelectHints, SeriesIdEncoding, SeriesSource};

#[path = "../benches/support/generated.rs"]
mod generated;
use generated::{Generated, Shape};

fn shape() -> Shape {
    Shape {
        series: 3,
        samples: 9,
        scrape_ms: 1000,
        chunk: Some(2),
        rows_per_batch: 2,
    }
}

#[tokio::test]
async fn streamed_and_resident_benchmark_sources_keep_ids_and_chronology_across_batches() {
    let ctx = SessionContext::new();
    let sources: Vec<(Generated, SeriesIdEncoding)> = vec![
        (Generated::streamed(shape()), SeriesIdEncoding::UInt64),
        (Generated::resident(shape()), SeriesIdEncoding::UInt64),
        (
            Generated::streamed_with_ids(shape(), SeriesIdEncoding::FixedSizeBinary),
            SeriesIdEncoding::FixedSizeBinary,
        ),
    ];
    for (source, encoding) in sources {
        let plan = source
            .select(&ctx.state(), &[], SelectHints::range(0, 8000))
            .await
            .unwrap();
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        assert_eq!(batches.len(), 8);
        let mut row_count = 0;
        for batch in batches {
            assert!(batch.num_rows() <= 2);
            let ids = batch.column_by_name(SERIES_ID).unwrap();
            assert_eq!(ids.null_count(), 0);
            for row in 0..batch.num_rows() {
                let identity = (row_count / 5) as u64;
                let expected = u64::MAX - identity;
                match encoding {
                    SeriesIdEncoding::UInt64 => assert_eq!(
                        ids.as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap()
                            .value(row),
                        expected
                    ),
                    SeriesIdEncoding::FixedSizeBinary => {
                        let mut bytes = [0xA5; 16];
                        bytes[8..].copy_from_slice(&expected.to_be_bytes());
                        assert_eq!(
                            ids.as_any()
                                .downcast_ref::<FixedSizeBinaryArray>()
                                .unwrap()
                                .value(row),
                            bytes
                        );
                    }
                }
                let decoded = series::decode(&[batch.slice(row, 1)]).unwrap();
                let series = &decoded[0];
                let chunk = row_count % 5;
                let expected_timestamps = ((chunk * 2)..((chunk * 2 + 2).min(9)))
                    .map(|sample| sample as i64 * 1000)
                    .collect::<Vec<_>>();
                assert_eq!(series.timestamps(), expected_timestamps);
                assert!(series.labels().any(|(name, value)| {
                    name == "pod" && value == format!("nginx-{identity}")
                }));
                row_count += 1;
            }
        }
        assert_eq!(row_count, 15);

        // Numeric answers are literal, not parity against the same generator.
        let output = Engine::new()
            .range_query_async(
                &source,
                "http_requests_total",
                &RangeQuery::new(8000, 8000, 1),
            )
            .await
            .unwrap();
        let decoded = series::decode(&output).unwrap();
        assert_eq!(decoded.len(), 3);
        for (pod, value) in [("nginx-0", 31.), ("nginx-1", 33.), ("nginx-2", 35.)] {
            let row = decoded
                .iter()
                .find(|row| row.labels().any(|(name, v)| name == "pod" && v == pod))
                .unwrap();
            assert_eq!(row.timestamps(), [8000]);
            assert_eq!(row.values(), [value]);
        }
    }
}

#[allow(dead_code)] // The bench reads accessors this test does not.
#[path = "../benches/support/scale.rs"]
mod scale;

#[tokio::test]
async fn native_scale_rate_covers_every_step_across_blocks() {
    let library = scale::Library::new(4, 3_600_000);
    let source = scale::Scale::new(&library, 40, 2);
    let range = RangeQuery::new(300_000, 7_200_000, 300_000);
    let batches = Engine::new()
        .range_query_async(
            &source,
            "histogram_count(rate(http_request_duration_seconds[5m]))",
            &range,
        )
        .await
        .unwrap();
    let rows = series::coalesce(series::decode(&batches).unwrap()).unwrap();
    assert_eq!(rows.len(), 40);
    for row in rows {
        assert_eq!(row.values().len(), 24);
        assert!(row.values().iter().all(|v| v.is_finite() && *v > 0.));
    }
    let hints = SelectHints::range(0, range.end_ms).with_window_ms(range.step_ms);
    let grid = library.grid(&hints);
    let (times, _) = scale::timeline(scale::JOBS, &grid);
    let samples: usize = scale::blocks(&grid)
        .iter()
        .map(|block| {
            let start = block.start_ms - grid.window_ms;
            times
                .iter()
                .filter(|&&t| start <= t && t < block.end_ms)
                .count()
        })
        .sum();
    assert_eq!(
        source.emitted_bytes(),
        40 * samples as u64 * scale::HISTOGRAM_BYTES
    );
}

/// The scale source hands over exactly what `MemorySeriesSource`, cut into
/// the same blocks, does for the same timelines, in contract order, while
/// sharing its sample buffers instead of building them per batch.
#[tokio::test]
async fn scale_source_matches_the_memory_source_and_shares_its_samples() {
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::num::NonZeroU64;

    use datafusion::arrow::array::{Array, AsArray, RecordBatch};
    use datafusion::physical_plan::collect_partitioned;
    use promql_engine::series::{block_of, FLOATS};
    use promql_engine::{MemorySeriesSource, Series};

    const SERIES: u64 = 300;
    let grid = scale::Grid {
        start_ms: 0,
        end_ms: 4 * 3_600_000,
        window_ms: 300_000,
        block_ms: 3_600_000,
    };
    let library = scale::Library::new(2, grid.block_ms);
    let source = scale::Scale::new(&library, SERIES as usize, 2);
    let memory = MemorySeriesSource::try_new(
        (0..SERIES)
            .map(|id| {
                let t = scale::template_of(id);
                let (ts, vs) = scale::timeline(t, &grid);
                let instance = scale::instance_of(id);
                let job = scale::job_of(t);
                Series::new(
                    &[
                        ("__name__", scale::METRIC),
                        ("instance", &instance),
                        ("job", &job),
                    ],
                    ts,
                    vs,
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
    .blocks(NonZeroU64::new(grid.block_ms as u64).unwrap());

    let ctx = SessionContext::new();
    let hints = SelectHints::range(grid.start_ms, grid.end_ms).with_window_ms(grid.window_ms);
    type Labels = Vec<(String, String)>;
    type Samples = BTreeMap<(i64, i64, Labels), Vec<(i64, u64)>>;
    // Rows by block edges and full label set, chunks in arrival order.
    fn gather(batches: &[RecordBatch], into: &mut Samples) {
        for batch in batches {
            for row in 0..batch.num_rows() {
                let block = block_of(batch, row);
                let decoded = series::decode(&[batch.slice(row, 1)]).unwrap();
                let s = &decoded[0];
                let labels = s
                    .labels()
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .collect();
                into.entry((block.start_ms, block.end_ms, labels))
                    .or_default()
                    .extend(
                        s.timestamps()
                            .iter()
                            .zip(s.values())
                            .map(|(&t, v)| (t, v.to_bits())),
                    );
            }
        }
    }

    let plan = source
        .select(&ctx.state(), &[], hints.clone())
        .await
        .unwrap();
    let parts = collect_partitioned(plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(parts.len(), 2);
    let mut got = Samples::new();
    let (mut rows, mut samples) = (0u64, 0u64);
    let mut entries = HashSet::new();
    // An identity stays in one partition throughout the selection.
    let mut owner = HashMap::new();
    for (p, part) in parts.iter().enumerate() {
        // Blocks ascend; within one, an ID's chunks are contiguous, never
        // reopened, chronological and at most one head chunk long.
        let mut block = i64::MIN;
        let mut closed = HashSet::new();
        let mut current: Option<(u64, i64)> = None;
        for batch in part {
            let ids = batch.column_by_name(SERIES_ID).unwrap();
            let ids = ids.as_any().downcast_ref::<UInt64Array>().unwrap();
            let list = batch.column_by_name(FLOATS).unwrap().as_list::<i32>();
            entries.insert(list.values().to_data().child_data()[0].buffers()[0].as_ptr());
            for row in 0..batch.num_rows() {
                let start = block_of(batch, row).start_ms;
                assert!(start >= block);
                if start > block {
                    (block, current) = (start, None);
                    closed.clear();
                }
                let chunk = series::decode(&[batch.slice(row, 1)]).unwrap();
                let chunk = &chunk[0];
                assert!((1..=scale::CHUNK).contains(&chunk.timestamps().len()));
                let id = ids.value(row);
                assert_eq!(
                    *owner.entry(id).or_insert(p),
                    p,
                    "ID {id} in two partitions"
                );
                assert_eq!(chunk.label("instance"), scale::instance_of(id));
                let first = chunk.timestamps()[0];
                match current {
                    Some((cur, last)) if cur == id => assert!(first > last),
                    Some((cur, _)) => {
                        closed.insert(cur);
                        assert!(!closed.contains(&id), "ID {id} reopened in block {block}");
                    }
                    None => {}
                }
                current = Some((id, *chunk.timestamps().last().unwrap()));
                rows += 1;
                samples += chunk.timestamps().len() as u64;
            }
        }
        gather(part, &mut got);
    }
    assert_eq!((rows, samples), source.totals(&hints));
    assert_eq!(source.emitted_bytes(), samples * 16);
    // One sample buffer per template and block, however many batches.
    let blocks = scale::blocks(&grid).len();
    assert!(
        entries.len() <= scale::TEMPLATES * blocks,
        "{}",
        entries.len()
    );

    let plan = memory.select(&ctx.state(), &[], hints).await.unwrap();
    let mut want = Samples::new();
    gather(&collect(plan, ctx.task_ctx()).await.unwrap(), &mut want);
    assert_eq!(got.len(), want.len());
    assert!(
        got == want,
        "the scale source's samples differ from the memory source's"
    );

    let engine = Engine::new();
    let range = RangeQuery::new(grid.window_ms, grid.end_ms, grid.window_ms);
    for query in [
        "sum(rate(http_requests_total[5m]))",
        "sum by (job) (rate(http_requests_total[5m]))",
        "sum by (job) (max_over_time(http_requests_total[5m]))",
    ] {
        // A range result leaves as one row per block; join each series.
        let answer =
            |out: Vec<RecordBatch>| series::coalesce(series::decode(&out).unwrap()).unwrap();
        let a = answer(
            engine
                .range_query_async(&source, query, &range)
                .await
                .unwrap(),
        );
        let b = answer(
            engine
                .range_query_async(&memory, query, &range)
                .await
                .unwrap(),
        );
        assert_eq!(a.len(), b.len(), "{query}");
        for (a, b) in a.iter().zip(&b) {
            assert!(a.labels().eq(b.labels()), "{query}");
            assert_eq!(a.timestamps(), b.timestamps(), "{query}");
            assert_eq!(a.timestamps().len(), 48, "{query}: every step answers");
            // Partitions sum in a different order than one memory partition.
            for (x, y) in a.values().iter().zip(b.values()) {
                assert!(
                    (x - y).abs() <= 1e-9 * y.abs().max(1.0),
                    "{query}: {x} vs {y}"
                );
            }
        }
    }
}
