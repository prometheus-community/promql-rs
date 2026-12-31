use super::*;
use crate::params::Reach;
use crate::{Engine, EngineError, RangeQuery, SelectHints, SeriesSource};
use async_trait::async_trait;
use datafusion::arrow::array::{
    FixedSizeBinaryArray, Float64Array, ListArray, StringViewArray, StructArray,
    TimestampMillisecondArray, UInt64Array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::catalog::Session;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_optimizer::projection_pushdown::ProjectionPushdown;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::{collect, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use promql_parser::ast::LabelMatcher;

#[derive(Debug)]
struct Raw(Vec<RecordBatch>);
#[async_trait]
impl SeriesSource for Raw {
    async fn select(
        &self,
        _: &dyn Session,
        _: &[LabelMatcher],
        _: SelectHints,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(MemorySourceConfig::try_new_exec(
            std::slice::from_ref(&self.0),
            self.0[0].schema(),
            None,
        )?)
    }
}

fn block(start_ms: i64, end_ms: i64) -> Block {
    Block { start_ms, end_ms }
}
const BLOCK: Block = Block {
    start_ms: 0,
    end_ms: 1_000,
};
type Row<'a> = (Block, u64, &'a str, &'a [(i64, f64)]);
fn batch(rows: &[Row<'_>], binary: bool) -> RecordBatch {
    let mut fields = series::schema(&["pod".into()]).fields().to_vec();
    fields.push(Arc::new(Field::new(
        SERIES_ID,
        if binary {
            DataType::FixedSizeBinary(16)
        } else {
            DataType::UInt64
        },
        false,
    )));
    let labels = StructArray::new(
        vec![Field::new("pod", DataType::Utf8View, false)].into(),
        vec![Arc::new(StringViewArray::from_iter_values(
            rows.iter().map(|r| r.2),
        ))],
        None,
    );
    let ts: Vec<_> = rows.iter().flat_map(|r| r.3.iter().map(|p| p.0)).collect();
    let vs: Vec<_> = rows.iter().flat_map(|r| r.3.iter().map(|p| p.1)).collect();
    let samples = ListArray::new(
        series::sample_item(),
        OffsetBuffer::from_lengths(rows.iter().map(|r| r.3.len())),
        Arc::new(StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts)),
                Arc::new(Float64Array::from(vs)),
            ],
            None,
        )),
        None,
    );
    let ids: ArrayRef = if binary && rows.is_empty() {
        Arc::new(FixedSizeBinaryArray::try_new(16, Vec::<u8>::new().into(), None).unwrap())
    } else if binary {
        Arc::new(
            FixedSizeBinaryArray::try_from_iter(rows.iter().map(|r| {
                let mut b = [0; 16];
                b[8..].copy_from_slice(&r.1.to_be_bytes());
                b
            }))
            .unwrap(),
        )
    } else {
        Arc::new(UInt64Array::from(
            rows.iter().map(|r| r.1).collect::<Vec<_>>(),
        ))
    };
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        vec![
            Arc::new(labels),
            Arc::new(samples),
            Arc::new(TimestampMillisecondArray::from(
                rows.iter().map(|r| r.0.start_ms).collect::<Vec<_>>(),
            )),
            Arc::new(TimestampMillisecondArray::from(
                rows.iter().map(|r| r.0.end_ms).collect::<Vec<_>>(),
            )),
            ids,
        ],
    )
    .unwrap()
}
async fn plan(source: &Raw, query: &str, range: &RangeQuery) -> Arc<dyn ExecutionPlan> {
    let plan = Engine::new()
        .prepare_async(source, query, range)
        .await
        .unwrap()
        .physical_plan()
        .clone();
    assert!(displayable(plan.as_ref())
        .indent(true)
        .to_string()
        .contains("SeriesEvalExec"));
    plan
}
fn lower(plan: &Arc<dyn ExecutionPlan>) -> &SeriesEvalExec {
    if let Some(exec) = plan.downcast_ref::<SeriesEvalExec>() {
        return exec;
    }
    lower(plan.children()[0])
}

fn project_columns(
    input: Arc<dyn ExecutionPlan>,
    columns: &[(&str, usize, &str)],
) -> Arc<dyn ExecutionPlan> {
    let projection = ProjectionExec::try_new(
        columns.iter().map(|&(name, index, alias)| ProjectionExpr {
            expr: Arc::new(Column::new(name, index)),
            alias: alias.into(),
        }),
        input.clone(),
    )
    .unwrap();
    input
        .try_swapping_with_projection(&projection)
        .unwrap()
        .unwrap_or_else(|| Arc::new(projection))
}

// A one-chunk numerical reference, not a second layout. The fixture alone
// materializes samples; production always folds raw chunks without concatenation.
// Duplicate timestamps within a chunk are retained; overlap between chunks is
// first-chunk-wins, including stale markers.
async fn reference(
    source: &Raw,
    query: &str,
    range: &RangeQuery,
    ctx: &SessionContext,
) -> Vec<RecordBatch> {
    type ReferenceSeries = (Block, u64, String, Vec<(i64, f64)>);
    let mut groups: Vec<ReferenceSeries> = Vec::new();
    let mut previous = None;
    for input in &source.0 {
        let samples = input.column_by_name(SAMPLES).unwrap().as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        for row in 0..input.num_rows() {
            let bounds = series::block_of(input, row);
            let ids = input.column_by_name(SERIES_ID).unwrap();
            let id = match ids.data_type() {
                DataType::UInt64 => ids
                    .as_primitive::<datafusion::arrow::datatypes::UInt64Type>()
                    .value(row),
                DataType::FixedSizeBinary(_) => u64::from_be_bytes(
                    ids.as_fixed_size_binary().value(row)[8..]
                        .try_into()
                        .unwrap(),
                ),
                _ => unreachable!(),
            };
            if groups
                .last()
                .is_none_or(|group| (group.0, group.1) != (bounds, id))
            {
                groups.push((
                    bounds,
                    id,
                    input
                        .column_by_name(LABELS)
                        .unwrap()
                        .as_struct()
                        .column(0)
                        .as_string_view()
                        .value(row)
                        .to_owned(),
                    Vec::new(),
                ));
                previous = None;
            }
            let offsets = samples.value_offsets();
            let (a, b) = (offsets[row] as usize, offsets[row + 1] as usize);
            let group = groups.last_mut().unwrap();
            for (&t, &v) in ts[a..b].iter().zip(&vs[a..b]) {
                if previous.is_none_or(|last| t > last) {
                    group.3.push((t, v));
                }
            }
            previous = previous.max(ts[a..b].last().copied());
        }
    }
    let rows: Vec<_> = groups
        .iter()
        .map(|group| (group.0, group.1, group.2.as_str(), group.3.as_slice()))
        .collect();
    let source = Raw(vec![batch(&rows, false)]);
    collect(plan(&source, query, range).await, ctx.task_ctx())
        .await
        .unwrap()
}
fn answers(batches: &[RecordBatch]) -> Vec<(String, Vec<(i64, u64)>)> {
    let mut answer: Vec<_> = series::decode(batches)
        .unwrap()
        .into_iter()
        .map(|s| {
            (
                s.labels().next().map_or("", |(_, v)| v).to_owned(),
                s.timestamps()
                    .iter()
                    .zip(s.values())
                    .map(|(&t, &v)| (t, v.to_bits()))
                    .collect(),
            )
        })
        .collect();
    answer.sort();
    answer
}
fn private_stream(exec: &SeriesEvalExec, ctx: &SessionContext, batch_size: usize) -> SeriesStream {
    let input = exec.input.execute(0, ctx.task_ctx()).unwrap();
    let input_schema = exec.input.schema();
    let DataType::Struct(fields) = input_schema
        .field_with_name(LABELS)
        .unwrap()
        .data_type()
        .clone()
    else {
        unreachable!()
    };
    let DataType::List(sample_item) = input_schema
        .field_with_name(SAMPLES)
        .unwrap()
        .data_type()
        .clone()
    else {
        unreachable!()
    };
    SeriesStream {
        input: Some(input),
        schema: exec.schema(),
        fields,
        sample_item,
        projection: exec.projection.clone(),
        grid: exec.grid,
        kernel: exec.kernel,
        batch_size,
        pending: None,
        push_cursor: PushCursor::default(),
        input_bytes: 0,
        block: None,
        current: None,
        output: None,
        output_ready: false,
        reservation: MemoryConsumer::new("test").register(&ctx.runtime_env().memory_pool),
        baseline: BaselineMetrics::new(&exec.metrics, 0),
        memory: MetricBuilder::new(&exec.metrics).mem_used(0),
        peak_memory: MetricBuilder::new(&exec.metrics).gauge("peak_mem_used", 0),
    }
}
fn assert_charged(stream: &SeriesStream) {
    assert_eq!(stream.reservation.size(), stream.size().unwrap());
    if let Some(current) = &stream.current {
        let labels = current.labels.as_ref().map_or(0, |values| {
            values.capacity() * std::mem::size_of::<String>()
                + values.iter().map(String::capacity).sum::<usize>()
        });
        assert_eq!(current.label_bytes, labels);
        assert_eq!(
            current.size().unwrap(),
            labels + current.id.heap_size() + current.fold.heap_size()
        );
    }
}

#[tokio::test]
async fn many_contiguous_series_produce_independent_bounded_arrays_across_batch_cuts() {
    for binary in [false, true] {
        let labels: Vec<_> = (0..257)
            .map(|i| format!("series-{i:04}-long-value"))
            .collect();
        let first = [(350, 1.), (500, -0.)];
        let second = [(510, 3.), (590, 4.)];
        // Descending IDs/labels are legal: only chunks of one identity are consecutive.
        let rows: Vec<_> = labels
            .iter()
            .enumerate()
            .rev()
            .flat_map(|(i, l)| {
                [
                    (BLOCK, i as u64, l.as_str(), &first[..]),
                    (BLOCK, i as u64, l.as_str(), &second[..]),
                ]
            })
            .collect();
        let all = batch(&rows, binary);
        let source = Raw((0..all.num_rows())
            .step_by(19)
            .map(|i| all.slice(i, 19.min(all.num_rows() - i)))
            .collect());
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 650, 100)).await;
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(3));
        let mut stream = lower(&physical).execute(0, ctx.task_ctx()).unwrap();
        let mut batches = Vec::new();
        let mut sample_backings = std::collections::HashSet::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            assert!(batch.num_rows() <= 3);
            let samples = batch.column_by_name(SAMPLES).unwrap().as_list::<i32>();
            assert_eq!(samples.offset(), 0);
            assert_eq!(samples.value_offsets()[0], 0);
            assert!(samples.values().len() <= 3);
            for child in samples.values().as_struct().columns() {
                let data = child.to_data();
                assert_eq!(data.offset(), 0);
                assert!(data.buffers()[0].capacity() <= samples.values().len() * 2 * 8);
                assert!(sample_backings.insert(data.buffers()[0].data_ptr().as_ptr() as usize));
            }
            let values = batch
                .column_by_name(LABELS)
                .unwrap()
                .as_struct()
                .column(0)
                .as_string_view();
            assert_eq!(values.views().len(), batch.num_rows());
            batches.push(batch);
        }
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            257
        );
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
        assert!(answers(&batches)
            .iter()
            .all(|(_, p)| p == &vec![(600, 4f64.to_bits())]));
        assert_eq!(
            answers(&batches),
            answers(
                &reference(
                    &source,
                    "{pod=~\".*\"}",
                    &RangeQuery::new(600, 650, 100),
                    &ctx
                )
                .await
            )
        );
    }
}

#[tokio::test]
async fn literal_fixed_lookup_semantics_and_modifiers_keep_bits_and_overlap_precedence() {
    let stale = f64::from_bits(crate::selector::STALE_NAN_BITS);
    let nan = f64::from_bits(0x7ff8_0000_0000_0017);
    let source = Raw(vec![batch(
        &[
            (BLOCK, 1, "overlap", &[(350, 1.), (500, 2.), (650, 3.)]),
            (BLOCK, 1, "overlap", &[(400, 9.), (590, 7.), (700, 4.)]),
            (BLOCK, 2, "stale", &[(590, 1.), (600, stale)]),
            (BLOCK, 2, "stale", &[(600, 9.)]),
            (BLOCK, 3, "nan", &[(600, nan)]),
            (BLOCK, 4, "lower", &[(300, 8.)]),
            (BLOCK, 5, "after-lower", &[(301, -0.)]),
            (BLOCK, 6, "equals", &[(600, 1.), (600, -0.)]),
            (BLOCK, 7, "equals-stale", &[(600, 1.), (600, stale)]),
            (BLOCK, 8, "positive-infinity", &[(600, f64::INFINITY)]),
            (BLOCK, 9, "negative-infinity", &[(600, f64::NEG_INFINITY)]),
            (BLOCK, 10, "stale-equals", &[(600, stale), (600, 5.)]),
        ],
        false,
    )]);
    for (query, range) in [
        ("{pod=~\".*\"}", RangeQuery::new(600, 650, 100)),
        ("{pod=~\".*\"} offset 100ms", RangeQuery::new(700, 700, 100)),
        (
            "{pod=~\".*\"} offset -100ms",
            RangeQuery::new(500, 500, 100),
        ),
        (
            "{pod=~\".*\"} @ 0.7 offset 100ms",
            RangeQuery::new(600, 600, 100),
        ),
        ("{pod=~\".*\"} @ start()", RangeQuery::new(600, 600, 100)),
    ] {
        let range = RangeQuery {
            lookback_ms: 300,
            ..range
        };
        let physical = plan(&source, query, &range).await;
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(2));
        let trial = collect(physical, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            answers(&trial),
            vec![
                (
                    "after-lower".into(),
                    vec![(range.start_ms, (-0f64).to_bits())]
                ),
                ("equals".into(), vec![(range.start_ms, (-0f64).to_bits())]),
                ("nan".into(), vec![(range.start_ms, nan.to_bits())]),
                (
                    "negative-infinity".into(),
                    vec![(range.start_ms, f64::NEG_INFINITY.to_bits())]
                ),
                ("overlap".into(), vec![(range.start_ms, 2f64.to_bits())]),
                (
                    "positive-infinity".into(),
                    vec![(range.start_ms, f64::INFINITY.to_bits())]
                ),
                (
                    "stale-equals".into(),
                    vec![(range.start_ms, 5f64.to_bits())]
                ),
            ],
            "{query}"
        );
        assert_eq!(
            answers(&trial),
            answers(&reference(&source, query, &range, &ctx).await)
        );
    }
    // @ end() resolves the external end (650), not the only grid step (600).
    let range = RangeQuery {
        lookback_ms: 300,
        ..RangeQuery::new(600, 650, 100)
    };
    let physical = plan(&source, "{pod=~\".*\"} @ end()", &range).await;
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(2));
    let trial = collect(physical, ctx.task_ctx()).await.unwrap();
    let actual = answers(&trial);
    assert!(actual.contains(&("overlap".into(), vec![(600, 3f64.to_bits())])));
    assert!(!actual.iter().any(|(label, _)| label == "after-lower"));
    assert_eq!(
        actual,
        answers(&reference(&source, "{pod=~\".*\"} @ end()", &range, &ctx).await)
    );
}

#[tokio::test]
async fn same_id_across_blocks_closes_afresh_and_keeps_empty_rows() {
    let source = Raw(vec![batch(
        &[
            (block(0, 500), 7, "a", &[(400, 1.)]),
            (block(0, 500), 2, "b", &[(400, 4.)]),
            // Every answering block includes its available 200ms reach-back.
            (block(500, 700), 7, "a", &[(400, 1.), (590, 2.)]),
            (block(500, 700), 2, "b", &[(400, 4.)]),
            (block(700, 800), 7, "a", &[(590, 2.), (750, 3.)]),
        ],
        false,
    )]);
    let range = RangeQuery {
        lookback_ms: 200,
        ..RangeQuery::new(600, 750, 150)
    };
    let physical = plan(&source, "{pod=~\".*\"}", &range).await;
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
    let batches = collect(physical, ctx.task_ctx()).await.unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
    assert_eq!(
        batches
            .iter()
            .map(|batch| {
                batch
                    .column_by_name(SAMPLES)
                    .unwrap()
                    .as_list::<i32>()
                    .value_offsets()
                    .windows(2)
                    .filter(|offsets| offsets[0] == offsets[1])
                    .count()
            })
            .sum::<usize>(),
        3
    );
    assert_eq!(
        answers(&batches),
        vec![
            ("a".into(), vec![(600, 2f64.to_bits())]),
            ("a".into(), vec![(750, 3f64.to_bits())]),
        ]
    );
    assert_eq!(
        answers(&batches),
        answers(&reference(&source, "{pod=~\".*\"}", &range, &ctx).await)
    );
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn sample_projection_does_not_retain_or_emit_label_columns_on_any_grid() {
    for binary in [false, true] {
        let source = Raw(vec![batch(
            &[
                (BLOCK, 1, "first-long-label-value", &[(500, 1.), (590, 2.)]),
                (BLOCK, 2, "second-long-label-value", &[(500, 3.), (590, 4.)]),
            ],
            binary,
        )]);
        for (query, range) in [
            ("count({pod=~\".*\"})", RangeQuery::new(600, 600, 1)),
            ("count({pod=~\".*\"})", RangeQuery::new(600, 700, 50)),
            (
                "sum(rate({pod=~\".*\"}[1s]))",
                RangeQuery::new(600, 700, 50),
            ),
        ] {
            let physical = plan(&source, query, &range).await;
            let exec = lower(&physical);
            assert!(!exec.projection.contains(&0));
            assert!(exec.schema().field_with_name(LABELS).is_err());
            let ctx = SessionContext::new();
            let mut owned = private_stream(exec, &ctx, 1);
            owned.update(&source.0[0], 0).unwrap();
            assert!(owned.current.as_ref().unwrap().labels.is_none());
            assert_eq!(owned.current.as_ref().unwrap().label_bytes, 0);
            drop(owned);
            let mut stream = exec.execute(0, ctx.task_ctx()).unwrap();
            let first = stream.next().await.unwrap().unwrap();
            assert_eq!(first.num_rows(), 2);
            assert!(first.column_by_name(LABELS).is_none());
            assert!(stream.next().await.is_none());
            assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
        }
    }
}

#[tokio::test]
async fn reservation_errors_and_cancellation_release_actual_state() {
    let labels: Vec<_> = (0..80).map(|i| format!("long-label-{i}")).collect();
    let samples = [(590, 1.)];
    let rows: Vec<_> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| (BLOCK, i as u64, l.as_str(), &samples[..]))
        .collect();
    let all = batch(&rows, false);
    let source = Raw(vec![all.clone(), all.slice(0, 0)]);
    let cancellation_limit = 2 * all.num_rows() * all.get_array_memory_size();
    for limit in [512, 4096, cancellation_limit] {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(limit)))
            .build_arc()
            .unwrap();
        let ctx =
            SessionContext::new_with_config_rt(SessionConfig::new().with_batch_size(1), runtime);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
        let mut stream = lower(&physical).execute(0, ctx.task_ctx()).unwrap();
        let first = stream.next().await.unwrap();
        if limit < cancellation_limit {
            assert!(first
                .unwrap_err()
                .to_string()
                .contains("Resources exhausted"));
            assert!(stream.next().await.is_none());
            assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
        } else {
            assert_eq!(first.unwrap().num_rows(), 1);
            assert!(ctx.runtime_env().memory_pool.reserved() > 0);
            drop(stream);
            assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
        }
    }
}

#[tokio::test]
async fn one_owned_id_and_label_capture_survive_only_the_current_series() {
    for binary in [false, true] {
        for query in [
            "{pod=~\".*\"}",
            "rate({pod=~\".*\"}[1s])",
            "min_over_time({pod=~\".*\"}[1s])",
            "changes({pod=~\".*\"}[1s])",
        ] {
            let source = Raw(vec![batch(
                &[(BLOCK, 9, "first-long-label-value", &[(590, 1.)])],
                binary,
            )]);
            let physical = plan(&source, query, &RangeQuery::new(600, 800, 50)).await;
            let ctx = SessionContext::new();
            let mut stream = private_stream(lower(&physical), &ctx, 1);
            stream.input_bytes = source.0[0].get_array_memory_size();
            stream.update(&source.0[0], 0).unwrap();
            assert_charged(&stream);
            let labels_ptr = stream.current.as_ref().unwrap().labels.as_ref().unwrap()[0].as_ptr();
            let id_bytes = stream.current.as_ref().unwrap().id.heap_size();
            assert_eq!(id_bytes, if binary { 16 } else { 0 });
            for step in 0..128 {
                let samples = [(591 + step, if step % 2 == 0 { 4. } else { 1. })];
                let input = batch(&[(BLOCK, 9, "first-long-label-value", &samples)], binary);
                stream.input_bytes = input.get_array_memory_size();
                stream.update(&input, 0).unwrap();
                assert_charged(&stream);
                assert_eq!(
                    stream.current.as_ref().unwrap().labels.as_ref().unwrap()[0].as_ptr(),
                    labels_ptr
                );
                assert_eq!(stream.current.as_ref().unwrap().id.heap_size(), id_bytes);
            }
            stream.input_bytes = 0;
            stream.charge(0).unwrap();
            assert!(stream.finish_series().unwrap());
            assert!(stream.current.is_none());
            assert_charged(&stream);
            let output = stream.emit().unwrap();
            stream.release();
            assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
            assert_eq!(
                output
                    .column(0)
                    .as_struct()
                    .column(0)
                    .as_string_view()
                    .value(0),
                "first-long-label-value"
            );
        }
    }
}

/// The samples an output's tail holds.
fn tail_samples(output: &Output) -> usize {
    output.samples.samples_past()
}

// The timestamps and values a series under way holds on the heap: where
// they are, how many, and their capacity.
type Held = (*const i64, *const f64, usize, usize);
fn held(stream: &SeriesStream) -> Option<Held> {
    match &stream.current.as_ref().expect("open series").fold.out {
        state::SingleSeriesSamples::Heap { timestamps, values } => Some((
            timestamps.as_ptr(),
            values.as_ptr(),
            timestamps.len(),
            timestamps.capacity().min(values.capacity()),
        )),
        state::SingleSeriesSamples::Inline(_) => None,
    }
}

/// Within a batch a series fills the sample vectors the one before it
/// left, both as its samples arrive and at its close, and holds none of
/// that series' samples. The vectors go on only where the output has room
/// to lend them, and a full batch hands nothing on.
#[tokio::test]
async fn a_series_fills_the_sample_vectors_of_the_one_before_it() {
    for binary in [false, true] {
        // The sample at 800 answers every step as it arrives.
        let whole: &[(i64, f64)] = &[(590, 1.), (800, 5.)];
        let rows: [Row<'_>; 10] = [
            (BLOCK, 1, "a", whole),
            (BLOCK, 2, "b", whole),
            (BLOCK, 3, "c", whole),
            (BLOCK, 4, "d", whole),
            (BLOCK, 5, "e", whole),
            (BLOCK, 6, "f", &[(590, 2.), (800, 6.)]),
            // One sample at one step, known only at the close.
            (BLOCK, 7, "g", &[(790, 3.)]),
            // Every step is known only at the close.
            (BLOCK, 8, "h", &[(590, 4.)]),
            (BLOCK, 9, "i", &[(590, 8.)]),
            (BLOCK, 10, "j", &[(590, 9.)]),
        ];
        let source = Raw(vec![batch(&rows, binary)]);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 800, 50)).await;
        let ctx = SessionContext::new();
        let mut stream = private_stream(lower(&physical), &ctx, 9);
        let run = |stream: &mut SeriesStream, row: usize| {
            let input = batch(&rows[row..=row], binary);
            stream.input_bytes = input.get_array_memory_size();
            let consumed = stream.update(&input, 0).unwrap();
            assert_charged(stream);
            consumed
        };
        // The room in the output's sample vectors and in its tail, and the
        // room appending alone would have given the vectors.
        let room = |stream: &SeriesStream| {
            let output = stream.output.as_ref().expect("a closed series");
            (
                output.samples.sample_capacity(),
                output.tail().len(),
                output.grown(),
            )
        };

        // Five samples grow eight slots. The first four rows leave the
        // output less room than that, so each of the first five series
        // grows vectors of its own.
        for (row, after) in [None, Some((5, 0, 5)), Some((10, 0, 10)), Some((20, 0, 20))]
            .into_iter()
            .enumerate()
        {
            assert_eq!(run(&mut stream, row), 1);
            assert_eq!(stream.output.as_ref().map(|_| room(&stream)), after);
            let own = held(&stream).expect("five steps answered");
            assert_eq!((own.2, own.3), (5, 8));
        }
        assert_eq!(run(&mut stream, 4), 1);
        assert_eq!(room(&stream), (20, 0, 20));
        let left = held(&stream).expect("five steps answered");
        assert_eq!((left.2, left.3), (5, 8));

        // The fifth row doubles the output, which now has fifteen slots to
        // spare and keeps eight fewer. The sixth series answers its five
        // steps into the fifth's vectors as its samples arrive.
        assert_eq!(run(&mut stream, 5), 1);
        assert_eq!(room(&stream), (32, 0, 40));
        assert_eq!(held(&stream), Some(left));

        // The seventh starts in them with no sample yet. Its one sample goes
        // into them at its close, and the eighth starts in them again.
        let empty = Some((left.0, left.1, 0, left.3));
        assert_eq!(run(&mut stream, 6), 1);
        assert_eq!(held(&stream), empty);
        assert_eq!(run(&mut stream, 7), 1);
        assert_eq!(held(&stream), empty);
        assert_eq!(room(&stream), (32, 0, 40));

        // The eighth row needs the room that was lent. The output's vectors
        // stay as they are: one of the row's samples fills them, the other
        // four go to a tail of those eight slots, and the ninth series
        // starts with no vectors.
        assert_eq!(run(&mut stream, 8), 1);
        assert_eq!(room(&stream), (32, 8, 40));
        assert_eq!(tail_samples(stream.output.as_ref().unwrap()), 4);
        assert_eq!(held(&stream), None);

        // The ninth row doubles the room and fills the batch: the output
        // takes the tail's samples into vectors sized for exactly the
        // batch's forty-one, the tenth series waits, and nothing of the
        // ninth is kept or charged.
        assert_eq!(run(&mut stream, 9), 0);
        assert_eq!(room(&stream), (41, 0, 80));
        assert!(stream.output_ready && stream.current.is_none());
        let mut expected: Vec<_> = ["a", "b", "c", "d", "e"]
            .into_iter()
            .map(|pod| (pod.to_owned(), step_answers(600, 1., 5.)))
            .collect();
        expected.extend([
            ("f".to_owned(), step_answers(600, 2., 6.)),
            ("g".to_owned(), vec![(800, 3f64.to_bits())]),
            ("h".to_owned(), step_answers(600, 4., 4.)),
            ("i".to_owned(), step_answers(600, 8., 8.)),
        ]);
        assert_eq!(answers(&[stream.emit().unwrap()]), expected);
        assert_charged(&stream);

        // The first series of the next batch starts with none.
        assert_eq!(run(&mut stream, 9), 1);
        assert_eq!(held(&stream), None);
        assert!(stream.finish_series().unwrap());
        assert_eq!(
            answers(&[stream.emit().unwrap()]),
            [("j".to_owned(), step_answers(600, 9., 9.))]
        );
        assert_charged(&stream);
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

// The steps a series of these tests answers: `early` at each step from
// `from` up to 800, where it answers `last`.
fn step_answers(from: i64, early: f64, last: f64) -> Vec<(i64, u64)> {
    let mut steps: Vec<_> = (from..800)
        .step_by(50)
        .map(|t| (t, early.to_bits()))
        .collect();
    steps.push((800, last.to_bits()));
    steps
}

// How a batch of the tests below goes out: full by its row budget, at
// the end of its block, at the end of the input, or with a series still
// under way, as when the input is pending.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ending {
    Rows,
    Block,
    Input,
    UnderWay,
}

// Feeds `rows` one at a time to a stream whose batches hold `rows.len()`
// rows for `Ending::Rows` and any number otherwise, brings the batch to its
// ending, and returns the stream with that batch ready to go out.
async fn stream_at_ending(
    rows: &[Row<'_>],
    range: &RangeQuery,
    binary: bool,
    ending: Ending,
    ctx: &SessionContext,
) -> SeriesStream {
    let source = Raw(vec![batch(rows, binary)]);
    let physical = plan(&source, "{pod=~\".*\"}", range).await;
    let batch_size = if ending == Ending::Rows {
        rows.len()
    } else {
        100
    };
    let mut stream = private_stream(lower(&physical), ctx, batch_size);
    for row in 0..rows.len() {
        let input = batch(&rows[row..=row], binary);
        stream.input_bytes = input.get_array_memory_size();
        assert_eq!(stream.update(&input, 0).unwrap(), 1);
        assert_charged(&stream);
        // The batch is used up and dropped, as in `poll_inner`.
        stream.input_bytes = 0;
        stream.charge(0).unwrap();
    }
    match ending {
        // The next series finds the batch full, or its block another one.
        Ending::Rows | Ending::Block => {
            let next = if ending == Ending::Rows {
                BLOCK
            } else {
                block(1_000, 2_000)
            };
            let input = batch(&[(next, 99, "next", &[(590, 8.)])], binary);
            stream.input_bytes = input.get_array_memory_size();
            assert_eq!(stream.update(&input, 0).unwrap(), 0);
            assert!(stream.output_ready && stream.current.is_none());
        }
        Ending::Input => {
            assert!(stream.finish_series().unwrap());
            assert!(stream.current.is_none());
        }
        Ending::UnderWay => assert!(stream.current.is_some()),
    }
    assert_charged(&stream);
    stream
}

/// The row that fills a batch, or ends a block or the input, and that the
/// output's vectors have no room for, is appended to them sized once for
/// exactly the batch's samples, the rows of a tail with it: a tail would be
/// emptied as the batch goes out.
#[tokio::test]
async fn the_last_row_of_a_batch_is_appended_to_vectors_sized_for_the_batch() {
    let whole: &[(i64, f64)] = &[(590, 1.), (800, 5.)];
    // Six rows of five samples leave two of the thirty-two slots the output
    // kept when it lent eight. The seventh row's one sample fits, and the
    // eighth, of five, is the first to need what was lent. Or the seventh's
    // three need it, with the eighth series still to come, and wait in a
    // tail that the eighth row finds.
    for (seventh, steps_from, tail, total) in [(790, 800, 0, 36), (690, 700, 8, 38)] {
        for (binary, ending) in [
            (false, Ending::Rows),
            (true, Ending::Rows),
            (false, Ending::Block),
            (false, Ending::Input),
        ] {
            let waits = [(seventh, 3.)];
            let rows: [Row<'_>; 8] = [
                (BLOCK, 1, "a", whole),
                (BLOCK, 2, "b", whole),
                (BLOCK, 3, "c", whole),
                (BLOCK, 4, "d", whole),
                (BLOCK, 5, "e", whole),
                (BLOCK, 6, "f", &[(590, 2.), (800, 6.)]),
                (BLOCK, 7, "g", &waits),
                (BLOCK, 8, "h", &[(590, 4.), (800, 7.)]),
            ];
            let ctx = SessionContext::new();
            let range = RangeQuery::new(600, 800, 50);
            // What the eighth row finds, its series still under way.
            let stream = stream_at_ending(&rows, &range, binary, Ending::UnderWay, &ctx).await;
            let output = stream.output.as_ref().unwrap();
            assert_eq!(
                (output.samples.sample_capacity(), output.tail().len()),
                (32, tail)
            );
            drop(stream);

            let mut stream = stream_at_ending(&rows, &range, binary, ending, &ctx).await;
            let output = stream.output.as_ref().unwrap();
            assert_eq!(
                (
                    output.samples.sample_capacity(),
                    output.tail().len(),
                    output.grown()
                ),
                (total, 0, 40),
                "{ending:?}"
            );
            assert_eq!(output.sample_count(), total);

            let out = stream.emit().unwrap();
            assert_charged(&stream);
            let samples = out.column_by_name(SAMPLES).unwrap().as_list::<i32>();
            for child in samples.values().as_struct().columns() {
                assert_eq!(child.to_data().buffers()[0].capacity(), total * 8);
            }
            let mut expected: Vec<_> = ["a", "b", "c", "d", "e"]
                .into_iter()
                .map(|pod| (pod.to_owned(), step_answers(600, 1., 5.)))
                .collect();
            expected.extend([
                ("f".to_owned(), step_answers(600, 2., 6.)),
                ("g".to_owned(), step_answers(steps_from, 3., 3.)),
                ("h".to_owned(), step_answers(600, 4., 7.)),
            ]);
            assert_eq!(answers(&[out]), expected, "{ending:?}");
            stream.release();
            assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
        }
    }
}

/// The row that fills a batch, or ends a block or the input, leaves the
/// output as it is where the output's vectors hold it: no room is given up
/// for vectors that no series will fill.
#[tokio::test]
async fn the_last_row_of_a_batch_that_fits_leaves_the_output_as_it_is() {
    for (binary, ending) in [
        (false, Ending::Rows),
        (true, Ending::Rows),
        (false, Ending::Block),
        (false, Ending::Input),
    ] {
        // Forty-one samples, eight and sixteen. The second row doubles the
        // room to eighty-two slots and its eight go on, so the vectors
        // keep seventy-four. The third series grows them to sixteen, which
        // a series after it could be handed only from vectors of sixty-six.
        let rows: [Row<'_>; 3] = [
            (BLOCK, 1, "a", &[(590, 1.)]),
            (BLOCK, 2, "b", &[(765, 2.)]),
            (BLOCK, 3, "c", &[(725, 3.)]),
        ];
        let ctx = SessionContext::new();
        let range = RangeQuery::new(600, 800, 5);
        let room = |stream: &SeriesStream| {
            let output = stream.output.as_ref().unwrap();
            (
                output.samples.sample_capacity(),
                output.tail().len(),
                output.grown(),
                output.sample_count(),
            )
        };
        // What the third row finds, its series still under way.
        let stream = stream_at_ending(&rows, &range, binary, Ending::UnderWay, &ctx).await;
        assert_eq!(room(&stream), (74, 0, 82, 49));
        drop(stream);

        let mut stream = stream_at_ending(&rows, &range, binary, ending, &ctx).await;
        assert_eq!(room(&stream), (74, 0, 82, 65), "{ending:?}");

        let out = stream.emit().unwrap();
        assert_charged(&stream);
        let samples = out.column_by_name(SAMPLES).unwrap().as_list::<i32>();
        for child in samples.values().as_struct().columns() {
            assert_eq!(child.to_data().buffers()[0].capacity(), 74 * 8);
        }
        let counts: Vec<_> = answers(&[out])
            .into_iter()
            .map(|(pod, steps)| (pod, steps.len(), steps[0].0, steps[0].1))
            .collect();
        assert_eq!(
            counts,
            [
                ("a".to_owned(), 41, 600, 1f64.to_bits()),
                ("b".to_owned(), 8, 765, 2f64.to_bits()),
                ("c".to_owned(), 16, 725, 3f64.to_bits()),
            ]
        );
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

/// A batch that goes out while its tail holds rows, as with a series under
/// way and the input pending, takes them into buffers that hold exactly its
/// samples, and its answers are those of a batch that never had a tail.
#[tokio::test]
async fn a_batch_goes_out_with_the_rows_in_its_tail() {
    for binary in [false, true] {
        let whole: &[(i64, f64)] = &[(590, 1.), (800, 5.)];
        // The seventh row's three samples need the room the output lent,
        // with the eighth series still to come.
        let rows: [Row<'_>; 8] = [
            (BLOCK, 1, "a", whole),
            (BLOCK, 2, "b", whole),
            (BLOCK, 3, "c", whole),
            (BLOCK, 4, "d", whole),
            (BLOCK, 5, "e", whole),
            (BLOCK, 6, "f", &[(590, 2.), (800, 6.)]),
            (BLOCK, 7, "g", &[(690, 3.)]),
            (BLOCK, 8, "h", &[(590, 4.), (800, 7.)]),
        ];
        let ctx = SessionContext::new();
        let range = RangeQuery::new(600, 800, 50);
        let mut stream = stream_at_ending(&rows, &range, binary, Ending::UnderWay, &ctx).await;
        let output = stream.output.as_ref().unwrap();
        assert_eq!(
            (output.samples.sample_capacity(), output.tail().len()),
            (32, 8)
        );
        // One of the seventh row's samples waits in the tail.
        assert_eq!((output.sample_count(), tail_samples(output)), (33, 1));
        // The series under way grew its own vectors: none went on from the
        // row that waits.
        let own = held(&stream).expect("five steps answered");
        assert_eq!((own.2, own.3), (5, 8));

        let out = stream.emit().unwrap();
        assert_charged(&stream);
        let samples = out.column_by_name(SAMPLES).unwrap().as_list::<i32>();
        assert_eq!(samples.values().len(), 33);
        for child in samples.values().as_struct().columns() {
            assert_eq!(child.to_data().buffers()[0].capacity(), 33 * 8);
        }
        let mut expected: Vec<_> = ["a", "b", "c", "d", "e"]
            .into_iter()
            .map(|pod| (pod.to_owned(), step_answers(600, 1., 5.)))
            .collect();
        expected.extend([
            ("f".to_owned(), step_answers(600, 2., 6.)),
            ("g".to_owned(), step_answers(700, 3., 3.)),
        ]);
        assert_eq!(answers(&[out]), expected);
        // The series under way is as it was, and its row follows.
        assert_eq!(held(&stream), Some(own));
        assert!(stream.finish_series().unwrap());
        let last = ("h".to_owned(), step_answers(600, 4., 7.));
        assert_eq!(answers(&[stream.emit().unwrap()]), [last]);
        assert_charged(&stream);
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

/// Within a batch a series writes its label values over the strings the
/// one before it left, each resized to exactly its value's bytes, so it
/// holds what an owned copy of its values would. The series here have one
/// sample and no vectors, so their strings go on alone.
#[tokio::test]
async fn a_series_writes_its_label_values_over_strings_resized_to_fit_them() {
    let long = "first-long-label-value";
    let other = "other-long-label-value";
    for binary in [false, true] {
        let rows: [Row<'_>; 4] = [
            (BLOCK, 1, long, &[(590, 1.)]),
            (BLOCK, 2, other, &[(590, 2.)]),
            (BLOCK, 3, "b", &[(590, 3.)]),
            (BLOCK, 4, "c", &[(590, 4.)]),
        ];
        let source = Raw(vec![batch(&rows, binary)]);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 50)).await;
        let ctx = SessionContext::new();
        let mut stream = private_stream(lower(&physical), &ctx, 8);
        let run = |stream: &mut SeriesStream, row: usize| {
            let input = batch(&rows[row..=row], binary);
            stream.input_bytes = input.get_array_memory_size();
            assert_eq!(stream.update(&input, 0).unwrap(), 1);
            assert_charged(stream);
        };
        let label = |stream: &SeriesStream| {
            let strings = stream.current.as_ref().unwrap().labels.as_ref().unwrap();
            assert_eq!(strings.len(), 1);
            (
                strings[0].clone(),
                strings[0].as_ptr(),
                strings[0].capacity(),
            )
        };

        // A stream's first series holds what an owned copy would.
        run(&mut stream, 0);
        let (value, pointer, capacity) = label(&stream);
        assert_eq!((value.as_str(), capacity), (long, long.len()));

        // A value of the same length goes into that string.
        run(&mut stream, 1);
        assert_eq!(label(&stream), (other.to_owned(), pointer, capacity));

        // For a shorter one the string shrinks, and nothing of the long
        // one stays with the series.
        run(&mut stream, 2);
        let (value, pointer, capacity) = label(&stream);
        assert_eq!((value.as_str(), capacity), ("b", 1));

        // The first two rows go out with the third series under way, which
        // has nothing to give back.
        let output = stream.emit().unwrap();
        let pods = output.column(0).as_struct().column(0).as_string_view();
        assert_eq!(pods.iter().collect::<Vec<_>>(), [Some(long), Some(other)]);
        assert_eq!(label(&stream), ("b".to_owned(), pointer, capacity));
        assert_charged(&stream);

        run(&mut stream, 3);
        assert_eq!(label(&stream), ("c".to_owned(), pointer, capacity));
        assert!(stream.finish_series().unwrap());
        let output = stream.emit().unwrap();
        let pods = output.column(0).as_struct().column(0).as_string_view();
        assert_eq!(pods.iter().collect::<Vec<_>>(), [Some("b"), Some("c")]);
        assert_charged(&stream);
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

/// A finished series hands on its label strings, and its sample vectors
/// with them where the output has room for those. Where it has none the
/// vectors are freed and uncharged before the next series opens, as they
/// are where nothing is handed on. A projection that drops the labels has
/// none to hand on.
#[tokio::test]
async fn a_finished_series_hands_on_its_label_strings_and_the_vectors_the_output_has_room_for() {
    let whole: &[(i64, f64)] = &[(590, 1.), (800, 5.)];
    let pods = ["first", "second", "third", "fourth", "fifth", "sixth"];
    let rows: Vec<Row<'_>> = pods
        .iter()
        .enumerate()
        .map(|(id, pod)| (BLOCK, id as u64 + 1, *pod, whole))
        .collect();
    let source = Raw(vec![batch(&rows, false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 800, 50)).await;
    let base = lower(&physical);
    for labelled in [true, false] {
        let mut exec = SeriesEvalExec::try_new(base.input.clone(), base.kernel, base.grid).unwrap();
        if !labelled {
            exec = exec.with_projection(vec![]).unwrap();
        }
        let ctx = SessionContext::new();
        let mut stream = private_stream(&exec, &ctx, 8);
        // What comes back from the close of each series, as the capacity of
        // each label string and of the vectors a series opened with them
        // holds.
        let mut handed = Vec::new();
        for row in 0..rows.len() {
            let input = batch(&rows[row..=row], false);
            stream.input_bytes = input.get_array_memory_size();
            if row != 0 {
                let spare = stream
                    .finish_series_budgeted(&mut WorkBudget::new(usize::MAX), true)
                    .unwrap()
                    .expect("a row that fits the batch");
                let strings: Vec<_> = spare
                    .labels
                    .iter()
                    .map(|label| (label.as_str().to_owned(), label.capacity()))
                    .collect();
                let context = &stream.block.as_ref().unwrap().context;
                let vectors = state::SeriesFold::with_spare(context, spare.samples)
                    .out
                    .capacity();
                if vectors == 0 {
                    // No vectors came on: the series is uncharged already,
                    // its label strings too.
                    assert_charged(&stream);
                }
                handed.push((strings, vectors));
            }
            assert_eq!(stream.update(&input, 0).unwrap(), 1);
            assert_charged(&stream);
        }
        // Five samples grow eight slots, which the output has room to lend
        // only once the fifth row has doubled it to forty.
        let expected: Vec<_> = pods[..5]
            .iter()
            .zip([0, 0, 0, 0, 8])
            .map(|(pod, vectors)| {
                let strings = if labelled {
                    vec![((*pod).to_owned(), pod.len())]
                } else {
                    vec![]
                };
                (strings, vectors)
            })
            .collect();
        assert_eq!(handed, expected);
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

/// A sealed series that a full batch holds back gives back what it was
/// handed and would not have grown when that batch goes out: the output
/// that lent it goes with the batch, so the vectors of a long series do not
/// stay charged beside every batch of the block.
#[tokio::test]
async fn a_series_held_back_by_a_full_batch_keeps_only_its_own_samples() {
    // Ten series of 100,000 samples, then one of 60,000 that does not fit
    // the batch with them.
    const STEPS: i64 = 100_000;
    const SHORT: i64 = 60_000;
    assert!(10 * STEPS as usize <= BATCH_SAMPLES);
    assert!((10 * STEPS + SHORT) as usize > BATCH_SAMPLES);
    let span = block(0, 200_000);
    let long: &[(i64, f64)] = &[(0, 1.)];
    let pods = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];
    let mut rows: Vec<Row<'_>> = pods
        .iter()
        .enumerate()
        .map(|(id, pod)| (span, id as u64 + 1, *pod, long))
        .collect();
    let short = [(STEPS - SHORT, 4.)];
    rows.push((span, 11, "k", &short));
    let source = Raw(vec![batch(&rows, false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(0, STEPS - 1, 1)).await;
    let ctx = SessionContext::new();
    let mut stream = private_stream(lower(&physical), &ctx, 8192);
    stream.input_bytes = source.0[0].get_array_memory_size();
    assert_eq!(stream.update(&source.0[0], 0).unwrap(), 11);
    assert_charged(&stream);

    // The ninth row doubled the output, which lent the ninth series'
    // vectors on. The eleventh holds them after the tenth, and its samples
    // do not fit the batch.
    let handed = (STEPS as usize).next_power_of_two();
    let output = stream.output.as_ref().unwrap();
    assert_eq!(
        (output.samples.sample_capacity(), output.grown()),
        (1_600_000 - handed, 1_600_000)
    );
    assert!(!stream.finish_series().unwrap());
    assert!(stream.output_ready);
    let (.., filled, capacity) = held(&stream).expect("handed vectors");
    assert_eq!((filled, capacity), (SHORT as usize, handed));

    let first = stream.emit().unwrap();
    assert_eq!(first.num_rows(), 10);
    for offsets in first.column(1).as_list::<i32>().value_offsets().windows(2) {
        assert_eq!(i64::from(offsets[1] - offsets[0]), STEPS);
    }
    // What it would hold had it grown them: the next power of two.
    let (.., filled, capacity) = held(&stream).expect("its own samples");
    assert_eq!((filled, capacity), (SHORT as usize, 65_536));
    assert_charged(&stream);

    assert!(stream.finish_series().unwrap());
    let last = answers(&[stream.emit().unwrap()]);
    assert_eq!(last.len(), 1);
    let (pod, samples) = &last[0];
    assert_eq!((pod.as_str(), samples.len()), ("k", SHORT as usize));
    assert_eq!(samples[0], (STEPS - SHORT, 4f64.to_bits()));
    assert_eq!(samples[SHORT as usize - 1], (STEPS - 1, 4f64.to_bits()));
    stream.release();
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

/// A batch that reaches its sample budget with a row is full with it: it
/// goes out before the next series opens, and that row takes the room the
/// output lent in the output's own vectors.
#[tokio::test]
async fn a_batch_full_by_its_samples_goes_out_before_the_next_series_opens() {
    // Sixteen series of 65,536 samples are the budget exactly.
    const STEPS: i64 = 65_536;
    assert_eq!(16 * STEPS as usize, BATCH_SAMPLES);
    let span = block(0, 200_000);
    let whole: &[(i64, f64)] = &[(0, 1.)];
    let rows: Vec<Row<'_>> = (1..=17).map(|id| (span, id, "a", whole)).collect();
    let source = Raw(vec![batch(&rows, false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(0, STEPS - 1, 1)).await;
    let ctx = SessionContext::new();
    let mut stream = private_stream(lower(&physical), &ctx, 8192);
    stream.input_bytes = source.0[0].get_array_memory_size();
    // The seventeenth series closes the sixteenth and is not opened.
    assert_eq!(stream.update(&source.0[0], 0).unwrap(), 16);
    assert!(stream.output_ready && stream.current.is_none());
    assert_charged(&stream);
    let output = stream.output.as_ref().unwrap();
    assert_eq!(
        (output.samples.sample_capacity(), output.tail().len()),
        (BATCH_SAMPLES, 0)
    );
    let first = stream.emit().unwrap();
    assert_eq!(first.num_rows(), 16);
    assert_charged(&stream);

    assert_eq!(stream.update(&source.0[0], 16).unwrap(), 17);
    assert!(stream.finish_series().unwrap());
    let last = stream.emit().unwrap();
    let samples = last.column_by_name(SAMPLES).unwrap().as_list::<i32>();
    assert_eq!(
        (last.num_rows(), samples.values().len()),
        (1, STEPS as usize)
    );
    stream.release();
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

/// A finished series hands its buffers only to a next series of its
/// block. Closed at a block edge or with nothing after it, it is freed at
/// once and the charge follows, so a batch's arrays are not built beside a
/// series that is gone. That holds for the first series of a batch, whose
/// vectors the output has no room for, and for the fifth, whose vectors a
/// series after it in the block would be handed.
#[tokio::test]
async fn a_series_with_no_successor_in_its_block_is_freed_and_uncharged_at_once() {
    let whole: &[(i64, f64)] = &[(590, 1.), (800, 5.)];
    let pods = [
        "first-long-label-value",
        "second",
        "third",
        "fourth",
        "fifth",
    ];
    for last in [0, 4] {
        let mut rows: Vec<Row<'_>> = pods[..=last]
            .iter()
            .enumerate()
            .map(|(id, pod)| (BLOCK, id as u64 + 1, *pod, whole))
            .collect();
        rows.push((block(1_000, 2_000), 9, "b", &[(1_590, 2.)]));
        let source = Raw(vec![batch(&rows, false)]);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 1_800, 50)).await;
        let ctx = SessionContext::new();

        // What a series after it in the block would be handed.
        let mut stream = private_stream(lower(&physical), &ctx, 8);
        let input = batch(&rows[..=last], false);
        stream.input_bytes = input.get_array_memory_size();
        assert_eq!(stream.update(&input, 0).unwrap(), last + 1);
        let spare = stream
            .finish_series_budgeted(&mut WorkBudget::new(usize::MAX), true)
            .unwrap()
            .expect("a row that fits the batch");
        let context = &stream.block.as_ref().unwrap().context;
        let vectors = state::SeriesFold::with_spare(context, spare.samples)
            .out
            .capacity();
        assert_eq!(vectors != 0, last == 4);
        stream.release();

        // At a block edge the row of the next block waits for the batch.
        let mut stream = private_stream(lower(&physical), &ctx, 8);
        let input = batch(&rows, false);
        stream.input_bytes = input.get_array_memory_size();
        assert_eq!(stream.update(&input, 0).unwrap(), last + 1);
        assert!(stream.output_ready && stream.current.is_none());
        assert_charged(&stream);
        stream.release();

        // Closed with no row after it, as the end of the input closes it.
        let mut stream = private_stream(lower(&physical), &ctx, 8);
        let input = batch(&rows[..=last], false);
        stream.input_bytes = input.get_array_memory_size();
        assert_eq!(stream.update(&input, 0).unwrap(), last + 1);
        assert!(held(&stream).is_some());
        assert!(stream.finish_series().unwrap());
        assert!(!stream.output_ready && stream.current.is_none());
        assert_charged(&stream);
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

/// A batch can go out while a series is still being filled, when the input
/// is not ready. That series gives back what it was handed like a sealed
/// one: it keeps what it would have grown for the samples it has written
/// and a single sample goes back inline, so the capacity a longer series
/// left it is not charged beside this batch and the ones after it.
#[tokio::test]
async fn a_series_under_way_keeps_only_its_own_samples_when_a_batch_goes_out() {
    const LAST: i64 = 50_600;
    let span = block(0, 60_000);
    // The sample at `early` answers the steps up to it as it arrives.
    for (early, written) in [(600, 1), (650, 2)] {
        let first = [(590, 2.), (early, 3.)];
        let rows: [Row<'_>; 4] = [
            // 1,001 steps, then the last 201 of them.
            (span, 1, "a", &[(590, 1.)]),
            (span, 2, "b", &[(LAST - 10_010, 5.)]),
            (span, 3, "c", &first),
            (span, 3, "c", &[(LAST, 7.)]),
        ];
        let source = Raw(vec![batch(&rows, false)]);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, LAST, 50)).await;
        let ctx = SessionContext::new();
        let mut stream = private_stream(lower(&physical), &ctx, 8);
        let run = |stream: &mut SeriesStream, row: usize| {
            let input = batch(&rows[row..=row], false);
            stream.input_bytes = input.get_array_memory_size();
            assert_eq!(stream.update(&input, 0).unwrap(), 1);
            assert_charged(stream);
        };

        // The second row doubles the output past the first, so the third
        // series starts in the 256 slots the second grew.
        run(&mut stream, 0);
        run(&mut stream, 1);
        run(&mut stream, 2);
        let output = stream.output.as_ref().unwrap();
        assert_eq!(
            (output.samples.sample_capacity(), output.grown()),
            (2_002 - 256, 2_002)
        );
        let kept = held(&stream).map(|(.., filled, capacity)| (filled, capacity));
        assert_eq!(kept, Some((written, 256)));

        // The first two rows go out with the third series under way.
        assert_eq!(stream.emit().unwrap().num_rows(), 2);
        let kept = held(&stream).map(|(.., filled, capacity)| (filled, capacity));
        assert_eq!(kept, (written > 1).then_some((written, written)));
        assert_charged(&stream);

        // It goes on from what it kept.
        run(&mut stream, 3);
        assert!(stream.finish_series().unwrap());
        let mut steps: Vec<_> = (600..LAST)
            .step_by(50)
            .map(|t| (t, (if t < early { 2f64 } else { 3. }).to_bits()))
            .collect();
        steps.push((LAST, 7f64.to_bits()));
        assert_eq!(
            answers(&[stream.emit().unwrap()]),
            [("c".to_owned(), steps)]
        );
        stream.release();
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

/// What an output keeps of its room, a size or a tail, takes two words: a
/// tail is its slots and nothing beside them, in the stream or on the heap.
#[test]
fn an_outputs_room_takes_two_words() {
    assert_eq!(
        std::mem::size_of::<Room>(),
        2 * std::mem::size_of::<usize>()
    );
}

// What a series of `count` samples holds on the heap had it grown its
// vectors from nothing: none for one sample or fewer, else the doubling
// from two.
fn grown_alone(count: usize) -> usize {
    if count < 2 {
        0
    } else {
        count.next_power_of_two()
    }
}

/// What lending is for. An output that hands vectors on never holds, with
/// them, more than an output that appends the same rows and hands nothing
/// on, and a series whose vectors it cannot take holds no more than it
/// would have grown.
#[test]
fn an_output_and_the_vectors_it_lent_hold_no_more_than_appending_alone() {
    // A closing series of `count` samples numbered from `first`: in the
    // `spare` slots it was handed where they hold it, else in what it grew.
    fn series(count: usize, spare: usize, first: i64) -> state::SingleSeriesSamples {
        let capacity = if spare >= count {
            spare
        } else {
            grown_alone(count)
        };
        if capacity == 0 {
            return state::SingleSeriesSamples::Inline(
                (count == 1).then_some((first, first as f64)),
            );
        }
        let (mut timestamps, mut values) =
            (Vec::with_capacity(capacity), Vec::with_capacity(capacity));
        timestamps.extend(first..first + count as i64);
        values.extend(timestamps.iter().map(|&sample| sample as f64));
        state::SingleSeriesSamples::Heap { timestamps, values }
    }
    // What the last row of a full batch found: room in the vectors, or
    // none, in room that does not rise or that rises with it, each with
    // and without rows in a tail.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Last {
        Fits,
        Sized,
        Merges,
        Rises,
        RisesMerging,
    }
    // Rows whose vectors went on, and the times a buffer was sized: the
    // output's sample vectors by `make_room`, its tail, and the vectors
    // again by appending a row. The batch is `full` with its last row, as
    // one that reached its row or sample budget or the end of its block,
    // or goes out for another reason with a series still to follow.
    fn run(lengths: &[usize], full: bool) -> (usize, usize, usize, usize) {
        drive(lengths, full).0
    }
    fn full(lengths: &[usize]) -> ((usize, usize, usize, usize), Last) {
        let (counts, last) = drive(lengths, true);
        (counts, last.expect("a last row"))
    }
    fn drive(lengths: &[usize], full: bool) -> ((usize, usize, usize, usize), Option<Last>) {
        let mut output = Output::new(BLOCK, &Fields::empty(), false);
        let mut alone = SamplesBuilder::default();
        let (mut spare, mut handed_on) = (0, 0);
        let (mut sized, mut tails, mut appended) = (0, 0, 0);
        let mut last = None;
        for (row, &count) in lengths.iter().enumerate() {
            let follows = !full || row + 1 != lengths.len();
            let total = output.sample_count() + count;
            let mut closing = series(count, spare, output.sample_count() as i64);
            let before = output.samples.sample_capacity();
            let tail = output.tail().len();
            // An output that holds all appending alone had before the row.
            let whole = before == alone.sample_capacity();
            let held = closing.capacity();
            let reached = output.grown();
            let lends = output.make_room(total, &mut closing, follows);
            // A series with no vectors takes no room, wherever its row goes,
            // and nothing goes on from a row that none follows.
            assert!(lends == follows || (!lends && held != 0));
            let made = output.samples.sample_capacity();
            sized += usize::from(made != before);
            let in_tail = output.tail().len();
            tails += usize::from(in_tail != tail && in_tail != 0);
            output.append(&closing);
            assert_eq!(output.sample_count(), total);
            alone.append_samples(&vec![0; count], &vec![0.; count]);
            alone.finish_row();

            // `grown` is the room appending alone has, and vectors, tail and
            // what was handed on together stay within it. Only an output
            // that was whole and lends nothing is left for the row to grow,
            // and the tail is sized before the row, never by it.
            let own = output.samples.sample_capacity();
            let room = own + output.tail().len();
            assert_eq!(output.tail().len(), in_tail);
            // What the stream reserves for the output is its vectors and
            // the tail's slots, and nothing beside them.
            assert_eq!(matches!(output.room, Room::Tail(_)), in_tail != 0);
            assert_eq!(
                output.size().unwrap(),
                output.samples.size() - std::mem::size_of::<SamplesBuilder>() + in_tail * 16
            );
            assert_eq!(output.grown(), alone.sample_capacity());
            assert!(room >= total);
            let lent = if lends { closing.capacity() } else { 0 };
            if !follows {
                // The row that none follows leaves output and series as
                // they were where the vectors hold it. Any other is
                // appended to vectors sized for exactly the batch's
                // samples, the rows of a tail with it, its series having
                // given back what it was handed.
                let found = if total <= before {
                    assert_eq!((made, in_tail, closing.capacity()), (before, 0, held));
                    Last::Fits
                } else {
                    assert_eq!((made, in_tail), (total, 0));
                    assert_eq!(closing.capacity(), grown_alone(count));
                    match (output.grown() != reached, tail != 0) {
                        (false, false) => Last::Sized,
                        (false, true) => Last::Merges,
                        (true, false) => Last::Rises,
                        (true, true) => Last::RisesMerging,
                    }
                };
                last = Some(found);
                assert_eq!(own, made, "appending the row sizes nothing");
            } else if whole && lent == 0 {
                assert_eq!((made, in_tail), (before, 0), "left to the row");
                assert_eq!(own, output.grown());
            } else {
                assert_eq!(own, made, "the row fits the room made for it");
            }
            // The tail is made once, of all the room the vectors lack, and
            // holds samples only once they are full. No vectors go on from
            // a row that waits in it.
            if in_tail != 0 {
                assert!(tail == 0 || tail == in_tail);
                assert_eq!(own + in_tail, alone.sample_capacity());
                assert_ne!(tail_samples(&output), 0);
                assert_eq!(output.samples.sample_room(), 0);
                assert_eq!(lent, 0);
            }
            appended += usize::from(own != made);
            // As the row is copied, the output and the series it came from
            // hold no more than appending alone and a series that grew its
            // own vectors.
            assert!(room + closing.capacity() <= output.grown() + grown_alone(count));
            if lends {
                spare = closing.capacity();
                assert!(room + spare <= output.grown());
                handed_on += usize::from(spare != 0);
            } else {
                spare = 0;
                // A series that another follows gave back what it was
                // handed. One that none follows did so unless the vectors
                // held its row.
                if follows || total > before {
                    assert_eq!(closing.capacity(), grown_alone(count));
                }
                assert!(room <= output.grown());
            }
            // To the byte: what the stream reserves for the output, and
            // what the vectors handed on hold, is within what it reserves
            // for an output that only appends.
            assert!(
                output.size().unwrap() + spare * 16
                    <= alone.size() - std::mem::size_of::<SamplesBuilder>()
            );
        }
        // The batch goes out in vectors that hold exactly its samples where
        // a tail had some of them, and as they are where it had none.
        let (own, in_tail, total) = (
            output.samples.sample_capacity(),
            tail_samples(&output),
            output.sample_count(),
        );
        let grown = output.grown();
        output.close();
        assert!(output.tail().is_empty());
        assert_eq!(output.grown(), grown);
        assert_eq!(
            output.samples.sample_capacity(),
            if in_tail == 0 { own } else { total }
        );
        let rows = output.samples.take_all();
        assert_eq!(rows.len(), lengths.len());
        let ends: Vec<_> = lengths
            .iter()
            .scan(0, |end, count| {
                *end += *count as i32;
                Some(*end)
            })
            .collect();
        assert_eq!(rows.offsets()[1..], ends);
        let (timestamps, values) = series::sample_slices(rows.values().as_struct());
        assert!(timestamps.iter().copied().eq(0..total as i64));
        assert!(values
            .iter()
            .copied()
            .eq((0..total).map(|sample| sample as f64)));
        ((handed_on, sized, tails, appended), last)
    }

    // Equal series: the first four rows leave no room and grow the output
    // by appending. Each doubling after them sizes it once, and a tail
    // holds the rows that need what it lent.
    assert_eq!(run(&[5; 40], false), (30, 4, 3, 3));
    // The same rows going out from the tail, and at the doubling after it.
    assert_eq!(run(&[5; 7], false), (2, 1, 1, 3));
    assert_eq!(run(&[5; 9], false), (3, 2, 1, 3));
    // The same rows where the batch is full with the last of them. The
    // seventh needs room the output lent: the vectors are sized a second
    // time, for it, and no tail is made. The eighth finds the seventh in
    // the tail that row made, and the vectors are sized for both. With the
    // ninth the room rises, and the vectors are sized for the batch. The
    // fortieth fits and hands nothing on.
    assert_eq!(full(&[5; 7]), ((2, 2, 0, 3), Last::Sized));
    assert_eq!(full(&[5; 8]), ((2, 2, 1, 3), Last::Merges));
    assert_eq!(full(&[5; 9]), ((2, 2, 1, 3), Last::RisesMerging));
    assert_eq!(full(&[5; 40]), ((29, 4, 3, 3), Last::Fits));
    // A last row of one sample in the eight slots the seventh handed on: it
    // needs a slot of that room, and gives the eight back first.
    assert_eq!(full(&[5, 5, 5, 5, 5, 5, 2, 1]), ((3, 2, 0, 3), Last::Sized));
    // A last row that fits, from a series whose vectors a next one could
    // be handed only from a smaller output: the output is not sized again.
    assert_eq!(run(&[40, 8, 16], false), (2, 2, 0, 1));
    assert_eq!(full(&[40, 8, 16]), ((1, 1, 0, 1), Last::Fits));
    // A last row that fills the vectors to the slot, in eight slots it was
    // handed for two samples: it keeps them until the caller frees it.
    assert_eq!(full(&[5, 5, 5, 5, 5, 5, 2]), ((2, 1, 0, 3), Last::Fits));
    // A batch of one row holds exactly that row.
    assert_eq!(full(&[7]), ((0, 1, 0, 0), Last::Rises));
    assert_eq!(full(&[0]), ((0, 0, 0, 0), Last::Fits));
    // A long series and a single sample in turn: the single samples carry
    // the long series' vectors to the next one.
    let alternating: Vec<_> = (0..60)
        .map(|row| if row % 2 == 0 { 300 } else { 1 })
        .collect();
    assert_eq!(run(&alternating, false), (52, 4, 3, 2));
    // One long series, then short ones: its row leaves no room, so its
    // vectors go nowhere and the output grows only by appending.
    let long_first: Vec<_> = std::iter::once(5_000).chain([1; 3_000]).collect();
    assert_eq!(run(&long_first, false), (0, 0, 0, 2));
    // Rising from nothing, and lengths with no pattern.
    assert_eq!(run(&(0..200).collect::<Vec<_>>(), false), (183, 17, 11, 2));
    let mixed: Vec<_> = (0..400).map(|row| (row * 7919) % 97).collect();
    assert_eq!(run(&mixed, false), (379, 14, 6, 1));
    // A row that needs the room lent takes all of it: the fifth series'
    // two slots would fit in what its row leaves, and do not go on.
    assert_eq!(run(&[9, 3, 7, 9, 2, 4], false), (2, 2, 1, 1));
    // Vectors smaller than the room the output gave up for the ones before
    // them go on without sizing it: the fifth series' two slots after the
    // second's eight.
    assert_eq!(run(&[40, 8, 3, 14, 2], false), (3, 1, 0, 1));
    // A single sample in vectors its row leaves no room for: the ninth
    // series gives back the eight slots it was handed. The tenth has none,
    // and its row waits in the tail beside the ninth's.
    assert_eq!(run(&[5, 5, 5, 5, 5, 5, 1, 1, 1, 1], false), (4, 1, 1, 3));
    // No vectors to hand on: the output is never sized here.
    assert_eq!(run(&[1; 50], false), (0, 0, 0, 5));
    assert_eq!(run(&[0; 10], false), (0, 0, 0, 0));
    // Whatever the lengths: every bound `run` asserts, row by row, for 500
    // generated batches of series with no samples, one, a few and thousands.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut below = move |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound as u64) as usize
    };
    let mut seen = (0, 0, 0, 0);
    let mut last = [0; 5];
    for _ in 0..500 {
        let lengths: Vec<_> = (0..=below(120))
            .map(|_| match below(8) {
                0 => 0,
                1 => 1,
                2..=4 => below(9),
                5 | 6 => below(300),
                _ => below(5_000),
            })
            .collect();
        let (handed_on, sized, tails, appended) = run(&lengths, false);
        last[full(&lengths).1 as usize] += 1;
        seen = (
            seen.0 + handed_on,
            seen.1 + sized,
            seen.2 + tails,
            seen.3 + appended,
        );
    }
    // Every path is taken many times over: vectors handed on, the output
    // sized for them, rows in a tail, and rows that grow the output.
    assert!(seen.0 > 1_000 && seen.1 > 1_000 && seen.2 > 100 && seen.3 > 100);
    // So is each thing the last row of a full batch can find, with every
    // prefix of 200 batches of short rows going out as a full batch too.
    for _ in 0..200 {
        let lengths: Vec<_> = (0..=below(40)).map(|_| below(9)).collect();
        for end in 1..=lengths.len() {
            last[full(&lengths[..end]).1 as usize] += 1;
        }
    }
    assert!(last.iter().all(|&found| found > 100), "{last:?}");
}

/// Short series carry a long series' vectors to the next long one: the
/// long ones allocate nothing between them, and at no point, with a series
/// just opened in the vectors or closed, do output and vectors hold more
/// than an output that hands nothing on.
#[tokio::test]
async fn short_series_carry_a_long_series_vectors_to_the_next_long_one() {
    const LAST: i64 = 600 + 99 * 50;
    let span = block(0, 6_000);
    // One hundred steps answered as the second sample arrives, and one
    // step known only at the close.
    let long: &[(i64, f64)] = &[(590, 1.), (LAST, 2.)];
    let short: &[(i64, f64)] = &[(LAST - 10, 3.)];
    let lengths: Vec<usize> = [100; 5]
        .into_iter()
        .chain([1; 40])
        .chain([100, 100, 100, 1, 100])
        .collect();
    assert_eq!(lengths.len(), 50);
    let rows: Vec<Row<'_>> = lengths
        .iter()
        .enumerate()
        .map(|(id, &length)| {
            (
                span,
                id as u64 + 1,
                "pod",
                if length == 1 { short } else { long },
            )
        })
        .collect();
    let source = Raw(vec![batch(&rows, false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, LAST, 50)).await;
    let ctx = SessionContext::new();
    let mut stream = private_stream(lower(&physical), &ctx, 8192);
    let mut alone = SamplesBuilder::default();
    let (mut vectors, mut lent) = (Vec::new(), Vec::new());
    for (row, &length) in lengths.iter().enumerate() {
        let input = batch(&rows[row..=row], false);
        stream.input_bytes = input.get_array_memory_size();
        assert_eq!(stream.update(&input, 0).unwrap(), 1);
        assert_charged(&stream);
        if row != 0 {
            let closed = lengths[row - 1];
            alone.append_samples(&vec![0; closed], &vec![0.; closed]);
            alone.finish_row();
        }
        // The series under way holds its own samples, if it is a long one,
        // in vectors it was handed or grew.
        let current = &stream.current.as_ref().unwrap().fold.out;
        let filled = if length == 1 { 0 } else { length };
        assert_eq!(current.len(), filled);
        let room = stream.output.as_ref().map_or(0, |output| {
            output.samples.sample_capacity() + output.tail().len()
        });
        assert!(
            room + current.capacity() <= alone.sample_capacity() + grown_alone(filled),
            "row {row}"
        );
        vectors.push(
            held(&stream).map(|(timestamps, values, _, capacity)| (timestamps, values, capacity)),
        );
        lent.push(
            stream.output.as_ref().map(|output| {
                output.grown() - output.samples.sample_capacity() - output.tail().len()
            }),
        );
    }
    // The first four rows leave the output no room to lend, so each of
    // the first five series grows its own 128 slots.
    assert!(vectors[..5].iter().all(|own| own.unwrap().2 == 128));
    assert_eq!(lent[..5], [None, Some(0), Some(0), Some(0), Some(0)]);
    // The fifth row doubles the output, which lends the fifth series'
    // vectors on. The forty short series and the two long ones after them
    // all sit in those.
    let fifth = vectors[4];
    assert!(vectors[5..=46].iter().all(|handed| *handed == fifth));
    assert!(lent[5..=46].iter().all(|lent| *lent == Some(128)));
    // The second of those long rows needs the room back, so the next
    // series grows its own. Its row doubles the output again, and its
    // vectors go on from there.
    assert_eq!(lent[47..], [Some(0), Some(128), Some(128)]);
    assert_eq!(vectors[47].unwrap().2, 128);
    assert_eq!(vectors[48..], [vectors[47], vectors[47]]);

    assert!(stream.finish_series().unwrap());
    let output = stream.emit().unwrap();
    assert_eq!(output.num_rows(), lengths.len());
    let offsets = output.column(1).as_list::<i32>().value_offsets();
    let emitted: Vec<_> = offsets
        .windows(2)
        .map(|row| (row[1] - row[0]) as usize)
        .collect();
    assert_eq!(emitted, lengths);
    stream.release();
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn native_resource_total_overflow_does_not_grow_the_reservation() {
    let source = Raw(vec![batch(&[(BLOCK, 1, "first", &[(590, 1.)])], true)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let ctx = SessionContext::new();
    let mut stream = private_stream(lower(&physical), &ctx, 1);
    stream.input_bytes = usize::MAX;
    assert!(matches!(
        stream.size().unwrap_err(),
        datafusion::error::DataFusionError::ResourcesExhausted(message)
            if message == "series evaluation memory charge overflow"
    ));
    assert!(stream
        .charge(0)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    stream.input_bytes = 0;
    assert!(stream
        .charge(usize::MAX)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
    stream.input_bytes = source.0[0].get_array_memory_size();
    stream.update(&source.0[0], 0).unwrap();
    let admitted = stream.reservation.size();
    stream.current.as_mut().unwrap().label_bytes = usize::MAX;
    assert!(stream.current.as_ref().unwrap().size().is_err());
    assert!(stream
        .charge(0)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
    assert_eq!(stream.reservation.size(), admitted);
    let later = batch(&[(BLOCK, 1, "first", &[(599, 2.)])], true);
    assert!(stream
        .update(&later, 0)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
    assert_eq!(stream.reservation.size(), admitted);
    stream.release();
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

const KERNEL_NAMES: [&str; 19] = [
    "selector",
    "timestamp",
    "rate",
    "increase",
    "delta",
    "irate",
    "idelta",
    "sum_over_time",
    "avg_over_time",
    "min_over_time",
    "max_over_time",
    "count_over_time",
    "first_over_time",
    "last_over_time",
    "present_over_time",
    "stddev_over_time",
    "stdvar_over_time",
    "changes",
    "resets",
];
// Translate sample timestamps with offsets, but keep evaluated timestamps on
// 650..950. Pinned windows have one binding block that answers all seven steps.
const MODIFIER_BLOCKS: [(&str, i64, Block); 5] = [
    (
        "",
        0,
        Block {
            start_ms: 650,
            end_ms: 951,
        },
    ),
    (
        " offset 1s",
        -1000,
        Block {
            start_ms: -350,
            end_ms: -49,
        },
    ),
    (
        " offset -1s",
        1000,
        Block {
            start_ms: 1650,
            end_ms: 1951,
        },
    ),
    (
        " @ 0.7",
        0,
        Block {
            start_ms: 700,
            end_ms: 701,
        },
    ),
    (
        " @ end() offset 1s",
        -1000,
        Block {
            start_ms: -50,
            end_ms: -49,
        },
    ),
];
fn kernel_query(name: &str, modifier: &str) -> String {
    match name {
        "selector" => format!("{{pod=~\".*\"}}{modifier}"),
        "timestamp" => format!("timestamp({{pod=~\".*\"}}{modifier})"),
        _ => format!("{name}({{pod=~\".*\"}}[1s]{modifier})"),
    }
}

#[tokio::test]
async fn all_kernels_and_multistep_modifiers_match_one_chunk_with_bounded_batches() {
    let stale = f64::from_bits(crate::selector::STALE_NAN_BITS);
    let nan = f64::from_bits(0x7ff8_0000_0000_1234);
    let names: Vec<_> = (0..17).map(|i| format!("pod-{i}")).collect();
    let range = RangeQuery {
        lookback_ms: 1000,
        ..RangeQuery::new(650, 950, 50)
    };
    for binary in [false, true] {
        for (modifier, shift, bounds) in MODIFIER_BLOCKS {
            let first = [(50 + shift, 1.), (200 + shift, -0.), (500 + shift, stale)];
            let second = [(200 + shift, 99.), (600 + shift, 3.), (900 + shift, nan)];
            let rows: Vec<_> = names
                .iter()
                .enumerate()
                .flat_map(|(i, name)| {
                    [
                        (bounds, i as u64, name.as_str(), &first[..]),
                        (bounds, i as u64, name.as_str(), &second[..]),
                    ]
                })
                .collect();
            let all = batch(&rows, binary);
            // Empty batches, unlike empty raw chunks, are legal mid-identity.
            let source = Raw(vec![
                all.slice(0, 1),
                all.slice(0, 0),
                all.slice(1, all.num_rows() - 1),
            ]);
            for name in KERNEL_NAMES {
                let query = kernel_query(name, modifier);
                let physical = plan(&source, &query, &range).await;
                let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(3));
                let expected = reference(&source, &query, &range, &ctx).await;
                let actual = collect(physical, ctx.task_ctx()).await.unwrap();
                assert!(actual.iter().all(|batch| batch.num_rows() <= 3));
                let actual = answers(&actual);
                assert_eq!(actual.len(), names.len(), "binary={binary} query={query}");
                assert!(
                    actual.iter().all(|(_, points)| points.len() == 7),
                    "{query}"
                );
                assert_eq!(actual, answers(&expected), "binary={binary} query={query}");
                assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
            }
        }
    }
}

#[tokio::test]
async fn all_kernels_and_modifiers_have_independent_nonempty_literal_answers() {
    let range = RangeQuery {
        lookback_ms: 1000,
        ..RangeQuery::new(650, 950, 50)
    };
    for binary in [false, true] {
        for (modifier, shift, bounds) in MODIFIER_BLOCKS {
            // These three constant samples stay inside every 1s window. The
            // overlap's 99 must lose to the earlier chunk's 4. No reference
            // executor or numerical sizing helper supplies the expected values.
            let first = [(100 + shift, 4.), (300 + shift, 4.)];
            let second = [(300 + shift, 99.), (600 + shift, 4.)];
            let all = batch(
                &[(bounds, 9, "pod", &first), (bounds, 9, "pod", &second)],
                binary,
            );
            let source = Raw(vec![all.slice(0, 1), all.slice(0, 0), all.slice(1, 1)]);
            for name in KERNEL_NAMES {
                let query = kernel_query(name, modifier);
                let value: f64 = match name {
                    "selector" | "avg_over_time" | "min_over_time" | "max_over_time"
                    | "first_over_time" | "last_over_time" => 4.,
                    "timestamp" => (600 + shift) as f64 / 1000.,
                    "sum_over_time" => 12.,
                    "count_over_time" => 3.,
                    "present_over_time" => 1.,
                    "rate" | "increase" | "delta" | "irate" | "idelta" | "stddev_over_time"
                    | "stdvar_over_time" | "changes" | "resets" => 0.,
                    _ => unreachable!(),
                };
                let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
                let actual = collect(plan(&source, &query, &range).await, ctx.task_ctx())
                    .await
                    .unwrap();
                assert_eq!(
                    answers(&actual),
                    vec![(
                        "pod".into(),
                        (650..=950)
                            .step_by(50)
                            .map(|t| (t, value.to_bits()))
                            .collect(),
                    )],
                    "binary={binary} query={query}"
                );
                assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
            }
        }
    }
}

#[tokio::test]
async fn child_replacement_binds_columns_without_restricting_source_operators() {
    let source = Raw(vec![batch(&[(BLOCK, 1, "a", &[(600, 1.)])], false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    assert!(matches!(
        exec.input_distribution_requirements()
            .per_child_distributions()
            .next(),
        Some(Distribution::UnspecifiedDistribution)
    ));
    assert_eq!(
        exec.required_input_ordering()[0]
            .as_ref()
            .unwrap()
            .first()
            .len(),
        1
    );
    assert_eq!(exec.benefits_from_input_partitioning(), vec![false]);
    assert_eq!(exec.schema().fields().len(), 4);
    assert!(matches!(
        exec.properties().partitioning,
        Partitioning::UnknownPartitioning(1)
    ));
    let input = exec.input.clone();
    let instance =
        Arc::new(SeriesEvalExec::try_new(input.clone(), exec.kernel, exec.grid).unwrap());
    let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
    assert!(instance.clone().replace_children(vec![], options).is_err());
    assert!(instance
        .clone()
        .replace_children(vec![input.clone(), input.clone()], options)
        .is_err());
    let reordered = ProjectionExec::try_new(
        [SERIES_ID, BLOCK_END, SAMPLES, LABELS, BLOCK_START]
            .into_iter()
            .map(|name| {
                (
                    Arc::new(Column::new_with_schema(name, &input.schema()).unwrap())
                        as Arc<dyn PhysicalExpr>,
                    name.to_owned(),
                )
            })
            .collect::<Vec<_>>(),
        input,
    )
    .unwrap();
    let rebuilt = instance
        .replace_children(vec![Arc::new(reordered)], options)
        .unwrap();
    let output = collect(rebuilt, SessionContext::new().task_ctx())
        .await
        .unwrap();
    assert_eq!(
        answers(&output),
        vec![("a".into(), vec![(600, 1f64.to_bits())])]
    );
}

#[tokio::test]
async fn instant_functions_grouping_and_final_duplicate_checks_are_unchanged() {
    use crate::{MemorySeriesSource, Series, SeriesIdEncoding};
    use std::num::NonZeroUsize;
    let rows = vec![
        Series::new(&[("__name__", "a"), ("pod", "p")], vec![590], vec![-0.]).unwrap(),
        Series::new(&[("__name__", "b"), ("pod", "p")], vec![590], vec![-2.]).unwrap(),
    ];
    for id in [SeriesIdEncoding::UInt64, SeriesIdEncoding::FixedSizeBinary] {
        for partitions in [1, 4] {
            let source = MemorySeriesSource::try_new(rows.clone())
                .unwrap()
                .with_ids(id)
                .partitions(NonZeroUsize::new(partitions).unwrap())
                .rows_per_batch(NonZeroUsize::new(1).unwrap());
            let engine = Engine::new();
            let range = RangeQuery::new(600, 650, 100);
            assert_eq!(
                answers(
                    &engine
                        .range_query_async(&source, "count({pod=\"p\"})", &range)
                        .await
                        .unwrap()
                ),
                vec![("".into(), vec![(600, 2f64.to_bits())])]
            );
            assert_eq!(
                answers(
                    &engine
                        .range_query_async(&source, "sum by(pod)({pod=\"p\"})", &range)
                        .await
                        .unwrap()
                ),
                vec![("p".into(), vec![(600, (-2f64).to_bits())])]
            );
            let error = engine
                .range_query_async(&source, "abs({pod=\"p\"})", &range)
                .await
                .unwrap_err();
            assert!(matches!(error, EngineError::Query(_)));
            assert_eq!(error.to_string(), crate::labelset::SAME_LABELSET);
            let result = engine
                .range_query_async(&source, "abs(a)", &range)
                .await
                .unwrap();
            assert_eq!(
                answers(&result),
                vec![("p".into(), vec![(600, 0f64.to_bits())])]
            );
            assert_eq!(series::label_names(&result[0].schema()), ["pod"]);
        }
    }
}

#[tokio::test]
async fn large_finalized_fold_output_exhausts_the_pool_without_emitting() {
    let source = Raw(vec![batch(
        &[(block(0, 200_000), 1, "pod", &[(0, 1.)])],
        false,
    )]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(0, 100_000, 1)).await;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1_000_000)))
        .build_arc()
        .unwrap();
    let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
    let exec = lower(&physical);
    let mut stream = exec.execute(0, ctx.task_ctx()).unwrap();
    assert!(matches!(futures::poll!(stream.next()), Poll::Pending));
    assert!(ctx.runtime_env().memory_pool.reserved() < 10_000);
    let error = stream.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("Resources exhausted"));
    assert_eq!(exec.metrics.clone_inner().output_rows().unwrap(), 0);
    assert!(stream.next().await.is_none());
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn range_results_roll_by_samples_without_whole_block_backing() {
    let span = block(0, 800_000);
    let chunks = [(0, 1.), (699_999, 2.)];
    let source = Raw(vec![batch(
        &[
            (span, 1, "a", &chunks),
            (span, 2, "b", &chunks),
            (span, 3, "c", &chunks),
            (span, 4, "d", &chunks),
        ],
        false,
    )]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(0, 700_000, 1)).await;
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(8192));
    let mut stream = lower(&physical).execute(0, ctx.task_ctx()).unwrap();
    let mut rows = 0;
    let mut batches = 0;
    while let Some(batch) = stream.next().await {
        let batch = batch.unwrap();
        let samples = batch.column(1).as_list::<i32>();
        assert!(samples.values().len() <= BATCH_SAMPLES);
        for column in samples.values().as_struct().columns() {
            // Ordinary Vec builders may retain at most their doubling slack,
            // never the four-series block or another emitted batch's backing.
            assert!(column.to_data().buffers()[0].capacity() <= BATCH_SAMPLES * 2 * 8);
        }
        for offsets in samples.value_offsets().windows(2) {
            assert_eq!(offsets[1] - offsets[0], 300_002);
        }
        rows += batch.num_rows();
        batches += 1;
    }
    assert_eq!(rows, 4);
    assert_eq!(batches, 2);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn canonical_column_pruning_fuses_and_preserves_source_dependencies() {
    let source = Raw(vec![batch(&[(BLOCK, 1, "pod", &[(590, -0.)])], false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    let base: Arc<dyn ExecutionPlan> =
        Arc::new(SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid).unwrap());
    for indices in [
        vec![0, 1],
        vec![1],
        vec![1, 2, 3],
        vec![0],
        vec![2, 3],
        vec![],
    ] {
        let schema = base.schema();
        let expressions = indices.iter().map(|&index| ProjectionExpr {
            expr: Arc::new(Column::new(schema.field(index).name(), index)),
            alias: schema.field(index).name().clone(),
        });
        let projection = ProjectionExec::try_new(expressions, base.clone()).unwrap();
        let fused = base
            .try_swapping_with_projection(&projection)
            .unwrap()
            .unwrap();
        assert!(fused.is::<SeriesEvalExec>());
        assert_eq!(lower(&fused).projection, indices);
        assert_eq!(fused.schema(), projection.schema());
        assert_eq!(fused.children()[0].schema(), base.children()[0].schema());
        assert_eq!(fused.children()[0].schema().fields().len(), 5);
        assert_eq!(
            fused.properties().output_ordering().is_some(),
            indices.contains(&2)
        );
        let ctx = SessionContext::new();
        let actual = collect(fused, ctx.task_ctx()).await.unwrap();
        let expected = collect(Arc::new(projection), ctx.task_ctx()).await.unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual[0].num_rows(), 1);
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

#[tokio::test]
async fn aliases_reordering_and_duplicates_remain_native_with_identical_results_and_metadata() {
    let input = batch(&[(BLOCK, 1, "long-label-value", &[(590, -0.)])], true);
    let metadata = std::collections::HashMap::from([("query".into(), "preserved".into())]);
    let fields: Vec<_> = input
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone().with_metadata(metadata.clone()))
        .collect();
    let input = RecordBatch::try_new(
        Arc::new(Schema::new_with_metadata(fields, metadata.clone())),
        input.columns().to_vec(),
    )
    .unwrap();
    let source = Raw(vec![input]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    let base: Arc<dyn ExecutionPlan> =
        Arc::new(SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid).unwrap());
    for columns in [
        vec![(SAMPLES, 1, "values")],
        vec![(SAMPLES, 1, SAMPLES), (LABELS, 0, LABELS)],
        vec![(SAMPLES, 1, SAMPLES), (SAMPLES, 1, SAMPLES)],
        vec![
            (BLOCK_END, 3, BLOCK_END),
            (SAMPLES, 1, SAMPLES),
            (BLOCK_START, 2, BLOCK_START),
            (LABELS, 0, LABELS),
        ],
        vec![
            (SAMPLES, 1, "values"),
            (BLOCK_START, 2, "start"),
            (SAMPLES, 1, "values_again"),
        ],
    ] {
        let projected = project_columns(base.clone(), &columns);
        assert!(projected.is::<ProjectionExec>());
        let pruned = lower(&projected);
        assert_eq!(
            pruned.projection.contains(&0),
            columns.iter().any(|&(name, _, _)| name == LABELS)
        );
        assert_eq!(pruned.input.schema(), exec.input.schema());
        let native = ProjectionExec::try_new(
            columns.iter().map(|&(name, index, alias)| ProjectionExpr {
                expr: Arc::new(Column::new(name, index)),
                alias: alias.into(),
            }),
            base.clone(),
        )
        .unwrap();
        assert_eq!(projected.schema(), native.schema());
        let ctx = SessionContext::new();
        let batches = collect(projected, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            batches,
            collect(Arc::new(native), ctx.task_ctx()).await.unwrap()
        );
        assert_eq!(batches[0].schema().metadata(), &metadata);
        let sample_indices: Vec<_> = columns
            .iter()
            .enumerate()
            .filter_map(|(index, &(name, _, _))| (name == SAMPLES).then_some(index))
            .collect();
        if sample_indices.len() == 2 {
            assert!(Arc::ptr_eq(
                batches[0].column(sample_indices[0]),
                batches[0].column(sample_indices[1])
            ));
        }
        let (ts, vs) = series::sample_slices(
            batches[0]
                .column(sample_indices[0])
                .as_list::<i32>()
                .values()
                .as_struct(),
        );
        assert_eq!(ts, &[600]);
        assert_eq!(vs[0].to_bits(), (-0f64).to_bits());
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

#[tokio::test]
async fn arbitrary_projection_expressions_remain_native() {
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};

    let source = Raw(vec![batch(&[(BLOCK, 1, "pod", &[(590, 1.)])], false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    let base: Arc<dyn ExecutionPlan> =
        Arc::new(SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid).unwrap());
    let ctx = SessionContext::new();
    for (expr, retained) in [
        (
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))) as Arc<dyn PhysicalExpr>,
            vec![],
        ),
        (
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new(BLOCK_START, 2)),
                Operator::Eq,
                Arc::new(Column::new(BLOCK_END, 3)),
            )) as Arc<dyn PhysicalExpr>,
            vec![2, 3],
        ),
    ] {
        let projection = Arc::new(
            ProjectionExec::try_new(vec![(expr, "expression".into())], base.clone()).unwrap(),
        );
        assert!(base
            .try_swapping_with_projection(&projection)
            .unwrap()
            .is_some());
        let optimized = ProjectionPushdown::new()
            .optimize(
                projection.clone(),
                &datafusion::common::config::ConfigOptions::new(),
            )
            .unwrap();
        assert!(optimized.is::<ProjectionExec>());
        assert_eq!(lower(&optimized).projection, retained);
        assert_eq!(
            collect(optimized, ctx.task_ctx()).await.unwrap(),
            collect(projection, ctx.task_ctx()).await.unwrap()
        );
    }
}

#[test]
fn raw_projection_keeps_selected_field_metadata() {
    use datafusion::physical_expr::projection::ProjectionExprs;
    use datafusion::physical_plan::empty::EmptyExec;

    let pod = Field::new("pod", series::label_type(), false).with_metadata(
        std::collections::HashMap::from([("source".into(), "kept".into())]),
    );
    let mut fields = batch(&[], false).schema().fields().to_vec();
    fields[0] = Arc::new(
        Field::new(
            LABELS,
            DataType::Struct(
                vec![pod.clone(), Field::new("zone", series::label_type(), false)].into(),
            ),
            false,
        )
        .with_metadata(std::collections::HashMap::from([(
            "parent".into(),
            "kept".into(),
        )])),
    );
    let schema = Arc::new(Schema::new(fields));
    let identity = ProjectionExprs::from_indices(&[0, 1, 2, 3, 4], &schema);
    let input = ProjectionExec::try_new(
        identity.iter().cloned(),
        Arc::new(EmptyExec::new(schema.clone())),
    )
    .unwrap();
    let field = ScalarFunctionExpr::try_new(
        get_field(),
        vec![
            Arc::new(Column::new(LABELS, 0)),
            Arc::new(Literal::new(ScalarValue::from("pod"))),
        ],
        &schema,
        Arc::default(),
    )
    .unwrap();
    let request = ProjectionExpr {
        expr: Arc::new(field),
        alias: "key".into(),
    };
    let input: Arc<dyn ExecutionPlan> = Arc::new(input);
    for (requests, children) in [(vec![request], vec![pod]), (vec![], vec![])] {
        let narrowed = project_raw_input(input.clone(), &requests, &schema)
            .unwrap()
            .unwrap();
        let expected = schema
            .field(0)
            .clone()
            .with_data_type(DataType::Struct(children.into()));
        assert_eq!(narrowed.schema().field(0), &expected);
    }
}

#[tokio::test]
async fn nested_projections_preserve_name_binding_child_replacement_and_optimizer_fixpoint() {
    let source = Raw(vec![batch(&[(BLOCK, 1, "pod", &[(590, -0.)])], true)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    let base: Arc<dyn ExecutionPlan> =
        Arc::new(SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid).unwrap());
    let pruned = project_columns(
        base,
        &[(SAMPLES, 1, SAMPLES), (BLOCK_START, 2, BLOCK_START)],
    );
    let presented = project_columns(
        pruned,
        &[
            (BLOCK_START, 1, "start"),
            (SAMPLES, 0, "values"),
            (SAMPLES, 0, "again"),
        ],
    );
    let nested: Arc<dyn ExecutionPlan> = Arc::new(
        ProjectionExec::try_new(
            vec![(
                Arc::new(Column::new("again", 2)) as Arc<dyn PhysicalExpr>,
                "result".into(),
            )],
            presented,
        )
        .unwrap(),
    );
    let expected_schema = nested.schema();
    let ctx = SessionContext::new();
    let expected = collect(nested.clone(), ctx.task_ctx()).await.unwrap();
    let optimizer = ProjectionPushdown::new();
    let config = datafusion::common::config::ConfigOptions::new();
    let mut optimized = optimizer.optimize(nested, &config).unwrap();
    let shape = displayable(optimized.as_ref()).indent(true).to_string();
    for _ in 0..4 {
        optimized = optimizer.optimize(optimized, &config).unwrap();
        assert_eq!(
            displayable(optimized.as_ref()).indent(true).to_string(),
            shape
        );
        assert!(optimized.is::<ProjectionExec>());
        assert_eq!(optimized.schema(), expected_schema);
        assert_eq!(lower(&optimized).projection, vec![1]);
        assert!(optimized.properties().output_ordering().is_none());
        assert_eq!(
            collect(optimized.clone(), ctx.task_ctx()).await.unwrap(),
            expected
        );
    }
    let pruned = optimized.children()[0].clone();
    assert!(pruned.is::<SeriesEvalExec>());
    let rebuilt = pruned
        .clone()
        .replace_children(
            vec![exec.input.clone()],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap();
    assert_eq!(rebuilt.schema(), pruned.schema());
    assert_eq!(lower(&rebuilt).projection, vec![1]);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn label_bearing_projection_keeps_aliases_copied_values_and_nested_metadata() {
    let input = batch(
        &[
            (BLOCK, 1, "first-long-label-value", &[(590, -0.)]),
            (BLOCK, 2, "second-long-label-value", &[(590, 2.)]),
        ],
        true,
    );
    let nested = std::collections::HashMap::from([("label".into(), "nested".into())]);
    let outer = std::collections::HashMap::from([("query".into(), "preserved".into())]);
    let labels = StructArray::new(
        vec![Field::new("pod", DataType::Utf8View, false).with_metadata(nested.clone())].into(),
        input.column(0).as_struct().columns().to_vec(),
        None,
    );
    let mut fields = input.schema().fields().to_vec();
    fields[0] = Arc::new(
        Field::new(LABELS, labels.data_type().clone(), false).with_metadata(outer.clone()),
    );
    let mut columns = input.columns().to_vec();
    columns[0] = Arc::new(labels);
    let input = RecordBatch::try_new(
        Arc::new(Schema::new_with_metadata(fields, outer.clone())),
        columns,
    )
    .unwrap();
    let payload = input
        .column(0)
        .as_struct()
        .column(0)
        .as_string_view()
        .data_buffers()[0]
        .data_ptr();
    let source = Raw(vec![input]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    let base =
        Arc::new(SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid).unwrap());
    let projected = project_columns(
        base,
        &[
            (LABELS, 0, "labels_one"),
            (LABELS, 0, "labels_two"),
            (SAMPLES, 1, "values"),
        ],
    );
    assert!(projected.is::<ProjectionExec>());
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
    let output = collect(projected, ctx.task_ctx()).await.unwrap();
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    for (row, batch) in output.iter().enumerate() {
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.schema().metadata(), &outer);
        assert_eq!(batch.schema().field(0).name(), "labels_one");
        assert_eq!(batch.schema().field(0).metadata(), &outer);
        assert!(Arc::ptr_eq(batch.column(0), batch.column(1)));
        let labels = batch.column(0).as_struct();
        assert_eq!(labels.fields()[0].metadata(), &nested);
        assert_ne!(
            labels.column(0).as_string_view().data_buffers()[0].data_ptr(),
            payload
        );
        assert_eq!(
            labels.column(0).as_string_view().value(0),
            ["first-long-label-value", "second-long-label-value"][row]
        );
    }
}

fn metadata_sample_item() -> FieldRef {
    let fields: Fields = series::sample_fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            Arc::new(
                field
                    .as_ref()
                    .clone()
                    .with_metadata(std::collections::HashMap::from([(
                        "sample-child".into(),
                        ["timestamp-ms", "value-bits"][i].into(),
                    )])),
            )
        })
        .collect();
    Arc::new(
        Field::new("item", DataType::Struct(fields), false).with_metadata(
            std::collections::HashMap::from([("sample-item".into(), "preserved".into())]),
        ),
    )
}

#[test]
fn declared_sample_fields_rewrap_without_copying_offsets_or_sample_payloads() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0017);
    let mut builder = SamplesBuilder::default();
    builder.push(600, -0.);
    builder.push(650, nan);
    builder.finish_row();
    builder.finish_row(); // Empty evaluated rows are legal.
    let canonical = builder.take_all();
    let item = metadata_sample_item();
    let output = samples_with_declared_fields(canonical.clone(), &item).unwrap();
    assert_eq!(output.data_type(), &DataType::List(item));
    assert_eq!(output.value_offsets(), &[0, 2, 2]);
    assert_eq!(
        output.value_offsets().as_ptr(),
        canonical.value_offsets().as_ptr()
    );
    for (actual, original) in output
        .values()
        .as_struct()
        .columns()
        .iter()
        .zip(canonical.values().as_struct().columns())
    {
        assert!(Arc::ptr_eq(actual, original));
        assert_eq!(
            actual.to_data().buffers()[0].data_ptr(),
            original.to_data().buffers()[0].data_ptr()
        );
    }
    let (ts, vs) = series::sample_slices(output.values().as_struct());
    assert_eq!(ts, &[600, 650]);
    assert_eq!(
        vs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [(-0f64).to_bits(), nan.to_bits()]
    );
}

#[tokio::test]
async fn legal_nested_sample_metadata_matches_canonical_and_projected_output_types() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0017);
    for binary in [false, true] {
        let input = batch(
            &[
                (BLOCK, 1, "first", &[(500, 1.)]),
                (BLOCK, 1, "first", &[(590, -0.)]),
                (BLOCK, 2, "second", &[(580, nan)]),
            ],
            binary,
        );
        let item = metadata_sample_item();
        let DataType::Struct(sample_fields) = item.data_type() else {
            unreachable!()
        };
        // Construct a genuinely legal raw array with the decorated nested
        // fields, not just a schema that lies about canonical array types.
        let raw_samples = input.column(1).as_list::<i32>();
        let samples = ListArray::new(
            item.clone(),
            raw_samples.offsets().clone(),
            Arc::new(StructArray::new(
                sample_fields.clone(),
                raw_samples.values().as_struct().columns().to_vec(),
                None,
            )),
            None,
        );
        let metadata = std::collections::HashMap::from([("source".into(), "preserved".into())]);
        let mut fields = input.schema().fields().to_vec();
        fields[1] = Arc::new(
            Field::new(SAMPLES, samples.data_type().clone(), false).with_metadata(metadata.clone()),
        );
        let mut columns = input.columns().to_vec();
        columns[1] = Arc::new(samples);
        let input = RecordBatch::try_new(
            Arc::new(Schema::new_with_metadata(fields, metadata.clone())),
            columns,
        )
        .unwrap();
        let declared_type = input.schema().field(1).data_type().clone();
        assert_eq!(input.column(1).data_type(), &declared_type);
        let raw_children = input
            .column(1)
            .as_list::<i32>()
            .values()
            .as_struct()
            .columns()
            .to_vec();
        let source = Raw(vec![
            input.slice(0, 1),
            input.slice(0, 0),
            input.slice(1, 2),
        ]);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
        let base = lower(&physical);
        for mode in 0..4 {
            let mut exec: Arc<dyn ExecutionPlan> = Arc::new(
                SeriesEvalExec::try_new(base.input.clone(), base.kernel, base.grid).unwrap(),
            );
            if mode != 0 {
                let columns = match mode {
                    1 => vec![
                        (SAMPLES, 1, "values"),
                        (LABELS, 0, "identity"),
                        (SAMPLES, 1, "again"),
                        (BLOCK_START, 2, "start"),
                    ],
                    2 => vec![(SAMPLES, 1, "values"), (SAMPLES, 1, "again")],
                    3 => vec![(LABELS, 0, "identity")],
                    _ => unreachable!(),
                };
                exec = project_columns(exec, &columns);
                assert!(exec.is::<ProjectionExec>());
            }
            let expected_schema = exec.schema();
            let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
            let output = collect(exec, ctx.task_ctx()).await.unwrap();
            assert_eq!(output.len(), 2);
            for (row, batch) in output.iter().enumerate() {
                assert_eq!(batch.num_rows(), 1);
                assert_eq!(batch.schema(), expected_schema);
                assert_eq!(batch.schema().metadata(), &metadata);
                for (field, array) in batch.schema().fields().iter().zip(batch.columns()) {
                    assert_eq!(array.data_type(), field.data_type());
                }
                if mode != 2 {
                    let labels = batch.column(if mode == 1 { 1 } else { 0 }).as_struct();
                    assert_eq!(
                        labels.column(0).as_string_view().value(0),
                        ["first", "second"][row]
                    );
                }
                if mode == 3 {
                    continue;
                }
                let column = if mode == 0 { 1 } else { 0 };
                assert_eq!(batch.schema().field(column).metadata(), &metadata);
                let samples = batch.column(column).as_list::<i32>();
                assert_eq!(samples.data_type(), &declared_type);
                assert_eq!(samples.values().as_struct().fields(), sample_fields);
                if mode == 1 {
                    assert!(Arc::ptr_eq(batch.column(0), batch.column(2)));
                }
                if mode == 2 {
                    assert!(Arc::ptr_eq(batch.column(0), batch.column(1)));
                }
                let (ts, vs) = series::sample_slices(samples.values().as_struct());
                assert_eq!(ts, &[600]);
                assert_eq!(vs[0].to_bits(), [(-0f64).to_bits(), nan.to_bits()][row]);
                for (actual, raw) in samples
                    .values()
                    .as_struct()
                    .columns()
                    .iter()
                    .zip(&raw_children)
                {
                    assert_ne!(
                        actual.to_data().buffers()[0].data_ptr(),
                        raw.to_data().buffers()[0].data_ptr()
                    );
                }
            }
            assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
        }
        // The normal collector's explicit schema utility must accept the same
        // legal metadata-bearing output, not only the physical stream above.
        let output = Engine::new()
            .range_query_async(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1))
            .await
            .unwrap();
        assert_eq!(
            answers(&output),
            vec![
                ("first".into(), vec![(600, (-0f64).to_bits())]),
                ("second".into(), vec![(600, nan.to_bits())]),
            ]
        );
        assert!(output
            .iter()
            .all(|batch| batch.schema().field(1).data_type() == &declared_type));
        for (lookback_ms, expected) in [
            (20, vec![("first".into(), vec![(600, (-0f64).to_bits())])]),
            (10, vec![]),
        ] {
            let source = Raw(vec![input.slice(1, if lookback_ms == 20 { 2 } else { 1 })]);
            let range = RangeQuery {
                lookback_ms,
                ..RangeQuery::new(600, 600, 1)
            };
            let output = Engine::new()
                .range_query_async(&source, "{pod=~\".*\"}", &range)
                .await
                .unwrap();
            assert_eq!(answers(&output), expected);
            assert!(output
                .iter()
                .all(|batch| batch.schema().field(1).data_type() == &declared_type));
        }
        for (query, value) in [("abs({pod=~\".*\"})", 0f64), ("{pod=~\".*\"} + 1", 1f64)] {
            let output = Engine::new()
                .range_query_async(&source, query, &RangeQuery::new(600, 600, 1))
                .await
                .unwrap();
            let actual = answers(&output);
            assert_eq!(actual.len(), 2);
            assert_eq!(actual[0], ("first".into(), vec![(600, value.to_bits())]));
            assert_eq!(actual[1].0, "second");
            assert_eq!(actual[1].1.len(), 1);
            assert_eq!(actual[1].1[0].0, 600);
            assert!(f64::from_bits(actual[1].1[0].1).is_nan());
        }
    }
}

#[tokio::test]
async fn empty_output_projection_preserves_row_counts_without_retaining_labels() {
    // b has a legal chunk at the excluded lookback boundary: an empty
    // evaluated row must still count in a zero-column projection.
    let source = Raw(vec![batch(
        &[(BLOCK, 1, "a", &[(590, 1.)]), (BLOCK, 2, "b", &[(300, 2.)])],
        false,
    )]);
    let range = RangeQuery {
        lookback_ms: 300,
        ..RangeQuery::new(600, 600, 1)
    };
    let physical = plan(&source, "{pod=~\".*\"}", &range).await;
    let exec = lower(&physical);
    let base: Arc<dyn ExecutionPlan> =
        Arc::new(SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid).unwrap());
    let projection = ProjectionExec::try_new(Vec::<ProjectionExpr>::new(), base).unwrap();
    let fused = exec
        .try_swapping_with_projection(&projection)
        .unwrap()
        .unwrap();
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
    let output = collect(fused, ctx.task_ctx()).await.unwrap();
    assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    assert!(output.iter().all(|batch| batch.num_columns() == 0));
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn fixed_binary_ids_are_opaque_at_every_positive_width() {
    for width in [1, 7, 16, 32] {
        let input = batch(
            &[
                (BLOCK, 0, "a", &[(500, 1.)]),
                (BLOCK, 0, "a", &[(590, 2.)]),
                (BLOCK, u64::MAX, "b", &[(500, 3.)]),
                (BLOCK, u64::MAX, "b", &[(590, 4.)]),
            ],
            false,
        );
        let ids = FixedSizeBinaryArray::try_from_iter(
            [0u8, 0, 255, 255].into_iter().map(|byte| vec![byte; width]),
        )
        .unwrap();
        let mut fields = input.schema().fields().to_vec();
        fields[4] = Arc::new(Field::new(
            SERIES_ID,
            DataType::FixedSizeBinary(width as i32),
            false,
        ));
        let mut columns = input.columns().to_vec();
        columns[4] = Arc::new(ids);
        let source = Raw(vec![RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )
        .unwrap()]);
        let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
        let actual = collect(physical, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            answers(&actual),
            vec![
                ("a".into(), vec![(600, 2f64.to_bits())]),
                ("b".into(), vec![(600, 4f64.to_bits())])
            ]
        );
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
}

mod resources;

#[tokio::test]
async fn expression_visitors_leave_pruning_indices_to_the_native_projection() {
    let source = Raw(vec![batch(&[(BLOCK, 1, "a", &[(590, 1.)])], false)]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let exec = lower(&physical);
    let mut count = 0;
    exec.apply_expressions(&mut |_| {
        count += 1;
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert_eq!(count, 0);
    let exec = SeriesEvalExec::try_new(exec.input.clone(), exec.kernel, exec.grid)
        .unwrap()
        .with_projection(vec![1, 2])
        .unwrap();
    exec.apply_expressions(&mut |_| {
        count += 1;
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert_eq!(count, 0);
    let projected = project_columns(
        Arc::new(exec),
        &[(SAMPLES, 0, "values"), (BLOCK_START, 1, "start")],
    );
    projected
        .apply_expressions(&mut |_| {
            count += 1;
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    assert_eq!(count, 2);
    count = 0;
    assert_eq!(
        projected
            .apply_expressions(&mut |_| {
                count += 1;
                Ok(TreeNodeRecursion::Stop)
            })
            .unwrap(),
        TreeNodeRecursion::Stop
    );
    assert_eq!(count, 1);
}

#[test]
fn constructor_requires_a_supported_id_without_a_runtime_schema_audit() {
    use datafusion::physical_plan::empty::EmptyExec;
    let schema = batch(&[], false).schema();
    let grid = Params {
        start_ms: 600,
        end_ms: 600,
        step_ms: 1,
        window_ms: 300,
        offset_ms: 0,
        at_ms: None,
        reach: Reach::NONE,
    };
    let kernel = Kernel::Selector(crate::selector::Pick::Value);
    let missing = Arc::new(Schema::new(schema.fields()[..4].to_vec()));
    assert!(SeriesEvalExec::try_new(Arc::new(EmptyExec::new(missing)), kernel, grid).is_err());
    for dtype in [
        DataType::Int64,
        DataType::Utf8View,
        DataType::FixedSizeBinary(0),
    ] {
        let mut fields = schema.fields().to_vec();
        fields[4] = Arc::new(Field::new(SERIES_ID, dtype, false));
        let input = Arc::new(EmptyExec::new(Arc::new(Schema::new(fields))));
        assert!(SeriesEvalExec::try_new(input, kernel, grid)
            .unwrap_err()
            .to_string()
            .contains("does not support series_id"));
    }
}

#[tokio::test]
async fn empty_label_schema_keeps_the_real_completed_row_count() {
    let input = batch(
        &[
            (BLOCK, 9, "unused", &[(500, 1.)]),
            (BLOCK, 9, "unused", &[(590, 2.)]),
        ],
        false,
    );
    let mut fields = input.schema().fields().to_vec();
    fields[0] = Arc::new(Field::new(LABELS, DataType::Struct(Fields::empty()), false));
    let mut columns = input.columns().to_vec();
    columns[0] = Arc::new(StructArray::new_empty_fields(2, None));
    let input = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let source = Raw(vec![input]);
    let physical = plan(&source, "{pod=~\".*\"}", &RangeQuery::new(600, 600, 1)).await;
    let ctx = SessionContext::new();
    let output = collect(physical, ctx.task_ctx()).await.unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].column(0).as_struct().len(), 1);
    assert!(output[0].column(0).as_struct().fields().is_empty());
    assert_eq!(
        answers(&output),
        vec![("".into(), vec![(600, 2f64.to_bits())])]
    );
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}

#[tokio::test]
async fn empty_input_has_no_output_and_all_grids_share_execution() {
    let source = Raw(vec![batch(&[], false)]);
    let ctx = SessionContext::new();
    for (query, range) in [
        ("{pod=~\".*\"}", RangeQuery::new(600, 600, 1)),
        ("{pod=~\".*\"}", RangeQuery::new(500, 600, 100)),
        ("rate({pod=~\".*\"}[1s])", RangeQuery::new(600, 600, 1)),
        ("{pod=~\".*\"} @ 0.6", RangeQuery::new(500, 600, 100)),
    ] {
        assert!(collect(plan(&source, query, &range).await, ctx.task_ctx())
            .await
            .unwrap()
            .is_empty());
    }
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
}
