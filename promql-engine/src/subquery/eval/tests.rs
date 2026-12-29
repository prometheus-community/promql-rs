//! The operator on its own: the order and the IDs its reader relies on, and
//! what it holds of the memory pool. `tests/subquery.rs` checks answers.

use datafusion::arrow::array::{Float64Array, ListArray, TimestampMillisecondArray};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::UInt64Type;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::metrics::MetricValue;
use datafusion::prelude::{SessionConfig, SessionContext};

use super::*;
use crate::labelset::SAME_LABELSET;
use crate::series::Series;

const NAMES: [&str; 3] = [DROP_NAME, "__name__", "pod"];

fn names() -> Vec<String> {
    NAMES.map(String::from).to_vec()
}

/// One inner row: the block it starts, its labels in [`NAMES`] order and its
/// samples. The value of a sample is its time.
type Inside<'a> = (i64, [&'a str; 3], &'a [i64]);

/// The rows as an evaluated batch, which may hold one label set twice.
fn batch(rows: &[Inside]) -> RecordBatch {
    let rows: Vec<RecordBatch> = rows
        .iter()
        .map(|&(start_ms, labels, ts)| {
            let labels: Vec<_> = NAMES.into_iter().zip(labels).collect();
            let series =
                Series::new(&labels, ts.to_vec(), ts.iter().map(|&t| t as f64).collect()).unwrap();
            let block = Block {
                start_ms,
                end_ms: start_ms + 100,
            };
            series::encode(&names(), &[series], block).unwrap()
        })
        .collect();
    datafusion::arrow::compute::concat_batches(&rows[0].schema(), &rows).unwrap()
}

fn exec(batches: &[RecordBatch]) -> EvalSubqueryExec {
    let input =
        MemorySourceConfig::try_new_exec(&[batches.to_vec()], series::schema(&names()), None);
    EvalSubqueryExec::try_new(input.unwrap()).unwrap()
}

/// The collecting half alone, with its metrics.
fn inner(context: &TaskContext, input: &Schema) -> (Inner, ExecutionPlanMetricsSet) {
    let metrics = ExecutionPlanMetricsSet::new();
    let memory = Memory {
        reservation: MemoryConsumer::new("test").register(&context.runtime_env().memory_pool),
        used: MetricBuilder::new(&metrics).mem_used(0),
        peak: MetricBuilder::new(&metrics).gauge("peak_mem_used", 0),
    };
    (Inner::try_new(input, memory).unwrap(), metrics)
}

fn context(batch_size: usize, pool_bytes: usize) -> Arc<TaskContext> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(pool_bytes)))
        .build_arc()
        .unwrap();
    let config = SessionConfig::new().with_batch_size(batch_size);
    SessionContext::new_with_config_rt(config, runtime).task_ctx()
}

fn reserved(context: &TaskContext) -> usize {
    context.runtime_env().memory_pool.reserved()
}

/// `(id, labels, timestamps)` of every row, batch by batch.
type Out = Vec<Vec<(u64, [String; 3], Vec<i64>)>>;

fn rows_of(batches: &[RecordBatch]) -> Out {
    batches
        .iter()
        .map(|batch| {
            series::validate(&batch.schema()).unwrap();
            let ids = column(batch, SERIES_ID).as_primitive::<UInt64Type>();
            let labels = column(batch, LABELS).as_struct();
            (0..batch.num_rows())
                .map(|row| {
                    assert_eq!(series::block_of(batch, row), ALL_TIME);
                    let (ts, vs) = samples_of(batch, row);
                    assert!(ts.iter().zip(vs).all(|(&t, &v)| t as f64 == v));
                    let labels = [0, 1, 2].map(|i| {
                        labels
                            .column_by_name(NAMES[i])
                            .unwrap()
                            .as_string_view()
                            .value(row)
                            .to_string()
                    });
                    (ids.value(row), labels, ts.to_vec())
                })
                .collect()
        })
        .collect()
}

async fn run(batches: &[RecordBatch], batch_size: usize) -> Result<Out> {
    let context = context(batch_size, usize::MAX);
    let stream = exec(batches).execute(0, Arc::clone(&context))?;
    let out = stream.try_collect::<Vec<_>>().await;
    assert_eq!(reserved(&context), 0);
    Ok(rows_of(&out?))
}

fn is_the_duplicate(error: DataFusionError) -> bool {
    matches!(EngineError::from(error), EngineError::Query(message) if message == SAME_LABELSET)
}

#[tokio::test]
async fn one_row_per_series_leaves_uncopied() {
    let first = batch(&[(0, ["", "a", "x"], &[0, 10]), (0, ["", "a", "y"], &[0])]);
    let second = batch(&[(0, ["", "b", "x"], &[0, 20])]);
    let context = context(8192, usize::MAX);
    let stream = exec(&[first.clone(), second.clone()]).execute(0, context);
    let out: Vec<RecordBatch> = stream.unwrap().try_collect().await.unwrap();
    let ids: Vec<Vec<u64>> = rows_of(&out)
        .into_iter()
        .map(|batch| batch.into_iter().map(|(id, ..)| id).collect())
        .collect();
    assert_eq!(ids, [vec![0, 1], vec![2]]);
    for (out, input) in out.iter().zip([&first, &second]) {
        let start = |batch: &RecordBatch| samples_of(batch, 0).0.as_ptr();
        assert_eq!(start(out), start(input), "the samples were copied");
    }
}

#[tokio::test]
async fn the_blocks_of_a_series_come_together_in_time_order() {
    let (x, y) = (["", "a", "x"], ["", "a", "y"]);
    let batches = [
        batch(&[(100, y, &[100]), (0, x, &[0, 50])]),
        batch(&[(0, y, &[40]), (100, x, &[110]), (200, x, &[200, 210])]),
    ];
    for batch_size in [1, 2, 3, 8192] {
        let out = run(&batches, batch_size).await.unwrap();
        assert!(out.iter().all(|batch| batch.len() <= batch_size));
        let rows: Vec<_> = out
            .iter()
            .flatten()
            .map(|(id, labels, ts)| (*id, labels[2].as_str(), &ts[..]))
            .collect();
        assert_eq!(
            rows,
            [
                (0, "y", &[40][..]),
                (0, "y", &[100]),
                (1, "x", &[0, 50]),
                (1, "x", &[110]),
                (1, "x", &[200, 210]),
            ]
        );
    }
}

/// Two series that lost their names, sampled at different times.
#[tokio::test]
async fn interleaved_rows_of_one_label_set_become_one_chunk() {
    let x = ["", "", "x"];
    let batches = [
        batch(&[(0, x, &[0, 40]), (0, ["", "", "y"], &[5])]),
        batch(&[(0, x, &[10, 50]), (0, x, &[20])]),
    ];
    let out = run(&batches, 8192).await.unwrap().concat();
    assert_eq!(out[0].2, [0, 10, 20, 40, 50]);
    assert_eq!(out[1].2, [5]);
    assert_eq!(out.len(), 2);
}

#[tokio::test]
async fn one_label_set_twice_at_one_time_is_the_query_error_of_go_prometheus() {
    let x = ["", "", "x"];
    for rows in [
        [(0, x, &[0, 10][..]), (0, x, &[10, 20])],
        [(0, x, &[0, 10, 20]), (0, x, &[5, 10])],
        [(0, x, &[0]), (100, x, &[0])],
    ] {
        assert!(is_the_duplicate(
            run(&[batch(&rows)], 8192).await.unwrap_err()
        ));
    }
}

/// `DropName` of a series in Go Prometheus is the one of its first sample.
#[tokio::test]
async fn a_mark_does_not_tell_series_apart_and_the_first_in_time_wins() {
    let (marked, kept) = (["1", "a", "x"], ["", "a", "x"]);
    let merged = |rows: &[Inside]| {
        let batch = batch(rows);
        async move { run(&[batch], 8192).await.unwrap().concat() }
    };
    let blocks = merged(&[(100, marked, &[100]), (0, kept, &[0])]).await;
    assert_eq!(blocks.iter().map(|row| row.0).collect::<Vec<_>>(), [0, 0]);
    assert_eq!(blocks[0].1[0], "");
    let interleaved = merged(&[(0, kept, &[10]), (0, marked, &[0, 20])]).await;
    assert_eq!(interleaved.len(), 1);
    assert_eq!(interleaved[0].1[0], "1");
}

#[tokio::test]
async fn rows_without_samples_are_left_out() {
    let (x, y) = (["", "a", "x"], ["", "a", "y"]);
    let batches = [
        batch(&[(0, x, &[]), (0, y, &[7])]),
        batch(&[(100, x, &[110]), (100, y, &[])]),
        batch(&[(200, x, &[])]),
    ];
    let out = run(&batches, 8192).await.unwrap().concat();
    let rows: Vec<_> = out.iter().map(|(id, _, ts)| (*id, &ts[..])).collect();
    assert_eq!(rows, [(0, &[7][..]), (1, &[110])]);
    assert!(run(&batches[2..], 8192).await.unwrap().is_empty());
    assert!(run(&[], 8192).await.unwrap().is_empty());
}

#[tokio::test]
async fn series_without_labels_are_one_series() {
    let row = |start_ms, ts: Vec<i64>| {
        let vs = vec![1.0; ts.len()];
        let end_ms = start_ms + 100;
        let series = Series::new(&[], ts, vs).unwrap();
        series::encode(&[], &[series], Block { start_ms, end_ms }).unwrap()
    };
    let run = |batches: Vec<RecordBatch>| async move {
        let schema = series::schema(&[]);
        let input = MemorySourceConfig::try_new_exec(&[batches], schema, None).unwrap();
        let exec = EvalSubqueryExec::try_new(input).unwrap();
        let stream = exec.execute(0, context(8192, usize::MAX)).unwrap();
        stream.try_collect::<Vec<_>>().await
    };
    let out = run(vec![row(100, vec![100]), row(0, vec![0])]).await;
    let [out] = &out.unwrap()[..] else {
        panic!("one batch");
    };
    assert_eq!(out.num_rows(), 2);
    assert_eq!(samples_of(out, 0).0, [0]);
    assert_eq!(
        column(out, SERIES_ID).as_ref(),
        &UInt64Array::from(vec![0, 0])
    );
    let twice = run(vec![row(0, vec![0]), row(100, vec![0])]).await;
    assert!(is_the_duplicate(twice.unwrap_err()));
}

/// `batch` as a store that puts metadata on the fields inside `samples` hands
/// it over.
fn tagged(batch: &RecordBatch) -> RecordBatch {
    let tag = |field: &Field| field.clone().with_metadata([("unit", "requests")]);
    let samples = column(batch, SAMPLES).as_list::<i32>();
    let values = samples.values().as_struct();
    let fields: Fields = values.fields().iter().map(|f| tag(f)).collect();
    let values = StructArray::new(fields.clone(), values.columns().to_vec(), None);
    let samples = ListArray::new(
        Arc::new(tag(&Field::new("item", DataType::Struct(fields), false))),
        samples.offsets().clone(),
        Arc::new(values),
        None,
    );
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields[1] = Field::new(SAMPLES, samples.data_type().clone(), false);
    let mut columns = batch.columns().to_vec();
    columns[1] = Arc::new(samples);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// The output has the source's metadata whether its rows were copied, merged
/// or left as they came.
#[tokio::test]
async fn metadata_inside_the_samples_is_kept() {
    let (x, y) = (["", "a", "x"], ["", "a", "y"]);
    for (rows, left) in [
        (vec![(0, x, &[0][..]), (0, y, &[0])], 2),
        (vec![(0, x, &[0]), (100, x, &[100])], 2),
        (vec![(0, x, &[0, 20]), (0, x, &[10])], 1),
        (vec![(0, x, &[]), (0, y, &[0])], 1),
        (vec![(0, x, &[])], 0),
    ] {
        let input = tagged(&batch(&rows));
        let schema = input.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![input]], schema, None).unwrap();
        let exec = EvalSubqueryExec::try_new(input).unwrap();
        let stream = exec.execute(0, context(8192, usize::MAX)).unwrap();
        let out: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), left);
        for out in out {
            assert_eq!(out.schema(), exec.schema(), "{rows:?}");
            let DataType::List(item) = column(&out, SAMPLES).data_type() else {
                panic!("not a list");
            };
            assert_eq!(item.metadata()["unit"], "requests", "{rows:?}");
        }
    }
}

/// The last time of one series says nothing about the first of the next.
#[tokio::test]
async fn a_series_may_start_where_the_merged_one_before_it_ends() {
    let (x, y) = (["", "", "x"], ["", "", "y"]);
    let rows = [
        (0, x, &[0, 20][..]),
        (0, x, &[10, 30]),
        (0, y, &[30, 50]),
        (0, y, &[40]),
    ];
    let out = run(&[batch(&rows)], 8192).await.unwrap().concat();
    let rows: Vec<_> = out.iter().map(|(id, _, ts)| (*id, &ts[..])).collect();
    assert_eq!(rows, [(0, &[0, 10, 20, 30][..]), (1, &[30, 40, 50])]);
}

/// A batch is cut at the sample budget, but never inside a row.
#[tokio::test]
async fn a_built_batch_keeps_to_the_sample_budget() {
    let half: Vec<i64> = (0..BATCH_SAMPLES as i64 / 2).collect();
    let half_past: Vec<i64> = half.iter().map(|t| t + BATCH_SAMPLES as i64).collect();
    let x = ["", "a", "x"];
    let batches = [batch(&[
        (0, x, &half),
        (0, x, &half_past),
        (0, ["", "a", "y"], &[0]),
    ])];
    let out = run(&batches, 8192).await.unwrap();
    assert_eq!(out.iter().map(Vec::len).collect::<Vec<_>>(), [2, 1]);

    // A row past the budget is a batch of its own.
    let long: Vec<i64> = (0..=BATCH_SAMPLES as i64).collect();
    let batches = [batch(&[(0, x, &long), (0, x, &[BATCH_SAMPLES as i64 + 1])])];
    let mut stream = exec(&batches)
        .execute(0, context(8192, usize::MAX))
        .unwrap();
    for samples in [BATCH_SAMPLES + 1, 1] {
        let out = stream.next().await.unwrap().unwrap();
        assert_eq!(out.num_rows(), 1);
        assert_eq!(samples_of(&out, 0).0.len(), samples);
    }
    assert!(stream.next().await.is_none());
}

/// Rows of 100 samples over `blocks` blocks: `pods` series each.
fn inner_result(pods: usize, blocks: i64) -> Vec<RecordBatch> {
    (0..blocks)
        .map(|block| {
            let ts: Vec<i64> = (0..100).map(|t| block * 100 + t).collect();
            let pods: Vec<String> = (0..pods).map(|pod| pod.to_string()).collect();
            let rows: Vec<Inside> = pods
                .iter()
                .map(|pod| (block * 100, ["", "a", pod.as_str()], &ts[..]))
                .collect();
            batch(&rows)
        })
        .collect()
}

#[tokio::test]
async fn a_pool_too_small_refuses_and_gets_everything_back() {
    let batches = inner_result(10, 20);
    let context = context(8192, 200_000);
    let held: usize = batches.iter().map(|b| b.get_array_memory_size()).sum();
    assert!(held > 200_000);
    let mut stream = exec(&batches).execute(0, Arc::clone(&context)).unwrap();
    let error = stream.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("Resources exhausted"), "{error}");
    assert_eq!(reserved(&context), 0);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn an_error_and_a_reader_that_stops_give_the_memory_back() {
    let x = ["", "", "x"];
    let context = context(1, usize::MAX);
    // The series before the duplicate leaves first.
    let twice = batch(&[(0, ["", "", "w"], &[0]), (0, x, &[0]), (0, x, &[0])]);
    let mut stream = exec(&[twice]).execute(0, Arc::clone(&context)).unwrap();
    stream.next().await.unwrap().unwrap();
    assert!(reserved(&context) > 0);
    assert!(is_the_duplicate(stream.next().await.unwrap().unwrap_err()));
    assert_eq!(reserved(&context), 0);

    for batches in [inner_result(3, 1), inner_result(3, 2)] {
        let batches = [&batches[..], &[batch(&[(0, ["", "z", "z"], &[0])])]].concat();
        let mut stream = exec(&batches).execute(0, Arc::clone(&context)).unwrap();
        stream.next().await.unwrap().unwrap();
        assert!(reserved(&context) > 0);
        drop(stream);
        assert_eq!(reserved(&context), 0);
    }
}

/// The reader charges the batch it is handed. Kept here too, the last batch
/// would be charged twice.
#[tokio::test]
async fn a_batch_that_leaves_uncopied_is_no_longer_charged_here() {
    let batches = [
        batch(&[(0, ["", "a", "x"], &[0; 0])]),
        inner_result(500, 1).remove(0),
        batch(&[(0, ["", "a", "last"], &[0])]),
    ];
    let context = context(8192, usize::MAX);
    let mut stream = exec(&batches).execute(0, Arc::clone(&context)).unwrap();
    stream.next().await.unwrap().unwrap();
    assert!(reserved(&context) < batches[1].get_array_memory_size() / 2);
}

/// An aggregation cuts one allocation into batches. Charged in full for each
/// of them, a wide inner result would be refused far below the pool's size.
#[tokio::test]
async fn slices_of_one_allocation_are_charged_once() {
    let whole = inner_result(100, 1).remove(0);
    let slices: Vec<RecordBatch> = (0..100).map(|row| whole.slice(row, 1)).collect();
    let bytes = whole.get_array_memory_size();
    // No room for a move: a buffer that is shared stays where it is.
    assert_eq!(largest_move(&slices[0]), 0);
    let context = context(8192, 2 * bytes);
    let stream = exec(&slices).execute(0, Arc::clone(&context)).unwrap();
    assert_eq!(stream.try_collect::<Vec<_>>().await.unwrap().len(), 100);
}

/// `rows` series of one sample, with their `width` bytes of label in one
/// buffer, as a store or an aggregation returns them.
fn with_long_labels(rows: usize, width: usize) -> RecordBatch {
    let mut pods = StringViewBuilder::new().with_fixed_block_size((rows * width) as u32);
    for row in 0..rows {
        pods.append_value(format!("{row:0width$}"));
    }
    let batch = batch(&vec![(0, ["", "", ""], &[0][..]); rows]);
    let labels = batch.column(0).as_struct();
    let mut columns = labels.columns().to_vec();
    columns[2] = Arc::new(pods.finish());
    let labels = StructArray::new(labels.fields().clone(), columns, None);
    let mut columns = batch.columns().to_vec();
    columns[0] = Arc::new(labels);
    RecordBatch::try_new(batch.schema(), columns).unwrap()
}

/// `sum by (pod) (a) * 2`: new samples, and labels that are still slices of
/// what the aggregation returned.
#[test]
fn labels_shared_by_the_batches_are_charged_once() {
    let strings = 100 * 10_000;
    let whole = with_long_labels(100, 10_000);
    let context = context(8192, usize::MAX);
    let (mut inner, metrics) = inner(&context, &whole.schema());
    for row in 0..100 {
        let mut columns = whole.slice(row, 1).columns().to_vec();
        columns[1] = Arc::clone(batch(&[(0, ["", "", ""], &[0])]).column(1));
        inner
            .push(RecordBatch::try_new(whole.schema(), columns).unwrap())
            .unwrap();
    }
    let peak = metrics.clone_inner().sum_by_name("peak_mem_used").unwrap();
    // In the batch at hand and in the table that tells series apart, which
    // grows by doubling.
    assert!((strings..4 * strings).contains(&peak.as_usize()));
}

/// The labels of a series are held once, however many blocks it has.
#[test]
fn labels_are_held_once_for_all_blocks() {
    let block = with_long_labels(100, 10_000);
    let context = context(8192, usize::MAX);
    let (mut inner, _) = inner(&context, &block.schema());
    for _ in 0..20 {
        inner.push(block.clone()).unwrap();
    }
    let strings = 100 * 10_000;
    assert!((strings..3 * strings).contains(&reserved(&context)));
}

/// Each block has its series in one order, so the first ones leave with the
/// first batch of every block. A function over this one, collecting its own
/// result, needs that room.
#[tokio::test]
async fn a_batch_is_let_go_after_its_last_row() {
    let (pods, blocks) = (100, 10);
    let batches: Vec<RecordBatch> = inner_result(pods, blocks)
        .iter()
        .flat_map(|block| (0..pods).step_by(10).map(|at| block.slice(at, 10)))
        .map(|slice| {
            let row = copied(&slice);
            RecordBatch::try_new(slice.schema(), row).unwrap()
        })
        .collect();
    let context = context(10 * blocks as usize, usize::MAX);
    let mut stream = exec(&batches).execute(0, Arc::clone(&context)).unwrap();
    let mut left = Vec::new();
    while let Some(batch) = stream.next().await {
        batch.unwrap();
        left.push(reserved(&context));
    }
    assert_eq!(left.len(), 10);
    assert!(left[5] < left[0] * 2 / 3, "{left:?}");
    assert!(left[8] < left[0] / 3, "{left:?}");
}

/// The memory itself goes back, not only its charge.
#[test]
fn the_samples_of_a_read_batch_are_freed() {
    let context = context(2, usize::MAX);
    let (mut inner, _) = inner(&context, &series::schema(&names()));
    let mut samples = Vec::new();
    for pod in ["x", "y"] {
        for start_ms in [0, 100] {
            let batch = batch(&[(start_ms, ["", "a", pod], &[start_ms])]);
            let values = column(&batch, SAMPLES).as_list::<i32>().values().clone();
            samples.push(Arc::downgrade(&values));
            drop(values);
            inner.push(batch).unwrap();
        }
    }
    let schema = exec(&[]).schema();
    let mut series = inner.into_series(schema, 2).unwrap();
    series.next_batch().unwrap().unwrap();
    let held: Vec<bool> = samples.iter().map(|s| s.upgrade().is_some()).collect();
    assert_eq!(held, [false, false, true, true]);
}

/// Batches that share an allocation keep all of it until the last is read.
#[tokio::test]
async fn a_shared_allocation_is_charged_until_its_last_row() {
    let blocks = inner_result(100, 2);
    let whole = datafusion::arrow::compute::concat_batches(&blocks[0].schema(), &blocks).unwrap();
    let slices: Vec<RecordBatch> = (0..20).map(|at| whole.slice(at * 10, 10)).collect();
    let context = context(20, usize::MAX);
    let mut stream = exec(&slices).execute(0, Arc::clone(&context)).unwrap();
    let samples = 100 * 2 * 100 * 16;
    for _ in 0..9 {
        stream.next().await.unwrap().unwrap();
        assert!(reserved(&context) >= samples);
    }
    stream.next().await.unwrap().unwrap();
    assert!(reserved(&context) < samples / 2);
}

/// The hashes of the first two label sets are equal, so the table numbers the
/// second after the third.
#[tokio::test]
async fn series_keep_their_samples_and_marks_if_their_hashes_collide() {
    let rows = [
        (["", "job-539", "BO].,++D-pod-001"], 1),
        (["1", "job-539", "BO].,++D-pod-002"], 2),
        (["", "zzz", "other"], 3),
    ];
    let block = |start_ms: i64| {
        let ts = rows.map(|(_, t)| [start_ms + t]);
        let rows: Vec<Inside> = rows
            .iter()
            .zip(&ts)
            .map(|(&(labels, _), ts)| (start_ms, labels, &ts[..]))
            .collect();
        batch(&rows)
    };
    for blocks in [vec![block(0)], vec![block(0), block(100)]] {
        let out = run(&blocks, 8192).await.unwrap().concat();
        let id = |t| out.iter().find(|(.., ts)| ts[0] == t).unwrap().0;
        assert_eq!([id(1), id(2), id(3)], [0, 2, 1], "they no longer collide");
        assert_eq!(out.len(), 3 * blocks.len());
        for (_, labels, ts) in out {
            let (expected, _) = rows.iter().find(|(_, t)| *t == ts[0] % 100).unwrap();
            assert_eq!(labels, *expected);
        }
    }
}

/// The reader charges all a batch refers to, so a batch refers only to its own
/// labels.
#[tokio::test]
async fn a_batch_leaves_with_only_its_own_labels() {
    let whole = with_long_labels(100, 10_000);
    let slices: Vec<RecordBatch> = (0..100).map(|row| whole.slice(row, 1)).collect();
    let stream = exec(&slices).execute(0, context(8192, usize::MAX)).unwrap();
    for batch in stream.try_collect::<Vec<_>>().await.unwrap() {
        assert!(column(&batch, LABELS).get_array_memory_size() < 10 * 10_000);
    }
}

/// With a sample or two a batch, what is kept about them outweighs them.
#[test]
fn many_small_batches_and_marks_are_charged() {
    let context = context(8192, usize::MAX);
    let (mut inner, _) = inner(&context, &series::schema(&names()));
    let pods: Vec<String> = (0..500).map(|pod| pod.to_string()).collect();
    for start_ms in [0, 100] {
        for pod in &pods {
            inner
                .push(batch(&[(start_ms, ["", "a", &pod[..]], &[start_ms])]))
                .unwrap();
        }
    }
    let kept = 1000 * size_of::<Held>() + 500 * size_of::<(i64, bool)>();
    let labels = inner.labels.as_ref().unwrap().size();
    let before = reserved(&context);
    assert!(before >= inner.batch_bytes + labels + kept);
    let series = inner.into_series(exec(&[]).schema(), 8192).unwrap();
    assert!(reserved(&context) >= series.batch_bytes + series.label_bytes + kept);
}

/// The rows of a batch, copied out of the allocation they were cut from.
fn copied(batch: &RecordBatch) -> Vec<ArrayRef> {
    let all = UInt64Array::from_iter_values(0..batch.num_rows() as u64);
    let take = |column: &ArrayRef| datafusion::arrow::compute::take(column, &all, None).unwrap();
    batch.columns().iter().map(take).collect()
}

#[tokio::test]
async fn the_metrics_say_what_was_held() {
    let batches = inner_result(10, 3);
    let held: usize = batches.iter().map(|b| b.get_array_memory_size()).sum();
    let exec = exec(&batches);
    let stream = exec.execute(0, context(8192, usize::MAX)).unwrap();
    stream.try_collect::<Vec<_>>().await.unwrap();
    let metrics = exec.metrics().unwrap();
    assert_eq!(metrics.output_rows(), Some(30));
    let gauge = |name: &str| metrics.sum_by_name(name).unwrap().as_usize();
    assert!((held..3 * held).contains(&gauge("peak_mem_used")));
    let used = metrics.sum(|m| matches!(m.value(), MetricValue::CurrentMemoryUsage(_)));
    assert_eq!(used.unwrap().as_usize(), 0);
}

/// The labels are held until the last series leaves.
#[tokio::test]
async fn labels_stay_charged_while_batches_leave() {
    let input = with_long_labels(500, 1000);
    let input = MemorySourceConfig::try_new_exec(&[vec![input.clone()]], input.schema(), None);
    let exec = EvalSubqueryExec::try_new(input.unwrap()).unwrap();
    let context = context(8192, usize::MAX);
    let mut stream = exec.execute(0, Arc::clone(&context)).unwrap();
    stream.next().await.unwrap().unwrap();
    assert!(reserved(&context) > 500 * 1000);
    assert!(stream.next().await.is_none());
    drop(stream);
    assert_eq!(reserved(&context), 0);
}

/// A batch built here is a second copy of its samples until it leaves, when
/// the reader charges it.
#[tokio::test]
async fn the_copy_is_charged_until_it_leaves() {
    let batches = inner_result(10, 20);
    let samples = 10 * 20 * 100 * 16;
    let exec = exec(&batches);
    let context = context(8192, usize::MAX);
    let mut stream = exec.execute(0, Arc::clone(&context)).unwrap();
    stream.next().await.unwrap().unwrap();
    let peak = exec.metrics().unwrap().sum_by_name("peak_mem_used");
    assert!(peak.unwrap().as_usize() >= 2 * samples);
    assert!(reserved(&context) < samples / 2);
}

/// A batch whose vectors have room for four times its samples.
fn with_spare_capacity(samples: usize) -> RecordBatch {
    let mut ts = Vec::with_capacity(4 * samples);
    ts.extend(0..samples as i64);
    let mut vs = Vec::with_capacity(4 * samples);
    vs.extend(ts.iter().map(|&t| t as f64));
    let values = StructArray::new(
        series::sample_fields(),
        vec![
            Arc::new(TimestampMillisecondArray::from(ts)),
            Arc::new(Float64Array::from(vs)),
        ],
        None,
    );
    let batch = batch(&[(0, ["", "a", "x"], &[0])]);
    let mut columns = batch.columns().to_vec();
    let offsets = OffsetBuffer::from_lengths([samples]);
    columns[1] = Arc::new(ListArray::new(
        series::sample_item(),
        offsets,
        Arc::new(values),
        None,
    ));
    RecordBatch::try_new(batch.schema(), columns).unwrap()
}

/// What is held is what the samples use. Until then the batch counts as it
/// came, with room for the buffer that moves.
#[test]
fn a_batch_is_held_without_its_spare_capacity() {
    let samples = 10_000;
    let context = context(8192, usize::MAX);
    let (mut inner, metrics) = inner(&context, &series::schema(&names()));
    let came = with_spare_capacity(samples);
    let bytes = came.get_array_memory_size();
    assert!(bytes > 64 * samples);
    inner.push(came).unwrap();
    assert!((16 * samples..20 * samples).contains(&reserved(&context)));
    let peak = metrics.clone_inner().sum_by_name("peak_mem_used").unwrap();
    assert!(peak.as_usize() >= bytes + 8 * samples);
    assert_eq!(samples_of(&inner.batches[0].samples, 0).0.len(), samples);
}

/// What says where a row belongs is charged from the batch it arrives in, not
/// only once the input is complete.
#[test]
fn the_index_of_the_rows_is_charged() {
    let context = context(8192, usize::MAX);
    let one = Series::new(&[], vec![0], vec![1.0]).unwrap();
    let block = Block {
        start_ms: 0,
        end_ms: 1,
    };
    let one = series::encode(&[], &[one], block).unwrap();
    let rows = datafusion::arrow::compute::concat_batches(&one.schema(), &vec![one; 500]).unwrap();
    let (mut inner, metrics) = inner(&context, &rows.schema());
    inner.push(rows.clone()).unwrap();
    let samples = rows.column(1).get_array_memory_size();
    // The series of each row, twice: as interned, and kept.
    let arriving = 500 * (size_of::<usize>() + size_of::<u32>());
    assert!(reserved(&context) >= samples + arriving);
    let before = reserved(&context);
    inner.memory.peak.set(0);
    let series = inner.into_series(rows.schema(), 8192).unwrap();
    assert!(reserved(&context) >= samples + 500 * size_of::<(u32, u32)>());
    drop(series);
    // It is built while all of the rest is still held.
    let peak = metrics.clone_inner().sum_by_name("peak_mem_used").unwrap();
    assert!(peak.as_usize() >= before + Order::bytes(1, 500));
}

#[test]
fn the_columns_below_are_bound_by_name() {
    use datafusion::logical_expr::{col, lit, LogicalPlanBuilder};
    let input = |columns: Vec<Expr>| {
        let schema = DFSchema::try_from(series::schema(&names())).unwrap();
        let empty = LogicalPlan::EmptyRelation(datafusion::logical_expr::EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(schema),
        });
        let builder = LogicalPlanBuilder::from(empty);
        builder.project(columns).unwrap().build().unwrap()
    };
    let node = EvalSubquery::try_new(input(CANONICAL.map(col).to_vec())).unwrap();
    // What the optimizer does when it computes something early.
    let reordered = [
        lit(1).alias("extracted"),
        col(BLOCK_END),
        col(SAMPLES),
        col(LABELS),
        col(BLOCK_START),
    ];
    let node = node
        .with_exprs_and_inputs(vec![], vec![input(reordered.to_vec())])
        .unwrap();
    let names: Vec<_> = node.schema.fields().iter().map(|f| f.name()).collect();
    assert_eq!(names, [LABELS, SAMPLES, BLOCK_START, BLOCK_END, SERIES_ID]);
    assert_eq!(
        node.necessary_children_exprs(&[1]),
        Some(vec![vec![3, 2, 4, 1]])
    );
    assert!(EvalSubquery::try_new(input(vec![col(LABELS)])).is_err());
}
