//! Planning stays linear in the depth of stacked label rewrites.
//!
//! One test to a binary: the optimizer is synchronous and cannot be
//! interrupted, so a regression leaves its thread planning, at about 20 GB a
//! minute, until the process exits. Here the failing test ends the process.
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use promql_engine::{series, Engine, MemorySeriesSource, RangeQuery, Series};

/// Each `label_replace` rebuilds `labels` by reading every label of its input
/// with `get_field`. With DataFusion's leaf-expression pushdown on, the
/// optimizer copied the input's struct into each of those reads. Over 27
/// labels, issue #128 measured 1.7 s to plan three levels and 70 s to plan
/// four, in an optimized build. Passing takes well under a second even in a
/// debug build.
#[test]
fn nested_label_replace_plans_in_linear_time() {
    let mut labels: Vec<(String, String)> = (0..24)
        .map(|i| (format!("l{i:02}"), format!("v{i}")))
        .collect();
    labels.extend(
        [("__name__", "x"), ("node", "n"), ("pod", "p")]
            .map(|(name, value)| (name.to_owned(), value.to_owned())),
    );
    labels.sort();
    let labels: Vec<(&str, &str)> = labels
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    let source = MemorySeriesSource::try_new(vec![
        Series::new(&labels, vec![0], vec![1.0]).unwrap(),
        Series::new(
            &[("__name__", "info"), ("gpu", "a100"), ("node", "n")],
            vec![0],
            vec![1.0],
        )
        .unwrap(),
    ])
    .unwrap();
    let mut query = "x * on (node) group_left (gpu) info".to_owned();
    for i in 0..8 {
        query = format!(r#"label_replace({query}, "dst{i}", "$1", "l{i:02}", "(.*)")"#);
    }
    let query = format!("sum by (gpu, dst0) ({query})");
    let engine = Engine::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let (planned, finished) = channel();
    let worker = std::thread::spawn(move || {
        runtime.block_on(async {
            let prepared = engine
                .prepare_async(&source, &query, &RangeQuery::new(0, 0, 1000))
                .await
                .unwrap();
            // Sent before executing, so the deadline covers planning alone.
            planned.send(()).unwrap();
            series::decode(&engine.execute_async(&prepared).await.unwrap()).unwrap()
        })
    });
    // A disconnect is the thread panicking, which the join reports.
    if finished.recv_timeout(Duration::from_secs(10)) == Err(RecvTimeoutError::Timeout) {
        panic!("eight nested label_replace calls did not plan within 10 s");
    }
    let rows = worker
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].labels().collect::<Vec<_>>(),
        [("dst0", "v0"), ("gpu", "a100")]
    );
    assert_eq!(rows[0].values(), [1.0]);
}
