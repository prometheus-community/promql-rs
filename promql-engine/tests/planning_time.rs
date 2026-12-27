//! This test needs its own binary. The optimizer can't be interrupted, so if
//! planning gets slow again, its thread keeps allocating memory until the
//! process exits.
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use promql_engine::{series, Engine, MemorySeriesSource, RangeQuery, Series};

/// Four levels took 70 s in issue #128. Eight now take well under a second,
/// even in a debug build. `docs/engine.md` explains the cause.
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
            // Sent before executing, to time only the planning.
            planned.send(()).unwrap();
            series::decode(&engine.execute_async(&prepared).await.unwrap()).unwrap()
        })
    });
    // If the thread panicked, the join below reports it.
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
