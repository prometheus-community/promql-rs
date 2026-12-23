//! Planning stays linear in the depth of stacked label rewrites.
//!
//! One test to a binary: the optimizer is synchronous and cannot be
//! interrupted, so a regression leaves its thread planning, at about 20 GB a
//! minute, until the process exits. Here the failing test ends the process.
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use promql_engine::{series, Engine, InstantResult, MemorySeriesSource, Series};

/// Each `label_replace` rebuilds `labels` from `get_field`s of the struct
/// below. With DataFusion's leaf-expression pushdown on, the optimizer
/// inlined each level's struct into every field read of the level above, so
/// planning grew about fortyfold per level over 27 labels: four levels took
/// 70 s in a release build. Passing takes well under a second even in a debug
/// build.
#[test]
fn nested_label_replace_plans_in_linear_time() {
    let (done, finished) = channel();
    let planner = std::thread::spawn(move || {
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
        let engine = Engine::blocking().unwrap();
        let InstantResult::Vector(batches) = engine.instant_query(&source, &query, 0).unwrap()
        else {
            panic!("a sum answers with an instant vector");
        };
        done.send(()).unwrap();
        series::decode(&batches).unwrap()
    });
    // A disconnect is the thread panicking, which the join reports.
    if finished.recv_timeout(Duration::from_secs(10)) == Err(RecvTimeoutError::Timeout) {
        panic!("eight nested label_replace calls did not plan within 10 s");
    }
    let rows = planner
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].labels().collect::<Vec<_>>(),
        [("dst0", "v0"), ("gpu", "a100")]
    );
    assert_eq!(rows[0].values(), [1.0]);
}
