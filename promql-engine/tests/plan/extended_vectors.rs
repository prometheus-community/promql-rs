//! Plan pins for the topic of
//! `promql-conformance/testdata/prometheus/extended_vectors.test`: the
//! `anchored` and `smoothed` range-selector modifiers.

use insta::assert_snapshot;

use super::{Bounds, Case};

const RANGE: Bounds = Bounds {
    start_ms: 600_000,
    end_ms: 1_200_000,
    step_ms: 30_000,
};

const LOAD: &[&str] = &[r#"x{pod="a"} 0"#, r#"x{pod="b"} 0"#];

/// `rate` over an anchored range selector is the plain range function's
/// shape with a different kernel: the same evaluation per series per
/// block, now reading a lookback before each window. The store hears that
/// as a wider reach-back, which the physical plan's hints show.
#[test]
fn anchored_rate() {
    let case = Case::new(RANGE, LOAD);
    let query = "rate(x[5m] anchored)";
    assert_snapshot!("anchored_rate", case.plan(query), query);
    assert_snapshot!("anchored_rate_physical", case.physical(query), query);
}

/// `smoothed` reads a lookback either side of each window, so the store
/// is asked for one more lookback past the query's end too.
#[test]
fn smoothed_increase() {
    let case = Case::new(RANGE, LOAD);
    let query = "increase(x[5m] smoothed)";
    assert_snapshot!("smoothed_increase", case.plan(query), query);
    assert_snapshot!("smoothed_increase_physical", case.physical(query), query);
}

/// A smoothed instant selector is a window fold, not the selector kernel,
/// and keeps every label as a selector does.
#[test]
fn smoothed_instant_selector() {
    let case = Case::new(RANGE, LOAD);
    let query = "x smoothed";
    assert_snapshot!("smoothed_instant_selector", case.plan(query), query);
    assert_snapshot!(
        "smoothed_instant_selector_physical",
        case.physical(query),
        query
    );
}

/// A bare anchored range selector is an instant query's result. Unlike a
/// plain one, filtered chunk by chunk where it lies, it is folded per
/// series per block: its bounds are read off samples that may sit in
/// another chunk.
#[test]
fn anchored_range_selector() {
    let case = Case::new(RANGE, LOAD).instant();
    let query = "x[5m] anchored";
    assert_snapshot!("anchored_range_selector", case.plan(query), query);
}
