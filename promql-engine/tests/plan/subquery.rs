//! Plan pins for the topic of `promql-conformance/testdata/prometheus/subquery.test`.

use insta::assert_snapshot;

use super::{Bounds, Case};

const RANGE: Bounds = Bounds {
    start_ms: 600_000,
    end_ms: 1_200_000,
    step_ms: 30_000,
};

/// `EvalSubquery` stands where a store's scan would, between two
/// evaluations, each on its own grid. The physical plan brings the rows of
/// all partitions into one before it.
#[test]
fn a_function_over_a_subquery() {
    let case = Case::new(RANGE, &[r#"x{pod="a"} 1+1x9"#, r#"x{pod="b"} 1+1x9"#])
        .blocks(150_000)
        .partitions(2);
    let query = "max_over_time(rate(x[5m])[10m:1m])";
    assert_snapshot!("a_function_over_a_subquery", case.plan(query), query);
    assert_snapshot!(
        "a_function_over_a_subquery_physical",
        case.physical(query),
        query
    );
}

#[test]
fn a_subquery_inside_a_subquery() {
    let case = Case::new(RANGE, &[r#"x{pod="a"} 0"#]);
    let query = "max_over_time(sum_over_time(x[2m:30s] offset 1m)[10m:1m] @ end())";
    assert_snapshot!("a_subquery_inside_a_subquery", case.plan(query), query);
}

/// No aggregation above reads the name, and `rate` still keeps it: it tells
/// two inner series apart. `max_over_time` is what drops it.
#[test]
fn a_name_is_kept_until_the_function_over_the_subquery() {
    let case = Case::new(RANGE, &[r#"x{pod="a"} 0"#]);
    let query = "sum by (pod) (max_over_time(rate(x[5m])[10m:1m]))";
    assert_snapshot!(
        "a_name_is_kept_until_the_function_over_the_subquery",
        case.plan(query),
        query
    );
}

/// No multiple of 1h is in any window, so nothing is scanned.
#[test]
fn a_subquery_without_a_step() {
    let case = Case::new(RANGE, &[r#"x{pod="a"} 0"#]);
    let query = "max_over_time(x[5m:1h])";
    assert_snapshot!("a_subquery_without_a_step", case.plan(query), query);
}
