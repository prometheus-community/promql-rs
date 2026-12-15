//! Plan pins for the topic of `promql-conformance/testdata/prometheus/name_label_dropping.test`.

use insta::assert_snapshot;

use super::{Bounds, Case};

const RANGE: Bounds = Bounds {
    start_ms: 600_000,
    end_ms: 1_200_000,
    step_ms: 30_000,
};

/// `label_replace` reads the name `rate` marked, so `rate` keeps it, and
/// only the `promql_drop_name` projection over the root drops it.
#[test]
fn a_rewrite_reads_the_name_a_range_function_marked() {
    let case = Case::new(RANGE, &[r#"http_requests_total{job="api"} 0"#]);
    let query =
        r#"label_replace(rate(http_requests_total[5m]), "metric", "$1", "__name__", "(.+)")"#;
    assert_snapshot!(
        "a_rewrite_reads_the_name_a_range_function_marked",
        case.plan(query),
        query
    );
}

/// The sides of `or` disagree, so the mark becomes the per-row
/// `__promql_drop_name__` label, and `sum by (__name__)` carries it on as
/// a group's `max` over the members that answered.
#[test]
fn grouping_by_name_over_sides_that_disagree() {
    let case = Case::new(RANGE, &[r#"http_requests_total{job="api"} 0"#]);
    let query = r#"sum by (__name__) (http_requests_total or rate(http_requests_total[5m]))"#;
    assert_snapshot!(
        "grouping_by_name_over_sides_that_disagree",
        case.plan(query),
        query
    );
}

/// Nothing over `or` reads the name and `or` matches without it, so
/// `rate` drops it at once and no per-row mark is planned.
#[test]
fn or_at_the_root_drops_a_side_name_at_once() {
    let case = Case::new(RANGE, &[r#"http_requests_total{job="api"} 0"#]);
    let query = r#"http_requests_total or rate(http_requests_total[5m])"#;
    let plan = case.plan(query);
    assert!(!plan.contains("__promql_drop_name__"), "{plan}");
    assert_snapshot!("or_at_the_root_drops_a_side_name_at_once", plan, query);
}

/// `and` hands back none of its right-hand rows, so their name goes at
/// once even where a rewrite above reads the left-hand one.
#[test]
fn and_drops_a_right_hand_name_at_once() {
    let case = Case::new(RANGE, &[r#"http_requests_total{job="api"} 0"#]);
    let query = r#"label_replace(http_requests_total and rate(http_requests_total[5m]), "n", "$1", "__name__", "(.+)")"#;
    let plan = case.plan(query);
    assert!(!plan.contains("__promql_drop_name__"), "{plan}");
}

/// `without` groups on no metadata label. So `rate` drops `__name__` and
/// `__type__` at once, before the aggregation.
#[test]
fn without_drops_the_metadata_below_it_at_once() {
    let case = Case::new(
        RANGE,
        &[r#"http_requests_total{__type__="counter", job="api"} 0"#],
    );
    let query = r#"sum without (job) (rate(http_requests_total[5m]))"#;
    let plan = case.plan(query);
    assert!(!plan.contains("__type__"), "{plan}");
}
