//! End to end: aggregations over the in-memory source, expectations worked
//! by hand from the semantics.

use std::collections::BTreeMap;
use std::sync::Arc;

use promql_engine::{Engine, EngineError, MemorySeriesSource, RangeQuery, Series};
use promql_parser::SeriesDescription;

fn load(lines: &[&str]) -> Vec<SeriesDescription> {
    lines
        .iter()
        .map(|l| promql_parser::parse_series_desc(l).expect("series line parses"))
        .collect()
}

/// Three series at 30s: two pods on route "/", one on "/api"; the "/api"
/// one is short (4 samples).
fn source() -> Arc<MemorySeriesSource> {
    Arc::new(MemorySeriesSource::from_descriptions(
        &load(&[
            r#"http_requests_total{pod="envoy-1", route="/"} 1+1x10"#,
            r#"http_requests_total{pod="envoy-2", route="/"} 1+2x10"#,
            r#"http_requests_total{pod="envoy-3", route="/api"} 100+0x3"#,
        ]),
        30.0,
    ))
}

fn query(q: &str, range: RangeQuery) -> Vec<Series> {
    let batches = Engine::blocking()
        .unwrap()
        .range_query(source().as_ref(), q, &range)
        .unwrap();
    promql_engine::series::decode(&batches).unwrap()
}

#[test]
fn sum_over_everything_yields_one_unlabelled_series() {
    let out = query(
        "sum(http_requests_total)",
        RangeQuery::new(0, 60_000, 30_000),
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].labels().count(), 0);
    // t=0: 1+1+100, t=30s: 2+3+100, t=60s: 3+5+100.
    assert_eq!(out[0].timestamps(), [0, 30_000, 60_000]);
    assert_eq!(out[0].values(), [102.0, 105.0, 108.0]);
}

#[test]
fn by_keeps_only_the_listed_labels() {
    let out = query(
        "sum by (route) (http_requests_total)",
        RangeQuery::new(0, 30_000, 30_000),
    );
    assert_eq!(out.len(), 2);
    let by_route: BTreeMap<&str, &Series> = out.iter().map(|s| (s.label("route"), s)).collect();
    assert_eq!(by_route["/"].timestamps(), [0, 30_000]);
    assert_eq!(by_route["/"].values(), [2.0, 5.0]);
    assert_eq!(by_route["/api"].timestamps(), [0, 30_000]);
    assert_eq!(by_route["/api"].values(), [100.0, 100.0]);
    assert!(out.iter().all(|s| s.labels().count() == 1), "{out:?}");
}

#[test]
fn without_drops_the_listed_labels_and_the_metric_name() {
    let out = query(
        "max without (pod) (http_requests_total)",
        RangeQuery::new(0, 30_000, 30_000),
    );
    assert_eq!(out.len(), 2);
    let slash = out.iter().find(|s| s.label("route") == "/").unwrap();
    assert_eq!(slash.labels().collect::<Vec<_>>(), vec![("route", "/")]);
    assert_eq!(slash.timestamps(), [0, 30_000]);
    assert_eq!(slash.values(), [1.0, 3.0]);
}

#[test]
fn a_group_lives_exactly_as_long_as_its_series() {
    // envoy-3 has samples at 0, 30, 60, 90s and is visible through the 5m
    // lookback until t < 90s + 5m = 390s. Its group ends where it ends;
    // the "/" group runs to the end of the query.
    let out = query(
        "count by (route) (http_requests_total)",
        RangeQuery::new(0, 600_000, 30_000),
    );
    let api = out.iter().find(|s| s.label("route") == "/api").unwrap();
    assert_eq!(api.timestamps().len(), 13);
    assert_eq!(api.timestamps().last(), Some(&360_000));
    assert_eq!(api.values().last(), Some(&1.0));
    // The "/" series end at 300s and expire at 600s: 20 steps, 0..=570s.
    let slash = out.iter().find(|s| s.label("route") == "/").unwrap();
    assert_eq!(slash.timestamps().len(), 20);
    assert_eq!(slash.timestamps().last(), Some(&570_000));
    assert!(slash.values().iter().all(|v| *v == 2.0));
}

#[test]
fn avg_and_the_spread_statistics() {
    let out = query(
        "avg by (route) (http_requests_total)",
        RangeQuery::new(30_000, 30_000, 30_000),
    );
    let slash = out.iter().find(|s| s.label("route") == "/").unwrap();
    assert_eq!(slash.timestamps(), [30_000]);
    assert_eq!(slash.values(), [2.5]);

    // Values at 30s on "/": 2 and 3. Population variance 0.25, stddev 0.5.
    let out = query(
        "stdvar by (route) (http_requests_total)",
        RangeQuery::new(30_000, 30_000, 30_000),
    );
    let slash = out.iter().find(|s| s.label("route") == "/").unwrap();
    assert_eq!(slash.values(), [0.25]);
    let out = query(
        "stddev by (route) (http_requests_total)",
        RangeQuery::new(30_000, 30_000, 30_000),
    );
    let slash = out.iter().find(|s| s.label("route") == "/").unwrap();
    assert_eq!(slash.values(), [0.5]);
}

#[test]
fn by_can_keep_the_metric_name() {
    let out = query(
        r#"count by (__name__) ({__name__=~".+"})"#,
        RangeQuery::new(0, 0, 30_000),
    );
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0].labels().collect::<Vec<_>>(),
        vec![("__name__", "http_requests_total")]
    );
    assert_eq!(out[0].timestamps(), [0]);
    assert_eq!(out[0].values(), [3.0]);
}

/// `avg`'s overflow switch must not trip on a group's very first sample:
/// a lone `+Inf` averaged with a plain value must stay `+Inf`, not fold
/// to NaN. Own fixture, since [`source`] has no infinite series.
#[test]
fn avg_of_a_group_with_an_infinite_series_stays_infinite() {
    let source = Arc::new(MemorySeriesSource::from_descriptions(
        &load(&[
            r#"pos_inf{group="a", pod="p1"} +Inf +Inf +Inf"#,
            r#"pos_inf{group="a", pod="p2"} 2+0x2"#,
        ]),
        30.0,
    ));
    let batches = Engine::blocking()
        .unwrap()
        .range_query(
            source.as_ref(),
            "avg by (group) (pos_inf)",
            &RangeQuery::new(0, 60_000, 30_000),
        )
        .unwrap();
    let out = promql_engine::series::decode(&batches).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].timestamps(), [0, 30_000, 60_000]);
    assert!(
        out[0].values().iter().all(|v| *v == f64::INFINITY),
        "{:?}",
        out[0].values()
    );
}

#[test]
fn an_aggregation_over_nothing_is_nothing() {
    let out = query("sum(no_such_metric)", RangeQuery::new(0, 60_000, 30_000));
    assert!(out.is_empty(), "{out:?}");
    let out = query(
        "sum by (pod) (no_such_metric)",
        RangeQuery::new(0, 60_000, 30_000),
    );
    assert!(out.is_empty(), "{out:?}");
}

#[test]
fn aggregations_nest() {
    let out = query(
        "max(sum by (route) (http_requests_total))",
        RangeQuery::new(0, 30_000, 30_000),
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].timestamps(), [0, 30_000]);
    assert_eq!(out[0].values(), [100.0, 100.0]);
}

#[test]
fn selection_tracks_winners_and_keeps_full_labels() {
    let range = RangeQuery::new(0, 60_000, 30_000);
    let out = query("topk by (route) (1, http_requests_total)", range);
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].label("__name__"), "http_requests_total");
    assert_eq!(out[0].label("pod"), "envoy-1");
    assert_eq!(out[0].timestamps(), [0]);
    assert_eq!(out[1].timestamps(), [30_000, 60_000]);
    assert_eq!(out[1].values(), [3., 5.]);
    assert_eq!(out[2].values(), [100.; 3]);
    let out = query("bottomk without (pod) (1.9, http_requests_total)", range);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].values(), [1., 2., 3.]);
}

#[test]
fn selection_uses_the_scalar_at_each_step() {
    for param in [
        "scalar(http_requests_total{pod=\"envoy-1\"})",
        "1 + time()/30",
    ] {
        let out = query(
            &format!("count(topk({param}, http_requests_total))"),
            RangeQuery::new(0, 60_000, 30_000),
        );
        assert_eq!(out[0].values(), [1., 2., 3.]);
    }
}

#[test]
fn selection_evaluates_wrapped_scalar_parameters_before_validating_k() {
    let source = MemorySeriesSource::from_descriptions(
        &load(&[
            "k 1 2 3",
            "neg -1 -2 -3",
            r#"x{id="a"} 1 1 1"#,
            r#"x{id="b"} 2 2 2"#,
            r#"x{id="c"} 3 3 3"#,
        ]),
        1.,
    );
    let engine = Engine::blocking().unwrap();
    for (param, expected) in [
        ("scalar(k) + 1", [2., 3., 3.]),
        ("-scalar(neg)", [1., 2., 3.]),
        ("4 - (scalar(k) * 1)", [3., 2., 1.]),
        ("scalar(k) - time()", [1., 1., 1.]),
        ("scalar(k) + scalar(neg) + 2", [2., 2., 2.]),
    ] {
        for op in ["topk", "bottomk"] {
            let q = format!("count({op}({param}, x))");
            let batches = engine
                .range_query(&source, &q, &RangeQuery::new(0, 2000, 1000))
                .unwrap();
            let rows = promql_engine::series::decode(&batches).unwrap();
            assert_eq!(rows[0].values(), expected, "{q}");
        }
    }
}

#[test]
fn instant_selection_orders_groups_by_first_present_member_even_when_it_loses() {
    use std::num::NonZeroUsize;

    // The first present label set is in z, but a sorts first both by
    // grouping key and by smallest winning label set. Row 0 is filtered.
    let source = MemorySeriesSource::from_descriptions(
        &load(&[
            r#"x{a="0",g="a"} 0"#,
            r#"x{a="1",g="z"} 5"#,
            r#"x{a="2",g="a"} 4"#,
            r#"x{a="3",g="a"} 7"#,
            r#"x{a="4",g="z"} 6"#,
            r#"x{a="5",g="z"} 8"#,
            r#"x{a="6",g="z"} 1"#,
            r#"x{a="7",g="z"} 2"#,
        ]),
        1.,
    )
    .partitions(NonZeroUsize::new(4).unwrap());
    let engine = Engine::blocking().unwrap();
    for (op, expected) in [
        ("topk by (g)", ["5", "4", "3", "2"]),
        ("bottomk without (a)", ["6", "7", "2", "3"]),
    ] {
        let q = format!("{op} (2, x > 0)");
        let promql_engine::InstantResult::Vector(batches) =
            engine.instant_query(&source, &q, 0).unwrap()
        else {
            panic!("expected an instant vector");
        };
        let rows = promql_engine::series::decode(&batches).unwrap();
        assert_eq!(
            rows.iter().map(|s| s.label("a")).collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn selection_orders_instant_winners() {
    let out = query(
        "bottomk(9999999999, http_requests_total)",
        RangeQuery::new(30_000, 30_000, 30_000),
    );
    assert_eq!(
        out.iter().map(|s| s.values()[0]).collect::<Vec<_>>(),
        [2., 3., 100.]
    );
    let out = query(
        "topk(2, http_requests_total)",
        RangeQuery::new(30_000, 30_000, 30_000),
    );
    assert_eq!(
        out.iter().map(|s| s.values()[0]).collect::<Vec<_>>(),
        [100., 3.]
    );
}

#[test]
fn selection_checks_the_parameter_even_for_an_empty_vector() {
    let engine = Engine::blocking().unwrap();
    let range = RangeQuery::new(0, 60_000, 30_000);
    for (param, msg) in [
        ("NaN", "Parameter value is NaN"),
        ("scalar(missing)", "Parameter value is NaN"),
        ("scalar(missing) + 1", "Parameter value is NaN"),
        ("+Inf", "Scalar value +Inf overflows int64"),
        ("1e20", "Scalar value 1e+20 overflows int64"),
        ("(time()-1)*1e20", "Scalar value -1e+20 underflows int64"),
    ] {
        let q = format!("topk({param},missing)");
        let err = engine
            .range_query(source().as_ref(), &q, &range)
            .unwrap_err();
        assert!(
            matches!(&err, EngineError::Query(m) if m.contains(msg)),
            "{q}: {err:?}"
        );
    }
    for param in ["-Inf", "0.9", "-2", "0"] {
        assert!(query(&format!("bottomk({param},http_requests_total)"), range).is_empty());
    }
    assert_eq!(
        query("topk(1,vector(2))", RangeQuery::new(0, 0, 1))[0].values(),
        [2.]
    );
}

#[test]
fn selection_matches_full_sort_across_blocks_partitions_and_churn() {
    use promql_engine::series::{coalesce, decode};
    use std::num::{NonZeroU64, NonZeroUsize};
    let engine = Engine::blocking().unwrap();
    let ts: Vec<_> = (0..20).map(|i| i * 1000).collect();
    let limits: Vec<_> = (0..20).map(|i| ((i * 7) % 11) as f64).collect();
    let mut input = vec![Series::new(&[("__name__", "k")], ts.clone(), limits.clone()).unwrap()];
    for i in 0..40 {
        let values = (0..20).map(|t| ((i * 31 + t * 13) % 17) as f64).collect();
        input.push(
            Series::new(
                &[("__name__", "x"), ("id", &format!("{i:02}"))],
                ts.clone(),
                values,
            )
            .unwrap(),
        );
    }
    let source = MemorySeriesSource::try_new(input.clone())
        .unwrap()
        .blocks(NonZeroU64::new(5000).unwrap())
        .partitions(NonZeroUsize::new(4).unwrap())
        .rows_per_batch(NonZeroUsize::new(3).unwrap());
    for op in ["topk", "bottomk"] {
        for k in ["5", "scalar(k)"] {
            let q = format!("{op}({k},x)");
            let batches = engine
                .range_query(&source, &q, &RangeQuery::new(0, 19000, 1000))
                .unwrap();
            let out = coalesce(decode(&batches).unwrap()).unwrap();
            for (step, t) in ts.iter().enumerate() {
                let mut expected: Vec<_> = input[1..]
                    .iter()
                    .map(|s| (s.label("id"), s.values()[step]))
                    .collect();
                expected.sort_by(|a, b| {
                    if op == "topk" {
                        b.1.total_cmp(&a.1)
                    } else {
                        a.1.total_cmp(&b.1)
                    }
                });
                expected.truncate(if k == "5" { 5 } else { limits[step] as usize });
                expected.sort_by_key(|x| x.0);
                let actual: Vec<_> = out
                    .iter()
                    .filter_map(|s| {
                        s.timestamps()
                            .binary_search(t)
                            .ok()
                            .map(|i| (s.label("id"), s.values()[i]))
                    })
                    .collect();
                assert_eq!(actual, expected, "{q} at {t}");
            }
        }
    }
}

#[test]
fn selection_ranks_nan_last_and_compares_zeros_numerically() {
    let source = MemorySeriesSource::from_descriptions(
        &load(&[r#"x{id="a"} -0"#, r#"x{id="b"} 0"#, r#"x{id="c"} NaN"#]),
        1.,
    );
    let engine = Engine::blocking().unwrap();
    for op in ["topk", "bottomk"] {
        for k in [1, 3] {
            let batches = engine
                .range_query(&source, &format!("{op}({k},x)"), &RangeQuery::new(0, 0, 1))
                .unwrap();
            let out = promql_engine::series::decode(&batches).unwrap();
            assert_eq!(out.len(), k);
            if k == 1 {
                assert_eq!(out[0].label("id"), "a");
                assert!(out[0].values()[0].is_sign_negative());
            } else {
                assert!(out[2].values()[0].is_nan());
            }
        }
    }
}

#[test]
fn remaining_parameterized_aggregations_are_named_as_unsupported() {
    let engine = Engine::blocking().unwrap();
    for (q, what) in [
        (
            "quantile(0.5, http_requests_total)",
            "the quantile aggregation",
        ),
        (
            "count_values(\"v\", http_requests_total)",
            "the count_values aggregation",
        ),
    ] {
        match engine.range_query(source().as_ref(), q, &RangeQuery::new(0, 0, 30_000)) {
            Err(EngineError::Unsupported(f)) => assert_eq!(f, what, "{q}"),
            other => panic!("{q}: {other:?}"),
        }
    }
}

#[tokio::test]
async fn the_plan_is_an_aggregate_over_the_label_fields() {
    let engine = Engine::new();
    let source = source();
    let plan = engine
        .plan_async(
            source.as_ref(),
            "sum by (route) (http_requests_total)",
            &RangeQuery::new(0, 60_000, 30_000),
        )
        .await
        .unwrap();
    let rendered = promql_engine::explain_plan(&plan);
    assert!(
        rendered.contains("Aggregate: sum by (route) (samples, 0..60000 step 30s) per block"),
        "{rendered}"
    );
    assert!(rendered.contains("SeriesEval: vector_selector(samples, 0..60000 step 30s, lookback 5m) per series per block"), "{rendered}");
    assert_eq!(
        promql_engine::series::label_names(plan.schema().as_arrow()),
        ["route"]
    );
}
