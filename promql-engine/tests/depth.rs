//! A query nested deeper than `EngineOptions::max_depth` is a query error on
//! every path, not a stack overflow that takes the process with it.

use promql_engine::{Engine, EngineError, EngineOptions, MemorySeriesSource, RangeQuery};

const MAX: usize = EngineOptions::DEFAULT_MAX_DEPTH;

fn source() -> MemorySeriesSource {
    let line = promql_parser::parse_series_desc(r#"x{a="b"} 1 2 3"#).expect("series line parses");
    MemorySeriesSource::from_descriptions(&[line], 30.0)
}

fn range() -> RangeQuery {
    RangeQuery::new(0, 60_000, 30_000)
}

/// Queries with `n` operators, functions or aggregations above the deepest
/// selector or number.
fn shapes(n: usize) -> Vec<String> {
    let nest = |open: &str, close: &str| format!("{}x{}", open.repeat(n), close.repeat(n));
    let chain = |item: &str, op: &str| vec![item; n + 1].join(op);
    vec![
        nest("+", ""),
        nest("sum(", ")"),
        nest("sort(", ")"),
        nest("x or (", ")"),
        chain("x", " or "),
        chain("x", " + "),
        chain("(x)", " and "),
        chain("1", " + "),
        chain("1", " ^ "),
    ]
}

/// A Tokio worker's 2 MiB in a release build, which the default is chosen for.
/// Debug frames are several times larger and need more.
const STACK: usize = if cfg!(debug_assertions) {
    64 << 20
} else {
    2 << 20
};

fn on_a_worker_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(f)
}

fn is_too_deep<T>(result: Result<T, EngineError>, max: usize) -> bool {
    match result {
        Err(e @ EngineError::Query(_)) => {
            assert!(e.is_user_error());
            e.to_string().contains(&format!("nests more than {max} "))
        }
        _ => false,
    }
}

#[test]
fn a_query_over_the_limit_is_refused_on_every_path() {
    let engine = Engine::new();
    // `x or (` takes two of the parser's 1,000 levels for one of these.
    for levels in [MAX + 1, 450] {
        for query in shapes(levels) {
            let (source, range) = (source(), range());
            let shown: String = query.chars().take(20).collect();
            let expr = engine.parse(&query).unwrap();
            block_on(async {
                let r = engine.plan_async(&source, &query, &range).await;
                assert!(is_too_deep(r, MAX), "plan {shown}");
                let r = engine.plan_instant_async(&source, &query, 0).await;
                assert!(is_too_deep(r, MAX), "plan_instant {shown}");
                let r = engine.prepare_async(&source, &query, &range).await;
                assert!(is_too_deep(r, MAX), "prepare {shown}");
                let r = engine.range_query_expr_async(&source, &expr, &range).await;
                assert!(is_too_deep(r, MAX), "range {shown}");
                let r = engine.instant_query_async(&source, &query, 0).await;
                assert!(is_too_deep(r, MAX), "instant {shown}");
            });
        }
    }
}

#[test]
fn a_query_at_the_limit_is_answered() {
    on_a_worker_stack(|| {
        for query in shapes(MAX) {
            let shown: String = query.chars().take(20).collect();
            let r = block_on(Engine::new().instant_query_async(&source(), &query, 0));
            assert!(r.is_ok(), "{shown}: {}", r.unwrap_err());
        }
    });
}

/// Every argument is walked, not only the first or the last.
#[test]
fn depth_is_found_in_every_operand() {
    let deep = vec!["1"; MAX + 1].join("+");
    for query in [
        format!("({deep}) * x"),
        format!("x * ({deep})"),
        format!("topk({deep}, x)"),
        format!("quantile_over_time({deep}, x[1m])"),
        format!("clamp(x, 0, {deep})"),
        format!("sum_over_time((x * ({deep}))[1m:30s])"),
        format!("({deep} + 1)[1m]"),
        format!("rate(({deep})[1m])"),
    ] {
        let r = block_on(Engine::new().instant_query_async(&source(), &query, 0));
        assert!(is_too_deep(r, MAX), "{query}");
    }
}

/// They add nothing to the plan, so they are free up to the parser's limit.
#[test]
fn parentheses_do_not_count() {
    let query = format!("{}x{}", "(".repeat(900), ")".repeat(900));
    block_on(Engine::new().instant_query_async(&source(), &query, 0)).unwrap();
}

#[test]
fn the_limit_is_an_option() {
    let engine = Engine::with_options(EngineOptions::new().with_max_depth(1));
    block_on(engine.instant_query_async(&source(), "x + x", 0)).unwrap();
    let r = block_on(engine.instant_query_async(&source(), "x + x + x", 0));
    assert!(is_too_deep(r, 1));
}
