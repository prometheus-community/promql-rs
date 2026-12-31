//! A query nested too deeply is an error, not a stack overflow: the parser
//! must neither build nor free a tree that is too deep to walk. Every case
//! runs on a 2 MiB stack, which is what a Tokio worker has.

use std::thread::JoinHandle;

use promql_parser::ast::Expr;
use promql_parser::{parse_expr, ParseErrors};

fn on_a_worker_stack(f: impl FnOnce() + Send + 'static) -> JoinHandle<()> {
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(f)
        .unwrap()
}

/// Deep enough that a debug build runs out of a 2 MiB stack freeing the tree.
const FAR_TOO_DEEP: usize = 25_000;

/// Queries `n` levels deep, one for each way to nest.
fn shapes(n: usize) -> Vec<String> {
    let nest = |open: &str, close: &str| format!("{}x{}", open.repeat(n), close.repeat(n));
    let chain = |op: &str| vec!["x"; n + 1].join(op);
    vec![
        nest("(", ")"),
        nest("-", ""),
        nest("abs(", ")"),
        nest("sum(", ")"),
        nest("", "[5m:1m]"),
        chain(" or "),
        chain(" + "),
        chain(" ^ "),
        chain(" == on (a) "),
    ]
}

fn is_too_deep(result: &Result<Expr, ParseErrors>) -> bool {
    matches!(result, Err(e) if e.to_string().contains("nested too deeply"))
}

/// Each query on a thread of its own: lexing the largest takes a debug build
/// seconds.
fn assert_refused(queries: Vec<String>) {
    let threads: Vec<_> = queries
        .into_iter()
        .map(|query| {
            on_a_worker_stack(move || {
                let shown: String = query.chars().take(20).collect();
                assert!(is_too_deep(&parse_expr(&query)), "{shown}");
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn a_query_nested_too_deeply_is_refused() {
    assert_refused(shapes(1_001));
    assert_refused(shapes(FAR_TOO_DEEP));
}

/// The part before a syntax error is built and freed as well.
#[test]
fn a_deep_query_with_a_syntax_error_is_refused() {
    let deep = [
        "(".repeat(FAR_TOO_DEEP) + "x",
        "-".repeat(FAR_TOO_DEEP) + "x +",
        vec!["x"; FAR_TOO_DEEP].join(" or ") + ")",
    ];
    assert_refused(deep.into());
}

#[test]
fn a_tree_at_the_limit_can_be_walked() {
    on_a_worker_stack(|| {
        for query in shapes(999) {
            let shown: String = query.chars().take(20).collect();
            let expr = parse_expr(&query).unwrap_or_else(|e| panic!("{shown}: {e}"));
            assert_eq!(expr.clone(), expr);
            assert!(!expr.to_string().is_empty());
            assert!(!format!("{expr:?}").is_empty());
            expr.position_range();
            expr.value_type();
        }
    })
    .join()
    .unwrap();
}

/// Length alone is no reason to refuse a query.
#[test]
fn a_long_query_that_is_not_deep_parses() {
    let matchers = vec![r#"a!="b""#; 5_000].join(",");
    parse_expr(&format!("x{{{matchers}}}")).unwrap();
    let labels = vec!["a"; 5_000].join(",");
    parse_expr(&format!("sum by ({labels}) (x)")).unwrap();
    let sources = vec![r#""a""#; 5_000].join(",");
    parse_expr(&format!(r#"label_join(x, "b", ",", {sources})"#)).unwrap();
}
