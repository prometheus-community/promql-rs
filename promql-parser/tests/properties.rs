//! Property-based tests over queries drawn from `fixtures/promql.lark` with
//! Hegel (`hegeltest`), which shrinks a failing query along the grammar's
//! derivation, so a counterexample stays valid PromQL as it gets smaller.
//!
//! `printer.rs` checks the printer on the queries of two corpora; these
//! check it on queries nobody wrote down. Locally a run draws a fresh seed
//! and keeps failures in `.hegel/`; on CI Hegel's `ci` profile derandomizes
//! and turns the database off, so CI runs the same cases every time.
//! `HEGEL_TEST_CASES` raises the count for a longer local search.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{LazyLock, Mutex};

use hegel::generators as gs;
use hegel::TestCase;
use promql_parser::token::ItemType;
use promql_parser::{Expr, Parser, ParserOptions};
use regex::Regex;

const PROMQL: &str = include_str!("fixtures/promql.lark");

/// A query of at most `max_size` characters.
///
/// The start rule is drawn too: from `expr` alone, the walk spends its
/// budget on binary-operator chains, nine rules deep per nesting, and
/// almost never reaches a range, subquery or offset. The alphabet is ASCII
/// plus a 2-, 3- and 4-byte character, because Lark matches `"unless"i` as
/// Python's `re` does, Unicode case folding and all: `unleſs` and
/// `İgnoring` match it, and PromQL reads them as names.
fn query(tc: &TestCase, max_size: usize) -> String {
    let start = tc.draw(gs::sampled_from(vec![
        "expr",
        "postfix",
        "aggregate",
        "call",
    ]));
    tc.draw(
        gs::from_lark(PROMQL)
            .start(start)
            .max_size(max_size)
            .alphabet(
                gs::characters()
                    .max_codepoint(0x7f)
                    .include_characters("é世😀"),
            ),
    )
}

fn parser() -> Parser {
    Parser::new(ParserOptions::all())
}

/// Debug output without what a round trip may change. Reprinting moves
/// every node, since whitespace and comments go and `by()` drops out, and
/// sorts each selector's matchers, as upstream's `VectorSelector.String()`
/// does. It also adds parentheses around a signed base of `^` (`Inf ^ 2`
/// prints `(+Inf) ^ 2`), so parentheses and unary plus go too. That keeps
/// the property's teeth: a printer that drops a parenthesis the query
/// needs still changes which operator holds which operand.
///
/// A bare `ignoring()` also goes, as upstream prints it, and this parser
/// builds `None` without a modifier but the default `VectorMatching` with
/// one. Upstream builds `&VectorMatching{Card: CardOneToOne}` either way;
/// the planner reads both alike, so the two count as one shape here.
fn shape(expr: &Expr) -> String {
    static POSITIONS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"pos_range: PositionRange \{ start: \d+, end: \d+ \}|(start|end)_pos: \d+")
            .unwrap()
    });
    POSITIONS
        .replace_all(&format!("{:?}", canonical(expr.clone())), "")
        .replace(
            "Some(VectorMatching { card: OneToOne, matching_labels: [], on: false, include: [], \
             fill_values: VectorMatchFillValues { lhs: None, rhs: None } })",
            "None",
        )
}

fn canonical(expr: Expr) -> Expr {
    let c = |e: Box<Expr>| Box::new(canonical(*e));
    match expr {
        Expr::Paren(e) => canonical(*e.expr),
        Expr::Unary(e) if e.op == ItemType::Add => canonical(*e.expr),
        Expr::Unary(mut e) => {
            e.expr = c(e.expr);
            Expr::Unary(e)
        }
        Expr::VectorSelector(mut vs) => {
            vs.label_matchers
                .sort_by_key(|m| (m.name.clone(), m.value.clone(), format!("{:?}", m.op)));
            Expr::VectorSelector(vs)
        }
        Expr::MatrixSelector(mut e) => {
            e.vector_selector = c(e.vector_selector);
            Expr::MatrixSelector(e)
        }
        Expr::Subquery(mut e) => {
            e.expr = c(e.expr);
            Expr::Subquery(e)
        }
        Expr::StepInvariant(e) => Expr::StepInvariant(c(e)),
        Expr::Call(mut e) => {
            e.args = e.args.into_iter().map(canonical).collect();
            Expr::Call(e)
        }
        Expr::Binary(mut e) => {
            e.lhs = c(e.lhs);
            e.rhs = c(e.rhs);
            Expr::Binary(e)
        }
        Expr::Aggregate(mut e) => {
            e.expr = c(e.expr);
            e.param = e.param.map(c);
            Expr::Aggregate(e)
        }
        // Upstream prints `-0m` as `0s` (`printer.go` formats through
        // `model.Duration`, which has no negative zero), and so does this
        // port, though `1 / -0m` is -Inf and `1 / 0s` is +Inf. Upstream's
        // bug; until it is fixed there, the two zeros are one shape here.
        Expr::NumberLiteral(mut e) if e.duration && e.val == 0.0 => {
            e.val = 0.0;
            Expr::NumberLiteral(e)
        }
        e @ (Expr::NumberLiteral(_) | Expr::StringLiteral(_) | Expr::Duration(_)) => e,
    }
}

/// Parse, print, parse yields the AST the first parse did, and printing
/// with quoted names reaches a fixed point after one more round. The first
/// fails on a printer that drops a modifier or a parenthesis, prints a
/// float that reads back as another, or quotes a string Go would read
/// differently; the second on quoting output the grammar rejects. Quoted
/// output is not compared by AST: `x.y` quotes as `{__name__="x.y"}`, a
/// selector with no name. A query the parser rejects passes, as long as
/// the parser returns its error instead of panicking.
#[hegel::test]
fn printed_queries_parse_back_to_the_same_ast(tc: TestCase) {
    let query = query(&tc, 200);
    let parser = parser();
    let Ok(expr) = parser.parse_expr(&query) else {
        tc.event("rejected");
        return;
    };
    let printed = expr.to_string();
    tc.note(&format!("printed: {printed}"));
    let again = parser
        .parse_expr(&printed)
        .unwrap_or_else(|e| panic!("printed query does not parse: {e}"));
    assert_eq!(shape(&again), shape(&expr));

    let quoted = expr.printer().quoted_names().to_string();
    tc.note(&format!("quoted: {quoted}"));
    let read_back = parser
        .parse_expr(&quoted)
        .unwrap_or_else(|e| panic!("quoted query does not parse: {e}"));
    assert_eq!(read_back.printer().quoted_names().to_string(), quoted);
}

/// Arbitrary text, including text one edit away from a query, gets an
/// error or an AST, never a panic. The grammar-drawn queries above cover
/// valid syntax; this covers the lexer and the error paths.
#[hegel::test]
fn any_text_parses_or_errors_without_panicking(tc: TestCase) {
    let query = query(&tc, 60);
    let edit = tc.draw(gs::text().max_size(4));
    let at = tc.draw(gs::integers::<usize>().max_value(query.len()));
    let at = (0..=at).rev().find(|&i| query.is_char_boundary(i)).unwrap();
    let mangled = format!("{}{edit}{}", &query[..at], &query[at..]);
    let _ = parser().parse_expr(&mangled);
    let _ = parser().parse_expr(&tc.draw(gs::text().max_size(40)));
}

/// Upstream's answer for one query, from `tests/go-oracle`.
#[derive(serde::Deserialize)]
struct GoAnswer {
    ok: bool,
    printed: String,
    error: String,
}

/// One Go process for the whole test, fed a query per line. It exits when
/// the test process does and its stdin closes.
fn ask_go(query: &str) -> GoAnswer {
    type Oracle = (Child, ChildStdin, BufReader<ChildStdout>);
    static GO: LazyLock<Mutex<Oracle>> = LazyLock::new(|| {
        let path = std::env::var("PROMQL_GO_ORACLE")
            .expect("PROMQL_GO_ORACLE names the go-oracle binary; see tests/go-oracle/main.go");
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Mutex::new((child, stdin, stdout))
    });
    let mut go = GO.lock().unwrap_or_else(|e| e.into_inner());
    serde_json::to_writer(&mut go.1, query).unwrap();
    go.1.write_all(b"\n").unwrap();
    let mut line = String::new();
    go.2.read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap()
}

/// Errors upstream raises after parsing, in `checkAST` and the function
/// table. This parser leaves those checks to the engine's planner, so a
/// query Go rejects with one of them may parse here.
fn checked_after_parsing(go_error: &str) -> bool {
    static AFTER_PARSE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            "expected type|argument\\(s\\) in call to|unknown function|",
            "aggregation operator expected|binary expression|bool modifier can only|",
            "comparisons between scalars|filling in missing series|must not occur in ON and GROUP|",
            "metric name must not be set twice|no grouping allowed|set operator|",
            "subquery is only allowed on instant vector|unary expression only allowed|",
            "vector matching only allowed|at least one non-empty matcher|valid expression type",
        ))
        .unwrap()
    });
    AFTER_PARSE.is_match(go_error)
}

/// Rejections upstream makes that this parser does not yet, found by the
/// property below. Each goes when the parser makes the check.
fn known_divergence(go_error: &str) -> bool {
    [
        // `1or 1`, `0xfor 1`: upstream's lexer rejects a number run into a
        // name, the lrlex lexer reads `1 or 1`. The grammar cannot stop
        // Hegel drawing the two without a space between them.
        "bad number or duration syntax",
        // `x[0]`, `x[5m:0s]`: upstream checks this in the grammar action
        // for a range or step (`generated_parser.y:606`).
        "duration must be greater than 0",
        // `x[#c\n5m]`: upstream's lexer reads no comment where a duration
        // starts, right after `[` or `:`; the lrlex lexer skips it.
        "unexpected character in duration expression",
        // `sum by ("") (x)`: upstream checks grouping labels in the grammar
        // action (`generated_parser.y:437`). Not avoidable in the grammar:
        // `x or ignoring () group_right ('') - 0` reads `('')` as labels.
        "invalid label name for grouping",
        // `0x0e`, `0xbeef`: upstream's lexer reads a hex literal's `e` as
        // an exponent or a trailing unit letter as a duration. Upstream's
        // bug, not ours; this parser reads them as 14 and 48879.
        "unknown unit",
        // `{a=~"("}`: upstream compiles a regex matcher while parsing, this
        // crate when the engine plans the selector.
        "error parsing regexp",
    ]
    .iter()
    .any(|known| go_error.contains(known))
}

/// Upstream Prometheus at the commit `upstream/UPSTREAM.md` pins accepts
/// what this parser accepts, rejects what it rejects (but for the checks
/// upstream makes after parsing), and prints the same query. Needs a Go
/// toolchain and the oracle binary, so CI skips it.
#[hegel::test]
#[ignore = "needs PROMQL_GO_ORACLE, built from tests/go-oracle"]
fn upstream_parses_and_prints_queries_the_same(tc: TestCase) {
    let query = query(&tc, 200);
    let go = ask_go(&query);
    match parser().parse_expr(&query) {
        Ok(expr) if go.ok => assert_eq!(expr.printer().quoted_names().to_string(), go.printed),
        Ok(_) if checked_after_parsing(&go.error) => tc.event("Go rejects after parsing"),
        Ok(_) if known_divergence(&go.error) => tc.event("known divergence"),
        Ok(expr) => panic!("Go rejects what parses as {expr}: {}", go.error),
        Err(e) if go.ok => panic!("Go parses as {}, we reject: {e}", go.printed),
        Err(_) => tc.event("both reject"),
    }
}
