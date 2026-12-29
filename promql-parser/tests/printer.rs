//! Port of upstream's `printer_test.go` at ccdfcea8, plus a round trip over the
//! parse corpus.
//!
//! The duration-expression cases of `TestExprString` (`foo[step()]`,
//! `foo offset (5m)`, `foo[max_of(range(), 5s)]`, …) need a grammar that builds
//! `DurationExpr`, which this parser does not have yet; the hand-built cases
//! below print those nodes instead. `ShortString()` has no counterpart.

use std::path::PathBuf;

use promql_parser::ast::{
    BinaryExpr, DurationExpr, LabelMatcher, MatchOp, MatrixSelector, NumberLiteral, ParenExpr,
    UnaryExpr, VectorSelector,
};
use promql_parser::posrange::PositionRange;
use promql_parser::token::ItemType;
use promql_parser::{Expr, Parser, ParserOptions};
use serde::Deserialize;

fn parser() -> Parser {
    Parser::new(ParserOptions::all())
}

fn printed(input: &str) -> String {
    parser()
        .parse_expr(input)
        .unwrap_or_else(|e| panic!("{input}: {e}"))
        .to_string()
}

/// `TestExprString`: each input prints as `out`, or as itself when `out` is
/// `None`. Upstream runs the table with `EnableUnquotedUTF8Names` off; the
/// dotted and non-ASCII names here print bare, as with it on.
#[test]
fn expressions_print_as_upstream_prints_them() {
    for (input, out) in [
        (
            r#"sum by() (task:errors:rate10s{job="s"})"#,
            Some(r#"sum(task:errors:rate10s{job="s"})"#),
        ),
        (
            r#"sum by(code) (task:errors:rate10s{job="s"})"#,
            Some(r#"sum by (code) (task:errors:rate10s{job="s"})"#),
        ),
        (
            r#"sum without() (task:errors:rate10s{job="s"})"#,
            Some(r#"sum without () (task:errors:rate10s{job="s"})"#),
        ),
        (
            r#"sum without(instance) (task:errors:rate10s{job="s"})"#,
            Some(r#"sum without (instance) (task:errors:rate10s{job="s"})"#),
        ),
        (
            r#"sum by("foo.bar") (task:errors:rate10s{job="s"})"#,
            Some(r#"sum by (foo.bar) (task:errors:rate10s{job="s"})"#),
        ),
        (
            r#"sum without("foo.bar") (task:errors:rate10s{job="s"})"#,
            Some(r#"sum without (foo.bar) (task:errors:rate10s{job="s"})"#),
        ),
        (r#"topk(5, task:errors:rate10s{job="s"})"#, None),
        (
            r#"count_values("value", task:errors:rate10s{job="s"})"#,
            None,
        ),
        ("a - on() c", Some("a - on () c")),
        ("a - on(b) c", Some("a - on (b) c")),
        (
            "a - on(b) group_left(x) c",
            Some("a - on (b) group_left (x) c"),
        ),
        (
            "a - on(b) group_left(x, y) c",
            Some("a - on (b) group_left (x, y) c"),
        ),
        ("a - on(b) group_left c", Some("a - on (b) group_left () c")),
        (
            "a - on(b) group_left() (c)",
            Some("a - on (b) group_left () (c)"),
        ),
        ("a - ignoring(b) c", Some("a - ignoring (b) c")),
        ("a - ignoring() c", Some("a - c")),
        (
            "a - ignoring() group_left(__metric__) c",
            Some("a - ignoring () group_left (__metric__) c"),
        ),
        (
            "a - ignoring() group_left c",
            Some("a - ignoring () group_left () c"),
        ),
        ("Inf ^ 2", Some("(+Inf) ^ 2")),
        ("-Inf ^ 2", Some("-(+Inf) ^ 2")),
        ("Inf ^ 2 ^ 3", Some("(+Inf) ^ 2 ^ 3")),
        ("(Inf) ^ 2", Some("(+Inf) ^ 2")),
        ("(+Inf) ^ 2", None),
        ("(+inf) ^ 2", Some("(+Inf) ^ 2")),
        ("(-Inf) ^ 2", None),
        ("((Inf)) ^ 2", Some("((+Inf)) ^ 2")),
        ("-(Inf) ^ 2", Some("-(+Inf) ^ 2")),
        ("2 ^ -Inf", None),
        ("+Inf * 2", None),
        ("(-2) ^ 2", None),
        ("a + fill(-23) b", Some("a + fill (-23) b")),
        ("a + fill_left(-23) b", Some("a + fill_left (-23) b")),
        ("a + fill_right(42) b", Some("a + fill_right (42) b")),
        (
            "a + fill_left(-23) fill_right(42) b",
            Some("a + fill_left (-23) fill_right (42) b"),
        ),
        ("a + fill_left(5) fill_right(5) b", Some("a + fill (5) b")),
        (
            "a + on(b) group_left fill(-23) c",
            Some("a + on (b) group_left () fill (-23) c"),
        ),
        ("up > bool 0", None),
        ("a offset 1m", None),
        ("a offset -7m", None),
        (r#"a{c="d"}[5m] offset 1m"#, None),
        ("a[5m] offset 1m", None),
        ("a[12m] offset -3m", None),
        ("a[1h:5m] offset 1m", None),
        ("a anchored", None),
        ("a[5m] anchored", None),
        (r#"a{b="c"}[5m] anchored"#, None),
        (r#"a{b="c"}[5m] anchored offset 1m"#, None),
        (r#"a{b="c"}[5m] anchored @ start() offset 1m"#, None),
        ("a smoothed", None),
        ("a[5m] smoothed", None),
        (r#"a{b="c"}[5m] smoothed"#, None),
        (r#"a{b="c"}[5m] smoothed offset 1m"#, None),
        (r#"a{b="c"}[5m] smoothed @ start() offset 1m"#, None),
        (r#"{__name__="a"}"#, None),
        (r#"a{b!="c"}[1m]"#, None),
        (r#"a{b=~"c"}[1m]"#, None),
        (r#"a{b!~"c"}[1m]"#, None),
        ("a @ 10", Some("a @ 10.000")),
        ("a[1m] @ 10", Some("a[1m] @ 10.000")),
        ("a @ start()", None),
        ("a @ end()", None),
        ("a[1m] @ start()", None),
        ("a[1m] @ end()", None),
        (r#"{__name__="",a="x"}"#, None),
        (r#"{"a.b"="c"}"#, Some(r#"{a.b="c"}"#)),
        (r#"{"0"="1"}"#, None),
        (r#"{"_0"="1"}"#, Some(r#"{_0="1"}"#)),
        (r#"{""="0"}"#, None),
        (r#"{``="0"}"#, Some(r#"{""="0"}"#)),
        ("1048576", None),
        ("predict_linear(foo[1h], 3000)", None),
        (r#"sum by("üüü") (foo)"#, Some("sum by (üüü) (foo)")),
        (
            r#"sum without("äää") (foo)"#,
            Some("sum without (äää) (foo)"),
        ),
        (
            r#"count by("ööö", job) (foo)"#,
            Some("count by (ööö, job) (foo)"),
        ),
    ] {
        assert_eq!(printed(input), out.unwrap_or(input), "{input}");
    }
}

/// Upstream keeps `-5m` a unary minus; this grammar folds the sign into the
/// duration literal, and Go's `model.Duration` would print it empty. Each
/// output here is what upstream's `String()` prints for the same input.
#[test]
fn a_negative_duration_literal_keeps_its_sign() {
    for input in ["-5m", "-5m + 1", "1 - -5m", "-1h30m * 2"] {
        assert_eq!(printed(input), input);
    }
}

/// `TestBinaryExprUTF8Labels`, with the names bare as upstream prints them
/// with `EnableUnquotedUTF8Names` on.
#[test]
fn matching_labels_print_bare() {
    for (input, out) in [
        (r#"foo / on("äää") bar"#, "foo / on (äää) bar"),
        (r#"foo / ignoring("üüü") bar"#, "foo / ignoring (üüü) bar"),
        (
            r#"foo / on("äää") group_left("ööö") bar"#,
            "foo / on (äää) group_left (ööö) bar",
        ),
        (
            r#"foo / on("äää") group_right("ööö") bar"#,
            "foo / on (äää) group_right (ööö) bar",
        ),
        (
            r#"foo / on(legacy, "üüü") bar"#,
            "foo / on (legacy, üüü) bar",
        ),
        (
            "foo / on(job, instance) bar",
            "foo / on (job, instance) bar",
        ),
    ] {
        assert_eq!(printed(input), out, "{input}");
    }
}

fn matcher(name: &str, value: &str) -> LabelMatcher {
    LabelMatcher {
        name: name.to_string(),
        op: MatchOp::Equal,
        value: value.to_string(),
        pos_range: PositionRange::default(),
    }
}

fn selector(name: &str, label_matchers: Vec<LabelMatcher>) -> VectorSelector {
    VectorSelector {
        name: name.to_string(),
        original_offset_secs: 0.0,
        original_offset_expr: None,
        offset_secs: 0.0,
        timestamp: None,
        skip_histogram_buckets: false,
        start_or_end: None,
        label_matchers,
        bypass_empty_matcher_check: false,
        anchored: false,
        smoothed: false,
        pos_range: PositionRange::default(),
    }
}

fn number(val: f64) -> Expr {
    Expr::NumberLiteral(NumberLiteral {
        val,
        duration: false,
        pos_range: PositionRange::default(),
    })
}

fn duration(val: f64) -> Expr {
    Expr::NumberLiteral(NumberLiteral {
        val,
        duration: true,
        pos_range: PositionRange::default(),
    })
}

fn binary(op: ItemType, lhs: Expr, rhs: Expr) -> Expr {
    Expr::Binary(BinaryExpr {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        vector_matching: None,
        return_bool: false,
    })
}

fn paren(expr: Expr) -> Expr {
    Expr::Paren(ParenExpr {
        expr: Box::new(expr),
        pos_range: PositionRange::default(),
    })
}

/// `TestVectorSelector_String`.
#[test]
fn hand_built_selectors_print_their_name_once() {
    for (vs, out) in [
        (selector("", vec![]), ""),
        (selector("foobar", vec![]), "foobar"),
        (
            selector("foobar", vec![matcher("a", "x")]),
            r#"foobar{a="x"}"#,
        ),
        (
            selector("foobar", vec![matcher("a", "x"), matcher("b", "y")]),
            r#"foobar{a="x",b="y"}"#,
        ),
        (
            selector("", vec![matcher("a", "x"), matcher("b", "y")]),
            r#"{a="x",b="y"}"#,
        ),
        (
            selector("foobar", vec![matcher("__name__", "foobar")]),
            "foobar",
        ),
        (
            selector("", vec![matcher("__name__", "foobar")]),
            r#"{__name__="foobar"}"#,
        ),
        (
            selector("", vec![matcher("__name__", ""), matcher("a", "x")]),
            r#"{__name__="",a="x"}"#,
        ),
    ] {
        assert_eq!(vs.to_string(), out);
    }
}

/// `TestMatrixSelector_String`; this AST has no operand-less matrix selector.
#[test]
fn hand_built_matrix_selectors_print_their_operand() {
    for (operand, out) in [
        (
            Expr::VectorSelector(selector("foobar", vec![])),
            "foobar[5m]",
        ),
        (number(1.0), "1[5m]"),
    ] {
        let ms = MatrixSelector {
            vector_selector: Box::new(operand),
            range_secs: 300.0,
            range_expr: None,
            end_pos: 0,
        };
        assert_eq!(ms.to_string(), out);
    }
}

/// `TestBinaryExpr_String`: the parser only puts `+Inf` on the left of `^`
/// with a sign, but a rewritten AST can hold a negative number or a unary
/// expression there.
#[test]
fn a_signed_base_of_a_power_prints_in_parentheses() {
    let neg_foo = Expr::Unary(UnaryExpr {
        op: ItemType::Sub,
        expr: Box::new(Expr::VectorSelector(selector("foo", vec![]))),
        start_pos: 0,
    });
    let (mut nested, mut nested_str) = (number(2.0), "2".to_string());
    for _ in 0..40 {
        nested = binary(ItemType::Pow, paren(nested), number(2.0));
        nested_str = format!("({nested_str}) ^ 2");
    }
    for (expr, out) in [
        (
            binary(ItemType::Pow, number(f64::INFINITY), number(2.0)),
            "(+Inf) ^ 2",
        ),
        (binary(ItemType::Pow, number(-2.0), number(2.0)), "(-2) ^ 2"),
        (binary(ItemType::Pow, neg_foo, number(2.0)), "(-foo) ^ 2"),
        (
            binary(
                ItemType::Pow,
                Expr::StepInvariant(Box::new(number(-2.0))),
                number(2.0),
            ),
            "(-2) ^ 2",
        ),
        (binary(ItemType::Mul, number(-2.0), number(2.0)), "-2 * 2"),
        (nested, &nested_str),
    ] {
        assert_eq!(expr.to_string(), out);
    }
}

fn dur(op: ItemType, lhs: Option<Expr>, rhs: Option<Expr>, wrapped: bool) -> DurationExpr {
    DurationExpr {
        op,
        lhs: lhs.map(Box::new),
        rhs: rhs.map(Box::new),
        wrapped,
        start_pos: 0,
        end_pos: 0,
    }
}

/// The duration-expression cases of `TestExprString`, built by hand since the
/// grammar does not build them yet.
#[test]
fn hand_built_duration_expressions_print_as_upstream_prints_them() {
    let step = || Expr::Duration(dur(ItemType::Step, None, None, false));
    let range_of = |range: DurationExpr| MatrixSelector {
        vector_selector: Box::new(Expr::VectorSelector(selector("foo", vec![]))),
        range_secs: 0.0,
        range_expr: Some(Box::new(range)),
        end_pos: 0,
    };
    let offset_by = |offset: DurationExpr| VectorSelector {
        original_offset_expr: Some(Box::new(offset)),
        ..selector("foo", vec![])
    };
    let min_of = dur(
        ItemType::Min,
        Some(step()),
        Some(Expr::Duration(dur(
            ItemType::Sub,
            None,
            Some(number(1.0)),
            false,
        ))),
        false,
    );
    for (got, out) in [
        (
            range_of(dur(ItemType::Step, None, None, false)).to_string(),
            "foo[step()]",
        ),
        (
            range_of(dur(ItemType::Sub, None, Some(step()), false)).to_string(),
            "foo[-step()]",
        ),
        (
            range_of(dur(ItemType::Step, None, None, true)).to_string(),
            "foo[(step())]",
        ),
        (
            offset_by(dur(ItemType::Add, None, Some(number(5.0)), true)).to_string(),
            "foo offset (5)",
        ),
        (
            offset_by(dur(ItemType::Sub, None, Some(duration(1.001)), true)).to_string(),
            "foo offset (-1s1ms)",
        ),
        (
            range_of(dur(
                ItemType::Sub,
                Some(number(200.0)),
                Some(Expr::Duration(min_of)),
                false,
            ))
            .to_string(),
            "foo[200 - min_of(step(), -1)]",
        ),
        (
            range_of(dur(
                ItemType::Max,
                Some(Expr::Duration(dur(ItemType::Range, None, None, false))),
                Some(duration(5.0)),
                false,
            ))
            .to_string(),
            "foo[max_of(range(), 5s)]",
        ),
    ] {
        assert_eq!(got, out);
    }
}

/// Upstream's `TestUnquotedUTF8NamesPrinting` with the option on: a name
/// quotes only when the lexer would not read it bare.
#[test]
fn utf8_names_print_bare() {
    for (input, out) in [
        (r#"温度{場所="東京"}"#, r#"温度{場所="東京"}"#),
        ("http.requests[5m] offset 1m", "http.requests[5m] offset 1m"),
        ("http.requests[5m:1m] @ 1", "http.requests[5m:1m] @ 1.000"),
        (r#"foo{"service.name"="api"}"#, r#"foo{service.name="api"}"#),
        (
            "sum by (service.name, équipe) (foo)",
            "sum by (service.name, équipe) (foo)",
        ),
        (
            "sum without (service.name) (foo)",
            "sum without (service.name) (foo)",
        ),
        (
            "foo + on (service.name) group_left (équipe) bar",
            "foo + on (service.name) group_left (équipe) bar",
        ),
        (
            "foo + ignoring (service.name) group_right (équipe) bar",
            "foo + ignoring (service.name) group_right (équipe) bar",
        ),
        (
            r#"foo{".name"="x", "ö"="y", "😀"="z"}"#,
            r#"foo{".name"="x","😀"="z",ö="y"}"#,
        ),
        ("sum by (a:b) (foo)", r#"sum by ("a:b") (foo)"#),
        ("foo + on (a:b) bar", r#"foo + on ("a:b") bar"#),
        (r#"foo:bar{job="api"}"#, r#"foo:bar{job="api"}"#),
        (
            r#"{__name__="http.requests"}"#,
            r#"{__name__="http.requests"}"#,
        ),
    ] {
        assert_eq!(printed(input), out, "{input}");
        assert_eq!(printed(out), out, "{input} round trip");
    }
}

fn quoted(input: &str) -> String {
    parser()
        .parse_expr(input)
        .unwrap_or_else(|e| panic!("{input}: {e}"))
        .printer()
        .quoted_names()
        .to_string()
}

/// The quoting cases of `TestExprString` and all of
/// `TestBinaryExprUTF8Labels`, verbatim: upstream runs both with
/// `EnableUnquotedUTF8Names` off, which `quoted_names` prints.
#[test]
fn quoted_names_print_as_upstream_prints_them_by_default() {
    for (input, out) in [
        (
            r#"sum by("foo.bar") (task:errors:rate10s{job="s"})"#,
            r#"sum by ("foo.bar") (task:errors:rate10s{job="s"})"#,
        ),
        (
            r#"sum without("foo.bar") (task:errors:rate10s{job="s"})"#,
            r#"sum without ("foo.bar") (task:errors:rate10s{job="s"})"#,
        ),
        (r#"{__name__="a"}"#, r#"{__name__="a"}"#),
        (r#"{__name__="",a="x"}"#, r#"{__name__="",a="x"}"#),
        (r#"{"a.b"="c"}"#, r#"{"a.b"="c"}"#),
        (r#"{"0"="1"}"#, r#"{"0"="1"}"#),
        (r#"{"_0"="1"}"#, r#"{_0="1"}"#),
        (r#"{""="0"}"#, r#"{""="0"}"#),
        (r#"sum by("üüü") (foo)"#, r#"sum by ("üüü") (foo)"#),
        (
            r#"sum without("äää") (foo)"#,
            r#"sum without ("äää") (foo)"#,
        ),
        (
            r#"count by("ööö", job) (foo)"#,
            r#"count by ("ööö", job) (foo)"#,
        ),
        (r#"foo / on("äää") bar"#, r#"foo / on ("äää") bar"#),
        (
            r#"foo / ignoring("üüü") bar"#,
            r#"foo / ignoring ("üüü") bar"#,
        ),
        (
            r#"foo / on("äää") group_left("ööö") bar"#,
            r#"foo / on ("äää") group_left ("ööö") bar"#,
        ),
        (
            r#"foo / on("äää") group_right("ööö") bar"#,
            r#"foo / on ("äää") group_right ("ööö") bar"#,
        ),
        (
            r#"foo / on(legacy, "üüü") bar"#,
            r#"foo / on (legacy, "üüü") bar"#,
        ),
        (
            "foo / on(job, instance) bar",
            "foo / on (job, instance) bar",
        ),
    ] {
        assert_eq!(quoted(input), out, "{input}");
    }
}

/// A bare UTF-8 name moves into the braces, and the style reaches names
/// nested in every node that holds an expression. A node that printed its
/// operand without the style would leave one of these names bare.
#[test]
fn quoted_names_reach_every_nested_name() {
    for (input, out) in [
        (
            r#"http.requests{service.name="api"}"#,
            r#"{"service.name"="api",__name__="http.requests"}"#,
        ),
        ("温度", r#"{__name__="温度"}"#),
        ("foo:bar", "foo:bar"),
        (
            "sum by (a.b) (rate(x.y[5m] offset 1m))",
            r#"sum by ("a.b") (rate({__name__="x.y"}[5m] offset 1m))"#,
        ),
        (
            "max_over_time((-a.b)[1h:1m] @ 10)",
            r#"max_over_time((-{__name__="a.b"})[1h:1m] @ 10.000)"#,
        ),
        (
            "topk(scalar(k.v), x.y) ^ 2",
            r#"topk(scalar({__name__="k.v"}), {__name__="x.y"}) ^ 2"#,
        ),
        (
            "a.b + on (c.d) group_left (e.f) g.h",
            r#"{__name__="a.b"} + on ("c.d") group_left ("e.f") {__name__="g.h"}"#,
        ),
    ] {
        assert_eq!(quoted(input), out, "{input}");
        assert_eq!(quoted(out), out, "{input}: {out} reads back");
    }
}

/// Upstream's legacy metric name rule admits a leading `:`, which Go's lexer
/// reads bare and this one does not; quoted output follows Go.
#[test]
fn quoted_names_keep_a_leading_colon_bare_as_go_does() {
    let vs = Expr::VectorSelector(selector(":foo", vec![matcher("a", "x")]));
    assert_eq!(vs.printer().quoted_names().to_string(), r#":foo{a="x"}"#);
    assert_eq!(vs.to_string(), r#"{__name__=":foo",a="x"}"#);
}

/// A rewrite can set a name the lexer would not read bare; upstream would
/// print it bare and unparsable.
#[test]
fn a_hand_built_name_that_does_not_lex_moves_into_the_braces() {
    for (name, out) in [
        ("foo-bar", r#"{__name__="foo-bar",a="x"}"#),
        (":foo", r#"{__name__=":foo",a="x"}"#),
        ("5xx", r#"{__name__="5xx",a="x"}"#),
        ("http.requests", r#"http.requests{a="x"}"#),
    ] {
        let vs = selector(name, vec![matcher("a", "x")]);
        assert_eq!(vs.to_string(), out, "{name}");
        assert_eq!(printed(out), out, "{name} round trip");
    }
}

#[derive(Deserialize)]
struct Corpus {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    input: String,
    #[serde(default)]
    fail: bool,
}

/// A query that parses prints one that parses again and prints the same,
/// with names bare and quoted. A printer that drops a modifier or a
/// parenthesis, or emits something the grammar rejects, breaks one of the
/// two. Quoted output need not read back as the bare query: `x.y` quotes as
/// `{__name__="x.y"}`, a selector with no name. Returns whether `input` parsed.
fn round_trips(parser: &Parser, input: &str) -> bool {
    let Ok(expr) = parser.parse_expr(input) else {
        return false;
    };
    let once = expr.to_string();
    let again = parser
        .parse_expr(&once)
        .unwrap_or_else(|e| panic!("{input:?} printed {once:?}: {e}"));
    assert_eq!(again.to_string(), once, "{input:?}");
    let quoted = expr.printer().quoted_names().to_string();
    let read_back = parser
        .parse_expr(&quoted)
        .unwrap_or_else(|e| panic!("{input:?} printed quoted {quoted:?}: {e}"));
    let requoted = read_back.printer().quoted_names().to_string();
    assert_eq!(requoted, quoted, "{input:?}");
    true
}

#[test]
fn every_parse_corpus_expression_round_trips() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parse_test_corpus.json");
    let corpus: Corpus = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let parser = parser();
    let checked = corpus
        .cases
        .iter()
        .filter(|c| !c.fail && round_trips(&parser, &c.input))
        .count();
    assert!(checked >= 150, "only {checked} corpus expressions parsed");
}

/// The queries of the promqltest corpus: `eval instant at <t> <expr>` and
/// `eval range from <t> to <t> step <d> <expr>`.
#[test]
fn every_promqltest_query_round_trips() {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../promql-conformance/testdata/prometheus");
    let parser = parser();
    let (mut evals, mut checked) = (0, 0);
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "test") {
            continue;
        }
        for line in std::fs::read_to_string(&path).unwrap().lines() {
            let mut words = line.trim_start().splitn(2, ' ');
            if !words.next().unwrap().starts_with("eval") {
                continue;
            }
            let rest = words.next().unwrap_or_default();
            let skip = match rest.split(' ').next() {
                Some("instant") => 3, // instant at <t>
                Some("range") => 7,   // range from <t> to <t> step <d>
                _ => panic!("{}: {line}", path.display()),
            };
            let query = rest.splitn(skip + 1, ' ').nth(skip).unwrap_or_default();
            evals += 1;
            checked += usize::from(round_trips(&parser, query));
        }
    }
    assert!(
        evals > 2000,
        "only {evals} evals found in {}",
        dir.display()
    );
    // The rest use grammar this parser lacks: the trim operators, `@ 100s`,
    // duration expressions (`step()`, `range()`, arithmetic in a range or
    // offset), `start()`, `end()`, `step()` and `range()` as functions; two
    // are invalid on purpose. A drop here means the eval lines were misread.
    // Keep the floor at the parse rate, rounded down: left behind when the
    // grammar grows, it lets a whole file's evals stop parsing unseen.
    assert!(
        checked * 100 >= evals * 91,
        "only {checked} of {evals} queries parsed"
    );
}
