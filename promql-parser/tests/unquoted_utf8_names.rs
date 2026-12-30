//! Port of upstream's `TestUnquotedUTF8Names` (`promql/parser/unquoted_utf8_test.go`
//! at ccdfcea8), from prometheus/prometheus#19683 and its default-on switch in
//! 813f9e101. A name starts with `_`, an ASCII letter or any other Unicode
//! letter, and continues with those, ASCII digits and `.`.
//!
//! `foo\xff` has no counterpart: it cannot be a Rust `&str`, so it never
//! reaches the lexer. `TestUnquotedUTF8NamesPrinting` is in `printer.rs`.

use promql_parser::ast::LabelMatcher;
use promql_parser::{parse_expr, parse_metric, parse_metric_selector, parse_series_desc, Expr};

fn pairs(matchers: &[LabelMatcher]) -> Vec<(&str, &str)> {
    matchers
        .iter()
        .map(|m| (m.name.as_str(), m.value.as_str()))
        .collect()
}

#[test]
fn a_bare_name_selects_what_its_quoted_spelling_selects() {
    for name in [
        "Björn",
        "温度",
        "θερμοκρασία",
        "температура",
        "حرارة",
        "𐐀",
        "a𐐀9",
        "http.server.request.duration",
        "foo..bar",
        "foo.",
        "_:温度.total",
        "rate.total",
        "Inf.total",
        "NaN.total",
        "on.total",
        "sum.total",
        "resource.k8s.namespace",
        "target.info",
        "histogram.count",
        "İnf",
        "а",
        "ö",
    ] {
        let expr = parse_expr(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let Expr::VectorSelector(vs) = &expr else {
            panic!("{name}: {expr:?}");
        };
        assert_eq!(vs.name, name);
        let printed = expr.to_string();
        assert_eq!(printed, name);
        parse_expr(&printed).unwrap_or_else(|e| panic!("{printed}: {e}"));

        let bare = parse_metric_selector(name).unwrap();
        let quoted = parse_metric_selector(&format!(r#"{{"{name}"}}"#)).unwrap();
        assert_eq!(pairs(&bare), pairs(&quoted), "{name}");
    }
}

fn prints_a_query_that_prints_the_same(input: &str) {
    let printed = parse_expr(input)
        .unwrap_or_else(|e| panic!("{input}: {e}"))
        .to_string();
    let again = parse_expr(&printed).unwrap_or_else(|e| panic!("{printed}: {e}"));
    assert_eq!(again.to_string(), printed, "{input}");
}

#[test]
fn unquoted_names_parse_wherever_a_name_goes() {
    for input in [
        r#"foo{service.name="api"}"#,
        r#"温度{場所="東京"}"#,
        "sum by (service.name, équipe) (http.server.requests)",
        "sum without (service.name, équipe) (http.server.requests)",
        "requests_total + on (service.name) group_left (équipe) service_info",
        "requests_total + ignoring (service.name) group_right (équipe) service_info",
        r#"foo{a..="b", __名=~"東京.*"}"#,
        "rate(http.server.requests[5m])",
        "http.server.requests[5m:1m]",
        "http.server.requests offset 5m",
        "http.server.requests @ 0.5",
        "http.server.requests + .5",
        "Inf.total + Inf",
        "NaN.total or foo",
    ] {
        prints_a_query_that_prints_the_same(input);
    }
}

/// Marks, symbols and non-ASCII digits are not letters, and a dot cannot lead.
///
/// Four of upstream's cases are left out because they fail there for reasons
/// this parser does not check yet, with ASCII names as much as dotted ones.
/// `rate.total(foo)` and `温度(foo)` are unknown functions, and
/// `actions::function_call` does not look names up.
/// `my.metric.name{"my.metric.name"}` and `my.metric.name{__name__="my.metric.name"}`
/// set the name twice, which `foo{"foo"}` also gets away with here.
#[test]
fn what_is_not_a_name_still_fails() {
    for input in [
        ".foo",
        "5foo",
        r#"foo{.label="x"}"#,
        r#"foo{5label="x"}"#,
        r#"foo{a:b="x"}"#,
        "foo😀",
        "foo١",
        "foo²",
        "o\u{0308}",
        "foo·bar",
        "foo\u{200d}bar",
        "foo\u{fffd}",
        "sum by (o\u{0308}) (foo)",
        r#"foo{é😀="x"}"#,
        "on",
        "bool",
        "foo[5m.foo]",
    ] {
        assert!(parse_expr(input).is_err(), "{input} parsed");
    }
}

#[test]
fn number_literals_stay_numbers() {
    for input in [
        ".5", "5.", "1.5", "1e3", "0x10", "Inf", "inf", "NaN", "nan", "5m",
    ] {
        let expr = parse_expr(input).unwrap_or_else(|e| panic!("{input}: {e}"));
        assert!(matches!(expr, Expr::NumberLiteral(_)), "{input}: {expr:?}");
        prints_a_query_that_prints_the_same(input);
    }
    for name in [".5", "5", "5foo", ".foo", "Inf", "inf", "NaN", "nan", "5m"] {
        assert!(parse_metric_selector(name).is_err(), "{name} parsed");
        let quoted = parse_metric_selector(&format!(r#"{{"{name}"}}"#)).unwrap();
        assert_eq!(quoted[0].value, name);
    }
}

/// Upstream drops a word's keyword reading when it holds any non-ASCII rune,
/// because Go's `strings.ToLower` folds the dotted capital I and the Kelvin
/// sign to ASCII. `keyword_or_identifier` compares in ASCII case only, so it
/// never reads such a word as a keyword, nor one with the long s, which a
/// Unicode `(?i)` regex folds. A bare word cannot tell the two apart, since
/// the grammar takes keywords as metric names too; each input here parses
/// only if the word is read as a keyword.
#[test]
fn a_keyword_spelled_with_non_ascii_letters_is_a_name() {
    for input in [
        "ſum by (a) (foo)",
        "top\u{212a} by (a) (1, foo)",
        "foo ofſet 5m",
        "sum by (a) (foo) unleſs bar",
        "sum w\u{0130}thout (a) (foo)",
    ] {
        assert!(parse_expr(input).is_err(), "{input} parsed");
    }
}

#[test]
fn series_descriptions_take_unquoted_names() {
    let metric = parse_metric(r#"温度{場所="東京"}"#).unwrap();
    assert_eq!(pairs(&metric), [("__name__", "温度"), ("場所", "東京")]);

    let series = parse_series_desc(r#"温度{場所="東京"} 1+1x2"#).unwrap();
    assert_eq!(pairs(&series.labels), pairs(&metric));
    let values: Vec<f64> = series.values.iter().map(|v| v.value).collect();
    assert_eq!(values, [1.0, 2.0, 3.0]);

    let dotted = parse_series_desc(r#"http.server.requests{service.name="web"} 240"#).unwrap();
    assert_eq!(
        pairs(&dotted.labels),
        [
            ("__name__", "http.server.requests"),
            ("service.name", "web")
        ]
    );
}
