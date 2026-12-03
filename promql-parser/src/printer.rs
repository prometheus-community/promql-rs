//! Port of upstream `printer.go`: [`Expr`]'s `Display` is Go's `String()`.
//!
//! The printer adds parentheses only where the AST holds a [`ParenExpr`], plus
//! around a signed base of `^`. A parsed expression keeps its parentheses, so it
//! prints back to the same query. A rewritten AST has to insert [`Expr::Paren`]
//! itself where it puts a binary expression under a tighter operator: replacing
//! the `rate(x[5m])` in `2 / rate(x[5m])` with a bare `increase(x[5m]) / 300`
//! prints `2 / increase(x[5m]) / 300`, which divides by 300 instead.
//!
//! Names print as upstream prints them with `EnableUnquotedUTF8Names` on:
//! `http.server.requests{service.name="api"}`, not
//! `{"service.name"="api",__name__="http.server.requests"}`. That option only
//! changes printing; this parser, like upstream's since prometheus#19683, reads
//! such names bare whatever the options say. Prometheus releases before that
//! change cannot parse the output.

use std::fmt::{self, Write};
use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{
    go_quote, AggregateExpr, AtModifier, BinaryExpr, Call, DurationExpr, Expr, MatchOp,
    MatrixSelector, NumberLiteral, ParenExpr, StringLiteral, SubqueryExpr, UnaryExpr,
    VectorMatchCardinality, VectorSelector,
};
use crate::token::ItemType;
use promql_common::model::{secs_to_millis, Duration};

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Aggregate(e) => e.fmt(f),
            Expr::Binary(e) => e.fmt(f),
            Expr::Call(e) => e.fmt(f),
            Expr::MatrixSelector(e) => e.fmt(f),
            Expr::NumberLiteral(e) => e.fmt(f),
            Expr::Paren(e) => e.fmt(f),
            Expr::StringLiteral(e) => e.fmt(f),
            Expr::Subquery(e) => e.fmt(f),
            Expr::Unary(e) => e.fmt(f),
            Expr::VectorSelector(e) => e.fmt(f),
            // `StepInvariantExpr.String()` in `ast.go`.
            Expr::StepInvariant(e) => e.fmt(f),
            Expr::Duration(e) => e.fmt(f),
        }
    }
}

/// `AggregateExpr.String()` and `writeAggOpStr`. `without ()` survives
/// printing because it is not the same query as no grouping; an empty `by ()`
/// is, and drops.
impl fmt::Display for AggregateExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.op)?;
        if self.without {
            f.write_str(" without (")?;
            write_labels(f, &self.grouping)?;
            f.write_str(") ")?;
        } else if !self.grouping.is_empty() {
            f.write_str(" by (")?;
            write_labels(f, &self.grouping)?;
            f.write_str(") ")?;
        }
        f.write_char('(')?;
        if let Some(param) = self
            .param
            .as_ref()
            .filter(|_| is_aggregator_with_param(self.op))
        {
            write!(f, "{param}, ")?;
        }
        write!(f, "{})", self.expr)
    }
}

/// `ItemType.IsAggregatorWithParam`.
fn is_aggregator_with_param(op: ItemType) -> bool {
    matches!(
        op,
        ItemType::Topk
            | ItemType::Bottomk
            | ItemType::CountValues
            | ItemType::Quantile
            | ItemType::Limitk
            | ItemType::LimitRatio
    )
}

/// `writeLabels` with `unquotedUTF8Names` on.
fn write_labels(f: &mut fmt::Formatter<'_>, names: &[String]) -> fmt::Result {
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        if label_name_requires_quoting(name) {
            f.write_str(&go_quote(name))?;
        } else {
            f.write_str(name)?;
        }
    }
    Ok(())
}

/// `BinaryExpr.String()`.
impl fmt::Display for BinaryExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `BinaryExpr.lhs`: `^` binds tighter than a unary sign, so a bare
        // `-x ^ 2` or `+Inf ^ 2` would parse back as the sign of the power.
        if self.op == ItemType::Pow && prints_with_sign(&self.lhs) {
            write!(f, "({})", self.lhs)?;
        } else {
            write!(f, "{}", self.lhs)?;
        }
        write!(f, " {}", self.op)?;
        if self.return_bool {
            f.write_str(" bool")?;
        }
        self.write_matching(f)?;
        write!(f, " {}", self.rhs)
    }
}

impl BinaryExpr {
    /// `getMatchingStr`. An empty `ignoring ()` prints only when a `group_x`
    /// needs it, since the grammar admits no `group_x` without `on` or
    /// `ignoring`.
    fn write_matching(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(vm) = &self.vector_matching else {
            return Ok(());
        };
        let grouped = matches!(
            vm.card,
            VectorMatchCardinality::ManyToOne | VectorMatchCardinality::OneToMany
        );
        if !vm.matching_labels.is_empty() || vm.on || grouped {
            f.write_str(if vm.on { " on (" } else { " ignoring (" })?;
            write_labels(f, &vm.matching_labels)?;
            f.write_char(')')?;
        }
        if grouped {
            f.write_str(if vm.card == VectorMatchCardinality::ManyToOne {
                " group_left ("
            } else {
                " group_right ("
            })?;
            write_labels(f, &vm.include)?;
            f.write_char(')')?;
        }
        match (vm.fill_values.lhs, vm.fill_values.rhs) {
            (Some(lhs), Some(rhs)) if lhs == rhs => write!(f, " fill ({})", GoV(lhs))?,
            (lhs, rhs) => {
                if let Some(lhs) = lhs {
                    write!(f, " fill_left ({})", GoV(lhs))?;
                }
                if let Some(rhs) = rhs {
                    write!(f, " fill_right ({})", GoV(rhs))?;
                }
            }
        }
        Ok(())
    }
}

/// `printsWithSign`. It errs towards true: a NaN or a zero duration with the
/// sign bit set gets harmless parentheses.
fn prints_with_sign(e: &Expr) -> bool {
    match e {
        Expr::NumberLiteral(n) => n.val.is_sign_negative() || n.val == f64::INFINITY,
        Expr::Unary(_) => true,
        Expr::StepInvariant(e) => prints_with_sign(e),
        _ => false,
    }
}

/// `DurationExpr.writeTo`. The grammar does not build duration expressions
/// yet, so this prints hand-built ones. Upstream's `MIN_OF` and `MAX_OF`
/// tokens have no [`ItemType`]; `Min` and `Max` stand in for them.
impl fmt::Display for DurationExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let operand =
            |e: &Option<Box<Expr>>| e.as_deref().map(ToString::to_string).unwrap_or_default();
        if self.wrapped {
            f.write_char('(')?;
        }
        match self.op {
            ItemType::Step => f.write_str("step()")?,
            ItemType::Range => f.write_str("range()")?,
            ItemType::Min | ItemType::Max => {
                let name = if self.op == ItemType::Min {
                    "min_of"
                } else {
                    "max_of"
                };
                write!(f, "{name}({}, {})", operand(&self.lhs), operand(&self.rhs))?;
            }
            // Upstream panics on a unary operator other than `+` or `-`; a
            // `Display` impl must not, so any other one prints like `-`.
            _ if self.lhs.is_none() => {
                if self.op != ItemType::Add {
                    write!(f, "{}", self.op)?;
                }
                f.write_str(&operand(&self.rhs))?;
            }
            _ => write!(
                f,
                "{} {} {}",
                operand(&self.lhs),
                self.op,
                operand(&self.rhs)
            )?,
        }
        if self.wrapped {
            f.write_char(')')?;
        }
        Ok(())
    }
}

/// `Call.String()`.
impl fmt::Display for Call {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.func.name)?;
        for (i, arg) in self.args.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{arg}")?;
        }
        f.write_char(')')
    }
}

/// `MatrixSelector.String()`. The selector's `@`, offset and `anchored` or
/// `smoothed` belong to the range, so they print after the brackets:
/// `a[5m] offset 1m`, not `a offset 1m[5m]`.
impl fmt::Display for MatrixSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let range = Range(self.range_secs, self.range_expr.as_deref());
        let Expr::VectorSelector(vs) = &*self.vector_selector else {
            // Not from the parser: a hand-built operand has no modifiers to move.
            return write!(f, "{}[{range}]", self.vector_selector);
        };
        vs.write_selector(f)?;
        write!(f, "[{range}]")?;
        vs.write_extended(f)?;
        write_at(f, vs.timestamp, vs.start_or_end)?;
        write_offset(
            f,
            vs.original_offset_secs,
            vs.original_offset_expr.as_deref(),
        )
    }
}

/// `SubqueryExpr.String()` and `getSubqueryTimeSuffix`.
impl fmt::Display for SubqueryExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let range = Range(self.range_secs, self.range_expr.as_deref());
        write!(f, "{}[{range}:", self.expr)?;
        if let Some(step) = &self.step_expr {
            write!(f, "{step}")?;
        } else if self.step_secs != 0.0 {
            write!(f, "{}", Secs(self.step_secs))?;
        }
        f.write_char(']')?;
        write_at(f, self.timestamp, self.start_or_end)?;
        write_offset(
            f,
            self.original_offset_secs,
            self.original_offset_expr.as_deref(),
        )
    }
}

/// `NumberLiteral.String()`.
impl fmt::Display for NumberLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.duration {
            return write!(f, "{}", Secs(self.val));
        }
        write!(f, "{}", GoF(self.val))
    }
}

/// `ParenExpr.String()`.
impl fmt::Display for ParenExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({})", self.expr)
    }
}

/// `StringLiteral.String()`: `strconv.Quote`.
impl fmt::Display for StringLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&go_quote(&self.val))
    }
}

/// `UnaryExpr.String()`.
impl fmt::Display for UnaryExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.op, self.expr)
    }
}

/// `VectorSelector.String()`.
impl fmt::Display for VectorSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_selector(f)?;
        write_at(f, self.timestamp, self.start_or_end)?;
        self.write_extended(f)?;
        write_offset(
            f,
            self.original_offset_secs,
            self.original_offset_expr.as_deref(),
        )
    }
}

impl VectorSelector {
    /// The name and matchers. The `__name__` matcher the parser adds for a bare
    /// name is skipped, unless it is an explicit empty name. Matchers sort as
    /// strings, as upstream's `sort.Strings` does, so a rewrite that appends a
    /// matcher prints the same as one that inserts it.
    ///
    /// Upstream prints any name bare with `unquotedUTF8Names` on, since its
    /// parser only sets one it lexed. A rewrite can set any name, so one the
    /// lexer would not read bare moves into the braces as `__name__="…"`.
    fn write_selector(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut matchers: Vec<String> = self
            .label_matchers
            .iter()
            .filter(|m| {
                !(m.name == "__name__"
                    && m.op == MatchOp::Equal
                    && m.value == self.name
                    && !m.value.is_empty())
            })
            .map(|m| {
                if label_name_requires_quoting(&m.name) {
                    m.to_string()
                } else {
                    format!("{}{}{}", m.name, m.op, go_quote(&m.value))
                }
            })
            .collect();
        let mut name = self.name.as_str();
        if !name.is_empty() && !is_bare_metric_name(name) {
            matchers.push(format!("__name__={}", go_quote(name)));
            name = "";
        }
        f.write_str(name)?;
        if !matchers.is_empty() {
            matchers.sort();
            write!(f, "{{{}}}", matchers.join(","))?;
        }
        Ok(())
    }

    fn write_extended(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.anchored {
            f.write_str(" anchored")
        } else if self.smoothed {
            f.write_str(" smoothed")
        } else {
            Ok(())
        }
    }
}

/// The character classes of `lexer.l`'s `BRACE_IDENT` and `IDENT`, in the
/// regex engine that lexes them, so what prints bare is what parses bare.
/// `\p{L}` is Go's `unicode.IsLetter`, upstream's `isNameStart`.
static LABEL_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[_\p{L}][_\p{L}0-9.]*$").expect("valid regex"));
static METRIC_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[_\p{L}][_\p{L}0-9.:]*$").expect("valid regex"));

/// `labelNameRequiresQuoting` with `unquotedUTF8Names` on.
fn label_name_requires_quoting(name: &str) -> bool {
    !LABEL_NAME.is_match(name)
}

/// The lexer reads no name with a leading `:` bare, legacy or not, so
/// `:foo` prints as `{__name__=":foo"}`.
fn is_bare_metric_name(name: &str) -> bool {
    METRIC_NAME.is_match(name)
}

fn write_at(
    f: &mut fmt::Formatter<'_>,
    timestamp: Option<i64>,
    start_or_end: Option<AtModifier>,
) -> fmt::Result {
    match (timestamp, start_or_end) {
        (Some(ms), _) => write!(f, " @ {:.3}", ms as f64 / 1000.0),
        (None, Some(AtModifier::Start)) => f.write_str(" @ start()"),
        (None, Some(AtModifier::End)) => f.write_str(" @ end()"),
        (None, None) => Ok(()),
    }
}

/// The written offset, not the one `@` folding moves into `offset_secs`.
fn write_offset(
    f: &mut fmt::Formatter<'_>,
    offset_secs: f64,
    offset_expr: Option<&DurationExpr>,
) -> fmt::Result {
    if let Some(expr) = offset_expr {
        write!(f, " offset {expr}")
    } else if offset_secs != 0.0 {
        write!(f, " offset {}", Secs(offset_secs))
    } else {
        Ok(())
    }
}

/// A range in brackets: its duration expression if it has one, else the
/// seconds.
struct Range<'a>(f64, Option<&'a DurationExpr>);

impl fmt::Display for Range<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.1 {
            Some(expr) => write!(f, "{expr}"),
            None => write!(f, "{}", Secs(self.0)),
        }
    }
}

/// A duration held as seconds, printed as `model.Duration.String()` prints
/// it. Upstream holds `time.Duration` nanoseconds; rounding to milliseconds,
/// the grammar's smallest unit, recovers the written value: `1.001` is stored
/// as `1.000999…` and must print `1s1ms`, not `1s`.
///
/// Go prints a negative `model.Duration` empty, but its grammar never builds
/// one, keeping `-5m` a unary minus. This grammar folds the sign into the
/// literal, so the sign prints: `-5m`. A value no duration holds (NaN, beyond
/// ±292 years) prints as a number, which no parser takes as a duration.
struct Secs(f64);

impl fmt::Display for Secs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match secs_to_millis(self.0).and_then(|ms| Duration::from_millis(ms).ok()) {
            Some(d) => write!(f, "{d}"),
            None => write!(f, "{}", GoF(self.0)),
        }
    }
}

/// Go's `strconv.FormatFloat(v, 'f', -1, 64)`: the shortest decimal that
/// round-trips, never in exponent form. Rust's `{}` is the same apart from
/// infinities, which Go spells `+Inf` and `-Inf`.
struct GoF(f64);

impl fmt::Display for GoF {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            f64::INFINITY => f.write_str("+Inf"),
            f64::NEG_INFINITY => f.write_str("-Inf"),
            v => write!(f, "{v}"),
        }
    }
}

/// Go's `%v` for a `float64`: `strconv.FormatFloat(v, 'g', -1, 64)`. The
/// shortest round-trip digits, in exponent form when the decimal exponent is
/// below -4 or at least 6, with a two-digit minimum exponent: `1e+06`,
/// `1e-05`.
struct GoV(f64);

impl fmt::Display for GoV {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v = self.0;
        if !v.is_finite() {
            return write!(f, "{}", GoF(v));
        }
        let sci = format!("{v:e}");
        let (mantissa, exp) = sci
            .split_once('e')
            .expect("`{:e}` always writes an exponent");
        let exp: i32 = exp.parse().expect("`{:e}` writes a decimal exponent");
        if (-4..6).contains(&exp) {
            return write!(f, "{v}");
        }
        let sign = if exp < 0 { '-' } else { '+' };
        write!(f, "{mantissa}e{sign}{:02}", exp.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each case checked against `fmt.Sprintf("%v", v)` and
    /// `strconv.FormatFloat(v, 'f', -1, 64)` on the pinned Go toolchain.
    #[test]
    fn floats_print_as_go_prints_them() {
        for (v, want_v, want_f) in [
            (5.0, "5", "5"),
            (-23.0, "-23", "-23"),
            (0.5, "0.5", "0.5"),
            (-0.0, "-0", "-0"),
            (100_000.0, "100000", "100000"),
            (1e6, "1e+06", "1000000"),
            (123_456_789.0, "1.23456789e+08", "123456789"),
            (1e21, "1e+21", "1000000000000000000000"),
            (1.5e300, "1.5e+300", &format!("15{}", "0".repeat(299))),
            (1e-4, "0.0001", "0.0001"),
            (1.25e-5, "1.25e-05", "0.0000125"),
            (f64::INFINITY, "+Inf", "+Inf"),
            (f64::NEG_INFINITY, "-Inf", "-Inf"),
            (f64::NAN, "NaN", "NaN"),
        ] {
            assert_eq!(GoV(v).to_string(), want_v, "%v of {v}");
            assert_eq!(GoF(v).to_string(), want_f, "'f' of {v}");
        }
    }
}
