//! Per-production Rust action helpers. Mirrors upstream `parse.go`
//! helpers (`newBinaryExpression`, `newAggregateExpr`, `unquoteString`,
//! `addOffset`, `setTimestamp`, etc.).
//!
//! The grammar file calls into these so `src/grammar.y` stays
//! one-line-per-action and structurally diffable against upstream.
//!
//! Lifetime convention: every action takes
//! `&'l dyn NonStreamingLexer<'i, DefaultLexerTypes<u32>>` with
//! `'i: 'l` (the input string outlives the lexer borrow). This matches
//! the `__gt_lexer` / `__gt_input` lifetimes in grmtools' generated
//! parser.
//!
//! Current scope: the subset invoked by the core expression and series
//! description grammars (see `src/grammar.y` for the matching rule
//! coverage). Helpers for histogram descriptors, fill modifiers, and
//! duration-expression arithmetic are not yet implemented.

// Every action returns `Result<T, ()>`: that is grmtools' convention for
// the grammar's `%actiontype`, where `Err(())` signals "this production
// failed, error recovery takes over". The error type is fixed by the
// generated parser, so there is nothing richer to return here.
#![allow(clippy::result_unit_err)]

use cfgrammar::Span;
use lrlex::{DefaultLexeme, DefaultLexerTypes};
use lrpar::{Lexeme, NonStreamingLexer};

use crate::ast::{
    AggregateExpr, AtModifier, BinaryExpr, Call, Expr, FunctionRef, LabelMatcher, MatchOp,
    MatrixSelector, NumberLiteral, ParenExpr, SequenceValue, SeriesDescription, StringLiteral,
    SubqueryExpr, UnaryExpr, ValueType, VectorMatchCardinality, VectorMatching, VectorSelector,
};
use crate::context::ParserCtx;
use crate::posrange::{Pos, PositionRange};
use crate::token::ItemType;
use promql_histogram::{CounterResetHint, FloatHistogram};

/// Two-lifetime trait-object alias for the lexer trait grmtools passes
/// into every action. `'l` is the borrow lifetime (the `&'l dyn …`),
/// `'i` is the source string lifetime.
type L<'l, 'i> = dyn NonStreamingLexer<'i, DefaultLexerTypes<u32>> + 'l;

/// Short alias for the lexeme type the grammar's terminal actions see.
type Lx = DefaultLexeme<u32>;

/// Helper: source substring for a span.
pub fn span_str<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, span: Span) -> &'i str {
    lexer.span_str(span)
}

fn to_pos_range(span: Span) -> PositionRange {
    PositionRange::new(span.start() as Pos, span.end() as Pos)
}

// -------- binary modifiers --------

/// Intermediate struct for building up binary modifiers through the
/// grammar's left-recursive modifier rules. Mirrors upstream's approach
/// of threading a partial BinaryExpr through bool_modifier →
/// on_or_ignoring → group_modifiers → fill_modifiers.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BinModifiers {
    pub vector_matching: VectorMatching,
    pub return_bool: bool,
}

// -------- literals --------

pub fn number_literal<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, lx: Lx) -> Result<Expr, ()> {
    let span = lx.span();
    let raw = lexer.span_str(span);
    // Upstream's `number()` reports a literal `ParseFloat` rejects, `1e400`
    // included, as a parse error; a zero here would pass it on silently.
    let val = parse_number_literal(raw)?;
    Ok(Expr::NumberLiteral(NumberLiteral {
        val,
        duration: false,
        pos_range: to_pos_range(span),
    }))
}

/// `number_duration_literal : DURATION`.
///
/// An unparseable duration is an error, never a zero window: nothing
/// downstream validates it. grmtools fixes actions at `Result<T, ()>`,
/// so the span and message are lost until a side channel exists.
pub fn duration_literal<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, lx: Lx) -> Result<Expr, ()> {
    let span = lx.span();
    let raw = lexer.span_str(span);
    let val = parse_duration_seconds(raw)?;
    Ok(Expr::NumberLiteral(NumberLiteral {
        val,
        duration: true,
        pos_range: to_pos_range(span),
    }))
}

/// The value of a STRING token, for every grammar rule that reads one.
/// The lrlex lexer accepts any `\.`, so this is where upstream's
/// `lexEscape` errors surface; the raw text stands in so parsing goes on.
fn unquote_token(p: &ParserCtx, lexer: &L, span: Span) -> String {
    let raw = lexer.span_str(span);
    unquote_string(raw).unwrap_or_else(|message| {
        p.add_parse_err(to_pos_range(span), message);
        raw.to_string()
    })
}

pub fn string_literal<'l, 'i: 'l>(p: &ParserCtx, lexer: &'l L<'l, 'i>, lx: Lx) -> Result<Expr, ()> {
    let span = lx.span();
    let val = unquote_token(p, lexer, span);
    Ok(Expr::StringLiteral(StringLiteral {
        val,
        pos_range: to_pos_range(span),
    }))
}

/// Return just the string content of a STRING token (with outer
/// quotes stripped and escapes processed), useful when the grammar
/// wants the raw value rather than a full `StringLiteral` expression.
pub fn string_literal_value<'l, 'i: 'l>(
    p: &ParserCtx,
    lexer: &'l L<'l, 'i>,
    span: Span,
) -> Result<String, ()> {
    Ok(unquote_token(p, lexer, span))
}

pub fn paren<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    span: Span,
    inner: Result<Expr, ()>,
) -> Result<Expr, ()> {
    Ok(Expr::Paren(ParenExpr {
        expr: Box::new(inner?),
        pos_range: to_pos_range(span),
    }))
}

// -------- unary / binary --------

/// Grammar-facing binary helper. The operator arrives as a captured
/// token (`$2` in the emitted grammar) rather than a constant, so a
/// single helper covers every operator alt.
///
/// Upstream `newBinaryExpression`, including its fill-modifier gate: the
/// error is reported at the whole expression's range and the node is
/// still built, as upstream returns `ret` after `addParseErrf`.
pub fn binary<'l, 'i: 'l>(
    lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    op_lx: Lx,
    modifiers: Result<Option<BinModifiers>, ()>,
    lhs: Result<Expr, ()>,
    rhs: Result<Expr, ()>,
) -> Result<Expr, ()> {
    let op = op_item_type_from_lex(lexer, op_lx)?;
    let (vector_matching, return_bool) = match modifiers? {
        Some(mods) => (Some(mods.vector_matching), mods.return_bool),
        None => (None, false),
    };
    let expr = Expr::Binary(BinaryExpr {
        op,
        lhs: Box::new(lhs?),
        rhs: Box::new(rhs?),
        vector_matching,
        return_bool,
    });
    if !p.options().enable_binop_fill_modifiers {
        if let Expr::Binary(BinaryExpr {
            vector_matching: Some(vm),
            ..
        }) = &expr
        {
            if vm.fill_values.lhs.is_some() || vm.fill_values.rhs.is_some() {
                p.add_gate_err(
                    crate::options::BINOP_FILL_MODIFIERS,
                    expr.position_range(),
                    "binop fill modifiers are experimental and not enabled",
                );
            }
        }
    }
    Ok(expr)
}

/// Grammar-facing unary helper. Same shape as [`binary`] — op comes in
/// as a captured token.
pub fn unary_from_token<'l, 'i: 'l>(
    lexer: &'l L<'l, 'i>,
    span: Span,
    op_ty: Result<ItemType, ()>,
    inner: Result<Expr, ()>,
) -> Result<Expr, ()> {
    let _ = lexer;
    let op = op_ty?;
    let e = inner?;
    let start_pos = span.start() as Pos;
    if let Expr::NumberLiteral(mut nl) = e {
        if op == ItemType::Sub {
            nl.val = -nl.val;
        }
        nl.pos_range.start = start_pos;
        return Ok(Expr::NumberLiteral(nl));
    }
    Ok(Expr::Unary(UnaryExpr {
        op,
        expr: Box::new(e),
        start_pos,
    }))
}

/// Map an operator token's source text back to its [`ItemType`]. Used
/// by [`binary`] to convert a captured `$2` token into the enum value.
/// Panics on an unknown operator — grmtools' grammar shape restricts
/// the input to the operators enumerated below.
fn op_item_type_from_lex<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, lx: Lx) -> Result<ItemType, ()> {
    let raw = lexer.span_str(lx.span());
    let ty = match raw {
        "+" => ItemType::Add,
        "-" => ItemType::Sub,
        "*" => ItemType::Mul,
        "/" => ItemType::Div,
        "%" => ItemType::Mod,
        "^" => ItemType::Pow,
        "==" => ItemType::EqlC,
        "!=" => ItemType::Neq,
        "<" => ItemType::Lss,
        "<=" => ItemType::Lte,
        ">" => ItemType::Gtr,
        ">=" => ItemType::Gte,
        "</" => ItemType::TrimUpper,
        ">/" => ItemType::TrimLower,
        // Word operators are recovered from the source text, so they
        // have to fold case the way the lexer does.
        w if w.eq_ignore_ascii_case("and") => ItemType::Land,
        w if w.eq_ignore_ascii_case("or") => ItemType::Lor,
        w if w.eq_ignore_ascii_case("unless") => ItemType::Lunless,
        w if w.eq_ignore_ascii_case("atan2") => ItemType::Atan2,
        w if w.eq_ignore_ascii_case("bitand") => ItemType::Bitand,
        w if w.eq_ignore_ascii_case("bitor") => ItemType::Bitor,
        w if w.eq_ignore_ascii_case("bitxor") => ItemType::Bitxor,
        _ => return Err(()),
    };
    Ok(ty)
}

// -------- binary modifier helpers --------

/// Empty bool_modifier: no modifier, no allocation.
pub fn bool_modifier_empty() -> Result<Option<BinModifiers>, ()> {
    Ok(None)
}

/// Bool modifier: sets return_bool flag.
pub fn bool_modifier_bool() -> Result<Option<BinModifiers>, ()> {
    Ok(Some(BinModifiers {
        vector_matching: VectorMatching::default(),
        return_bool: true,
    }))
}

/// on_or_ignoring with IGNORING: takes bool_modifier and adds matching labels.
pub fn on_or_ignoring_ignoring(
    mods: Result<Option<BinModifiers>, ()>,
    labels: Result<Vec<String>, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.matching_labels = labels?;
    m.vector_matching.on = false;
    Ok(Some(m))
}

/// on_or_ignoring with ON: takes bool_modifier and adds matching labels + on flag.
pub fn on_or_ignoring_on(
    mods: Result<Option<BinModifiers>, ()>,
    labels: Result<Vec<String>, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.matching_labels = labels?;
    m.vector_matching.on = true;
    Ok(Some(m))
}

/// group_modifiers: pass through bool_modifier or on_or_ignoring unchanged.
pub fn group_modifiers_pass(
    mods: Result<Option<BinModifiers>, ()>,
) -> Result<Option<BinModifiers>, ()> {
    mods
}

/// group_modifiers with GROUP_LEFT: sets ManyToOne cardinality and include labels.
pub fn group_modifiers_left(
    mods: Result<Option<BinModifiers>, ()>,
    labels: Result<Vec<String>, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.card = VectorMatchCardinality::ManyToOne;
    m.vector_matching.include = labels?;
    Ok(Some(m))
}

/// group_modifiers with GROUP_RIGHT: sets OneToMany cardinality and include labels.
pub fn group_modifiers_right(
    mods: Result<Option<BinModifiers>, ()>,
    labels: Result<Vec<String>, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.card = VectorMatchCardinality::OneToMany;
    m.vector_matching.include = labels?;
    Ok(Some(m))
}

/// fill_modifiers: pass through group_modifiers unchanged.
pub fn fill_modifiers_pass(
    mods: Result<Option<BinModifiers>, ()>,
) -> Result<Option<BinModifiers>, ()> {
    mods
}

/// fill_modifiers with FILL: sets both LHS and RHS to the same fill value.
pub fn fill_modifiers_fill(
    mods: Result<Option<BinModifiers>, ()>,
    value: Result<f64, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    let v = value?;
    m.vector_matching.fill_values.lhs = Some(v);
    m.vector_matching.fill_values.rhs = Some(v);
    Ok(Some(m))
}

/// fill_modifiers with FILL_LEFT: sets only LHS fill value.
pub fn fill_modifiers_fill_left(
    mods: Result<Option<BinModifiers>, ()>,
    value: Result<f64, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.fill_values.lhs = Some(value?);
    Ok(Some(m))
}

/// fill_modifiers with FILL_RIGHT: sets only RHS fill value.
pub fn fill_modifiers_fill_right(
    mods: Result<Option<BinModifiers>, ()>,
    value: Result<f64, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.fill_values.rhs = Some(value?);
    Ok(Some(m))
}

/// fill_modifiers with FILL_LEFT then FILL_RIGHT: sets both fill values.
pub fn fill_modifiers_fill_left_right(
    mods: Result<Option<BinModifiers>, ()>,
    left_val: Result<f64, ()>,
    right_val: Result<f64, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.fill_values.lhs = Some(left_val?);
    m.vector_matching.fill_values.rhs = Some(right_val?);
    Ok(Some(m))
}

/// fill_modifiers with FILL_RIGHT then FILL_LEFT: sets both fill values.
pub fn fill_modifiers_fill_right_left(
    mods: Result<Option<BinModifiers>, ()>,
    right_val: Result<f64, ()>,
    left_val: Result<f64, ()>,
) -> Result<Option<BinModifiers>, ()> {
    let mut m = mods?.unwrap_or_default();
    m.vector_matching.fill_values.lhs = Some(left_val?);
    m.vector_matching.fill_values.rhs = Some(right_val?);
    Ok(Some(m))
}

/// Extract the numeric value from a fill_value production (number_duration_literal wrapped in parens).
pub fn fill_value_extract(expr: Result<Expr, ()>) -> Result<f64, ()> {
    match expr? {
        Expr::NumberLiteral(nl) => Ok(nl.val),
        _ => Err(()),
    }
}

/// Extract negated numeric value from a fill_value production with unary minus.
pub fn fill_value_unary(op: Result<ItemType, ()>, expr: Result<Expr, ()>) -> Result<f64, ()> {
    let op_ty = op?;
    match expr? {
        Expr::NumberLiteral(nl) => {
            if op_ty == ItemType::Sub {
                Ok(-nl.val)
            } else {
                Ok(nl.val)
            }
        }
        _ => Err(()),
    }
}

// -------- selectors --------

pub fn vector_selector<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    span: Span,
    metric_name: Option<String>,
    matchers: Option<Vec<LabelMatcher>>,
) -> Result<Expr, ()> {
    let name = metric_name.unwrap_or_default();
    let label_matchers = matchers.unwrap_or_default();
    Ok(Expr::VectorSelector(VectorSelector {
        name,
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
        pos_range: to_pos_range(span),
    }))
}

pub fn label_matcher<'l, 'i: 'l>(
    p: &ParserCtx,
    lexer: &'l L<'l, 'i>,
    span: Span,
    name_span: Span,
    op: MatchOp,
    value_lx: Lx,
) -> Result<LabelMatcher, ()> {
    let name = lexer.span_str(name_span).to_string();
    let value = unquote_token(p, lexer, value_lx.span());
    Ok(LabelMatcher {
        name,
        op,
        value,
        pos_range: to_pos_range(span),
    })
}

/// Variant of [`quoted_metric_name_matcher`] where the string has
/// already been unquoted (e.g. via `actions::string_literal_value`).
pub fn quoted_metric_name_matcher_from_ident<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    span: Span,
    value: String,
) -> Result<LabelMatcher, ()> {
    Ok(LabelMatcher {
        name: "__name__".to_string(),
        op: MatchOp::Equal,
        value,
        pos_range: to_pos_range(span),
    })
}

/// Matcher where the label *name* is a `string_identifier` (quoted
/// UTF-8 label) and the value is a `STRING` token. Upstream's
/// `label_matcher : string_identifier match_op STRING` form.
pub fn label_matcher_quoted_name<'l, 'i: 'l>(
    p: &ParserCtx,
    lexer: &'l L<'l, 'i>,
    span: Span,
    name: String,
    op: MatchOp,
    value_lx: Lx,
) -> Result<LabelMatcher, ()> {
    let value = unquote_token(p, lexer, value_lx.span());
    Ok(LabelMatcher {
        name,
        op,
        value,
        pos_range: to_pos_range(span),
    })
}

// -------- matrix / subquery / offset / @ --------

/// Variant of [`matrix_selector`] for the upstream-shaped grammar,
/// where the range arrives as a full Expr (produced by the
/// `positive_duration_expr → duration_expr → number_duration_literal`
/// chain) rather than a raw DURATION token. Currently only the literal
/// form is supported; its f64 value is extracted directly.
pub fn matrix_selector_from_expr<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    span: Span,
    selector: Result<Expr, ()>,
    range: Result<Expr, ()>,
) -> Result<Expr, ()> {
    let range_secs = duration_from_expr(&range?)?;
    Ok(Expr::MatrixSelector(MatrixSelector {
        vector_selector: Box::new(selector?),
        range_secs,
        range_expr: None,
        end_pos: span.end() as Pos,
    }))
}

/// Variant of [`subquery`] for the upstream-shaped grammar. Both the
/// range and the optional step are Exprs built by the duration
/// chain; each is currently expected to be a numeric literal.
pub fn subquery_from_exprs<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    span: Span,
    inner: Result<Expr, ()>,
    range: Result<Expr, ()>,
    step: Option<Result<Expr, ()>>,
) -> Result<Expr, ()> {
    let range_secs = duration_from_expr(&range?)?;
    let step_secs = match step {
        Some(r) => duration_from_expr(&r?)?,
        None => 0.0,
    };
    Ok(Expr::Subquery(SubqueryExpr {
        expr: Box::new(inner?),
        range_secs,
        range_expr: None,
        original_offset_secs: 0.0,
        original_offset_expr: None,
        offset_secs: 0.0,
        timestamp: None,
        start_or_end: None,
        step_secs,
        step_expr: None,
        end_pos: span.end() as Pos,
    }))
}

/// Variant of [`offset`] for the upstream-shaped grammar, where the
/// offset value flows through `offset_duration_expr → duration_expr`
/// rather than a raw DURATION token. Currently only the literal form
/// is supported; extracts the f64 and applies it to the subject.
pub fn offset_from_expr<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    span: Span,
    inner: Result<Expr, ()>,
    offset: Result<Expr, ()>,
) -> Result<Expr, ()> {
    let offset_secs = duration_from_expr(&offset?)?;
    apply_offset(p, inner?, offset_secs, span.end() as Pos)
}

/// Extract a seconds-valued f64 from an Expr whose shape is a
/// `NumberLiteral` (either a `DURATION` token or a numeric literal).
/// Other shapes — duration arithmetic, function calls — aren't
/// yet supported and produce `Err(())`.
fn duration_from_expr(e: &Expr) -> Result<f64, ()> {
    match e {
        Expr::NumberLiteral(nl) => Ok(nl.val),
        Expr::Paren(p) => duration_from_expr(&p.expr),
        _ => Err(()),
    }
}

/// Upstream `addOffset` (`parse.go`). The offset binds to the selector or
/// subquery it follows; on anything else upstream reports an error, so
/// ignoring it here would answer `sum(foo) offset 5m` as `sum(foo)`.
fn apply_offset(p: &ParserCtx, mut e: Expr, offset_secs: f64, end: Pos) -> Result<Expr, ()> {
    let range = e.position_range();
    let (original, has_expr, live) = match &mut e {
        Expr::VectorSelector(vs) => (
            &mut vs.original_offset_secs,
            vs.original_offset_expr.is_some(),
            &mut vs.offset_secs,
        ),
        Expr::MatrixSelector(ms) => match ms.vector_selector.as_mut() {
            Expr::VectorSelector(vs) => (
                &mut vs.original_offset_secs,
                vs.original_offset_expr.is_some(),
                &mut vs.offset_secs,
            ),
            _ => {
                p.add_parse_err(range, "ranges only allowed for vector selectors");
                return Err(());
            }
        },
        Expr::Subquery(sq) => (
            &mut sq.original_offset_secs,
            sq.original_offset_expr.is_some(),
            &mut sq.offset_secs,
        ),
        _ => {
            p.add_parse_err(
                range,
                "offset modifier must be preceded by an instant vector selector \
                 or range vector selector or a subquery",
            );
            return Err(());
        }
    };
    // Upstream tests the original offset against zero, so a leading
    // `offset 0s` does not count as having been set.
    if *original != 0.0 || has_expr {
        p.add_parse_err(range, "offset may not be set multiple times");
        return Err(());
    }
    *original = offset_secs;
    *live = offset_secs;
    extend_end(&mut e, end);
    Ok(e)
}

/// Upstream's `*endPosp = p.lastClosing`: a modifier the node takes
/// stretches the node's end over it, so a later error on the node (a
/// second offset, say) covers the first modifier too. Only the success
/// paths call this, after the slot borrows have ended; upstream returns
/// before the write on every error path.
fn extend_end(e: &mut Expr, end: Pos) {
    match e {
        Expr::VectorSelector(vs) => vs.pos_range.end = end,
        Expr::MatrixSelector(ms) => ms.end_pos = end,
        Expr::Subquery(sq) => sq.end_pos = end,
        _ => {}
    }
}

/// Upstream `getAtModifierVars`: the `@` slots of the selector or
/// subquery `e`, or an error for any other node and for a second `@`.
fn at_modifier_vars<'e>(
    p: &ParserCtx,
    e: &'e mut Expr,
) -> Result<(&'e mut Option<i64>, &'e mut Option<AtModifier>), ()> {
    let range = e.position_range();
    let (timestamp, start_or_end) = match e {
        Expr::VectorSelector(vs) => (&mut vs.timestamp, &mut vs.start_or_end),
        Expr::MatrixSelector(ms) => match ms.vector_selector.as_mut() {
            Expr::VectorSelector(vs) => (&mut vs.timestamp, &mut vs.start_or_end),
            _ => {
                p.add_parse_err(range, "ranges only allowed for vector selectors");
                return Err(());
            }
        },
        Expr::Subquery(sq) => (&mut sq.timestamp, &mut sq.start_or_end),
        _ => {
            p.add_parse_err(
                range,
                "@ modifier must be preceded by an instant vector selector \
                 or range vector selector or a subquery",
            );
            return Err(());
        }
    };
    if timestamp.is_some() || start_or_end.is_some() {
        p.add_parse_err(range, "@ <timestamp> may not be set multiple times");
        return Err(());
    }
    Ok((timestamp, start_or_end))
}

/// Upstream `setTimestamp`. Both of its checks run, so a bad timestamp on
/// a non-selector reports both errors, as upstream does.
fn apply_at_timestamp(p: &ParserCtx, mut e: Expr, secs: f64, end: Pos) -> Result<Expr, ()> {
    // Stricter than upstream's `ts >= MaxInt64` (in seconds): Go then
    // converts to milliseconds and wraps for |ts| past ~9.2e15 s, where
    // this reports the same error instead of a wrapped timestamp.
    let ts_ms = promql_common::model::secs_to_millis(secs);
    if ts_ms.is_none() {
        p.add_parse_err(
            e.position_range(),
            format!(
                "timestamp out of bounds for @ modifier: {}",
                go_percent_f(secs)
            ),
        );
    }
    let (timestamp, _) = at_modifier_vars(p, &mut e)?;
    *timestamp = Some(ts_ms.ok_or(())?);
    extend_end(&mut e, end);
    Ok(e)
}

/// Go's `%f`: six decimals, and `NaN` / `+Inf` / `-Inf` spelled its way.
fn go_percent_f(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "+Inf" } else { "-Inf" }.to_string()
    } else {
        format!("{v:.6}")
    }
}

/// Upstream `setAtModifierPreprocessor`: `@ start()` / `@ end()`.
pub fn at_modifier<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    span: Span,
    inner: Result<Expr, ()>,
    modifier: AtModifier,
) -> Result<Expr, ()> {
    let mut e = inner?;
    let (_, start_or_end) = at_modifier_vars(p, &mut e)?;
    *start_or_end = Some(modifier);
    extend_end(&mut e, span.end() as Pos);
    Ok(e)
}

// -------- anchored / smoothed --------

/// `anchored_expr : expr ANCHORED` and `smoothed_expr : expr SMOOTHED`.
/// Both modifiers live on the `VectorSelector`, reached through the
/// matrix selector when there is one; upstream's `setAnchored` and
/// `setSmoothed` differ only in which field they set, and in the words
/// of their messages.
///
/// The gate comes first and leaves the expression untouched, as
/// upstream's early `return` does.
fn set_range_modifier(p: &ParserCtx, inner: Result<Expr, ()>, anchored: bool) -> Result<Expr, ()> {
    let mut e = inner?;
    let name = if anchored { "anchored" } else { "smoothed" };
    let range = e.position_range();
    if !p.options().enable_extended_range_selectors {
        p.add_gate_err(
            crate::options::EXTENDED_RANGE_SELECTORS,
            range,
            format!("{name} modifier is experimental and not enabled"),
        );
        return Ok(e);
    }
    let vs = match &mut e {
        Expr::VectorSelector(vs) => vs,
        Expr::MatrixSelector(ms) => match ms.vector_selector.as_mut() {
            Expr::VectorSelector(vs) => vs,
            _ => return Err(()),
        },
        Expr::Subquery(_) => {
            p.add_parse_err(
                range,
                format!("{name} modifier is not supported for subqueries"),
            );
            return Err(());
        }
        _ => {
            p.add_parse_err(range, format!("{name} modifier not implemented"));
            return Err(());
        }
    };
    if anchored {
        vs.anchored = true;
    } else {
        vs.smoothed = true;
    }
    // Upstream: "anchored and smoothed modifiers cannot be used
    // together". It sets the flag first and then complains, so the
    // check is on both being set, not on the one arriving second.
    if vs.anchored && vs.smoothed {
        p.add_parse_err(
            range,
            "anchored and smoothed modifiers cannot be used together",
        );
        return Err(());
    }
    Ok(e)
}

pub fn set_anchored(p: &ParserCtx, inner: Result<Expr, ()>) -> Result<Expr, ()> {
    set_range_modifier(p, inner, true)
}

pub fn set_smoothed(p: &ParserCtx, inner: Result<Expr, ()>) -> Result<Expr, ()> {
    set_range_modifier(p, inner, false)
}

/// Variant of [`at_timestamp`] for the upstream-shaped grammar, where
/// the `@ <number>` arrives as a pre-parsed f64 (from the
/// `signed_or_unsigned_number → number` rule chain).
pub fn at_timestamp_val<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    span: Span,
    inner: Result<Expr, ()>,
    secs: f64,
) -> Result<Expr, ()> {
    apply_at_timestamp(p, inner?, secs, span.end() as Pos)
}

/// Just the f64 value of a NUMBER token — used by upstream's `number`
/// rule. Different return shape from `number_literal` (which wraps in
/// an Expr).
pub fn number_value<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, lx: Lx) -> Result<f64, ()> {
    let raw = lexer.span_str(lx.span());
    parse_number_literal(raw)
}

/// `unary_op number_duration_literal` — apply a +/- sign to a duration
/// Expr. Used by `offset_duration_expr` and `signed_number` chains.
pub fn signed_duration(op: Result<ItemType, ()>, inner: Result<Expr, ()>) -> Result<Expr, ()> {
    let e = inner?;
    let op = op?;
    if let Expr::NumberLiteral(mut nl) = e {
        if op == ItemType::Sub {
            nl.val = -nl.val;
        }
        return Ok(Expr::NumberLiteral(nl));
    }
    Ok(e)
}

// -------- function calls & aggregates --------

/// Upstream's `function_call` action, identifier arm.
pub fn function_call<'l, 'i: 'l>(
    lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    span: Span,
    name_lx: Lx,
    args: Vec<Expr>,
) -> Result<Expr, ()> {
    let name = lexer.span_str(name_lx.span()).to_string();
    let experimental = check_function_enabled(p, &name, to_pos_range(name_lx.span()));
    Ok(Expr::Call(Call {
        func: FunctionRef {
            name,
            arg_types: Vec::new(),
            return_type: ValueType::Vector,
            variadic: 0,
            experimental,
        },
        args,
        pos_range: to_pos_range(span),
    }))
}

/// The `fn.Experimental && !EnableExperimentalFunctions` check every
/// `function_call` arm repeats upstream. `range` is the function-name
/// token's, where upstream reports it. Returns whether `name` is
/// experimental.
fn check_function_enabled(p: &ParserCtx, name: &str, range: PositionRange) -> bool {
    let experimental = crate::functions::is_experimental(name);
    if experimental && !p.options().enable_experimental_functions {
        p.add_gate_err(
            crate::options::EXPERIMENTAL_FUNCTIONS,
            range,
            format!("function {name:?} is not enabled"),
        );
    }
    experimental
}

/// `function_call : at_modifier_preprocessors function_call_body`, i.e.
/// `start()` and `end()`. Gated; then rejected as before, since the arm
/// is not ported.
pub fn function_call_at_modifier(
    p: &ParserCtx,
    span: Span,
    modifier: Result<AtModifier, ()>,
) -> Result<Expr, ()> {
    let name = match modifier? {
        AtModifier::Start => "start",
        AtModifier::End => "end",
    };
    let start = span.start() as Pos;
    check_function_enabled(
        p,
        name,
        PositionRange::new(start, start + name.len() as Pos),
    );
    Err(())
}

/// `function_call : STEP function_call_body` and the `RANGE` twin. Gated;
/// then rejected as before, since the arms are not ported.
pub fn function_call_keyword<'l, 'i: 'l>(
    lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    lx: Lx,
) -> Result<Expr, ()> {
    // Upstream's `$1.Val`: the token as written.
    check_function_enabled(p, lexer.span_str(lx.span()), to_pos_range(lx.span()));
    Err(())
}

/// Upstream `newAggregateExpr`, including the experimental-aggregator
/// gate: `limitk` and `limit_ratio` follow `EnableExperimentalFunctions`.
/// Upstream reports each problem and returns the half-built node; this
/// returns an error, since nothing downstream can use that node.
///
/// The checks run in upstream's order, so `limitk()` with the gate off
/// reports the missing arguments rather than the gate.
pub fn aggregate<'l, 'i: 'l>(
    _lexer: &'l L<'l, 'i>,
    p: &ParserCtx,
    span: Span,
    op: ItemType,
    modifier: Option<(bool, Vec<String>)>,
    mut args: Vec<Expr>,
) -> Result<Expr, ()> {
    let pos_range = to_pos_range(span);
    if args.is_empty() {
        p.add_parse_err(pos_range, "no arguments for aggregate expression provided");
        return Err(());
    }
    let desired = if aggregator_takes_param(op) {
        if !p.options().enable_experimental_functions
            && matches!(op, ItemType::Limitk | ItemType::LimitRatio)
        {
            p.add_gate_err(
                crate::options::EXPERIMENTAL_FUNCTIONS,
                pos_range,
                format!(
                    "{op}() is experimental and must be enabled with \
                     --enable-feature=promql-experimental-functions"
                ),
            );
            return Err(());
        }
        2
    } else {
        1
    };
    if args.len() != desired {
        p.add_parse_err(
            pos_range,
            format!(
                "wrong number of arguments for aggregate expression provided, \
                 expected {desired}, got {}",
                args.len()
            ),
        );
        return Err(());
    }
    let expr = args.pop().expect("checked len");
    let param = args.pop().map(Box::new);
    let (without, grouping) = modifier.unwrap_or((false, Vec::new()));
    Ok(Expr::Aggregate(AggregateExpr {
        op,
        expr: Box::new(expr),
        param,
        grouping,
        without,
        pos_range,
    }))
}

fn aggregator_takes_param(op: ItemType) -> bool {
    matches!(
        op,
        ItemType::Topk
            | ItemType::Bottomk
            | ItemType::Quantile
            | ItemType::CountValues
            | ItemType::Limitk
            | ItemType::LimitRatio
    )
}

// -------- start-symbol dispatch --------

/// Result of the `start` rule, one variant per parse mode. Upstream
/// stores this in `parser.generatedParserResult` as an `any` and type-
/// asserts per entry point (`parse.go`); grmtools needs a single
/// concrete return type, so the modes become an enum.
#[derive(Debug, Clone, PartialEq)]
pub enum ParseResult {
    /// `START_EXPRESSION` / `START_METRIC_SELECTOR`.
    Expr(Expr),
    /// `START_METRIC` — a bare label set.
    Metric(Vec<LabelMatcher>),
    /// `START_SERIES_DESCRIPTION`.
    SeriesDescription(SeriesDescription),
}

// -------- label sets (series descriptions & START_METRIC) --------

/// `metric : metric_identifier label_set`. Upstream sets `__name__` on
/// a `labels.Builder`; we prepend the equivalent `Equal` matcher.
///
/// Going through a Builder has an observable side effect that the bare
/// `metric : label_set` alternative does not share: `Builder.Reset`
/// treats an empty value as a deletion, so `foo{bar=""} 1` yields just
/// `__name__="foo"`. Dropping empties here — and only here — keeps us
/// byte-identical with upstream on the promqltest corpus.
pub fn metric_with_name(
    span: Span,
    name: String,
    mut labels: Vec<LabelMatcher>,
) -> Result<Vec<LabelMatcher>, ()> {
    labels.retain(|l| !l.value.is_empty());
    labels.insert(
        0,
        LabelMatcher {
            name: "__name__".to_string(),
            op: MatchOp::Equal,
            value: name,
            pos_range: to_pos_range(span),
        },
    );
    Ok(labels)
}

pub fn push_label(mut acc: Vec<LabelMatcher>, item: LabelMatcher) -> Result<Vec<LabelMatcher>, ()> {
    acc.push(item);
    Ok(acc)
}

/// `label_set_item : IDENTIFIER EQL STRING`. Unlike `label_matcher`,
/// a label set only ever has `=`.
pub fn label_from_ident<'l, 'i: 'l>(
    p: &ParserCtx,
    lexer: &'l L<'l, 'i>,
    span: Span,
    name: Result<Lx, Lx>,
    value: Result<Lx, Lx>,
) -> Result<LabelMatcher, ()> {
    let name = lexer.span_str(name.map_err(|_| ())?.span()).to_string();
    let value = unquote_token(p, lexer, value.map_err(|_| ())?.span());
    Ok(LabelMatcher {
        name,
        op: MatchOp::Equal,
        value,
        pos_range: to_pos_range(span),
    })
}

/// `label_set_item : string_identifier EQL STRING` — quoted UTF-8
/// label name.
pub fn label_from_string_ident<'l, 'i: 'l>(
    p: &ParserCtx,
    lexer: &'l L<'l, 'i>,
    span: Span,
    name: String,
    value: Result<Lx, Lx>,
) -> Result<LabelMatcher, ()> {
    let value = unquote_token(p, lexer, value.map_err(|_| ())?.span());
    Ok(LabelMatcher {
        name,
        op: MatchOp::Equal,
        value,
        pos_range: to_pos_range(span),
    })
}

/// `label_set_item : string_identifier` — a bare quoted string in a
/// label set is the metric name.
pub fn label_metric_name(span: Span, value: String) -> Result<LabelMatcher, ()> {
    Ok(LabelMatcher {
        name: "__name__".to_string(),
        op: MatchOp::Equal,
        value,
        pos_range: to_pos_range(span),
    })
}

// -------- series descriptions --------

/// Upstream's stale marker: `math.Float64frombits(value.StaleNaN)`,
/// a quiet NaN with a distinguishing low bit.
const STALE_NAN: u64 = 0x7ff0_0000_0000_0002;

pub fn series_description(
    labels: Vec<LabelMatcher>,
    values: Vec<SequenceValue>,
) -> Result<SeriesDescription, ()> {
    Ok(SeriesDescription { labels, values })
}

/// Upper bound on the points one series description may expand to.
///
/// [`MAX_REPEAT_COUNT`] bounds a *single* run, but `series_values` is
/// left-recursive and runs chain into one accumulator. This is exactly
/// what one maximal run expands to, so a single run is the whole budget,
/// still ~100x the largest line in upstream's promqltest corpus.
const MAX_DESCRIPTION_VALUES: usize = MAX_REPEAT_COUNT as usize + 1;

/// `series_values : series_values SPACE series_item`.
///
/// Left-recursive, so this is the one place that sees the whole
/// description and the accumulator's length *is* the running total, with
/// no extra state threaded through the grammar. Bounding here rather
/// than in [`series_description`] refuses before the allocation.
pub fn extend_values(
    mut acc: Vec<SequenceValue>,
    item: Vec<SequenceValue>,
) -> Result<Vec<SequenceValue>, ()> {
    if acc.len() + item.len() > MAX_DESCRIPTION_VALUES {
        return Err(());
    }
    // The first run already owns its backing storage. In particular,
    // avoid allocating and moving a whole `0+1x1000` line a second time.
    if acc.is_empty() {
        return Ok(item);
    }
    acc.extend(item);
    Ok(acc)
}

/// `_ x<count>` — a run of gaps.
///
/// Note the asymmetry with [`series_repeat`]: upstream's `BLANK TIMES
/// uint` loop is `i < $3`, not `i <= $3`, so `_x5` yields exactly 5
/// omitted points while `1x5` yields 6.
///
/// `count` is bounded by [`MAX_REPEAT_COUNT`] in [`parse_uint`], the
/// only rule that produces it.
pub fn repeat_omitted(count: u64) -> Vec<SequenceValue> {
    vec![SequenceValue::omitted(); count as usize]
}

/// `<value>[<step>]x<count>` — an arithmetic run.
///
/// Upstream loops `for i := 0; i <= count; i++`, i.e. it emits
/// `count + 1` points: "Add an additional value for time 0, which we
/// ignore in tests". So `46.00+13.00x40` is 41 values, not 40.
///
/// `count` is bounded by [`MAX_REPEAT_COUNT`] in [`parse_uint`], the
/// only rule that produces it; that is what makes the `count + 1`
/// below safe from overflow.
pub fn series_repeat(start: f64, step: f64, count: u64) -> Vec<SequenceValue> {
    let mut out = Vec::with_capacity(count as usize + 1);
    let mut val = start;
    for _ in 0..=count {
        out.push(SequenceValue::value(val));
        val += step;
    }
    out
}

/// `series_value : IDENTIFIER` — the only identifier a value sequence
/// accepts is `stale`.
pub fn stale_value<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, lx: Result<Lx, Lx>) -> Result<f64, ()> {
    let raw = lexer.span_str(lx.map_err(|_| ())?.span());
    if raw != "stale" {
        return Err(());
    }
    Ok(f64::from_bits(STALE_NAN))
}

/// The keys of one `{{...}}` descriptor, upstream's `map[string]any`
/// typed. A key given twice is a parse error there
/// (`mergeMaps`), and here.
#[derive(Debug, Default)]
pub struct HistogramDesc {
    pub schema: Option<i64>,
    pub sum: Option<f64>,
    pub count: Option<f64>,
    pub zero_count: Option<f64>,
    pub zero_threshold: Option<f64>,
    pub custom_values: Option<Vec<f64>>,
    pub buckets: Option<Vec<f64>>,
    pub offset: Option<i64>,
    pub negative_buckets: Option<Vec<f64>>,
    pub negative_offset: Option<i64>,
    pub counter_reset_hint: Option<CounterResetHint>,
}

/// A built histogram and upstream's `lastHistogramCounterResetHintSet`.
/// Box large grammar values: the generated LR stack reserves the size of
/// its largest variant for every entry, even outside series descriptions.
#[derive(Debug, Clone)]
pub struct DescribedHistogram {
    pub histogram: Box<FloatHistogram>,
    pub counter_reset_hint_set: bool,
}

/// Upstream `mergeMaps`.
pub fn merge_histogram_desc(
    mut left: Box<HistogramDesc>,
    right: HistogramDesc,
) -> Result<Box<HistogramDesc>, ()> {
    macro_rules! merge {
        ($($field:ident),*) => {$(
            if right.$field.is_some() {
                if left.$field.is_some() {
                    return Err(());
                }
                left.$field = right.$field;
            }
        )*};
    }
    merge!(
        schema,
        sum,
        count,
        zero_count,
        zero_threshold,
        custom_values,
        buckets,
        offset,
        negative_buckets,
        negative_offset,
        counter_reset_hint
    );
    Ok(left)
}

/// Upstream `buildHistogramFromMap` and `buildHistogramBucketsAndSpans`:
/// each side's buckets are one span starting at its offset.
pub fn build_histogram(desc: HistogramDesc) -> DescribedHistogram {
    fn side(
        buckets: Option<Vec<f64>>,
        offset: Option<i64>,
    ) -> (Vec<f64>, Vec<promql_histogram::Span>) {
        let buckets = buckets.unwrap_or_default();
        let spans = if buckets.is_empty() {
            Vec::new()
        } else {
            vec![promql_histogram::Span {
                // Go's `int32(val)` conversion wraps the same way.
                offset: offset.unwrap_or(0) as i32,
                length: buckets.len() as u32,
            }]
        };
        (buckets, spans)
    }
    let (positive_buckets, positive_spans) = side(desc.buckets, desc.offset);
    let (negative_buckets, negative_spans) = side(desc.negative_buckets, desc.negative_offset);
    DescribedHistogram {
        counter_reset_hint_set: desc.counter_reset_hint.is_some(),
        histogram: Box::new(FloatHistogram {
            counter_reset_hint: desc.counter_reset_hint.unwrap_or_default(),
            schema: desc.schema.unwrap_or(0) as i32,
            count: desc.count.unwrap_or(0.0),
            sum: desc.sum.unwrap_or(0.0),
            zero_threshold: desc.zero_threshold.unwrap_or(0.0),
            zero_count: desc.zero_count.unwrap_or(0.0),
            negative_spans,
            negative_buckets,
            positive_spans,
            positive_buckets,
            custom_values: desc.custom_values.unwrap_or_default(),
        }),
    }
}

/// Upstream `newHistogramSequenceValue`.
pub fn histogram_value(h: DescribedHistogram) -> SequenceValue {
    SequenceValue {
        histogram: Some(h.histogram),
        counter_reset_hint_set: h.counter_reset_hint_set,
        ..SequenceValue::default()
    }
}

/// `{{...}}x<count>`: `count + 1` copies, as [`series_repeat`].
pub fn histogram_repeat(h: DescribedHistogram, count: u64) -> Vec<SequenceValue> {
    vec![histogram_value(h); count as usize + 1]
}

/// `{{...}}+{{...}}x<count>` and its `-` form: upstream
/// `histogramsIncreaseSeries` / `histogramsDecreaseSeries`. The hint
/// flag is the increment's, the last histogram built, as upstream reads
/// it off the parser after both.
pub fn histogram_series(
    base: DescribedHistogram,
    inc: DescribedHistogram,
    count: u64,
    decrease: bool,
) -> Result<Vec<SequenceValue>, ()> {
    let hint_set = inc.counter_reset_hint_set;
    let mut out = Vec::with_capacity(count as usize + 1);
    let mut cur = *base.histogram;
    out.push(SequenceValue::histogram(cur.clone(), hint_set));
    for _ in 0..count {
        if cur.schema > inc.histogram.schema {
            return Err(());
        }
        if decrease {
            cur.sub(&inc.histogram).map_err(|_| ())?;
        } else {
            cur.add(&inc.histogram).map_err(|_| ())?;
        }
        out.push(SequenceValue::histogram(cur.clone(), hint_set));
    }
    Ok(out)
}

/// `bucket_set_list : bucket_set_list SPACE signed_or_unsigned_number`.
pub fn push_bucket(mut list: Vec<f64>, value: f64) -> Result<Vec<f64>, ()> {
    list.push(value);
    Ok(list)
}

/// `int : SUB uint`.
pub fn negative_int(value: u64) -> Result<i64, ()> {
    Ok(-(value as i64))
}

/// Upper bound on an `x<count>` repetition.
///
/// Upstream has no explicit limit: Go would simply attempt the
/// allocation. Here the count is a `u64` taken straight from the input
/// text and [`series_repeat`] emits `count + 1` points, so an unbounded
/// value overflows `usize` on a 64-bit target (`metric 1x18446744073709551615`
/// panicked with "attempt to add with overflow" before this bound
/// existed) or asks for an allocation no test could want. promqltest's
/// own fixtures stay in the low thousands, so this is far above any
/// legitimate input while keeping a bad one a parse error.
///
/// One run only; chained runs are bounded by [`MAX_DESCRIPTION_VALUES`].
const MAX_REPEAT_COUNT: u64 = 1_000_000;

/// `uint : NUMBER` — the repetition count after `x`.
///
/// Rejects counts above [`MAX_REPEAT_COUNT`], which is what keeps
/// [`series_repeat`] and [`repeat_omitted`] from being handed a value
/// they cannot allocate for. Both reach their count through this rule,
/// so bounding it here covers both.
pub fn parse_uint<'l, 'i: 'l>(lexer: &'l L<'l, 'i>, lx: Result<Lx, Lx>) -> Result<u64, ()> {
    let count = lexer
        .span_str(lx.map_err(|_| ())?.span())
        .parse::<u64>()
        .map_err(|_| ())?;
    if count > MAX_REPEAT_COUNT {
        return Err(());
    }
    Ok(count)
}

// -------- shared parsers (number, duration, string) --------

/// Upstream `number()`: `strconv.ParseInt(val, 0, 64)`, and
/// `strconv.ParseFloat(val, 64)` only if that fails. Base 0 is what makes
/// `010` octal (8) and lets `_` separate digits; a decimal parse alone
/// would answer 10 and change the query's value without an error.
fn parse_number_literal(raw: &str) -> Result<f64, ()> {
    go_parse_int_base0(raw)
        .map(|n| n as f64)
        .or_else(|| go_parse_float(raw))
        .ok_or(())
}

fn split_sign(s: &str) -> (bool, &str) {
    match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    }
}

/// `strconv.ParseInt(s, 0, 64)`; `None` for its syntax and range errors.
fn go_parse_int_base0(s: &str) -> Option<i64> {
    let (negative, body) = split_sign(s);
    let b = body.as_bytes();
    if b.is_empty() {
        return None;
    }
    // `ParseUint`'s base-0 prefixes: a prefix needs at least one character
    // after it, and any other leading `0` means octal.
    let (radix, digits) = match b {
        [b'0', p, _, ..] if matches!(p | 0x20, b'b' | b'o' | b'x') => {
            let radix = match p | 0x20 {
                b'b' => 2,
                b'o' => 8,
                _ => 16,
            };
            (radix, &body[2..])
        }
        [b'0', ..] => (8, &body[1..]),
        _ => (10, body),
    };
    let mut n: u64 = 0;
    let mut underscores = false;
    for c in digits.chars() {
        if c == '_' {
            underscores = true;
            continue;
        }
        let d = c.to_digit(radix)?;
        n = n.checked_mul(u64::from(radix))?.checked_add(u64::from(d))?;
    }
    if underscores && !go_underscore_ok(s) {
        return None;
    }
    if negative {
        // -2^63 is the one magnitude past i64::MAX that still fits.
        (n <= 1 << 63).then(|| (n as i64).wrapping_neg())
    } else {
        i64::try_from(n).ok()
    }
}

/// `strconv.ParseFloat(s, 64)` for numeric strings, including classic
/// histogram bounds. Unlike a PromQL literal, `010` is always decimal.
pub fn go_parse_float(s: &str) -> Option<f64> {
    // Most bucket bounds are ordinary decimals. Avoid allocating a copy
    // to fold case or strip separators when neither is needed.
    if let Ok(v) = s.parse::<f64>() {
        if v.is_finite() {
            return Some(v);
        }
    }
    let (negative, body) = split_sign(s);
    let signed = |v: f64| if negative { -v } else { v };
    let lower = body.to_ascii_lowercase();
    // `special()`: a sign falls through to the infinity case only, so
    // `+nan` is a syntax error while `+inf` is not.
    if lower == "inf" || lower == "infinity" {
        return Some(signed(f64::INFINITY));
    }
    if lower == "nan" {
        return (body.len() == s.len()).then_some(f64::NAN);
    }
    if let Some(hex) = lower.strip_prefix("0x") {
        if !go_underscore_ok(s) {
            return None;
        }
        return parse_hex_float(&hex.replace('_', "")).map(signed);
    }
    if body.starts_with(['+', '-']) {
        return None;
    }
    if !body
        .bytes()
        .all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'e' | b'E' | b'+' | b'-'))
    {
        return None;
    }
    if body.contains('_') && !go_underscore_ok(s) {
        return None;
    }
    let v: f64 = body.replace('_', "").parse().ok()?;
    // Go reports overflow as `ErrRange` where Rust saturates to infinity;
    // underflow to zero is not an error in either.
    v.is_finite().then(|| signed(v))
}

/// `strconv.readFloat` / `atofHex` for a signless hex float. Keep the
/// first 16 significant hex digits and a sticky bit. Converting the
/// mantissa to f64 before scaling would round subnormals twice.
fn parse_hex_float(hex: &str) -> Option<f64> {
    let (digits, exponent) = hex.split_once('p')?;
    let (negative, exponent) = split_sign(exponent);
    if exponent.is_empty() || !exponent.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut exp = exponent.parse::<i64>().unwrap_or(i64::MAX);
    if negative {
        exp = -exp;
    }
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    exp = exp.saturating_sub(4 * fraction.len() as i64);
    let mut mantissa = 0u64;
    for digit in whole.chars().chain(fraction.chars()) {
        let d = u64::from(digit.to_digit(16)?);
        if mantissa < 1 << 60 {
            mantissa = (mantissa << 4) | d;
        } else {
            mantissa |= u64::from(d != 0);
            exp = exp.saturating_add(4);
        }
    }
    if mantissa == 0 {
        return Some(0.0);
    }
    let leading = mantissa.leading_zeros();
    exp = exp.saturating_add(i64::from(63 - leading));
    if exp < -1075 {
        return Some(0.0);
    }
    if exp > 1023 {
        return None;
    }
    // Round to nearest even, including the tie halfway to the smallest
    // subnormal. The implicit leading bit supplies one exponent unit.
    let bits = u128::from(mantissa << leading);
    let shift = 11 + (-1022 - exp).max(0);
    let half = 1u128 << (shift - 1);
    let rounded = (bits + half - 1 + ((bits >> shift) & 1)) >> shift;
    let biased = (exp + 1022).max(0) as u64;
    let value = f64::from_bits((biased << 52) + rounded as u64);
    value.is_finite().then_some(value)
}

/// Go's `strconv.underscoreOK`: `_` only between digits, or between a
/// base prefix and a digit.
fn go_underscore_ok(s: &str) -> bool {
    let (_, body) = split_sign(s);
    let b = body.as_bytes();
    let mut saw = b'^';
    let mut start = 0;
    let mut hex = false;
    if b.len() >= 2 && b[0] == b'0' && matches!(b[1] | 0x20, b'b' | b'o' | b'x') {
        start = 2;
        saw = b'0';
        hex = b[1] | 0x20 == b'x';
    }
    for &c in &b[start..] {
        if c.is_ascii_digit() || hex && matches!(c | 0x20, b'a'..=b'f') {
            saw = b'0';
            continue;
        }
        if c == b'_' {
            if saw != b'0' {
                return false;
            }
            saw = b'_';
            continue;
        }
        if saw == b'_' {
            return false;
        }
        saw = b'!';
    }
    saw != b'_'
}

/// Parse a PromQL duration literal (`30s`, `1h30m`, `500ms`) into
/// seconds. Delegates the grammar to `promql_common::model::Duration`,
/// the hand-port of upstream's `model.ParseDuration` — one duration
/// grammar for the whole workspace instead of a second, subtly different
/// one living here.
///
/// Public because promqltest scripts carry durations of their own, in
/// `load <interval>` directives and in eval ranges, and those are the
/// same literals. A second implementation would drift.
pub fn parse_duration_seconds(raw: &str) -> Result<f64, ()> {
    promql_common::model::Duration::parse(raw)
        .map(|d| d.as_secs_f64())
        .map_err(|_| ())
}

/// Upstream `strutil.Unquote`, a port of Go's `strconv.Unquote` that also
/// takes single-quoted strings, with `lexEscape`'s messages. `\xNN` and
/// octal escapes are bytes, so the result can be invalid UTF-8, which Go
/// keeps and a Rust `String` cannot hold.
fn unquote_string(raw: &str) -> Result<String, String> {
    let malformed = || "malformed string literal".to_string();
    if raw.len() < 2 {
        return Err(malformed());
    }
    let bytes = raw.as_bytes();
    let open = bytes[0];
    let close = bytes[raw.len() - 1];
    if open != close {
        return Err(malformed());
    }
    let inner = &raw[1..raw.len() - 1];
    if open == b'`' || !inner.contains('\\') {
        return Ok(inner.to_string());
    }
    let mut out: Vec<u8> = Vec::with_capacity(inner.len());
    let mut chars = inner.chars();
    let mut utf8 = [0u8; 4];
    while let Some(character) = chars.next() {
        if character != '\\' {
            out.extend_from_slice(character.encode_utf8(&mut utf8).as_bytes());
            continue;
        }
        let first = chars.next().ok_or("escape sequence not terminated")?;
        // `\xNN` and octal are one byte each; `\u` and `\U` a code point.
        // An octal escape's first digit is the one already read.
        if let Some(byte) = simple_escape(first) {
            out.push(byte);
            continue;
        }
        if first == char::from(open) {
            out.push(open);
            continue;
        }
        let (digits, radix, seed, is_byte) = match first {
            '0'..='7' => (2, 8, u32::from(first) - u32::from('0'), true),
            'x' => (2, 16, 0, true),
            'u' => (4, 16, 0, false),
            'U' => (8, 16, 0, false),
            other => return Err(format!("unknown escape sequence {}", go_rune(other))),
        };
        let mut value = seed;
        for _ in 0..digits {
            // `inner` lost the closing quote, which upstream's `lexEscape`
            // reads as the next digit and reports as the illegal character.
            let character = chars.next().unwrap_or(char::from(open));
            let digit = character.to_digit(radix).ok_or_else(|| {
                format!(
                    "illegal character {} in escape sequence",
                    go_rune(character)
                )
            })?;
            value = value * radix + digit;
        }
        let invalid = || "escape sequence is an invalid Unicode code point".to_string();
        if is_byte {
            out.push(u8::try_from(value).map_err(|_| invalid())?);
        } else {
            let character = char::from_u32(value).ok_or_else(invalid)?;
            out.extend_from_slice(character.encode_utf8(&mut utf8).as_bytes());
        }
    }
    String::from_utf8(out).map_err(|_| "invalid UTF-8 in string after unescaping".to_string())
}

fn simple_escape(escape: char) -> Option<u8> {
    Some(match escape {
        'a' => 0x07,
        'b' => 0x08,
        'f' => 0x0c,
        'n' => b'\n',
        'r' => b'\r',
        't' => b'\t',
        'v' => 0x0b,
        '\\' => b'\\',
        _ => return None,
    })
}

/// Go's `%#U`: `U+0064 'd'`.
fn go_rune(character: char) -> String {
    format!("U+{:04X} '{character}'", character as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Go's `strconv.Unquote`: `\x` and octal are bytes, `\u` and `\U`
    /// are code points, and bytes that are not UTF-8 have no `String`.
    #[test]
    fn unquote_decodes_every_escape_go_does() {
        assert_eq!(
            unquote_string(r#""\x41\101\u00e9\U0001F600""#),
            Ok("AA\u{e9}\u{1F600}".to_string())
        );
        assert_eq!(unquote_string(r#""\xc3\xa9""#), Ok("\u{e9}".to_string()));
        assert_eq!(
            unquote_string(r#""\a\b\f\n\r\t\v\\\"""#),
            Ok("\x07\x08\x0c\n\r\t\x0b\\\"".to_string())
        );
        assert_eq!(unquote_string(r#"'\''"#), Ok("'".to_string()));
        assert_eq!(unquote_string(r#""\000""#), Ok("\0".to_string()));
        assert_eq!(
            unquote_string(r#""\xff""#).unwrap_err(),
            "invalid UTF-8 in string after unescaping"
        );
        assert_eq!(
            unquote_string(r#""\d""#).unwrap_err(),
            "unknown escape sequence U+0064 'd'"
        );
        assert_eq!(
            unquote_string(r#""\xg0""#).unwrap_err(),
            "illegal character U+0067 'g' in escape sequence"
        );
        for short in [r#""\x4""#, r#""\0""#] {
            assert_eq!(
                unquote_string(short).unwrap_err(),
                "illegal character U+0022 '\"' in escape sequence"
            );
        }
        assert_eq!(
            unquote_string(r#""\400""#).unwrap_err(),
            "escape sequence is an invalid Unicode code point"
        );
    }

    /// The grammar's lexer accepts any `\.`, so the parse is where a bad
    /// escape surfaces, wherever the string sits.
    #[test]
    fn a_bad_escape_fails_the_parse_with_its_message() {
        for query in [
            r#"label_replace(up, "\xff", "", "a", "")"#,
            r#"up{a="\xff"}"#,
            r#"{"\xff"}"#,
        ] {
            let err = crate::parse_expr(query).unwrap_err().to_string();
            assert!(
                err.contains("invalid UTF-8 in string after unescaping"),
                "{query}: {err}"
            );
        }
        for series in [r#"up{a="\xff"} 1"#, r#"up{"a"="\xff"} 1"#] {
            let err = crate::parse_series_desc(series).unwrap_err().to_string();
            assert!(
                err.contains("invalid UTF-8 in string after unescaping"),
                "{series}: {err}"
            );
        }
        assert!(crate::parse_expr(r#"up{a="\d"}"#)
            .unwrap_err()
            .to_string()
            .contains("unknown escape sequence U+0064 'd'"));
    }

    /// `parse_duration_seconds` delegates to `Duration::parse`, which
    /// stops at `ms` (see `promql_common::model::time`'s `unit_info_basic`
    /// doc comment) — the PromQL grammar has never had a sub-millisecond
    /// duration unit, so `rate(x[5us])` is rejected the same way upstream
    /// rejects it.
    #[test]
    fn duration_literal_rejects_sub_millisecond_unit() {
        assert!(parse_duration_seconds("5us").is_err());
    }

    #[test]
    fn parse_float_accepts_hex_bounds_and_rounds_once() {
        for (s, expected) in [
            ("010", 10.),
            ("-0X_1.8P+1", -3.),
            ("0x.8p-2", 0.125),
            ("0x1.00000000000008p0", 1.),
            ("0x1.000000000000080001p0", 1.0 + f64::EPSILON),
            ("0x1.fffffffffffffp1023", f64::MAX),
            ("0x1p-1074", f64::from_bits(1)),
            ("-0x1p-1075", -0.),
            ("0x1.00000000000001p-1075", f64::from_bits(1)),
        ] {
            assert_eq!(
                go_parse_float(s).unwrap().to_bits(),
                expected.to_bits(),
                "{s}"
            );
        }
        for s in [
            "0x1", "0x.p1", "0x1.p", "0x1p+", "0x1__2p0", "0x1p1024", "0x1p1e2", "+NaN",
        ] {
            assert_eq!(go_parse_float(s), None, "{s}");
        }
    }

    /// Upstream `number()` on the shapes its two `strconv` calls treat
    /// differently from a plain decimal parse. Expected values are Go's
    /// own answers (`strconv` at go1.26), not derived from this code.
    #[test]
    fn number_literals_parse_as_go_does() {
        for (raw, want) in [
            ("010", Some(8.0)),
            ("0755", Some(493.0)),
            ("08", Some(8.0)),
            ("09.5", Some(9.5)),
            ("0", Some(0.0)),
            ("00", Some(0.0)),
            ("0_7", Some(7.0)),
            ("017e1", Some(170.0)),
            ("00.5", Some(0.5)),
            ("1_000", Some(1000.0)),
            ("1_000.5", Some(1000.5)),
            ("0x_1F", Some(31.0)),
            ("0x1_F", Some(31.0)),
            ("0o17", Some(15.0)),
            ("0B101", Some(5.0)),
            ("0x7FFFFFFFFFFFFFFF", Some(9.223372036854776e18)),
            ("9223372036854775808", Some(9.223372036854776e18)),
            ("99999999999999999999", Some(1e20)),
            ("1E3", Some(1000.0)),
            (".5", Some(0.5)),
            ("1.", Some(1.0)),
            ("1e-400", Some(0.0)),
            ("Inf", Some(f64::INFINITY)),
            ("-Inf", Some(f64::NEG_INFINITY)),
            ("infinity", Some(f64::INFINITY)),
            ("0x", None),
            ("0xFFFFFFFFFFFFFFFF", None),
            ("1e400", None),
            ("+nan", None),
            ("1__0", None),
            ("_1", None),
            ("1_", None),
            ("1_.5", None),
            ("1_e5", None),
        ] {
            assert_eq!(parse_number_literal(raw).ok(), want, "{raw}");
        }
        assert!(parse_number_literal("NaN").unwrap().is_nan());
    }
}
