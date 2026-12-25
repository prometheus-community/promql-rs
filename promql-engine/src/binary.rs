//! The binary operators: what every shape of operand shares.
//!
//! [`Op`] is the arithmetic, upstream's `vectorElemBinop`
//! (`promql/engine.go:4273` at ccdfcea8) restricted to the float/float
//! arms. [`Matching`] is the `on`/`ignoring` and `group_left`/
//! `group_right` modifiers, which decide the match signature and the
//! result's labels.
//!
//! The operands decide which code evaluates an operator:
//!
//! | operands | where | upstream |
//! |---|---|---|
//! | scalar, scalar | [`crate::scalar`], folded while planning | `scalarBinop` |
//! | vector, scalar | [`crate::elementwise`], a sample at a time | `VectorscalarBinop` |
//! | vector, vector | [`vector`], build and probe | `VectorBinop`, `VectorAnd`, `VectorOr`, `VectorUnless` |

use datafusion::arrow::array::{ArrayRef, AsArray, Datum, Float64Array};
use datafusion::arrow::buffer::BooleanBuffer;
use datafusion::arrow::compute::binary;
use datafusion::arrow::compute::kernels::numeric;
use datafusion::arrow::datatypes::Float64Type;
use datafusion::arrow::error::ArrowError;
use datafusion::error::{DataFusionError, Result};
use promql_parser::token::ItemType;

use crate::drop_name::{is_metadata, DROP_NAME};

pub(crate) mod vector;

/// The two operands of an operator, as an index.
pub(crate) const LHS: usize = 0;
pub(crate) const RHS: usize = 1;

/// Every binary operator between two vectors.
///
/// The set operators sit here with the rest even though they never read
/// a value: they match on the same signature, so they are the same
/// grouping with a different rule for which samples come out of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Atan2,
    Eql,
    Neq,
    Gtr,
    Lss,
    Gte,
    Lte,
    And,
    Or,
    Unless,
}

impl Op {
    /// Every operator, for the round trips that have to name them all.
    pub const ALL: [Op; 16] = [
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::Div,
        Op::Mod,
        Op::Pow,
        Op::Atan2,
        Op::Eql,
        Op::Neq,
        Op::Gtr,
        Op::Lss,
        Op::Gte,
        Op::Lte,
        Op::And,
        Op::Or,
        Op::Unless,
    ];

    pub fn from_token(op: ItemType) -> Option<Op> {
        Some(match op {
            ItemType::Add => Op::Add,
            ItemType::Sub => Op::Sub,
            ItemType::Mul => Op::Mul,
            ItemType::Div => Op::Div,
            ItemType::Mod => Op::Mod,
            ItemType::Pow => Op::Pow,
            ItemType::Atan2 => Op::Atan2,
            ItemType::EqlC => Op::Eql,
            ItemType::Neq => Op::Neq,
            ItemType::Gtr => Op::Gtr,
            ItemType::Lss => Op::Lss,
            ItemType::Gte => Op::Gte,
            ItemType::Lte => Op::Lte,
            ItemType::Land => Op::And,
            ItemType::Lor => Op::Or,
            ItemType::Lunless => Op::Unless,
            _ => return None,
        })
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Op::Add => "+",
            Op::Sub => "-",
            Op::Mul => "*",
            Op::Div => "/",
            Op::Mod => "%",
            Op::Pow => "^",
            Op::Atan2 => "atan2",
            Op::Eql => "==",
            Op::Neq => "!=",
            Op::Gtr => ">",
            Op::Lss => "<",
            Op::Gte => ">=",
            Op::Lte => "<=",
            Op::And => "and",
            Op::Or => "or",
            Op::Unless => "unless",
        }
    }

    /// The operators upstream's `IsSetOperator` answers for. They read
    /// no value at all: which samples come out is decided by which
    /// signatures the other side has at that step.
    pub fn is_set(&self) -> bool {
        matches!(self, Op::And | Op::Or | Op::Unless)
    }

    /// The operators upstream's `IsComparisonOperator` answers for.
    /// They filter rather than compute: the sample keeps its own value
    /// and is dropped where the comparison does not hold.
    pub fn is_comparison(&self) -> bool {
        matches!(
            self,
            Op::Eql | Op::Neq | Op::Gtr | Op::Lss | Op::Gte | Op::Lte
        )
    }

    /// Whether the result stops being the metric it was computed from.
    ///
    /// Upstream's `changesMetricSchema` (`promql/engine.go:5249` at
    /// ccdfcea8) excludes comparisons and set operators, so a
    /// comparison keeps `__name__` — it answers with a sample that was
    /// already there. `bool` replaces the value with a 1 or a 0, which
    /// is no longer that metric either, and drops it too.
    pub fn drops_metric_name(&self, return_bool: bool) -> bool {
        self.changes_metric_schema() || (self.is_comparison() && return_bool)
    }

    /// Upstream's `changesMetricSchema`: only vector arithmetic removes
    /// metadata even when name removal is delayed.
    pub fn changes_metric_schema(&self) -> bool {
        !self.is_set() && !self.is_comparison()
    }

    /// One pair of floats, upstream's `vectorElemBinop` with the
    /// `returnBool` wrapper its callers apply: `None` is the sample
    /// upstream leaves out of the result.
    ///
    /// Rust's `%` is Go's `math.Mod` — the remainder takes the sign of
    /// the dividend — and `powf` is `math.Pow`; the division by zero
    /// that yields an infinity or a NaN is IEEE in both languages, so
    /// none of these needs a Go-shaped wrapper the way `clamp`'s
    /// `math.Min` did. A NaN compares false to everything, in Go and in
    /// Rust alike, so it is simply filtered away.
    pub fn value(&self, lhs: f64, rhs: f64, return_bool: bool) -> Option<f64> {
        debug_assert!(!self.is_set(), "a set operator never combines two values");
        if !self.is_comparison() {
            return Some(match self {
                Op::Add => lhs + rhs,
                Op::Sub => lhs - rhs,
                Op::Mul => lhs * rhs,
                Op::Div => lhs / rhs,
                Op::Mod => lhs % rhs,
                Op::Pow => lhs.powf(rhs),
                Op::Atan2 => lhs.atan2(rhs),
                _ => unreachable!("every comparison is handled below, every set operator above"),
            });
        }
        let keep = self.compare(lhs, rhs);
        match (return_bool, keep) {
            (true, keep) => Some(if keep { 1.0 } else { 0.0 }),
            (false, true) => Some(lhs),
            (false, false) => None,
        }
    }

    /// Whether the comparison holds. Meaningless for the arithmetic
    /// operators, which never ask.
    pub fn compare(&self, lhs: f64, rhs: f64) -> bool {
        match self {
            Op::Eql => lhs == rhs,
            Op::Neq => lhs != rhs,
            Op::Gtr => lhs > rhs,
            Op::Lss => lhs < rhs,
            Op::Gte => lhs >= rhs,
            Op::Lte => lhs <= rhs,
            _ => unreachable!("only a comparison compares"),
        }
    }

    /// [`Op::value`] over whole lanes, for the two shapes with a vector
    /// in them. It must stay bit for bit what `value` answers, pair by
    /// pair; the tests hold it to that.
    ///
    /// The arithmetic is Arrow's `numeric` kernels, which for floats run
    /// the `_wrapping` ops (`float_op`, arrow-arith 58.4.0), and for
    /// `f64` those are the bare IEEE `+ - * / %`. The `_checked` ones
    /// would refuse the division by zero that Go answers with an
    /// infinity or a NaN.
    ///
    /// A comparison answers with where it holds rather than with values:
    /// the value a filtering comparison keeps is the caller's to name.
    pub fn kernel(&self, lhs: Operand, rhs: Operand, return_bool: bool) -> Result<Computed> {
        if let (Operand::Lane(l), Operand::Lane(r)) = (lhs, rhs) {
            if l.len() != r.len() {
                return Err(DataFusionError::Internal(format!(
                    "binary operator: lanes of {} and {} values",
                    l.len(),
                    r.len()
                )));
            }
        }
        let holds = match self {
            Op::Add => return arithmetic(numeric::add, lhs, rhs),
            Op::Sub => return arithmetic(numeric::sub, lhs, rhs),
            Op::Mul => return arithmetic(numeric::mul, lhs, rhs),
            Op::Div => return arithmetic(numeric::div, lhs, rhs),
            Op::Mod => return arithmetic(numeric::rem, lhs, rhs),
            Op::Pow => return native(lhs, rhs, f64::powf),
            Op::Atan2 => return native(lhs, rhs, f64::atan2),
            // Not `arrow::compute::kernels::cmp`: it orders floats by
            // `total_cmp`, so there NaN == NaN and -0 < +0. Go's `==`
            // and `<`, like Rust's, have a NaN compare false to
            // everything and the two zeros equal, and the corpus
            // depends on both.
            Op::Eql => holds(lhs, rhs, |l, r| l == r),
            Op::Neq => holds(lhs, rhs, |l, r| l != r),
            Op::Gtr => holds(lhs, rhs, |l, r| l > r),
            Op::Lss => holds(lhs, rhs, |l, r| l < r),
            Op::Gte => holds(lhs, rhs, |l, r| l >= r),
            Op::Lte => holds(lhs, rhs, |l, r| l <= r),
            Op::And | Op::Or | Op::Unless => {
                return Err(DataFusionError::Internal(format!(
                    "binary operator: {} keeps samples and computes no value",
                    self.as_str()
                )))
            }
        };
        Ok(match return_bool {
            true => Computed::Values(Float64Array::from_iter_values(holds.iter().map(f64::from))),
            false => Computed::Holds(holds),
        })
    }
}

/// One side of [`Op::kernel`]: a lane of values, or the scalar a
/// `vector op scalar` folded while planning, standing at every position.
/// Two scalars answer with a lane of one.
#[derive(Debug, Clone, Copy)]
pub enum Operand<'a> {
    Lane(&'a Float64Array),
    Scalar(f64),
}

/// What [`Op::kernel`] answers with, position by position.
#[derive(Debug)]
pub enum Computed {
    Values(Float64Array),
    /// Where a filtering comparison holds. Between vectors the sample
    /// kept is the left one; against a scalar it is the vector's,
    /// whichever side the scalar was written on.
    Holds(BooleanBuffer),
}

type NumericKernel = fn(&dyn Datum, &dyn Datum) -> std::result::Result<ArrayRef, ArrowError>;

fn arithmetic(kernel: NumericKernel, lhs: Operand, rhs: Operand) -> Result<Computed> {
    let scalar = Float64Array::new_scalar;
    let out = match (lhs, rhs) {
        (Operand::Lane(l), Operand::Lane(r)) => kernel(l, r),
        (Operand::Lane(l), Operand::Scalar(r)) => kernel(l, &scalar(r)),
        (Operand::Scalar(l), Operand::Lane(r)) => kernel(&scalar(l), r),
        (Operand::Scalar(l), Operand::Scalar(r)) => kernel(&scalar(l), &scalar(r)),
    }?;
    Ok(Computed::Values(out.as_primitive::<Float64Type>().clone()))
}

/// The operators Arrow has no kernel for, through its arity kernels.
/// `f` is a function item, not a pointer, so each operator gets a loop
/// of its own with the call inlined.
fn native(lhs: Operand, rhs: Operand, f: impl Fn(f64, f64) -> f64) -> Result<Computed> {
    Ok(Computed::Values(match (lhs, rhs) {
        (Operand::Lane(l), Operand::Lane(r)) => binary::<_, _, _, Float64Type>(l, r, f)?,
        (Operand::Lane(l), Operand::Scalar(r)) => l.unary::<_, Float64Type>(|l| f(l, r)),
        (Operand::Scalar(l), Operand::Lane(r)) => r.unary::<_, Float64Type>(|r| f(l, r)),
        (Operand::Scalar(l), Operand::Scalar(r)) => Float64Array::from_value(f(l, r), 1),
    }))
}

/// Where `f` holds, 64 positions to a word, which is the shape LLVM
/// vectorises. The sample value column carries no nulls, so there is no
/// validity to fold in.
fn holds(lhs: Operand, rhs: Operand, f: impl Fn(f64, f64) -> bool) -> BooleanBuffer {
    match (lhs, rhs) {
        (Operand::Lane(l), Operand::Lane(r)) => {
            let (l, r) = (l.values(), r.values());
            BooleanBuffer::collect_bool(l.len(), |i| f(l[i], r[i]))
        }
        (Operand::Lane(l), Operand::Scalar(r)) => {
            let l = l.values();
            BooleanBuffer::collect_bool(l.len(), |i| f(l[i], r))
        }
        (Operand::Scalar(l), Operand::Lane(r)) => {
            let r = r.values();
            BooleanBuffer::collect_bool(r.len(), |i| f(l, r[i]))
        }
        (Operand::Scalar(l), Operand::Scalar(r)) => BooleanBuffer::collect_bool(1, |_| f(l, r)),
    }
}

/// How many series on each side one match may pair, upstream's
/// `VectorMatchCardinality` without the many-to-many the set operators
/// alone are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Card {
    #[default]
    OneToOne,
    /// `group_left`: many on the left, one on the right.
    ManyToOne,
    /// `group_right`: one on the left, many on the right.
    OneToMany,
}

/// The `on`/`ignoring` and `group_left`/`group_right` modifiers, which
/// together decide the match signature and the result's labels.
#[derive(Debug, Clone, Default)]
pub struct Matching {
    pub card: Card,
    /// `on(…)` rather than `ignoring(…)`.
    pub on: bool,
    /// The labels named by whichever of the two was written.
    pub labels: Vec<String>,
    /// The `group_left(…)` labels, copied from the "one" side.
    pub include: Vec<String>,
    /// `fill_left(v)` and `fill_right(v)`: the value to stand in for a
    /// side that has no series under this signature at a step, instead
    /// of dropping the sample. `fill(v)` writes both.
    ///
    /// Left and right refer to the operands as written. `VectorBinop`
    /// swaps both the operands and their fills for `group_right`
    /// (`promql/engine.go:3957-3962` at ccdfcea8).
    pub fill_lhs: Option<f64>,
    pub fill_rhs: Option<f64>,
}

/// By bits, so that `fill(NaN)` is the matching it was written as and a
/// plan node holding one can be hashed and compared.
impl PartialEq for Matching {
    fn eq(&self, other: &Self) -> bool {
        let bits = |m: &Self| (m.fill_lhs.map(f64::to_bits), m.fill_rhs.map(f64::to_bits));
        (self.card, self.on, &self.labels, &self.include, bits(self))
            == (
                other.card,
                other.on,
                &other.labels,
                &other.include,
                bits(other),
            )
    }
}

impl Eq for Matching {}

impl std::hash::Hash for Matching {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (self.card, self.on, &self.labels, &self.include).hash(state);
        (
            self.fill_lhs.map(f64::to_bits),
            self.fill_rhs.map(f64::to_bits),
        )
            .hash(state);
    }
}

/// Where one label of a result comes from; see [`Matching::label_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LabelSource {
    /// Not in the result: `__name__` where the operator changed what
    /// the metric means, or a label one-to-one matching narrows away.
    Dropped,
    /// Kept from the side that may hold many series per match group.
    Many,
    /// A `group_left(…)` label, copied over from the "one" side.
    One,
}

impl Matching {
    /// Upstream's `resultMetric` (`promql/engine.go:4126` at ccdfcea8)
    /// for one label, in its order: the metadata labels go first where
    /// the operator changed what the metric means, then one-to-one
    /// narrows to the match labels, then the `group_x` labels are
    /// copied over from the "one" side, or deleted where it has none.
    ///
    /// Not for a set operator, which answers with the sample it was
    /// handed and is not on that path at all
    /// (`promql/engine.go:3869-3942` at ccdfcea8).
    pub(crate) fn label_source(&self, drop_metadata: bool, name: &str) -> LabelSource {
        let named = |labels: &[String]| labels.iter().any(|l| l == name);
        if named(&self.include) {
            return LabelSource::One;
        }
        // `on` keeps only what it names and `ignoring` drops only what
        // it names, which is one test: the label goes where being named
        // is not what the modifier wanted.
        let dropped = (is_metadata(name) && drop_metadata)
            || (self.card == Card::OneToOne && self.on != named(&self.labels));
        match dropped {
            true => LabelSource::Dropped,
            false => LabelSource::Many,
        }
    }

    /// The modifiers as the query spelled them, so that a plan reads
    /// back as PromQL. Default matching writes nothing at all.
    pub fn literal(&self) -> String {
        let mut out = String::new();
        if self.on || !self.labels.is_empty() {
            out.push_str(if self.on { "on(" } else { "ignoring(" });
            out.push_str(&self.labels.join(", "));
            out.push(')');
        }
        let group = match self.card {
            Card::OneToOne => None,
            Card::ManyToOne => Some("group_left("),
            Card::OneToMany => Some("group_right("),
        };
        if let Some(group) = group {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(group);
            out.push_str(&self.include.join(", "));
            out.push(')');
        }
        for (word, fill) in [
            ("fill_left(", self.fill_lhs),
            ("fill_right(", self.fill_rhs),
        ] {
            let Some(fill) = fill else { continue };
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(word);
            // `{:?}` and not `{}`: the debug shape of an `f64` is the
            // shortest text that reads back as the same bits.
            out.push_str(&format!("{fill:?}"));
            out.push(')');
        }
        out
    }

    /// [`Matching::literal`] read back. Deliberately strict: anything
    /// this cannot spell is a plan it did not write.
    pub fn parse(s: &str) -> Option<Matching> {
        let mut out = Matching::default();
        let mut rest = s.trim();
        for (prefix, on) in [("on(", true), ("ignoring(", false)] {
            if let Some(tail) = rest.strip_prefix(prefix) {
                let (names, tail) = tail.split_once(')')?;
                out.on = on;
                out.labels = split_names(names);
                rest = tail.trim_start();
                break;
            }
        }
        for (prefix, card) in [
            ("group_left(", Card::ManyToOne),
            ("group_right(", Card::OneToMany),
        ] {
            if let Some(tail) = rest.strip_prefix(prefix) {
                let (names, tail) = tail.split_once(')')?;
                out.card = card;
                out.include = split_names(names);
                rest = tail.trim_start();
                break;
            }
        }
        for (prefix, side) in [("fill_left(", LHS), ("fill_right(", RHS)] {
            if let Some(tail) = rest.strip_prefix(prefix) {
                let (value, tail) = tail.split_once(')')?;
                let value = value.parse().ok()?;
                match side {
                    LHS => out.fill_lhs = Some(value),
                    _ => out.fill_rhs = Some(value),
                }
                rest = tail.trim_start();
            }
        }
        rest.is_empty().then_some(out)
    }

    /// Whether a label is part of the match signature, upstream's
    /// `matchLabels`: the `on` labels, or everything but metadata and
    /// the `ignoring` ones.
    pub(crate) fn in_signature(&self, name: &str) -> bool {
        // The per-row DropName flag travels with set operands but is
        // never a PromQL label, even when the two sides disagree.
        if name == DROP_NAME {
            return false;
        }
        if self.on {
            self.labels.iter().any(|l| l == name)
        } else {
            !is_metadata(name) && !self.labels.iter().any(|l| l == name)
        }
    }

    /// Which operand holds at most one series per group.
    pub(crate) fn one_side(&self) -> usize {
        match self.card {
            Card::OneToMany => LHS,
            _ => RHS,
        }
    }

    /// The word upstream puts in the duplicate message for that side.
    fn one_side_word(&self) -> &'static str {
        match self.card {
            Card::OneToMany => "left",
            _ => "right",
        }
    }
}

fn split_names(names: &str) -> Vec<String> {
    names
        .split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string)
        .collect()
}

/// The operator as a plan carries it: its PromQL spelling, with the
/// modifier written in where the query had one. One literal rather than
/// two arguments, so a plan text reads back as the query it came from.
pub fn literal(op: Op, return_bool: bool) -> &'static str {
    if !return_bool {
        return op.as_str();
    }
    match op {
        Op::Eql => "== bool",
        Op::Neq => "!= bool",
        Op::Gtr => "> bool",
        Op::Lss => "< bool",
        Op::Gte => ">= bool",
        Op::Lte => "<= bool",
        // `bool` is only ever written on a comparison; upstream's
        // parser refuses it anywhere else.
        other => other.as_str(),
    }
}

/// [`literal`] read back.
pub fn parse_literal(s: &str) -> Option<(Op, bool)> {
    let (spelling, return_bool) = match s.strip_suffix(" bool") {
        Some(spelling) => (spelling, true),
        None => (s, false),
    };
    let op = Op::ALL.into_iter().find(|op| op.as_str() == spelling)?;
    // `1 + bool 2` is not a query upstream's parser accepts, so it is
    // not a plan this reads back either.
    if return_bool && !op.is_comparison() {
        return None;
    }
    Some((op, return_bool))
}

/// A label set as Prometheus prints one, into `out`, keeping the names
/// `wanted` answers for. An empty value is how the canonical shape
/// spells a label that is not there, so it prints as nothing at all.
pub(crate) fn print_into<'a>(
    out: &mut String,
    schema: &[String],
    values: impl Iterator<Item = &'a str>,
    mut wanted: impl FnMut(&str) -> bool,
) {
    out.clear();
    out.push('{');
    for (name, value) in schema.iter().zip(values) {
        if value.is_empty() || !wanted(name) {
            continue;
        }
        if out.len() > 1 {
            out.push_str(", ");
        }
        out.push_str(name);
        out.push_str("=\"");
        out.push_str(value);
        out.push('"');
    }
    out.push('}');
}

/// The floats where Go and a plausible Rust port part ways, for the
/// tests of both kernels to pair up every way round: both zeros, NaN
/// with either sign bit, the infinities, the largest float and the
/// smallest subnormal.
#[cfg(test)]
pub(crate) const EDGES: [f64; 12] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.5,
    -3.0,
    f64::NAN,
    -f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MAX,
    5e-324,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matcher::METRIC_NAME;

    fn names(of: &[&str]) -> Vec<String> {
        of.iter().map(|n| n.to_string()).collect()
    }

    /// Bits to compare results by: every NaN is one value. Which NaN (sign,
    /// payload) an IEEE op yields from NaN inputs is unspecified and
    /// codegen picks it (Arrow's vectorised add gives the negative NaN in
    /// release where `Op::value` gives the positive one); PromQL output
    /// cannot see it. Stale markers, the one NaN with meaning, are dropped
    /// by the selector and range kernels before any operator. Everything
    /// else stays exact, so -0 against +0 still fails.
    fn bits(v: f64) -> u64 {
        if v.is_nan() {
            f64::NAN.to_bits()
        } else {
            v.to_bits()
        }
    }

    fn on(labels: &[&str]) -> Matching {
        Matching {
            on: true,
            labels: names(labels),
            ..Matching::default()
        }
    }

    /// The label set as Prometheus prints it, with the canonical
    /// shape's empty string read as a label that is not there.
    #[test]
    fn a_label_set_prints_as_prometheus_prints_it() {
        let schema = names(&[METRIC_NAME, "job", "pod"]);
        let print = |wanted: &dyn Fn(&str) -> bool| {
            let mut out = String::from("overwritten");
            print_into(&mut out, &schema, ["up", "api", ""].into_iter(), wanted);
            out
        };
        assert_eq!(print(&|_| true), r#"{__name__="up", job="api"}"#);
        assert_eq!(print(&|n| n != METRIC_NAME), r#"{job="api"}"#);
    }

    /// Upstream's `vectorElemBinop`, including the two Go functions the
    /// operators are: `math.Mod` takes the dividend's sign, and division
    /// by zero is an infinity rather than an error.
    #[test]
    fn the_arithmetic_is_upstreams_vector_elem_binop() {
        let v = |op: Op, l, r| op.value(l, r, false).expect("arithmetic always keeps");
        assert_eq!(v(Op::Add, 1.0, 2.0), 3.0);
        assert_eq!(v(Op::Sub, 1.0, 2.0), -1.0);
        assert_eq!(v(Op::Mul, 3.0, 4.0), 12.0);
        assert_eq!(v(Op::Div, 1.0, 4.0), 0.25);
        assert_eq!(v(Op::Pow, 2.0, 10.0), 1024.0);
        assert_eq!(v(Op::Atan2, 1.0, 1.0), std::f64::consts::FRAC_PI_4);

        assert_eq!(v(Op::Mod, 7.0, 3.0), 1.0);
        assert_eq!(v(Op::Mod, -7.0, 3.0), -1.0);
        assert_eq!(v(Op::Mod, 7.0, -3.0), 1.0);
        assert!(v(Op::Mod, 1.0, 0.0).is_nan());

        assert_eq!(v(Op::Div, 1.0, 0.0), f64::INFINITY);
        assert_eq!(v(Op::Div, -1.0, 0.0), f64::NEG_INFINITY);
        assert!(v(Op::Div, 0.0, 0.0).is_nan());
    }

    /// A comparison answers with the sample it was given or with
    /// nothing at all; `bool` turns that into a 1 or a 0 and always
    /// answers.
    #[test]
    fn a_comparison_filters_and_bool_scores() {
        assert_eq!(Op::Gtr.value(3.0, 2.0, false), Some(3.0));
        assert_eq!(Op::Gtr.value(2.0, 3.0, false), None);
        assert_eq!(Op::Gtr.value(3.0, 2.0, true), Some(1.0));
        assert_eq!(Op::Gtr.value(2.0, 3.0, true), Some(0.0));

        assert_eq!(Op::Eql.value(2.0, 2.0, false), Some(2.0));
        assert_eq!(Op::Neq.value(2.0, 2.0, false), None);
        assert_eq!(Op::Gte.value(2.0, 2.0, false), Some(2.0));
        assert_eq!(Op::Lte.value(2.0, 2.0, false), Some(2.0));
        assert_eq!(Op::Lss.value(2.0, 2.0, false), None);

        // A NaN compares false to everything, `!=` included by
        // negation, so it survives only that one.
        for op in [Op::Eql, Op::Gtr, Op::Lss, Op::Gte, Op::Lte] {
            assert_eq!(op.value(f64::NAN, 1.0, false), None, "{}", op.as_str());
            assert_eq!(op.value(f64::NAN, 1.0, true), Some(0.0), "{}", op.as_str());
        }
        assert!(Op::Neq.value(f64::NAN, 1.0, false).unwrap().is_nan());
    }

    /// Only a comparison without `bool` answers with the metric it was
    /// given, so only that one keeps its name.
    #[test]
    fn what_drops_the_metric_name_is_changes_metric_schema_plus_bool() {
        assert!(Op::Add.drops_metric_name(false));
        assert!(Op::Atan2.drops_metric_name(false));
        assert!(!Op::Gtr.drops_metric_name(false));
        assert!(Op::Gtr.drops_metric_name(true));
        // A set operator hands the sample back as it came, name and all.
        for op in [Op::And, Op::Or, Op::Unless] {
            assert!(!op.drops_metric_name(false), "{}", op.as_str());
        }
    }

    #[test]
    fn every_operator_round_trips_through_its_promql_spelling() {
        for op in Op::ALL {
            assert_eq!(parse_literal(literal(op, false)), Some((op, false)));
            if op.is_comparison() {
                assert_eq!(parse_literal(literal(op, true)), Some((op, true)));
                assert_eq!(literal(op, true), format!("{} bool", op.as_str()));
            }
        }
        assert_eq!(Op::from_token(ItemType::Add), Some(Op::Add));
        assert_eq!(Op::from_token(ItemType::Gtr), Some(Op::Gtr));
        assert_eq!(Op::from_token(ItemType::Land), Some(Op::And));
        assert_eq!(Op::from_token(ItemType::Lunless), Some(Op::Unless));
        assert_eq!(parse_literal("and"), Some((Op::And, false)));
        assert_eq!(parse_literal("and bool"), None);
        // `bool` belongs to a comparison and to nothing else, so a plan
        // that spells it anywhere else is not one this wrote.
        assert_eq!(parse_literal("+ bool"), None);
        assert_eq!(parse_literal("atan2 bool"), None);
    }

    #[test]
    fn only_explicit_on_matches_metadata_and_never_the_internal_mark() {
        let default = Matching::default();
        let explicit = on(&[METRIC_NAME, "__type__", "__unit__", DROP_NAME]);
        for name in crate::drop_name::METADATA {
            assert!(!default.in_signature(name));
            assert!(explicit.in_signature(name));
            assert_eq!(default.label_source(true, name), LabelSource::Dropped);
            assert_eq!(default.label_source(false, name), LabelSource::Many);
        }
        assert!(!default.in_signature(DROP_NAME));
        assert!(!explicit.in_signature(DROP_NAME));
    }

    /// The modifiers go into a plan as the query wrote them and come
    /// back the same.
    #[test]
    fn the_matching_modifiers_round_trip_through_promql() {
        let cases = [
            (Matching::default(), ""),
            (on(&["job", "pod"]), "on(job, pod)"),
            (
                Matching {
                    labels: names(&["zone"]),
                    ..Matching::default()
                },
                "ignoring(zone)",
            ),
            (
                Matching {
                    card: Card::ManyToOne,
                    on: true,
                    labels: names(&["job"]),
                    include: names(&["tier"]),
                    ..Matching::default()
                },
                "on(job) group_left(tier)",
            ),
            (
                Matching {
                    card: Card::OneToMany,
                    on: true,
                    labels: names(&["job"]),
                    include: Vec::new(),
                    ..Matching::default()
                },
                "on(job) group_right()",
            ),
            (
                Matching {
                    card: Card::ManyToOne,
                    ..Matching::default()
                },
                "group_left()",
            ),
            (
                Matching {
                    fill_lhs: Some(0.0),
                    fill_rhs: Some(0.0),
                    ..Matching::default()
                },
                "fill_left(0.0) fill_right(0.0)",
            ),
            (
                Matching {
                    card: Card::OneToMany,
                    on: true,
                    labels: names(&["pod"]),
                    fill_rhs: Some(-1.5),
                    ..Matching::default()
                },
                "on(pod) group_right() fill_right(-1.5)",
            ),
        ];
        for (matching, spelling) in cases {
            assert_eq!(matching.literal(), spelling);
            assert_eq!(Matching::parse(spelling), Some(matching), "{spelling}");
        }
        assert_eq!(Matching::parse("on(job"), None);
        assert_eq!(Matching::parse("group_sideways()"), None);
    }

    /// Every operator shape the kernel computes: `bool` only on a
    /// comparison, and no set operator, which keeps samples instead.
    fn shapes() -> impl Iterator<Item = (Op, bool)> {
        Op::ALL
            .into_iter()
            .filter(|op| !op.is_set())
            .flat_map(|op| {
                [(op, false), (op, true)]
                    .into_iter()
                    .filter(|(op, return_bool)| !return_bool || op.is_comparison())
            })
    }

    /// Every edge value against every other, itself included.
    fn edge_pairs() -> Vec<(f64, f64)> {
        EDGES
            .iter()
            .flat_map(|l| EDGES.iter().map(move |r| (*l, *r)))
            .collect()
    }

    /// The kernel's answer at each position against [`Op::value`] on the
    /// pair that stood there, compared as [`bits`] so that a zero's sign
    /// counts.
    fn assert_kernel_is_value(
        op: Op,
        return_bool: bool,
        lhs: Operand,
        rhs: Operand,
        pairs: &[(f64, f64)],
    ) {
        let got = op.kernel(lhs, rhs, return_bool).unwrap();
        let len = match &got {
            Computed::Values(values) => values.len(),
            Computed::Holds(holds) => holds.len(),
        };
        assert_eq!(len, pairs.len(), "{}", literal(op, return_bool));
        for (i, &(l, r)) in pairs.iter().enumerate() {
            let want = op.value(l, r, return_bool);
            let what = format!("{l:?} {} {r:?}", literal(op, return_bool));
            match &got {
                Computed::Values(values) => {
                    let want = want.unwrap_or_else(|| panic!("{what}: value drops it"));
                    assert_eq!(bits(values.value(i)), bits(want), "{what}");
                }
                Computed::Holds(holds) => {
                    assert!(op.is_comparison() && !return_bool, "{what}");
                    assert_eq!(holds.value(i), want.is_some(), "{what}");
                }
            }
        }
    }

    /// The lane kernel answers what `vectorElemBinop` does one pair at a
    /// time, for every operator, both lanes against each other and each
    /// against a scalar on either side.
    #[test]
    fn the_lane_kernel_is_vector_elem_binop_bit_for_bit() {
        let pairs = edge_pairs();
        let lhs = Float64Array::from_iter_values(pairs.iter().map(|p| p.0));
        let rhs = Float64Array::from_iter_values(pairs.iter().map(|p| p.1));
        let lane = Float64Array::from(EDGES.to_vec());
        for (op, return_bool) in shapes() {
            assert_kernel_is_value(
                op,
                return_bool,
                Operand::Lane(&lhs),
                Operand::Lane(&rhs),
                &pairs,
            );
            for s in EDGES {
                assert_kernel_is_value(
                    op,
                    return_bool,
                    Operand::Lane(&lane),
                    Operand::Scalar(s),
                    &EDGES.map(|v| (v, s)),
                );
                assert_kernel_is_value(
                    op,
                    return_bool,
                    Operand::Scalar(s),
                    Operand::Lane(&lane),
                    &EDGES.map(|v| (s, v)),
                );
            }
        }
    }

    /// Two lanes that do not line up are a broken caller, not a
    /// panic inside the comparison loop.
    #[test]
    fn lanes_of_different_lengths_are_refused() {
        let (short, long) = (
            Float64Array::from(vec![1.0]),
            Float64Array::from(vec![1.0, 2.0]),
        );
        for op in [Op::Add, Op::Pow, Op::Gtr] {
            assert!(op
                .kernel(Operand::Lane(&short), Operand::Lane(&long), false)
                .is_err());
        }
    }
}
