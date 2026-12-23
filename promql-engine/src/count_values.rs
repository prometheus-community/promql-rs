//! `count_values`: what a series said, split into one row per value.
//!
//! Upstream's `aggregationCountValues` (`promql/engine.go` at ccdfcea8)
//! writes each sample's value into a label and then groups and counts like
//! any aggregation. So does this engine, but a row here is a series over
//! many steps, and the label can differ at each of them. [`Split`] cuts the
//! row into one per distinct value, each holding the steps the series had
//! that value at. The planner unnests them, writes the label and hands the
//! rows to the `count` of [`crate::aggregate`]; nothing about the counting
//! or the partial states is new.
//!
//! A row per value is no more than the answer needs: every distinct value is
//! a series of its own in the output, unless another series shares it.

use std::fmt::Write;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, ListArray, StringViewBuilder, StructArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::plan_err;
use datafusion::error::Result;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

use crate::series::{self, SamplesBuilder, LIST_ITEM, SAMPLES, VALUE};

pub const NAME: &str = "promql_split_values";

/// `promql_split_values(samples)`: a list of `{value, samples}`, the value
/// as the label upstream writes and the samples that carry it, in timestamp
/// order.
pub fn call(samples: Expr) -> Expr {
    udf().call(vec![samples])
}

pub fn udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(Split::default())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Split {
    signature: Signature,
}

impl Default for Split {
    fn default() -> Self {
        Self {
            // Evaluated samples may retain nested field metadata; the shape
            // is checked without casting it away.
            signature: Signature::any(1, Volatility::Immutable),
        }
    }
}

fn part_fields() -> Fields {
    Fields::from(vec![
        Field::new(VALUE, series::label_type(), false),
        Field::new(SAMPLES, series::samples_type(), false),
    ])
}

fn part_item() -> FieldRef {
    Arc::new(Field::new(
        LIST_ITEM,
        DataType::Struct(part_fields()),
        false,
    ))
}

/// What makes two samples the same value: upstream groups by the formatted
/// text, which tells `-0` from `0` but spells every NaN alike.
fn identity(v: f64) -> u64 {
    if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Go's `strconv.FormatFloat(v, 'f', -1, 64)`: the shortest decimal that
/// round-trips, never in exponent form. Rust's `{}` is the same apart from
/// the infinities.
fn format_value(v: f64, out: &mut String) {
    out.clear();
    match v {
        f64::INFINITY => out.push_str("+Inf"),
        f64::NEG_INFINITY => out.push_str("-Inf"),
        v => write!(out, "{v}").expect("writing to a String does not fail"),
    }
}

fn split(list: &ListArray) -> ListArray {
    let (ts, vs) = series::sample_slices(list.values().as_struct());
    let mut values = StringViewBuilder::new();
    let mut samples = SamplesBuilder::default();
    let mut parts = Vec::with_capacity(list.len() + 1);
    parts.push(0i32);
    let mut order: Vec<usize> = Vec::new();
    let mut text = String::new();
    for (row, bounds) in list.offsets().windows(2).enumerate() {
        order.clear();
        if !list.is_null(row) {
            order.extend(bounds[0] as usize..bounds[1] as usize);
        }
        // Stable, so the samples of one value stay in timestamp order, which
        // the aggregate above relies on.
        order.sort_by_key(|&i| identity(vs[i]));
        for part in order.chunk_by(|&a, &b| identity(vs[a]) == identity(vs[b])) {
            format_value(vs[part[0]], &mut text);
            values.append_value(&text);
            for &i in part {
                samples.push(ts[i], vs[i]);
            }
            samples.finish_row();
        }
        // No more parts than samples, whose own offsets are `i32`.
        parts.push(samples.rows() as i32);
    }
    let columns: Vec<ArrayRef> = vec![Arc::new(values.finish()), Arc::new(samples.take_all())];
    ListArray::new(
        part_item(),
        OffsetBuffer::new(parts.into()),
        Arc::new(StructArray::new(part_fields(), columns, None)),
        None,
    )
}

impl ScalarUDFImpl for Split {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        if !arg_types.first().is_some_and(series::is_samples_type) {
            return plan_err!(
                "{NAME}: the argument must be {}, got {:?}",
                series::samples_type(),
                arg_types.first()
            );
        }
        Ok(DataType::List(part_item()))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let samples = args.args[0].to_array(args.number_rows)?;
        Ok(ColumnarValue::Array(Arc::new(split(
            samples.as_list::<i32>(),
        ))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Part = (String, Vec<(i64, f64)>);

    fn split_rows(rows: &[&[(i64, f64)]]) -> Vec<Vec<Part>> {
        let mut input = SamplesBuilder::default();
        for row in rows {
            for (t, v) in *row {
                input.push(*t, *v);
            }
            input.finish_row();
        }
        parts_of(&split(&input.take_all()))
    }

    fn parts_of(out: &ListArray) -> Vec<Vec<Part>> {
        (0..out.len())
            .map(|row| {
                let parts = out.value(row);
                let parts = parts.as_struct();
                let values = parts.column(0).as_string_view();
                let samples = parts.column(1).as_list::<i32>();
                (0..parts.len())
                    .map(|i| {
                        let entries = samples.value(i);
                        let (ts, vs) = series::sample_slices(entries.as_struct());
                        let points = ts.iter().copied().zip(vs.iter().copied()).collect();
                        (values.value(i).to_string(), points)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_row_is_cut_by_value_and_each_part_keeps_timestamp_order() {
        let mut out = split_rows(&[
            &[(0, 2.0), (1, 1.0), (2, 2.0), (3, 1.0), (4, 2.0)],
            &[],
            &[(0, 7.0), (5, 7.0)],
        ]);
        out[0].sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            out,
            [
                vec![
                    ("1".to_string(), vec![(1, 1.0), (3, 1.0)]),
                    ("2".to_string(), vec![(0, 2.0), (2, 2.0), (4, 2.0)]),
                ],
                vec![],
                vec![("7".to_string(), vec![(0, 7.0), (5, 7.0)])],
            ]
        );
    }

    /// Two NaNs with different payloads are one label value; the two zeros
    /// are equal floats and two.
    #[test]
    fn values_are_the_same_when_go_prints_them_the_same() {
        let other_nan = f64::from_bits(0xfff8_0000_0000_1234);
        let out = split_rows(&[&[(0, f64::NAN), (1, 0.0), (2, other_nan), (3, -0.0)]]);
        let mut counts: Vec<_> = out[0].iter().map(|(v, s)| (v.as_str(), s.len())).collect();
        counts.sort();
        assert_eq!(counts, [("-0", 1), ("0", 1), ("NaN", 2)]);
    }

    /// The expected text is what Go's `FormatFloat(v, 'f', -1, 64)` prints.
    #[test]
    fn values_are_spelled_as_go_spells_them() {
        let mut text = String::new();
        for (v, want) in [
            (6.0, "6"),
            (1.5, "1.5"),
            (0.1 + 0.2, "0.30000000000000004"),
            (1e10, "10000000000"),
            (1e21, "1000000000000000000000"),
            (1e-7, "0.0000001"),
            (-0.0, "-0"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "+Inf"),
            (f64::NEG_INFINITY, "-Inf"),
        ] {
            format_value(v, &mut text);
            assert_eq!(text, want);
        }
    }

    /// DataFusion slices batches, so a row's offsets need not start at 0.
    #[test]
    fn a_sliced_column_is_split_from_its_own_rows() {
        let mut input = SamplesBuilder::default();
        for v in [1.0, 2.0, 3.0] {
            input.push(0, v);
            input.finish_row();
        }
        let out = parts_of(&split(&input.take_all().slice(1, 2)));
        assert_eq!(
            out,
            [
                vec![("2".to_string(), vec![(0, 2.0)])],
                vec![("3".to_string(), vec![(0, 3.0)])],
            ]
        );
    }
}
