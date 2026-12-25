//! One operand's batch as an operator reads it, and the canonical batch
//! an operator answers with.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, ListArray, RecordBatch, StringViewArray, StructArray,
    TimestampMillisecondArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{DataType, Fields, SchemaRef};
use datafusion::common::{internal_err, Result};

use super::NAME;
use crate::series;

/// One side's batch: the label columns, which the planner widened to
/// the operator's schema, and each row's samples.
pub(super) struct Side<'a> {
    pub(super) labels: Vec<&'a StringViewArray>,
    list: &'a ListArray,
    pub(super) timestamps: &'a [i64],
    pub(super) values: &'a [f64],
}

impl<'a> Side<'a> {
    pub(super) fn new(width: usize, batch: &'a RecordBatch) -> Result<Self> {
        let labels = batch.column(0).as_struct();
        if labels.num_columns() != width {
            return internal_err!(
                "{NAME}: {} label columns, expected {width}",
                labels.num_columns()
            );
        }
        let labels = labels
            .columns()
            .iter()
            .map(|column| column.as_string_view_opt())
            .collect::<Option<Vec<_>>>();
        let (Some(labels), Some(list)) = (labels, batch.column(1).as_list_opt::<i32>()) else {
            return internal_err!("{NAME}: an input that is not (labels, samples)");
        };
        let (timestamps, values) = series::sample_slices(list.values().as_struct());
        Ok(Self {
            labels,
            list,
            timestamps,
            values,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.list.len()
    }

    /// The span of `row`'s samples in [`Side::timestamps`] and
    /// [`Side::values`], or `None` for a row without any: a row a
    /// filtering comparison emptied is no series.
    pub(super) fn samples(&self, row: usize) -> Option<(usize, usize)> {
        let offsets = self.list.value_offsets();
        let (lo, hi) = (offsets[row] as usize, offsets[row + 1] as usize);
        (lo < hi && !self.list.is_null(row)).then_some((lo, hi))
    }

    /// `columns` of `row` appended to `key`, each value behind its
    /// length so that `("ab", "")` and `("a", "b")` are two keys.
    pub(super) fn key(&self, key: &mut Vec<u8>, columns: &[usize], row: usize) {
        for &column in columns {
            let value = self.labels[column].value(row).as_bytes();
            key.extend_from_slice(&(value.len() as u32).to_le_bytes());
            key.extend_from_slice(value);
        }
    }
}

/// The canonical batch of `labels.len()` rows, row `i`'s samples ending
/// at `ends[i]`.
///
/// The block is the whole grid: two operands' block edges need not
/// agree, since a selector's offset moves them, so an operator between
/// them answers in one block over everything.
pub(super) fn batch(
    schema: &SchemaRef,
    labels: Vec<ArrayRef>,
    rows: usize,
    ends: Vec<i32>,
    timestamps: ArrayRef,
    values: ArrayRef,
) -> Result<RecordBatch> {
    let DataType::Struct(fields) = schema.field(0).data_type() else {
        return internal_err!("{NAME}: an output schema without a labels struct");
    };
    // With a length: `on()` over unlabelled series has no label column
    // to take one from.
    let labels = StructArray::try_new_with_length(Fields::clone(fields), labels, None, rows)?;
    let offsets: Vec<i32> = std::iter::once(0).chain(ends).collect();
    let samples = ListArray::new(
        series::sample_item(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(StructArray::new(
            series::sample_fields(),
            vec![timestamps, values],
            None,
        )),
        None,
    );
    Ok(RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(labels),
            Arc::new(samples),
            edge(i64::MIN, rows),
            edge(i64::MAX, rows),
        ],
    )?)
}

/// An operand's batch as the answer it already is, its samples and
/// labels untouched.
pub(super) fn whole(schema: &SchemaRef, batch: &RecordBatch) -> Result<RecordBatch> {
    let rows = batch.num_rows();
    Ok(RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::clone(batch.column(0)),
            Arc::clone(batch.column(1)),
            edge(i64::MIN, rows),
            edge(i64::MAX, rows),
        ],
    )?)
}

fn edge(ms: i64, rows: usize) -> ArrayRef {
    Arc::new(TimestampMillisecondArray::from_value(ms, rows))
}
