//! Per-series state and Arrow buffer ownership for contiguous evaluation.
//!
//! Each fold uses the shared buffered iterator for Prometheus's `evalSeries`
//! / `matrixIterSlice` (83962c35). The current series copies schema-ordered label
//! values separately from the sample window. Only selected histogram rows
//! can keep a consumed source batch's histogram buffers alive.
//! Owned label capacities are measured at capture. Output builders copy those
//! values again while the current series still lives. Finalized samples coexist
//! with input window capacity until the executor's release checkpoint.
//! A fold handed no vectors keeps empty/singleton results inline. The batch
//! owner alone creates Arrow row boundaries, including rows with no evaluated
//! samples.

use datafusion::arrow::array::{AsArray, StructArray};
#[cfg(test)]
use datafusion::arrow::{
    array::{ArrayRef, StringViewBuilder},
    datatypes::Fields,
};
use datafusion::common::{DataFusionError, Result};

#[cfg(test)]
use std::sync::Arc;

use crate::buffer::{BufferedSeriesIterator, Emit, EvalContext, PushCursor, Values, WorkBudget};
use crate::histogram::{Histogram, Selection};
use crate::series::SamplesBuilder;

#[cfg(test)]
mod tests;

/// One series' window and evaluated samples; labels belong to its caller.
pub(crate) struct SeriesFold {
    // Close retains capacities until the owner has charged output growth.
    iterator: Option<BufferedSeriesIterator>,
    pub(crate) out: SingleSeriesSamples,
    /// Each step is in `out` or here. Selection retains source indices;
    /// arithmetic owns its results until the batch builder takes them.
    pub(crate) histograms: Vec<(i64, Histogram)>,
    histogram_bytes: usize,
}

/// The sample vectors of a finished series, emptied, for the next series to
/// fill rather than grow its own from nothing. They keep the longest capacity
/// of the current batch, and are dropped when the batch fills, at a block
/// edge, and at the end of the input.
#[derive(Default)]
pub(crate) struct SpareSamples {
    timestamps: Vec<i64>,
    values: Vec<f64>,
}

/// Arrow row boundaries belong to the batch owner, not a numerical fold.
pub(crate) enum SingleSeriesSamples {
    Inline(Option<(i64, f64)>),
    Heap {
        timestamps: Vec<i64>,
        values: Vec<f64>,
    },
}
impl SingleSeriesSamples {
    /// A series starts on the heap in the vectors `spare` holds. Left none,
    /// it starts inline, as a stream's first series does.
    fn with_spare(spare: SpareSamples) -> Self {
        let SpareSamples { timestamps, values } = spare;
        if timestamps.capacity() == 0 {
            Self::Inline(None)
        } else {
            Self::Heap { timestamps, values }
        }
    }

    fn into_spare(self) -> SpareSamples {
        match self {
            Self::Inline(_) => SpareSamples::default(),
            Self::Heap {
                mut timestamps,
                mut values,
            } => {
                timestamps.clear();
                values.clear();
                SpareSamples { timestamps, values }
            }
        }
    }

    /// Ahead of a batch's charge the series, sealed or still being filled,
    /// keeps at most twice the samples it holds, as
    /// [`SamplesBuilder::take_first`] does, and none or one goes back
    /// inline. It regrows from there at most once: `poll_inner` sends a
    /// batch only once it has a row, and a batch gets its rows from series
    /// that close, so no second batch goes out while this series is filled.
    pub(crate) fn trim(&mut self) {
        let Self::Heap { timestamps, values } = self else {
            return;
        };
        match timestamps.len() {
            0 => *self = Self::Inline(None),
            1 => *self = Self::Inline(Some((timestamps[0], values[0]))),
            len => {
                if timestamps.capacity() > len.saturating_mul(2) {
                    timestamps.shrink_to_fit();
                }
                if values.capacity() > len.saturating_mul(2) {
                    values.shrink_to_fit();
                }
            }
        }
    }

    fn push(&mut self, timestamp: i64, value: f64) {
        match self {
            Self::Inline(None) => *self = Self::Inline(Some((timestamp, value))),
            Self::Inline(Some((first_t, first_v))) => {
                *self = Self::Heap {
                    timestamps: vec![*first_t, timestamp],
                    values: vec![*first_v, value],
                };
            }
            Self::Heap { timestamps, values } => {
                timestamps.push(timestamp);
                values.push(value);
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Inline(point) => usize::from(point.is_some()),
            Self::Heap { timestamps, .. } => timestamps.len(),
        }
    }

    fn heap_size(&self) -> usize {
        match self {
            Self::Inline(_) => 0,
            Self::Heap { timestamps, values } => {
                timestamps.capacity() * std::mem::size_of::<i64>()
                    + values.capacity() * std::mem::size_of::<f64>()
            }
        }
    }

    pub(crate) fn append_to(&self, output: &mut SamplesBuilder) {
        match self {
            Self::Inline(None) => {}
            Self::Inline(Some((timestamp, value))) => output.push(*timestamp, *value),
            Self::Heap { timestamps, values } => output.append_samples(timestamps, values),
        }
    }
}

#[cfg(test)]
pub(crate) fn copy_label_values(labels: &StructArray, row: usize) -> Vec<String> {
    let mut values = Vec::new();
    copy_label_values_into(labels, row, &mut values);
    values
}

/// `row`'s label values written over `values`, the strings a finished
/// series left behind. Each string keeps its allocation, so a series whose
/// values are no longer than the ones before it allocates nothing here.
/// What was left empty is allocated to fit, so a stream's first series
/// holds what an owned copy of its values would.
pub(crate) fn copy_label_values_into(labels: &StructArray, row: usize, values: &mut Vec<String>) {
    let columns = labels.columns();
    if values.capacity() == 0 {
        values.reserve_exact(columns.len());
    }
    values.resize_with(columns.len(), String::new);
    for (value, column) in values.iter_mut().zip(columns) {
        let label = column.as_string_view().value(row);
        value.clear();
        if value.capacity() == 0 {
            value.reserve_exact(label.len());
        }
        value.push_str(label);
    }
}

/// Ahead of a batch's charge: a string keeps at most twice its value, so
/// one long value does not stay with every series after it.
pub(crate) fn trim_label_values(values: &mut [String]) {
    for value in values {
        if value.capacity() > value.len().saturating_mul(2) {
            value.shrink_to_fit();
        }
    }
}

pub(crate) fn label_values_heap_size(values: &Vec<String>) -> Result<usize> {
    checked_label_capacity(values.capacity(), values.iter().map(String::capacity))
}

// Separate capacity arithmetic so overflow can be tested without huge allocations.
fn checked_label_capacity(
    vector_capacity: usize,
    string_capacities: impl IntoIterator<Item = usize>,
) -> Result<usize> {
    let overflow =
        || DataFusionError::ResourcesExhausted("series evaluation label charge overflow".into());
    let slots = vector_capacity
        .checked_mul(std::mem::size_of::<String>())
        .ok_or_else(overflow)?;
    string_capacities
        .into_iter()
        .try_fold(slots, |bytes, capacity| {
            bytes.checked_add(capacity).ok_or_else(overflow)
        })
}

#[cfg(test)]
pub(crate) fn emit_label_rows<'a>(
    fields: Fields,
    rows: impl ExactSizeIterator<Item = &'a Vec<String>>,
) -> Result<ArrayRef> {
    let len = rows.len();
    // An empty schema still needs
    // its real row count; there is no child array from which Arrow can infer it.
    debug_assert_ne!(len, 0);
    if fields.is_empty() {
        return Ok(Arc::new(StructArray::new_empty_fields(len, None)));
    }
    let mut builders: Vec<_> = fields
        .iter()
        .map(|_| StringViewBuilder::with_capacity(len))
        .collect();
    for values in rows {
        for (builder, value) in builders.iter_mut().zip(values) {
            builder.append_value(value);
        }
    }
    let columns = builders
        .iter_mut()
        .map(|builder| Arc::new(builder.finish()) as ArrayRef)
        .collect();
    // Fields, including nested metadata, belong to the shared schema; only
    // values are copied per series and then into builder-owned output strings.
    Ok(Arc::new(StructArray::try_new(fields, columns, None)?))
}

/// Selectors advance monotonically through the source: charge each
/// consecutive run of samples from the same Arrow batch only once.
fn keep(histograms: &mut Vec<(i64, Histogram)>, bytes: &mut usize, t: i64, h: Histogram) {
    if histograms
        .last()
        .is_none_or(|(_, last)| last.owner() != h.owner())
    {
        *bytes += h.retained_bytes();
    }
    histograms.push((t, h));
}

impl SeriesFold {
    #[cfg(test)]
    pub(crate) fn new(context: &EvalContext) -> Self {
        Self::with_spare(context, SpareSamples::default())
    }

    /// A fold whose output goes into `spare`, the vectors [`Self::into_spare`]
    /// took from the series before it, rather than into vectors of its own.
    pub(crate) fn with_spare(context: &EvalContext, spare: SpareSamples) -> Self {
        Self {
            iterator: Some(BufferedSeriesIterator::new(context)),
            out: SingleSeriesSamples::with_spare(spare),
            histograms: Vec::new(),
            histogram_bytes: 0,
        }
    }

    pub(crate) fn into_spare(self) -> SpareSamples {
        self.out.into_spare()
    }

    pub(crate) fn heap_size(&self) -> usize {
        self.iterator.as_ref().map_or(0, |it| {
            it.size() - std::mem::size_of::<BufferedSeriesIterator>()
        }) + self.out.heap_size()
            + self.histograms.capacity() * std::mem::size_of::<(i64, Histogram)>()
            + self.histogram_bytes
    }

    /// Evaluated samples of both types.
    pub(crate) fn len(&self) -> usize {
        self.out.len() + self.histograms.len()
    }

    pub(crate) fn append_histograms_to(&self, output: &mut Selection) {
        for (t, h) in &self.histograms {
            output.push(*t, h);
        }
    }

    #[cfg(test)]
    pub(crate) fn push(&mut self, context: &EvalContext, ts: &[i64], vs: &[f64]) {
        if !ts.is_empty() {
            let output = &mut self.out;
            self.iterator
                .as_mut()
                .expect("open fold")
                .push(context, ts, vs, |t, v| output.push(t, v));
        }
    }

    // Closing is numerically idempotent. Input capacity stays owned until
    // the caller's growth checkpoint.
    #[cfg(test)]
    pub(crate) fn finish_output(&mut self, context: &EvalContext) {
        if let Some(iterator) = self.iterator.as_mut() {
            let output = &mut self.out;
            iterator.close(context, |t, v| output.push(t, v));
        }
    }

    /// One chronological run of a raw row, floats or histograms.
    pub(crate) fn push_budgeted(
        &mut self,
        context: &EvalContext,
        ts: &[i64],
        vs: Values<'_>,
        cursor: &mut PushCursor,
        budget: &mut WorkBudget,
    ) -> bool {
        let Self {
            iterator,
            out,
            histograms,
            histogram_bytes,
        } = self;
        iterator.as_mut().expect("open fold").push_values_budgeted(
            context,
            ts,
            vs,
            cursor,
            budget,
            &mut Emit {
                floats: |t, v| out.push(t, v),
                histograms: |t, h| keep(histograms, histogram_bytes, t, h),
            },
        )
    }

    pub(crate) fn finish_output_budgeted(
        &mut self,
        context: &EvalContext,
        budget: &mut WorkBudget,
    ) -> bool {
        let Self {
            iterator,
            out,
            histograms,
            histogram_bytes,
        } = self;
        iterator.as_mut().is_none_or(|iterator| {
            iterator.close_budgeted(
                context,
                budget,
                &mut Emit {
                    floats: |t, v| out.push(t, v),
                    histograms: |t, h| keep(histograms, histogram_bytes, t, h),
                },
            )
        })
    }

    pub(crate) fn release_input(&mut self) {
        self.iterator = None;
    }
}

pub(crate) fn checked_sample_count(counts: impl IntoIterator<Item = usize>) -> Result<usize> {
    counts.into_iter().try_fold(0usize, |total, count| {
        total
            .checked_add(count)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                DataFusionError::Execution(
                    "series evaluation: more than i32::MAX samples in one output column".into(),
                )
            })
    })
}
