//! A selector changes timestamps, not buckets. Keep the source indices
//! until the output batch is flushed, then gather the Arrow children in
//! output order. Only computed values go through the bucket builders.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, ListArray, StructArray, TimestampMillisecondArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::interleave;
use datafusion::common::{HashMap, Result};

use super::{
    histogram_fields, histogram_item, offset, Histogram, HistogramColumns, HistogramsBuilder,
};

#[derive(Default)]
pub(crate) struct Selection {
    sources: Vec<Arc<HistogramColumns>>,
    owners: HashMap<usize, usize>,
    pinned: usize,
    indices: Vec<(usize, usize)>,
    timestamps: Vec<i64>,
    ends: Vec<i32>,
    computed: Option<Box<HistogramsBuilder>>,
}

impl Selection {
    pub(crate) fn push(&mut self, t: i64, sample: &Histogram) {
        let (source, row) = match sample {
            Histogram::Stored(entries, row) => {
                let source = *self.owners.entry(sample.owner()).or_insert_with(|| {
                    self.pinned += sample.retained_bytes();
                    self.sources.push(Arc::clone(entries));
                    self.sources.len()
                });
                (source, *row)
            }
            Histogram::Computed(h) => {
                let builder = self.computed.get_or_insert_with(Default::default);
                let row = builder.len();
                builder.push(t, h.as_ref());
                (0, row)
            }
        };
        self.indices.push((source, row));
        self.timestamps.push(t);
    }

    pub(crate) fn finish_row(&mut self) {
        self.ends.push(offset(self.indices.len()));
        if let Some(builder) = &mut self.computed {
            builder.finish_row();
        }
    }

    pub(crate) fn size(&self) -> usize {
        self.pinned
            + self.owners.allocation_size()
            + self.sources.capacity() * size_of::<Arc<HistogramColumns>>()
            + self.indices.capacity() * size_of::<(usize, usize)>()
            + self.timestamps.capacity() * size_of::<i64>()
            + self.ends.capacity() * size_of::<i32>()
            + self.computed.as_deref().map_or(0, HistogramsBuilder::size)
    }

    pub(crate) fn take_all(&mut self) -> Result<ArrayRef> {
        use datafusion::arrow::array::AsArray;
        let mut batch = std::mem::take(self);
        let offsets = OffsetBuffer::new(
            std::iter::once(0)
                .chain(batch.ends)
                .collect::<Vec<_>>()
                .into(),
        );
        let computed = batch.computed.as_mut().map(|builder| builder.take_all());
        if batch.sources.is_empty() {
            // A computed-only batch can hand its buffers straight to Arrow.
            let values = match computed {
                Some(list) => Arc::clone(list.values()),
                None => datafusion::arrow::array::new_empty_array(histogram_item().data_type()),
            };
            return Ok(Arc::new(ListArray::try_new(
                histogram_item(),
                offsets,
                values,
                None,
            )?));
        }
        let mut sources: Vec<_> = computed
            .iter()
            .map(|list| list.values().as_struct())
            .collect();
        sources.extend(batch.sources.iter().map(|columns| &columns.entries));
        if computed.is_none() {
            for (source, _) in &mut batch.indices {
                *source -= 1;
            }
        }
        let fields = histogram_fields();
        let mut columns: Vec<ArrayRef> =
            vec![Arc::new(TimestampMillisecondArray::from(batch.timestamps))];
        for i in 1..fields.len() {
            let arrays: Vec<&dyn Array> = sources.iter().map(|s| s.column(i).as_ref()).collect();
            columns.push(interleave(&arrays, &batch.indices)?);
        }
        let entries = StructArray::try_new(fields, columns, None)?;
        Ok(Arc::new(ListArray::try_new(
            histogram_item(),
            offsets,
            Arc::new(entries),
            None,
        )?))
    }
}
