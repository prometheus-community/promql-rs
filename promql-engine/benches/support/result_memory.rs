//! Result accounting independent of the allocator probe. Run the owner walk
//! **after** reading allocator peaks: building Arrow ArrayData/owner maps is
//! measurement overhead, not query state.

use std::collections::HashMap;

use datafusion::arrow::array::{ArrayData, AsArray, RecordBatch};
use datafusion::arrow::buffer::Buffer;
use promql_engine::series::{FLOATS, LABELS};

/// Logical payload: visible floats, native histograms and UTF-8 label
/// values. Excludes list offsets, views, block columns, capacities and headers.
/// A repeated label value counts once per logical occurrence, not per owner.
pub fn logical_bytes(batch: &RecordBatch) -> usize {
    let samples = batch.column_by_name(FLOATS).unwrap().as_list::<i32>();
    let points = samples.offsets()[batch.num_rows()] - samples.offsets()[0];
    let labels = batch.column_by_name(LABELS).unwrap().as_struct();
    let label_bytes: usize = labels
        .columns()
        .iter()
        .map(|column| {
            column
                .as_string_view()
                .iter()
                .flatten()
                .map(str::len)
                .sum::<usize>()
        })
        .sum();
    let histogram_bytes = batch
        .column_by_name(promql_engine::histogram::HISTOGRAMS)
        .map_or(0, |column| {
            let list = column.as_list::<i32>();
            let from = list.value_offsets()[0] as usize;
            let to = list.value_offsets()[batch.num_rows()] as usize;
            // Timestamp, hint, schema and four floats. Each nested item is
            // either a pair of 32-bit span fields or a 64-bit count/bound.
            let entries = list.values().as_struct();
            let nested = entries.columns()[7..]
                .iter()
                .map(|child| {
                    let offsets = child.as_list::<i32>().value_offsets();
                    (offsets[to] - offsets[from]) as usize
                })
                .sum::<usize>();
            (to - from) * 45 + nested * 8
        });
    points as usize * 16 + histogram_bytes + label_bytes
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Retained {
    /// Known Arrow backing allocation capacities, including hidden portions
    /// of slices, counted once across every column and batch. Not exclusive
    /// ownership: buffers also held by a source still keep the result alive.
    pub bytes: usize,
    /// Custom/external owners expose capacity zero. Do not invent their size
    /// from a visible slice; report that this part of retention is unknown.
    pub external_owners: usize,
}

/// Does not count schemas, array/RecordBatch headers, Arc control blocks or
/// Vec capacities. Those belong to the allocator's held/peak readings.
/// Owner base addresses (not slice pointers) remain valid throughout this
/// walk because the caller holds every batch. Never reuse this set across
/// drained streaming batches: allocators can recycle their addresses.
pub fn retained(batches: &[RecordBatch]) -> Retained {
    fn buffer(owners: &mut HashMap<usize, usize>, buffer: &Buffer) {
        if buffer.capacity() != 0 || !buffer.is_empty() {
            owners
                .entry(buffer.data_ptr().as_ptr() as usize)
                .and_modify(|size| *size = (*size).max(buffer.capacity()))
                .or_insert(buffer.capacity());
        }
    }
    fn visit(owners: &mut HashMap<usize, usize>, data: &ArrayData) {
        for b in data.buffers() {
            buffer(owners, b);
        }
        if let Some(nulls) = data.nulls() {
            buffer(owners, nulls.buffer());
        }
        for child in data.child_data() {
            visit(owners, child);
        }
    }
    let mut owners = HashMap::new();
    for batch in batches {
        for column in batch.columns() {
            visit(&mut owners, &column.to_data());
        }
    }
    Retained {
        bytes: owners.values().sum(),
        external_owners: owners.values().filter(|&&size| size == 0).count(),
    }
}
