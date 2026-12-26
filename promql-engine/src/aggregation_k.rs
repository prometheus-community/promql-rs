//! Prometheus `rangeEvalAgg` / `aggregationK` (ccdfcea8). Selection is
//! associative: a sample outside its partition's first k cannot win the
//! union. Partial and final groups therefore use the same series shape and
//! comparator, including a deterministic tie break across partitions.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, DictionaryArray, ListArray, StringViewArray,
    StringViewBuilder, StructArray, UInt32Array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, UInt32Type};
use datafusion::common::internal_err;
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    col, lit, Accumulator, AggregateUDF, AggregateUDFImpl, ColumnarValue, EmitTo, Expr,
    GroupsAccumulator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

use crate::aggregate::Grid;
use crate::error::EngineError;
use crate::series::{self, LABELS, SAMPLES};
use crate::{binary, RangeQuery};

const PARAM: &str = "__promql_k";

/// `rangeEvalAgg` checks the whole scalar before selecting, even if the
/// vector is empty. A uniformly negative grid returns before underflow.
pub fn validate(values: &[f64]) -> std::result::Result<(), EngineError> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(EngineError::Query("Parameter value is NaN".into()));
        }
        min = min.min(v);
        max = max.max(v);
    }
    if max < 1.0 {
        return Ok(());
    }
    let (value, why) = if min <= i64::MIN as f64 {
        (min, "underflows")
    } else if max >= i64::MAX as f64 {
        (max, "overflows")
    } else {
        return Ok(());
    };
    let number = if value.is_infinite() {
        if value.is_sign_positive() {
            "+Inf".into()
        } else {
            "-Inf".into()
        }
    } else {
        // Go's %v writes e+NN; Rust's {:e} omits the plus. Only
        // magnitudes >= 2^63 reach here, so the exponent is positive.
        format!("{value:e}").replace('e', "e+")
    };
    Err(EngineError::Query(format!(
        "Scalar value {number} {why} int64"
    )))
}

// The one-row scalar side of a cross join must stay one grid, not one
// copy per input series. Arrow take repeats only dictionary keys. Carry
// the same dictionary through partial aggregation for the final merge.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Parameter(Signature);

pub fn parameter() -> Expr {
    ScalarUDF::from(Parameter(Signature::any(1, Volatility::Immutable)))
        .call(vec![col(SAMPLES)])
        .alias(PARAM)
}

impl ScalarUDFImpl for Parameter {
    fn name(&self) -> &str {
        "promql_k"
    }

    fn signature(&self) -> &Signature {
        &self.0
    }

    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Dictionary(
            Box::new(DataType::UInt32),
            Box::new(types[0].clone()),
        ))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let array = args.args[0].clone().into_array(args.number_rows)?;
        let list = array.as_list::<i32>();
        for i in 0..list.len() {
            validate(series::sample_slices(list.value(i).as_struct()).1)
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
        }
        let keys = UInt32Array::from_iter_values(0..array.len() as u32);
        Ok(ColumnarValue::Array(Arc::new(DictionaryArray::new(
            keys, array,
        ))))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Selection {
    signature: Signature,
    top: bool,
    constant: Option<usize>,
    start: i64,
    end: i64,
    step: i64,
}

pub fn call(top: bool, constant: Option<usize>, query: &RangeQuery) -> Expr {
    AggregateUDF::from(Selection {
        signature: Signature::any(3, Volatility::Immutable),
        top,
        constant,
        start: query.start_ms,
        end: query.end_ms,
        step: query.step_ms,
    })
    .call(vec![
        col(LABELS),
        col(SAMPLES),
        constant.map_or_else(|| col(PARAM), |k| lit(k as u64)),
    ])
}

impl AggregateUDFImpl for Selection {
    fn name(&self) -> &str {
        if self.top {
            "promql_topk"
        } else {
            "promql_bottomk"
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        let DataType::Struct(fields) = &types[0] else {
            return internal_err!("expected series labels");
        };
        Ok(binary::output_type(
            &fields.iter().map(|f| f.name().clone()).collect::<Vec<_>>(),
        ))
    }

    fn is_nullable(&self) -> bool {
        false
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        internal_err!("selection always groups by block")
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let mut fields = vec![Arc::new(Field::new(
            format_state_name(args.name, "winners"),
            args.return_type().clone(),
            false,
        ))];
        if self.constant.is_none() {
            fields.push(Arc::new(Field::new(
                format_state_name(args.name, "k"),
                args.input_fields[2].data_type().clone(),
                false,
            )));
        }
        Ok(fields)
    }

    fn groups_accumulator_supported(&self, _: AccumulatorArgs) -> bool {
        true
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let DataType::List(item) = args.return_type() else {
            return internal_err!("expected list of winners");
        };
        Ok(Box::new(Grouped {
            grid: Grid::new(
                if self.top { "topk" } else { "bottomk" },
                self.start,
                self.end,
                self.step,
            )?,
            top: self.top,
            constant: self.constant,
            parameter: None,
            item: item.clone(),
            groups: vec![],
            heap_bytes: 0,
        }))
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    value: f64,
    slot: usize,
}

#[derive(Default)]
struct Slot {
    labels: Vec<String>,
    wins: usize,
}

/// Slot indices keep heaps compact. A series owns one label set no matter
/// how many steps it wins. Recycle its strings on eviction of its last win.
#[derive(Default)]
struct Group {
    // Most rows cover the same block. Index its first run directly;
    // never fill the gap to a distant second run with empty heaps.
    first: usize,
    run: Vec<Vec<Candidate>>,
    other: HashMap<usize, Vec<Candidate>>,
    slots: Vec<Slot>,
    free: Vec<usize>,
    bytes: usize,
}

// Less means worse (the heap root). Go compares the two zeros equal;
// total_cmp would also put some NaNs ahead of real numbers.
fn rank(top: bool, a: f64, b: f64) -> Ordering {
    match a.partial_cmp(&b) {
        Some(o) if top => o,
        Some(o) => o.reverse(),
        None => b.is_nan().cmp(&a.is_nan()),
    }
}

// labels.Compare skips missing fields. The schema is in name order, so
// field indices suffice and a borrowed input row needs no owned key.
fn key<S: AsRef<str>>(labels: &[S]) -> impl Iterator<Item = (usize, &str)> {
    labels
        .iter()
        .map(AsRef::as_ref)
        .enumerate()
        .filter(|(_, s)| !s.is_empty())
}

fn compare(top: bool, slots: &[Slot], a: Candidate, b: Candidate) -> Ordering {
    rank(top, a.value, b.value)
        .then_with(|| key(&slots[b.slot].labels).cmp(key(&slots[a.slot].labels)))
}

impl Group {
    fn size(&self) -> usize {
        self.bytes
            + self.run.capacity() * size_of::<Vec<Candidate>>()
            + self.other.capacity() * (size_of::<(usize, Vec<Candidate>)>() + 1)
            + self.slots.capacity() * size_of::<Slot>()
            + self.free.capacity() * size_of::<usize>()
    }

    fn offer(
        &mut self,
        top: bool,
        step: usize,
        k: usize,
        value: f64,
        labels: &[&str],
        id: &mut Option<usize>,
    ) {
        if k == 0 {
            return;
        }
        if self.run.is_empty() {
            self.first = step;
        }
        let index = step.wrapping_sub(self.first);
        let heap = if index < self.run.len() {
            &mut self.run[index]
        } else if index == self.run.len() && self.other.is_empty() {
            self.run.push(Vec::new());
            &mut self.run[index]
        } else {
            self.other.entry(step).or_default()
        };
        if heap.len() == k {
            let worst = heap[0];
            let order = rank(top, value, worst.value)
                .then_with(|| key(&self.slots[worst.slot].labels).cmp(key(labels)));
            if !order.is_gt() {
                return;
            }
            let victim = &mut self.slots[worst.slot];
            victim.wins -= 1;
            if victim.wins == 0 {
                self.free.push(worst.slot);
            }
        }
        let slot = *id.get_or_insert_with(|| {
            let i = self.free.pop().unwrap_or_else(|| {
                self.slots.push(Slot::default());
                self.slots.len() - 1
            });
            let dst = &mut self.slots[i].labels;
            if dst.is_empty() {
                dst.resize_with(labels.len(), String::new);
                self.bytes += dst.capacity() * size_of::<String>();
            }
            for (s, v) in dst.iter_mut().zip(labels) {
                let old = s.capacity();
                s.clear();
                s.push_str(v);
                self.bytes += s.capacity() - old;
            }
            i
        });
        self.slots[slot].wins += 1;
        let candidate = Candidate { value, slot };
        // BinaryHeap cannot borrow the group's slot table for ties. Sift
        // only the new entry, up on insertion and down on replacement.
        if heap.len() < k {
            let before = heap.capacity();
            let mut pos = heap.len();
            if k == 1 {
                heap.reserve_exact(1);
            }
            heap.push(candidate);
            self.bytes += (heap.capacity() - before) * size_of::<Candidate>();
            while pos > 0 {
                let parent = (pos - 1) / 2;
                if !compare(top, &self.slots, candidate, heap[parent]).is_lt() {
                    break;
                }
                heap[pos] = heap[parent];
                pos = parent;
            }
            heap[pos] = candidate;
        } else {
            let mut pos = 0;
            while 2 * pos + 1 < heap.len() {
                let mut child = 2 * pos + 1;
                if child + 1 < heap.len()
                    && compare(top, &self.slots, heap[child + 1], heap[child]).is_lt()
                {
                    child += 1
                }
                if !compare(top, &self.slots, heap[child], candidate).is_lt() {
                    break;
                }
                heap[pos] = heap[child];
                pos = child;
            }
            heap[pos] = candidate;
        }
    }
}

struct Grouped {
    grid: Grid,
    top: bool,
    constant: Option<usize>,
    parameter: Option<ListArray>,
    item: FieldRef,
    groups: Vec<Group>,
    heap_bytes: usize,
}

impl Grouped {
    fn add(
        &mut self,
        labels: &StructArray,
        samples: &ListArray,
        parameter: Option<&ArrayRef>,
        rows: impl Iterator<Item = (usize, usize)>,
        total: usize,
    ) -> Result<()> {
        self.groups.resize_with(total, Group::default);
        if let Some(p) = parameter.filter(|p| self.parameter.is_none() && !p.is_empty()) {
            let dict = p.as_dictionary::<UInt32Type>();
            self.parameter = Some(
                dict.values()
                    .as_list::<i32>()
                    .slice(dict.keys().value(0) as usize, 1),
            );
        }
        let param = self.parameter.as_ref().map(|p| p.value(0));
        let limits = param
            .as_ref()
            .map(|p| series::sample_slices(p.as_struct()).1);
        let columns: Vec<&StringViewArray> = labels
            .columns()
            .iter()
            .map(|a| a.as_string_view())
            .collect();
        let mut names = Vec::with_capacity(columns.len());
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        for (row, group) in rows {
            let g = &mut self.groups[group];
            let before = g.size();
            let mut slot = None;
            names.clear();
            names.extend(columns.iter().map(|c| c.value(row)));
            let lo = samples.value_offsets()[row] as usize;
            let hi = samples.value_offsets()[row + 1] as usize;
            self.grid.runs(&ts[lo..hi], |index, from, len| {
                for j in 0..len {
                    let step = index + j;
                    let k = self
                        .constant
                        .unwrap_or_else(|| limits.unwrap()[step] as usize);
                    g.offer(self.top, step, k, vs[lo + from + j], &names, &mut slot);
                }
            })?;
            self.heap_bytes = self.heap_bytes - before + g.size();
        }
        Ok(())
    }

    fn emit(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        let DataType::Struct(fields) = self.item.data_type() else {
            unreachable!()
        };
        let DataType::Struct(schema) = fields[0].data_type() else {
            unreachable!()
        };
        let mut builders: Vec<_> = schema.iter().map(|_| StringViewBuilder::new()).collect();
        let mut samples = series::SamplesBuilder::default();
        let mut offsets = vec![0i32];
        let mut sample_count = 0i32;
        for group in emit.take_needed(&mut self.groups) {
            self.heap_bytes -= group.size();
            let mut rows: Vec<_> = group
                .slots
                .iter()
                .map(|slot| Vec::with_capacity(slot.wins))
                .collect();
            let run = (group.first..).zip(group.run);
            let sparse = !group.other.is_empty();
            for (i, heap) in run.chain(group.other) {
                for c in heap {
                    rows[c.slot].push((self.grid.timestamp(i), c.value));
                }
            }
            for (slot, mut row) in group.slots.into_iter().zip(rows) {
                if row.is_empty() {
                    continue;
                }
                sample_count = i32::try_from(row.len())
                    .ok()
                    .and_then(|n| sample_count.checked_add(n))
                    .ok_or_else(|| DataFusionError::Execution("too many winning samples".into()))?;
                if sparse {
                    row.sort_unstable_by_key(|(ts, _)| *ts);
                }
                for (b, s) in builders.iter_mut().zip(slot.labels) {
                    b.append_value(s);
                }
                for (ts, v) in row {
                    samples.push(ts, v);
                }
                samples.finish_row();
            }
            offsets.push(
                i32::try_from(samples.rows())
                    .map_err(|_| DataFusionError::Execution("too many winning series".into()))?,
            );
        }
        let labels = StructArray::try_new_with_length(
            schema.clone(),
            builders
                .iter_mut()
                .map(|b| Arc::new(b.finish()) as ArrayRef)
                .collect(),
            None,
            samples.rows(),
        )?;
        let rows = StructArray::new(
            fields.clone(),
            vec![Arc::new(labels), Arc::new(samples.take_all())],
            None,
        );
        Ok(Arc::new(ListArray::new(
            self.item.clone(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(rows),
            None,
        )))
    }
}

impl GroupsAccumulator for Grouped {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        indices: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
    ) -> Result<()> {
        let rows = indices
            .iter()
            .copied()
            .enumerate()
            .filter(|(i, _)| filter.is_none_or(|f| f.is_valid(*i) && f.value(*i)));
        self.add(
            values[0].as_struct(),
            values[1].as_list::<i32>(),
            self.constant.is_none().then_some(&values[2]),
            rows,
            total,
        )
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        self.emit(emit)
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        let winners = self.emit(emit)?;
        let mut state = vec![winners];
        if self.constant.is_none() {
            let keys = UInt32Array::from(vec![0; state[0].len()]);
            let values = self
                .parameter
                .clone()
                .unwrap_or_else(|| ListArray::new_null(series::sample_item(), 0));
            state.push(Arc::new(DictionaryArray::new(keys, Arc::new(values))));
        }
        Ok(state)
    }

    fn merge_batch(&mut self, values: &[ArrayRef], indices: &[usize], total: usize) -> Result<()> {
        let list = values[0].as_list::<i32>();
        let pairs = list.values().as_struct();
        let rows = indices
            .iter()
            .zip(list.value_offsets().windows(2))
            .flat_map(|(&group, w)| (w[0] as usize..w[1] as usize).map(move |i| (i, group)));
        self.add(
            pairs.column(0).as_struct(),
            pairs.column(1).as_list::<i32>(),
            values.get(1),
            rows,
            total,
        )
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        // DataFusion 56 can bypass unordered partials, including the
        // dynamic parameter join. Each row becomes a singleton state;
        // the final merge still has to apply k, even where it is zero.
        if filter.is_some() {
            return internal_err!("selection has no FILTER");
        }
        let DataType::Struct(fields) = self.item.data_type() else {
            unreachable!()
        };
        let pairs = StructArray::try_new(fields.clone(), values[..2].to_vec(), None)?;
        let offsets = OffsetBuffer::from_lengths(std::iter::repeat_n(1, pairs.len()));
        let mut state = vec![Arc::new(ListArray::new(
            self.item.clone(),
            offsets,
            Arc::new(pairs),
            None,
        )) as ArrayRef];
        if self.constant.is_none() {
            state.push(values[2].clone());
        }
        Ok(state)
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.groups.capacity() * size_of::<Group>()
            + self.heap_bytes
            + self
                .parameter
                .as_ref()
                .map_or(0, Array::get_array_memory_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_follows_competitive_series_not_k_or_the_distance_between_samples() {
        let mut group = Group::default();
        for i in 0..10_000 {
            let mut id = None;
            let name = i.to_string();
            for step in [0, 999_999] {
                group.offer(true, step, 1, i as f64, &[&name], &mut id);
            }
        }
        assert_eq!(group.slots.len(), 2);
        assert_eq!(group.slots.iter().map(|s| s.wins).sum::<usize>(), 2);
        group.offer(true, 1, usize::MAX, 1., &["x"], &mut None);
        assert!(group.size() < 2048);
    }

    #[test]
    fn bypassed_rows_merge_like_partial_winners_and_can_emit_a_prefix() {
        let grid = Grid::new("topk", 0, 2, 1).unwrap();
        let DataType::List(item) = binary::output_type(&[]) else {
            unreachable!()
        };
        let mut grouped = Grouped {
            grid,
            top: true,
            constant: Some(1),
            parameter: None,
            item,
            groups: vec![],
            heap_bytes: 0,
        };
        let mut samples = series::SamplesBuilder::default();
        for value in [2., 4., 3.] {
            samples.push(0, value);
            samples.push(2, value);
            samples.finish_row();
        }
        let values: Vec<ArrayRef> = vec![
            Arc::new(StructArray::new_empty_fields(3, None)),
            Arc::new(samples.take_all()),
        ];
        let state = grouped.convert_to_state(&values, None).unwrap();
        grouped.merge_batch(&state, &[0, 0, 1], 2).unwrap();
        for expected in [4., 3.] {
            let out = grouped.evaluate(EmitTo::First(1)).unwrap();
            let pairs = out.as_list::<i32>().values().as_struct();
            let entries = pairs.column(1).as_list::<i32>().values().as_struct();
            let (ts, vs) = series::sample_slices(entries);
            assert_eq!(ts, [0, 2]);
            assert_eq!(vs, [expected; 2]);
        }
        assert_eq!(grouped.heap_bytes, 0);
    }
}
