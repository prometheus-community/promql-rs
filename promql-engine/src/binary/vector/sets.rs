//! `and`, `or` and `unless`: upstream's `VectorAnd`, `VectorOr` and
//! `VectorUnless` (`promql/engine.go:3869` at ccdfcea8).
//!
//! A set operator reads no value. It asks of a sample only whether the
//! *other* side has its match signature at that step, so all that has
//! to be held of the build side is a bit per signature and step. Every
//! sample that survives keeps its own labels and its own value, which
//! is why none of the matching failures can happen here.
//!
//! `and` and `unless` build the right operand and filter the left
//! through it. `or` answers with all of the left operand and with the
//! right only where the left put nothing, so it builds the *left*: each
//! of its batches is answered at once, untouched, and noted on the way.

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Float64Array, RecordBatch, TimestampMillisecondArray, UInt32Array,
};
use datafusion::arrow::compute::take;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{HashMap, Result};

use super::rows::{self, Side};
use super::{Config, Matcher};
use crate::binary::Op;

pub(super) struct Sets {
    config: Arc<Config>,
    schema: SchemaRef,
    /// Signature to match group.
    groups: HashMap<Vec<u8>, u32>,
    /// Per match group and step, whether the build side has a sample.
    present: Vec<u64>,
    key: Vec<u8>,
    key_bytes: usize,
}

impl Sets {
    pub(super) fn new(config: Arc<Config>, schema: SchemaRef) -> Self {
        Self {
            config,
            schema,
            groups: HashMap::new(),
            present: Vec::new(),
            key: Vec::new(),
            key_bytes: 0,
        }
    }

    /// Whether a sample is kept where the build side is present, or
    /// where it is absent.
    fn keeps_present(&self) -> bool {
        self.config.op == Op::And
    }
}

impl Matcher for Sets {
    fn build(&mut self, batch: RecordBatch) -> Result<Option<RecordBatch>> {
        let side = Side::new(self.config.names.len(), &batch)?;
        let steps = self.config.grid.len();
        for row in 0..side.rows() {
            let Some((lo, hi)) = side.samples(row) else {
                continue;
            };
            self.key.clear();
            side.key(&mut self.key, &self.config.signature, row);
            let groups = self.groups.len() as u32;
            let group = *self
                .groups
                .entry_ref(self.key.as_slice())
                .or_insert_with(|| {
                    self.key_bytes += self.key.len();
                    groups
                });
            let base = group as usize * steps;
            self.present
                .resize((base + steps).div_ceil(64).max(self.present.len()), 0);
            self.config
                .grid
                .runs(&side.timestamps[lo..hi], |index, _, len| {
                    for at in base + index..base + index + len {
                        self.present[at / 64] |= 1 << (at % 64);
                    }
                })?;
        }
        match self.config.op {
            Op::Or => Ok(Some(rows::whole(&self.schema, &batch)?)),
            _ => Ok(None),
        }
    }

    fn probe(&mut self, batch: &RecordBatch) -> Result<Option<RecordBatch>> {
        if self.keeps_present() && self.groups.is_empty() {
            return Ok(None);
        }
        let side = Side::new(self.config.names.len(), batch)?;
        let steps = self.config.grid.len();
        let keeps_present = self.keeps_present();
        let (mut kept_rows, mut ends) = (Vec::<u32>::new(), Vec::<i32>::new());
        let (mut timestamps, mut values) = (Vec::<i64>::new(), Vec::<f64>::new());
        for row in 0..side.rows() {
            let Some((lo, hi)) = side.samples(row) else {
                continue;
            };
            self.key.clear();
            side.key(&mut self.key, &self.config.signature, row);
            let before = timestamps.len();
            match self.groups.get(self.key.as_slice()) {
                // A signature the build side never had is absent at
                // every step.
                None if keeps_present => continue,
                None => {
                    timestamps.extend_from_slice(&side.timestamps[lo..hi]);
                    values.extend_from_slice(&side.values[lo..hi]);
                }
                Some(&group) => {
                    let base = group as usize * steps;
                    let present = &self.present;
                    self.config
                        .grid
                        .runs(&side.timestamps[lo..hi], |index, from, len| {
                            for k in 0..len {
                                let at = base + index + k;
                                if (present[at / 64] >> (at % 64) & 1 == 1) == keeps_present {
                                    timestamps.push(side.timestamps[lo + from + k]);
                                    values.push(side.values[lo + from + k]);
                                }
                            }
                        })?;
                }
            }
            if timestamps.len() > before {
                kept_rows.push(row as u32);
                ends.push(timestamps.len() as i32);
            }
        }
        if kept_rows.is_empty() {
            return Ok(None);
        }
        let rows = kept_rows.len();
        let kept_rows = UInt32Array::from(kept_rows);
        let labels = (side.labels.iter())
            .map(|&column| take(column, &kept_rows, None))
            .collect::<std::result::Result<Vec<ArrayRef>, _>>()?;
        Ok(Some(rows::batch(
            &self.schema,
            labels,
            rows,
            ends,
            Arc::new(TimestampMillisecondArray::from(timestamps)),
            Arc::new(Float64Array::from(values)),
        )?))
    }

    fn finish(&mut self) -> Result<Option<RecordBatch>> {
        Ok(None)
    }

    fn size(&self) -> usize {
        self.groups.capacity() * (size_of::<(Vec<u8>, u32)>() + 1)
            + self.key_bytes
            + self.present.capacity() * size_of::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{out, rows_of, side, Out, Row};
    use super::*;
    use crate::binary::Matching;

    /// The build side read, then each probe batch: every output row, in
    /// the order the stream would give them.
    fn run(op: Op, matching: &str, build: &[Row], probe: &[Row]) -> Vec<Out> {
        let matching = Matching::parse(matching).expect("a matching this module spells");
        let config = Arc::new(Config::for_test(op, false, matching));
        let mut sets = Sets::new(Arc::clone(&config), config.schema());
        let mut rows = Vec::new();
        rows.extend(sets.build(side(build)).unwrap().iter().flat_map(rows_of));
        sets.built().unwrap();
        rows.extend(sets.probe(&side(probe)).unwrap().iter().flat_map(rows_of));
        assert!(sets.finish().unwrap().is_none());
        rows
    }

    const LEFT: &[Row] = &[
        (["requests", "/x", "a", ""], &[(0, 1.0), (10_000, 2.0)]),
        (["requests", "/y", "b", ""], &[(0, 3.0)]),
    ];
    const RIGHT: &[Row] = &[
        (["limit", "", "a", "eu"], &[(10_000, 9.0)]),
        (["limit", "", "c", "us"], &[(0, 8.0)]),
    ];

    /// A left sample survives `and` where the right has its signature
    /// at that step, and keeps its own labels and value.
    #[test]
    fn and_keeps_what_the_other_side_has_at_that_step() {
        let rows = run(Op::And, "on(pod)", RIGHT, LEFT);
        assert_eq!(rows, [out(["requests", "/x", "a", ""], &[(10_000, 2.0)])]);
        assert_eq!(run(Op::And, "on(pod)", &[], LEFT), []);
    }

    /// `unless` is the samples `and` drops, a signature the right never
    /// had among them.
    #[test]
    fn unless_keeps_what_the_other_side_lacks_at_that_step() {
        let rows = run(Op::Unless, "on(pod)", RIGHT, LEFT);
        assert_eq!(
            rows,
            [
                out(["requests", "/x", "a", ""], &[(0, 1.0)]),
                out(["requests", "/y", "b", ""], &[(0, 3.0)]),
            ]
        );
        assert_eq!(run(Op::Unless, "on(pod)", &[], LEFT).len(), 2);
    }

    /// `or` is all of the left, then the right where the left put
    /// nothing under that signature at that step.
    #[test]
    fn or_falls_back_to_the_right_where_the_left_is_absent() {
        let rows = run(Op::Or, "on(pod)", LEFT, RIGHT);
        assert_eq!(
            rows,
            [
                out(["requests", "/x", "a", ""], &[(0, 1.0), (10_000, 2.0)]),
                out(["requests", "/y", "b", ""], &[(0, 3.0)]),
                out(["limit", "", "c", "us"], &[(0, 8.0)]),
            ]
        );
    }

    /// Any series of the build side makes its signature present, and a
    /// chunk of one only at its own steps.
    #[test]
    fn presence_is_per_signature_and_step_across_chunks() {
        let build: &[Row] = &[
            (["limit", "", "a", "eu"], &[(0, 9.0)]),
            (["limit", "", "a", "us"], &[(20_000, 9.0)]),
        ];
        let probe: &[Row] = &[(
            ["requests", "", "a", ""],
            &[(0, 1.0), (10_000, 2.0), (20_000, 3.0), (30_000, 4.0)],
        )];
        assert_eq!(
            run(Op::And, "on(pod)", build, probe),
            [out(["requests", "", "a", ""], &[(0, 1.0), (20_000, 3.0)])]
        );
        assert_eq!(
            run(Op::Unless, "on(pod)", build, probe),
            [out(
                ["requests", "", "a", ""],
                &[(10_000, 2.0), (30_000, 4.0)]
            )]
        );
    }
}
