//! The operators that pair two values: upstream's `VectorBinop`
//! (`promql/engine.go:3945` at ccdfcea8).
//!
//! [`Table`] is the side that holds at most one series per match group,
//! as what it put at each step. [`Pairing`] answers a batch of the other
//! side in three steps: [`Pairing::pair`] finds the samples that meet,
//! [`Pairs::compute`] runs the operator over all of them at once, and
//! [`Answer::into_batch`] gives each output row its labels.
//!
//! # What has to be remembered
//!
//! Upstream's two "multiple matches" errors are about probe series that
//! collide at a step, so the probe side cannot be entirely stateless.
//! One to one keeps a bit per signature and step. `group_left` and
//! `group_right` keep a bit per *output* series and step, keyed by the
//! labels that tell probe series of one match group apart.
//!
//! # Which error a failing query reports
//!
//! Upstream walks the steps in order and fails on the first, so the
//! error of the earliest step is the one to report, and at one step a
//! duplicate on the build side comes before either collision on the
//! probe side. Rows arrive here in no such order. [`Pairing`] therefore
//! notes the earliest failure it has seen and raises it once the probe
//! side is exhausted; raising the first one *found* would make the
//! message depend on batch order. For simultaneous build duplicates we
//! choose the least pair of label tuples in schema order, since parallel
//! input streams have no common series order.
//!
//! # `fill`
//!
//! A fill value stands in for a side that has no sample under a
//! signature at a step, so that the other side's sample still pairs.
//! Standing in for the build side is decided as a probe sample arrives.
//! Standing in for the probe side cannot be: a build sample is
//! unmatched only once every probe row has been seen, so those pairs
//! are answered last, from the steps no probe sample reached.

use std::fmt;
use std::hash::BuildHasher;
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, RecordBatch, StringViewArray,
    StringViewBuilder, TimestampMillisecondArray, UInt32Array,
};
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::compute::{concat, take, FilterBuilder};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{internal_err, HashMap, Result};
use datafusion::error::DataFusionError;
use hashbrown::{DefaultHashBuilder, HashTable};

use super::rows::{self, Side};
use super::{Config, Matcher, NAME};
use crate::binary::{print_into, Card, Computed, LabelSource, Operand, LHS};
use crate::error::EngineError;

mod lanes;
use lanes::Lanes;

/// No row: a step of the build side nothing put a sample at, or the
/// side of a pair a fill value stands in for.
const NONE: u32 = u32::MAX;

/// What the matching means for each label column.
struct Columns {
    /// Per label column, where the output takes it from. The "many"
    /// side is the probe side and the "one" side the build side.
    sources: Vec<LabelSource>,
    /// The columns copied from the build side. Build series of one
    /// match group that agree on these are interchangeable to a probe
    /// row.
    included: Vec<usize>,
    /// The columns that tell two output series of one match group
    /// apart: those kept from the probe side, less the signature, which
    /// a match group has one value of.
    distinct: Vec<usize>,
}

impl Columns {
    fn new(config: &Config) -> Self {
        let sources: Vec<LabelSource> = (config.names.iter())
            .map(|name| config.matching.label_source(config.drop_metadata, name))
            .collect();
        let columns = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
            (0..sources.len()).filter(|&column| keep(column)).collect()
        };
        Self {
            included: columns(&|c| sources[c] == LabelSource::One),
            distinct: columns(&|c| {
                sources[c] == LabelSource::Many && !config.signature.contains(&c)
            }),
            sources,
        }
    }
}

/// Retain slices without charging a shared Arrow allocation once per slice.
/// Owner addresses are valid until seal replaces all batches and their index.
#[derive(Default)]
struct Labels {
    batches: Vec<Vec<StringViewArray>>,
    starts: Vec<usize>,
    owners: HashMap<usize, usize>,
    bytes: usize,
}

impl Labels {
    fn charge(&mut self, buffer: &Buffer) {
        let owner = buffer.data_ptr().as_ptr() as usize;
        let bytes = buffer.capacity().max(buffer.ptr_offset() + buffer.len());
        let held = self.owners.entry(owner).or_default();
        if bytes > *held {
            self.bytes += bytes - *held;
            *held = bytes;
        }
    }

    fn push(&mut self, start: usize, columns: Vec<StringViewArray>) {
        for column in &columns {
            self.charge(column.views().inner());
            for buffer in column.data_buffers().iter() {
                self.charge(buffer);
            }
            if let Some(nulls) = column.nulls() {
                self.charge(nulls.buffer());
            }
        }
        self.bytes += columns.capacity() * size_of::<StringViewArray>();
        self.starts.push(start);
        self.batches.push(columns);
    }

    fn row(&self, row: u32) -> impl Iterator<Item = &str> {
        let batch = self.starts.partition_point(|&start| start <= row as usize) - 1;
        let offset = row as usize - self.starts[batch];
        self.batches[batch].iter().map(move |col| col.value(offset))
    }

    fn size(&self) -> usize {
        self.bytes
            + self.owners.allocation_size()
            + self.starts.capacity() * size_of::<usize>()
            + self.batches.capacity() * size_of::<Vec<StringViewArray>>()
    }
}

/// The build side: what the "one" side of every match group put at each
/// step. Upstream's `rightSigs`, for all steps at once.
///
/// A batch is folded in as it arrives, and only its label columns are
/// kept: the samples are in the lanes by then.
struct Table {
    /// The build side's label columns: a batch each while building,
    /// then one, so that a row is an index into them.
    labels: Labels,
    /// Preserve actual rows for duplicate diagnostics until seal.
    canonical: Vec<u32>,
    /// Signature to match group.
    groups: HashMap<Vec<u8>, u32>,
    steps: usize,
    lanes: Lanes,
    /// Per match group, included label values to the first row carrying
    /// them: how adjacent steps can share a single output row.
    shared: HashMap<Vec<u8>, u32>,
    shared_bytes: usize,
    key: Vec<u8>,
    key_bytes: usize,
}

impl Table {
    fn new(config: &Config) -> Self {
        Self {
            labels: Labels::default(),
            canonical: Vec::new(),
            groups: HashMap::new(),
            steps: config.grid.len(),
            lanes: Lanes::default(),
            shared: HashMap::new(),
            shared_bytes: 0,
            key: Vec::new(),
            key_bytes: 0,
        }
    }

    /// One batch of the build side folded into the lanes.
    fn absorb(&mut self, config: &Config, columns: &Columns, batch: &RecordBatch) -> Result<()> {
        let side = Side::new(config.names.len(), batch)?;
        let start = self.canonical.len();
        if side.rows() >= NONE as usize - start {
            return internal_err!("{NAME}: more than {NONE} series on the build side");
        }
        self.canonical.resize(start + side.rows(), NONE);
        self.labels
            .push(start, side.labels.iter().map(|&l| l.clone()).collect());
        let mut key = std::mem::take(&mut self.key);
        for row in 0..side.rows() {
            let Some((lo, hi)) = side.samples(row) else {
                continue;
            };
            key.clear();
            side.key(&mut key, &config.signature, row);
            let group = self.group(&key);
            let actual = (start + row) as u32;
            key.clear();
            key.extend_from_slice(&group.to_le_bytes());
            side.key(&mut key, &columns.included, row);
            self.canonical[start + row] =
                *self.shared.entry_ref(key.as_slice()).or_insert_with(|| {
                    self.shared_bytes += key.len();
                    actual
                });
            config
                .grid
                .runs(&side.timestamps[lo..hi], |index, from, len| {
                    self.lanes.insert(
                        group,
                        actual,
                        index,
                        &side.values[lo + from..lo + from + len],
                        &self.labels,
                        self.steps,
                    );
                })?;
        }
        self.key = key;
        Ok(())
    }

    /// The build side is whole: its label batches become one, and what
    /// only building needed goes.
    fn seal(&mut self, config: &Config) -> Result<()> {
        let whole = (0..config.names.len())
            .map(|column| {
                let parts: Vec<&dyn Array> = (self.labels.batches.iter())
                    .map(|batch| &batch[column] as &dyn Array)
                    .collect();
                match parts.is_empty() {
                    true => Ok(StringViewArray::from_iter_values([""; 0])),
                    false => Ok(concat(&parts)?.as_string_view().clone()),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        self.labels = Labels::default();
        self.labels.push(0, whole);
        self.lanes.seal(&self.labels, &self.canonical);
        self.canonical = Vec::new();
        self.shared = HashMap::new();
        self.shared_bytes = 0;
        Ok(())
    }

    /// Label column `column`, once [`Table::seal`] has made it one.
    fn column(&self, column: usize) -> &StringViewArray {
        &self.labels.batches[0][column]
    }

    /// The match group of `signature`, opened empty if it is new.
    fn group(&mut self, signature: &[u8]) -> u32 {
        if let Some(&group) = self.groups.get(signature) {
            return group;
        }
        let group = self.groups.len() as u32;
        self.key_bytes += signature.len();
        self.groups.insert(signature.to_vec(), group);
        self.lanes.open();
        group
    }

    fn size(&self) -> usize {
        // Recounting all previous batches here makes building quadratic.
        self.labels.size()
            + self.canonical.capacity() * size_of::<u32>()
            + self.key.capacity()
            + self.shared.capacity() * (size_of::<(Vec<u8>, u32)>() + 1)
            + self.shared_bytes
            + self.groups.capacity() * (size_of::<(Vec<u8>, u32)>() + 1)
            + self.key_bytes
            + self.lanes.size()
    }

    /// A duplicate can outlive this partition. Keep just its two rows,
    /// not the Arrow buffers of the entire build. Long overlaps share them.
    fn record_duplicates(&self, config: &Arc<Config>, state: &mut MatchState) {
        let mut pairs = HashMap::new();
        for (&step, &[a, b]) in &self.lanes.duplicates {
            if state.first.as_ref().is_some_and(|first| first.step < step) {
                continue;
            }
            let pair = pairs.entry((a, b)).or_insert_with(|| {
                Arc::new(Duplicate {
                    config: Arc::clone(config),
                    rows: [a, b].map(|row| self.labels.row(row).map(str::to_owned).collect()),
                })
            });
            if state.present[step] {
                state.record(step, MatchError::DuplicateSeries(Arc::clone(pair)));
            } else {
                state.pending.insert(step, Arc::clone(pair));
            }
        }
    }
}

/// `VectorBinop`'s matchedSigs. A wide group can have a key per probe
/// row. Store the keys and step masks in flat buffers so inserting a
/// series doesn't allocate either separately. The hash indexes the key;
/// only the full group and label bytes can establish a duplicate.
#[derive(Default)]
struct Claims {
    hasher: DefaultHashBuilder,
    index: HashTable<(u64, usize)>,
    keys: Vec<u8>,
    offsets: Vec<usize>,
    masks: Vec<u64>,
}

impl Claims {
    /// The first overlapping step, if any. Rows arrive in arbitrary
    /// order but `Grid::runs` visits a row's steps in increasing order.
    fn claim(&mut self, key: &[u8], steps: usize, row: &[u32]) -> Option<usize> {
        self.claim_hashed(self.hasher.hash_one(key), key, steps, row)
    }

    fn claim_hashed(&mut self, hash: u64, key: &[u8], steps: usize, row: &[u32]) -> Option<usize> {
        let next = self.index.len();
        let entry = self.index.entry(
            hash,
            |&(h, i)| h == hash && &self.keys[self.offsets[i]..self.offsets[i + 1]] == key,
            |&(h, _)| h,
        );
        let i = entry.or_insert_with(|| (hash, next)).get().1;
        if i == next {
            if i == 0 {
                self.offsets.push(0);
            }
            self.keys.extend_from_slice(key);
            self.offsets.push(self.keys.len());
        }
        // Every entry is made by a nonempty row. For an instant query
        // membership alone proves that the only step has been claimed.
        if steps == 1 {
            return (i != next).then_some(0);
        }
        let words = steps.div_ceil(64);
        if i == next {
            self.masks.resize(self.masks.len() + words, 0);
        }
        let mask = &mut self.masks[i * words..][..words];
        for &step in row {
            let step = step as usize;
            let word = &mut mask[step / 64];
            let bit = 1 << (step % 64);
            if *word & bit != 0 {
                return Some(step);
            }
            *word |= bit;
        }
        None
    }

    fn size(&self) -> usize {
        self.index.allocation_size()
            + self.keys.capacity()
            + self.offsets.capacity() * size_of::<usize>()
            + self.masks.capacity() * size_of::<u64>()
    }
}

#[derive(Debug, thiserror::Error)]
enum MatchError {
    #[error("{0}")]
    DuplicateSeries(Arc<Duplicate>),
    #[error("multiple matches for labels: many-to-one matching must be explicit (group_left/group_right)")]
    MultipleMatches,
    #[error("multiple matches for labels: grouping labels must ensure unique matches")]
    GroupingNotUnique,
}

#[derive(Debug)]
struct Duplicate {
    config: Arc<Config>,
    rows: [Vec<String>; 2],
}

impl fmt::Display for Duplicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let matching = &self.config.matching;
        let print = |row: &[String], wanted: &dyn Fn(&str) -> bool| {
            let mut out = String::new();
            print_into(
                &mut out,
                &self.config.names,
                row.iter().map(String::as_str),
                wanted,
            );
            out
        };
        let group = print(&self.rows[0], &|name| matching.in_signature(name));
        // VectorBinop sorts the rendered series, not their input rows
        // (`promql/engine.go:3981-3987` at ccdfcea8).
        let mut series = self.rows.each_ref().map(|row| print(row, &|_| true));
        series.sort_unstable();
        let [first, second] = series;
        let side = matching.one_side_word();
        write!(
            f,
            "found duplicate series for the match group {group} on the {side} hand-side of the \
             operation: [{first}, {second}];many-to-many matching not allowed: matching labels \
             must be unique on one side"
        )
    }
}

#[derive(Debug)]
struct Failure {
    step: usize,
    error: MatchError,
}

/// VectorBinop short-circuits an empty vector, not an unmatched signature
/// (`promql/engine.go:3949` at ccdfcea8). Keep unconfirmed duplicates
/// until we know whether another partition has a probe at their step.
#[derive(Debug, Default)]
struct MatchState {
    present: Vec<bool>,
    pending: HashMap<usize, Arc<Duplicate>>,
    first: Option<Failure>,
}

impl MatchState {
    fn record(&mut self, step: usize, error: MatchError) {
        // At equal steps VectorBinop sees the build duplicate before probing.
        if self.first.as_ref().is_none_or(|old| {
            step < old.step
                || (step == old.step
                    && match (&error, &old.error) {
                        (MatchError::DuplicateSeries(a), MatchError::DuplicateSeries(b)) => {
                            a.rows < b.rows
                        }
                        (MatchError::DuplicateSeries(_), _) => true,
                        _ => false,
                    })
        }) {
            self.first = Some(Failure { step, error });
        }
    }

    fn merge(&mut self, other: Self) {
        for (any, here) in self.present.iter_mut().zip(other.present) {
            *any |= here;
        }
        if let Some(failure) = other.first {
            self.record(failure.step, failure.error);
        }
        for (step, pair) in other.pending {
            self.pending
                .entry(step)
                .and_modify(|old| {
                    if pair.rows < old.rows {
                        *old = Arc::clone(&pair);
                    }
                })
                .or_insert(pair);
        }
    }

    fn into_error(mut self) -> Option<MatchError> {
        for (step, pair) in std::mem::take(&mut self.pending) {
            if self.present[step] {
                self.record(step, MatchError::DuplicateSeries(pair));
            }
        }
        self.first.map(|failure| failure.error)
    }
}

/// The last stream reports the result. Waiting at a barrier instead would
/// deadlock a consumer that drains partitions one at a time.
#[derive(Debug)]
pub(super) struct Checks {
    remaining: usize,
    state: Option<MatchState>,
}

impl Checks {
    pub(super) fn new(partitions: usize) -> Self {
        Self {
            remaining: partitions,
            state: None,
        }
    }

    fn submit(&mut self, part: MatchState) -> Result<Option<MatchState>> {
        let Some(remaining) = self.remaining.checked_sub(1) else {
            return internal_err!(
                "VectorBinopExec partition submitted after completion; reset the plan before reuse"
            );
        };
        self.remaining = remaining;
        match &mut self.state {
            None => self.state = Some(part),
            Some(all) => all.merge(part),
        }
        Ok(if self.remaining == 0 {
            self.state.take()
        } else {
            None
        })
    }
}

/// The samples of one batch that are paired, an output row at a time.
#[derive(Default)]
struct Pairs {
    /// Per output row, the probe row it is a chunk of and the build row
    /// its included labels come from. [`NONE`] is a fill value standing
    /// in for that side.
    probe_rows: Vec<u32>,
    build_rows: Vec<u32>,
    /// Where each output row's samples end.
    ends: Vec<i32>,
    timestamps: Vec<i64>,
    probe_values: Vec<f64>,
    build_values: Vec<f64>,
}

impl Pairs {
    /// One pair. A new output row opens where either row changes.
    fn push(&mut self, probe_row: u32, build_row: u32, timestamp: i64, probe: f64, build: f64) {
        let open = self.probe_rows.len() > self.ends.len();
        let same = (self.probe_rows.last(), self.build_rows.last())
            == (Some(&probe_row), Some(&build_row));
        if !(open && same) {
            self.close();
            self.probe_rows.push(probe_row);
            self.build_rows.push(build_row);
        }
        self.timestamps.push(timestamp);
        self.probe_values.push(probe);
        self.build_values.push(build);
    }

    /// End the open output row, if there is one.
    fn close(&mut self) {
        if self.probe_rows.len() > self.ends.len() {
            self.ends.push(self.timestamps.len() as i32);
        }
    }

    /// The operator over every pair at once, upstream's
    /// `vectorElemBinop`. A filtering comparison keeps the left operand
    /// where it holds, and a row it empties is no series.
    fn compute(mut self, config: &Config) -> Result<Answer> {
        if self.timestamps.len() > i32::MAX as usize {
            return internal_err!("{NAME}: {} samples in one batch", self.timestamps.len());
        }
        let (probe, build) = (
            Float64Array::from(self.probe_values),
            Float64Array::from(self.build_values),
        );
        let (lhs, rhs) = match config.build_side() {
            LHS => (build, probe),
            _ => (probe, build),
        };
        let timestamps: ArrayRef = Arc::new(TimestampMillisecondArray::from(self.timestamps));
        let computed =
            (config.op).kernel(Operand::Lane(&lhs), Operand::Lane(&rhs), config.return_bool)?;
        let (timestamps, values): (ArrayRef, ArrayRef) = match computed {
            Computed::Values(values) => (timestamps, Arc::new(values)),
            Computed::Holds(holds) => {
                let (mut kept_rows, mut kept_ends, mut lo) = (0, Vec::new(), 0);
                for row in 0..self.probe_rows.len() {
                    let hi = self.ends[row] as usize;
                    let kept = holds.slice(lo, hi - lo).count_set_bits() as i32;
                    lo = hi;
                    if kept == 0 {
                        continue;
                    }
                    self.probe_rows[kept_rows] = self.probe_rows[row];
                    self.build_rows[kept_rows] = self.build_rows[row];
                    kept_rows += 1;
                    kept_ends.push(kept_ends.last().copied().unwrap_or(0) + kept);
                }
                self.probe_rows.truncate(kept_rows);
                self.build_rows.truncate(kept_rows);
                self.ends = kept_ends;
                let predicate = FilterBuilder::new(&BooleanArray::new(holds, None))
                    .optimize()
                    .build();
                let lhs: ArrayRef = Arc::new(lhs);
                (predicate.filter(&timestamps)?, predicate.filter(&lhs)?)
            }
        };
        Ok(Answer {
            probe_rows: self.probe_rows,
            build_rows: self.build_rows,
            ends: self.ends,
            timestamps,
            values,
        })
    }
}

/// [`Pairs`] computed: the output rows that have a sample left.
struct Answer {
    probe_rows: Vec<u32>,
    build_rows: Vec<u32>,
    ends: Vec<i32>,
    timestamps: ArrayRef,
    values: ArrayRef,
}

impl Answer {
    /// The canonical batch, each label column taken from where
    /// [`Columns::sources`] says. `probe` is `None` where every pair
    /// has a fill value for its probe side.
    fn into_batch(self, pairing: &Pairing, probe: Option<&Side>) -> Result<Option<RecordBatch>> {
        let rows = self.probe_rows.len();
        if rows == 0 {
            return Ok(None);
        }
        let dropped: ArrayRef = Arc::new(StringViewArray::from_iter_values(std::iter::repeat_n(
            "", rows,
        )));
        let probe_rows = Rows::new(self.probe_rows);
        let build_rows = Rows::new(self.build_rows);
        let labels = (pairing.columns.sources.iter().enumerate())
            .map(|(column, source)| {
                let probe = probe.map(|side| (side.labels[column], &probe_rows));
                let build = Some((pairing.table.column(column), &build_rows));
                // A filled-in side carries the signature and nothing
                // else (`matchLabels` at `promql/engine.go:4087` and
                // `:4106` at ccdfcea8), and the signature is what the
                // other side has too.
                let in_signature = pairing.config.signature.contains(&column);
                let other = |side| match in_signature {
                    true => side,
                    false => None,
                };
                match source {
                    LabelSource::Dropped => Ok(Arc::clone(&dropped)),
                    LabelSource::Many => gather(rows, probe, other(build)),
                    LabelSource::One => gather(rows, build, other(probe)),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let (timestamps, values) = (self.timestamps, self.values);
        rows::batch(&pairing.schema, labels, rows, self.ends, timestamps, values).map(Some)
    }
}

/// Row indices into one side, and whether a fill value stands in for
/// any of them.
struct Rows {
    filled: bool,
    rows: UInt32Array,
}

impl Rows {
    fn new(rows: Vec<u32>) -> Self {
        Self {
            filled: rows.contains(&NONE),
            rows: UInt32Array::from(rows),
        }
    }
}

/// One label column of `rows` rows, a row at a time from `from`, or from `otherwise`
/// where a fill value stands in for that side, or empty where neither
/// has it. Taking a view column copies views, not label bytes.
fn gather(
    rows: usize,
    from: Option<(&StringViewArray, &Rows)>,
    otherwise: Option<(&StringViewArray, &Rows)>,
) -> Result<ArrayRef> {
    if let Some((labels, rows)) = from.filter(|(_, rows)| !rows.filled) {
        return Ok(take(labels, &rows.rows, None)?);
    }
    let mut out = StringViewBuilder::with_capacity(rows);
    for row in 0..rows {
        out.append_value(label(from, row).or(label(otherwise, row)).unwrap_or(""));
    }
    Ok(Arc::new(out.finish()))
}

/// `side`'s label for output row `row`, unless a fill value stands in
/// for that side there.
fn label<'a>(side: Option<(&'a StringViewArray, &Rows)>, row: usize) -> Option<&'a str> {
    let (labels, rows) = side?;
    let at = rows.rows.value(row);
    (at != NONE).then(|| labels.value(at as usize))
}

/// One partition's state: the build side, then what the probe side has
/// claimed of it.
pub(super) struct Pairing {
    config: Arc<Config>,
    schema: SchemaRef,
    columns: Columns,
    table: Table,
    /// Per match group and step, whether a probe sample paired there.
    /// One to one, a second one is upstream's "many-to-one matching
    /// must be explicit"; with a fill for the probe side, a step left
    /// clear is one the fill answers for.
    matched: Vec<u64>,
    /// Allocate only touched words for sparse and fill-only signatures.
    sparse_matched: HashMap<(u32, usize), u64>,
    /// `group_left`/`group_right`: per output series, the steps it has a
    /// sample at. A second probe series reaching one is upstream's
    /// "grouping labels must ensure unique matches". The key is the
    /// match group and the probe side's [`Columns::distinct`] labels.
    claimed: Claims,
    checks: Arc<Mutex<Checks>>,
    state: MatchState,
    key: Vec<u8>,
    /// The steps the current probe row paired at.
    row_steps: Vec<u32>,
}

impl Pairing {
    pub(super) fn new(config: Arc<Config>, checks: Arc<Mutex<Checks>>) -> Self {
        Self {
            columns: Columns::new(&config),
            table: Table::new(&config),
            schema: config.schema(),
            // With either fill the empty-vector short circuit never applies.
            state: MatchState {
                present: vec![
                    config.matching.fill_lhs.is_some()
                        || config.matching.fill_rhs.is_some();
                    config.grid.len()
                ],
                ..MatchState::default()
            },
            config,
            checks,
            matched: Vec::new(),
            sparse_matched: HashMap::new(),
            claimed: Claims::default(),
            key: Vec::new(),
            row_steps: Vec::new(),
        }
    }

    fn one_to_one(&self) -> bool {
        self.config.matching.card == Card::OneToOne
    }

    /// The value standing in for the build side, and for the probe
    /// side, where the query gave one.
    fn fills(&self) -> (Option<f64>, Option<f64>) {
        let m = &self.config.matching;
        match self.config.build_side() {
            LHS => (m.fill_lhs, m.fill_rhs),
            _ => (m.fill_rhs, m.fill_lhs),
        }
    }

    /// The samples of `probe` that are paired, with every failure on
    /// the way noted rather than raised.
    fn pair(&mut self, probe: &Side) -> Result<Pairs> {
        let (fill_build, _) = self.fills();
        let mut pairs = Pairs::default();
        for row in 0..probe.rows() {
            let Some((lo, hi)) = probe.samples(row) else {
                continue;
            };
            self.key.clear();
            probe.key(&mut self.key, &self.config.signature, row);
            let group = match self.table.groups.get(self.key.as_slice()) {
                Some(&group) => group,
                // A signature the build side never had still pairs,
                // with the fill, and still has to be matched once.
                None if fill_build.is_some() => self.table.group(&self.key),
                None => {
                    self.config
                        .grid
                        .runs(&probe.timestamps[lo..hi], |index, _, len| {
                            self.state.present[index..index + len].fill(true);
                        })?;
                    continue;
                }
            };
            let lanes = &self.table.lanes;
            self.row_steps.clear();
            (self.config.grid).runs(&probe.timestamps[lo..hi], |index, from, len| {
                self.state.present[index..index + len].fill(true);
                for k in 0..len {
                    let step = index + k;
                    let (included, build) = match lanes.get(group, step) {
                        Some(sample) => sample,
                        None => match fill_build {
                            Some(fill) => (NONE, fill),
                            None => continue,
                        },
                    };
                    let at = lo + from + k;
                    pairs.push(
                        row as u32,
                        included,
                        probe.timestamps[at],
                        probe.values[at],
                        build,
                    );
                    self.row_steps.push(step as u32);
                }
            })?;
            pairs.close();
            // Before the comparison is applied, because upstream checks
            // the match before it decides whether the sample survives
            // the operator.
            self.settle(probe, row, group);
        }
        Ok(pairs)
    }

    /// The current probe row's steps held against what earlier rows of
    /// its match group paired at.
    fn settle(&mut self, probe: &Side, row: usize, group: u32) {
        if self.row_steps.is_empty() {
            return;
        }
        let steps = self.table.steps;
        let one_to_one = self.one_to_one();
        if one_to_one || self.fills().1.is_some() {
            let base = self.table.lanes.dense_base(group);
            if let Some(base) = base {
                let words = (base + steps).div_ceil(64);
                self.matched.resize(words.max(self.matched.len()), 0);
            }
            for &step in &self.row_steps {
                let at = base.unwrap_or_default() + step as usize;
                let word = match base {
                    Some(_) => &mut self.matched[at / 64],
                    None => self.sparse_matched.entry((group, at / 64)).or_default(),
                };
                let bit = 1 << (at % 64);
                if one_to_one && *word & bit != 0 {
                    self.state
                        .record(step as usize, MatchError::MultipleMatches);
                }
                *word |= bit;
            }
        }
        if one_to_one {
            return;
        }
        self.key.clear();
        self.key.extend_from_slice(&group.to_le_bytes());
        probe.key(&mut self.key, &self.columns.distinct, row);
        if let Some(step) = self.claimed.claim(&self.key, steps, &self.row_steps) {
            self.state.record(step, MatchError::GroupingNotUnique);
        }
    }

    /// Upstream's second pass (`promql/engine.go:4095-4112` at
    /// ccdfcea8): every build sample no probe sample reached, paired
    /// with the fill that stands in for the probe side.
    fn unmatched(&self, fill: f64) -> Pairs {
        let (table, steps) = (&self.table, self.table.steps);
        let mut pairs = Pairs::default();
        for group in 0..table.groups.len() as u32 {
            let base = table.lanes.dense_base(group);
            table.lanes.visit(group, steps, |step, included, value| {
                let at = base.unwrap_or_default() + step;
                let word = match base {
                    Some(_) => self.matched.get(at / 64),
                    None => self.sparse_matched.get(&(group, at / 64)),
                };
                if !word.is_some_and(|w| w >> (at % 64) & 1 == 1) {
                    pairs.push(
                        NONE,
                        included,
                        self.config.grid.timestamp(step),
                        fill,
                        value,
                    );
                }
            });
            // Two match groups are never one output row.
            pairs.close();
        }
        pairs
    }
}

impl Matcher for Pairing {
    fn build(&mut self, batch: RecordBatch) -> Result<Option<RecordBatch>> {
        self.table.absorb(&self.config, &self.columns, &batch)?;
        Ok(None)
    }

    fn built(&mut self) -> Result<()> {
        self.table.seal(&self.config)
    }

    /// Upstream's loop over the "many" side (`promql/engine.go:4071` at
    /// ccdfcea8), a chunk row at a time. A probe row leaves as one
    /// output row, unless the build series it pairs with changes
    /// included labels partway, where it splits.
    fn probe(&mut self, batch: &RecordBatch) -> Result<Option<RecordBatch>> {
        let probe = Side::new(self.config.names.len(), batch)?;
        (self.pair(&probe)?.compute(&self.config)?).into_batch(self, Some(&probe))
    }

    fn finish(&mut self) -> Result<Option<RecordBatch>> {
        let mut part = std::mem::take(&mut self.state);
        self.table.record_duplicates(&self.config, &mut part);
        let result = self
            .checks
            .lock()
            .expect("matching checks poisoned")
            .submit(part)?;
        if let Some(error) = result.and_then(MatchState::into_error) {
            return Err(DataFusionError::External(Box::new(EngineError::Query(
                error.to_string(),
            ))));
        }
        match self.fills().1 {
            Some(fill) => (self.unmatched(fill).compute(&self.config)?).into_batch(self, None),
            None => Ok(None),
        }
    }

    fn size(&self) -> usize {
        self.table.size()
            + self.state.present.capacity()
            + self.key.capacity()
            + self.row_steps.capacity() * size_of::<u32>()
            + self.matched.capacity() * size_of::<u64>()
            + self.sparse_matched.allocation_size()
            + self.claimed.size()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{out, rows_of, side, Out, Row};
    use super::*;
    use crate::binary::{Matching, Op};

    const DUPLICATE_SERIES: &str = "found duplicate series for the match group";
    const MULTIPLE_MATCHES: &str = "multiple matches for labels: many-to-one matching must be explicit (group_left/group_right)";
    const GROUPING_NOT_UNIQUE: &str =
        "multiple matches for labels: grouping labels must ensure unique matches";

    /// The stream's calls in order: every output row, or the failure
    /// the stream would end on.
    fn run(of: Of, build: &[Row], probe: &[&[Row]]) -> Result<Vec<Out>> {
        let config = Arc::new(config(of));
        let mut pairing = Pairing::new(config, Arc::new(Mutex::new(Checks::new(1))));
        assert!(pairing.build(side(build))?.is_none());
        let mut rows = Vec::new();
        pairing.built()?;
        for batch in probe {
            rows.extend(pairing.probe(&side(batch))?.iter().flat_map(rows_of));
            assert!(pairing.size() >= pairing.table.size());
        }
        rows.extend(pairing.finish()?.iter().flat_map(rows_of));
        Ok(rows)
    }

    /// An operator, whether it is `bool`, and its matching as PromQL
    /// spells it.
    type Of = (Op, bool, &'static str);

    fn config((op, return_bool, matching): Of) -> Config {
        let matching = Matching::parse(matching).expect("a matching this module spells");
        Config::for_test(op, return_bool, matching)
    }

    fn message(result: Result<Vec<Out>>) -> String {
        match result {
            Err(error) => match EngineError::from(error) {
                EngineError::Query(message) => message,
                other => panic!("expected a user error, got {other:?}"),
            },
            other => panic!("a matching failure, not {other:?}"),
        }
    }

    const ALL: &[(i64, f64)] = &[(0, 1.0), (10_000, 2.0), (20_000, 3.0), (30_000, 4.0)];

    #[test]
    fn completed_checks_reject_unreset_execution() {
        let mut checks = Checks::new(1);
        assert!(checks.submit(MatchState::default()).unwrap().is_some());
        assert!(matches!(
            checks.submit(MatchState::default()),
            Err(DataFusionError::Internal(_))
        ));
    }

    #[test]
    fn sliced_labels_charge_shared_buffers_only_once() {
        let long = "shared".repeat(4096);
        let labels = StringViewArray::from_iter_values([long.as_str(), long.as_str()]);
        let mut held = Labels::default();
        held.push(0, vec![labels.slice(0, 1)]);
        let first = held.bytes;
        assert!(first >= long.len() * 2);
        held.push(1, vec![labels.slice(1, 1)]);
        assert_eq!(held.bytes, first + size_of::<StringViewArray>());
        assert_eq!(held.row(1).next(), Some(long.as_str()));
    }

    fn long_grid(matching: &'static str) -> Arc<Config> {
        let mut config = config((Op::Add, false, matching));
        config.grid = crate::aggregate::Grid::new(NAME, 0, 604_740_000, 60_000).unwrap();
        Arc::new(config)
    }

    #[test]
    fn sparse_chunks_promote_without_losing_samples_or_duplicates() {
        let mut part = Pairing::new(long_grid("on(pod)"), Arc::new(Mutex::new(Checks::new(1))));
        part.build(side(&[(
            ["info", "", "a", "eu"],
            &[(60_000, 7.0), (604_740_000, 9.0)],
        )]))
        .unwrap();
        assert!(part.table.lanes.dense_base(0).is_none());
        let chunk: Vec<_> = (0..5040).map(|i| (i * 60_000, 2.0)).collect();
        part.build(side(&[(["info", "", "a", "us"], &chunk)]))
            .unwrap();
        part.built().unwrap();
        assert!(part.table.lanes.dense_base(0).is_some());
        assert_eq!(part.table.lanes.get(0, 10_079).unwrap().1, 9.0);
        assert_eq!(part.table.lanes.get(0, 0).unwrap().1, 2.0);
        part.probe(&side(&[(["requests", "", "a", ""], &[(60_000, 1.0)])]))
            .unwrap();
        assert!(part
            .finish()
            .unwrap_err()
            .to_string()
            .contains(DUPLICATE_SERIES));
    }

    #[test]
    fn sparse_chunks_and_fill_only_groups_do_not_expand_to_the_grid() {
        let mut part = Pairing::new(
            long_grid("on(pod) fill_left(10) fill_right(20)"),
            Arc::new(Mutex::new(Checks::new(1))),
        );
        let last = 604_740_000;
        for ts in [last, 0, 60_000] {
            part.build(side(&[(["info", "", "a", ""], &[(ts, 2.0)])]))
                .unwrap();
        }
        part.built().unwrap();
        let probe = side(&[
            (["used", "", "a", ""], &[(60_000, 5.0), (120_000, 3.0)]),
            (["used", "", "b", ""], &[(last, 4.0)]),
        ]);
        let batch = part.probe(&probe).unwrap().unwrap();
        assert_eq!(
            rows_of(&batch),
            [
                out(["", "", "a", ""], &[(60_000, 7.0)]),
                out(["", "", "a", ""], &[(120_000, 23.0)]),
                out(["", "", "b", ""], &[(last, 24.0)]),
            ]
        );
        assert!(part.table.lanes.size() < 1024);
        assert!(part.matched.is_empty());
        assert_eq!(
            rows_of(&part.finish().unwrap().unwrap()),
            [out(["", "", "a", ""], &[(0, 12.0), (last, 12.0)])]
        );
    }

    #[test]
    fn duplicate_ties_are_stable_across_rows_batches_and_partitions() {
        for sparse in [false, true] {
            for pending in [false, true] {
                for reverse in [false, true] {
                    let config = if sparse {
                        long_grid("on(pod)")
                    } else {
                        Arc::new(config((Op::Add, false, "on(pod)")))
                    };
                    let checks = Arc::new(Mutex::new(Checks::new(3)));
                    let new_part = || Pairing::new(Arc::clone(&config), Arc::clone(&checks));
                    let probe = side(&[(["used", "", "other", ""], &[(0, 1.0)])]);
                    let mut parts = [new_part(), new_part()];
                    for (part, pods) in parts.iter_mut().zip([["a", "b"], ["c", "d"]]) {
                        let mut rows = Vec::new();
                        for pod in pods {
                            for zone in ["us", "eu", "au"] {
                                rows.push(["info", "", pod, zone]);
                            }
                        }
                        if reverse {
                            rows.reverse();
                        }
                        for labels in rows {
                            part.build(side(&[(labels, &[(0, 1.0)])])).unwrap();
                        }
                        part.built().unwrap();
                        if !pending {
                            part.probe(&probe).unwrap();
                        }
                    }
                    if reverse {
                        parts.reverse();
                    }
                    for mut part in parts {
                        part.finish().unwrap();
                    }
                    let mut last = new_part();
                    last.built().unwrap();
                    last.probe(&probe).unwrap();
                    let err = last.finish().unwrap_err().to_string();
                    assert!(err.contains("{pod=\"a\"}"), "{err}");
                    assert!(
                        err.contains("zone=\"au\"") && err.contains("zone=\"eu\""),
                        "{err}"
                    );
                }
            }
        }
    }

    /// A chunk of a probe series leaves as a chunk: nothing folds the
    /// series' rows together, and the labels `group_left` names come
    /// from the build side.
    #[test]
    fn a_probe_chunk_leaves_as_a_chunk_with_the_included_labels() {
        let of = (Op::Mul, false, "on(pod) group_left(zone)");
        let rows = run(
            of,
            &[(["info", "", "a", "eu"], ALL)],
            &[
                &[(["requests", "/x", "a", ""], &[(0, 10.0), (10_000, 20.0)])],
                &[
                    (["requests", "/x", "a", ""], &[(30_000, 40.0)]),
                    (["requests", "/y", "b", ""], ALL),
                ],
            ],
        )
        .unwrap();
        assert_eq!(
            rows,
            [
                out(["", "/x", "a", "eu"], &[(0, 10.0), (10_000, 40.0)]),
                out(["", "/x", "a", "eu"], &[(30_000, 160.0)]),
            ]
        );
    }

    /// Two build series under one signature at different steps are no
    /// duplicate, and a probe row that spans both splits where the
    /// labels it is handed change. Chunks of one build series do not
    /// split it.
    #[test]
    fn a_probe_row_splits_where_the_build_series_changes_labels() {
        let of = (Op::Add, false, "on(pod) group_left(zone)");
        let rows = run(
            of,
            &[
                (["info", "", "a", "eu"], &[(0, 100.0)]),
                (["info", "", "a", "eu"], &[(10_000, 200.0)]),
                (["info", "", "a", "us"], &[(20_000, 300.0), (30_000, 400.0)]),
            ],
            &[&[(["requests", "", "a", ""], ALL)]],
        )
        .unwrap();
        assert_eq!(
            rows,
            [
                out(["", "", "a", "eu"], &[(0, 101.0), (10_000, 202.0)]),
                out(["", "", "a", "us"], &[(20_000, 303.0), (30_000, 404.0)]),
            ]
        );
    }

    /// `group_right` builds the left operand, and a filtering
    /// comparison still keeps the *left* value, which is then the build
    /// side's. A row the comparison empties is no series.
    #[test]
    fn a_comparison_keeps_the_left_value_whichever_side_is_built() {
        let of = (Op::Gtr, false, "on(pod) group_right()");
        assert_eq!(config(of).build_side(), LHS);
        let rows = run(
            of,
            &[(["limit", "", "a", ""], &[(0, 2.5), (10_000, 2.5)])],
            &[&[
                (["used", "/x", "a", ""], &[(0, 1.0), (10_000, 3.0)]),
                (["used", "/y", "a", ""], &[(0, 9.0), (10_000, 9.0)]),
            ]],
        )
        .unwrap();
        assert_eq!(rows, [out(["used", "/x", "a", ""], &[(0, 2.5)])]);
    }

    /// Upstream's resultMetric keeps metadata for a delayed bool, so
    /// group_left still distinguishes these rows until result cleanup.
    #[test]
    fn bool_checks_uniqueness_before_delayed_name_removal() {
        for drop_metadata in [false, true] {
            let mut config = config((Op::Gtr, true, "on(pod) group_left()"));
            config.drop_metadata = drop_metadata;
            let mut part = Pairing::new(Arc::new(config), Arc::new(Mutex::new(Checks::new(1))));
            part.build(side(&[(["limit", "", "a", ""], ALL)])).unwrap();
            part.built().unwrap();
            let batch = part
                .probe(&side(&[
                    (["requests", "", "a", ""], ALL),
                    (["errors", "", "a", ""], ALL),
                ]))
                .unwrap()
                .unwrap();
            if drop_metadata {
                assert!(part
                    .finish()
                    .unwrap_err()
                    .to_string()
                    .contains(GROUPING_NOT_UNIQUE));
            } else {
                part.finish().unwrap();
                assert_eq!(rows_of(&batch).len(), 2);
            }
        }
    }

    /// A duplicate on the build side is a failure only at a step the
    /// probe side has a sample at.
    #[test]
    fn a_build_duplicate_fails_only_where_the_probe_side_reaches_it() {
        let of = (Op::Add, false, "on(pod) group_left()");
        let build: &[Row] = &[
            (["info", "", "a", "eu"], &[(0, 1.0), (10_000, 1.0)]),
            (["info", "", "a", "us"], &[(10_000, 1.0)]),
        ];
        let rows = run(of, build, &[&[(["requests", "", "a", ""], &[(0, 5.0)])]]);
        assert_eq!(rows.unwrap(), [out(["", "", "a", ""], &[(0, 6.0)])]);

        let failed = run(of, build, &[&[(["requests", "", "a", ""], ALL)]]);
        assert_eq!(
            message(failed),
            format!(
                "{DUPLICATE_SERIES} {{pod=\"a\"}} on the right hand-side of the operation: \
                 [{{__name__=\"info\", pod=\"a\", zone=\"eu\"}}, \
                 {{__name__=\"info\", pod=\"a\", zone=\"us\"}}];many-to-many matching not \
                 allowed: matching labels must be unique on one side"
            )
        );
    }

    /// The first series shares the signature and the included labels,
    /// but is absent when the other two collide in later build batches.
    #[test]
    fn a_duplicate_names_the_rows_present_at_the_failure() {
        let config = Arc::new(config((Op::Add, false, "on(pod)")));
        let mut part = Pairing::new(config, Arc::new(Mutex::new(Checks::new(1))));
        for (zone, ts) in [("old", 0), ("eu", 10_000), ("us", 10_000)] {
            part.build(side(&[(["info", "", "a", zone], &[(ts, 1.0)])]))
                .unwrap();
        }
        part.built().unwrap();
        part.probe(&side(&[(["requests", "", "b", ""], ALL)]))
            .unwrap();
        let err = part.finish().unwrap_err().to_string();
        assert!(
            err.contains("zone=\"us\"") && err.contains("zone=\"eu\""),
            "{err}"
        );
        assert!(!err.contains("old"), "{err}");
    }

    /// Exercise the reduction directly so the test does not depend on
    /// DataFusion hashing two particular pods into different partitions.
    #[test]
    fn failure_priority_is_independent_of_partition_completion_order() {
        for reverse in [false, true] {
            for (ts, expected) in [(0, MULTIPLE_MATCHES), (10_000, DUPLICATE_SERIES)] {
                let config = Arc::new(config((Op::Add, false, "on(pod)")));
                let checks = Arc::new(Mutex::new(Checks::new(2)));
                let mut a = Pairing::new(Arc::clone(&config), Arc::clone(&checks));
                let mut b = Pairing::new(config, checks);
                a.build(side(&[
                    (["info", "", "a", "eu"], ALL),
                    (["info", "", "a", "us"], &[(10_000, 1.0)]),
                ]))
                .unwrap();
                a.built().unwrap();
                b.build(side(&[(["info", "", "b", ""], ALL)])).unwrap();
                b.built().unwrap();
                b.probe(&side(&[
                    (["requests", "/x", "b", ""], ALL),
                    (["requests", "/y", "b", ""], &[(ts, 1.0)]),
                ]))
                .unwrap();
                let (mut first, mut last) = if reverse { (b, a) } else { (a, b) };
                first.finish().unwrap();
                let err = last.finish().unwrap_err().to_string();
                assert!(err.contains(expected), "{err}");
            }
        }
    }

    /// Two probe series are told apart by the labels the output keeps
    /// from them. Chunks of one series never collide, two series that
    /// differ only in a dropped `__name__` do, and only at a shared step.
    #[test]
    fn probe_series_reaching_one_output_series_at_one_step_collide() {
        let of = (Op::Add, false, "on(pod) group_left()");
        let build: &[Row] = &[(["info", "", "a", ""], ALL)];
        let apart = run(
            of,
            build,
            &[
                &[(["requests", "/x", "a", ""], &[(0, 1.0)])],
                &[(["requests", "/x", "a", ""], &[(10_000, 1.0)])],
                &[(["errors", "/x", "a", ""], &[(20_000, 1.0)])],
            ],
        );
        assert_eq!(apart.unwrap().len(), 3);

        let together = run(
            of,
            build,
            &[
                &[(["requests", "/x", "a", ""], &[(0, 1.0)])],
                &[(["errors", "/x", "a", ""], &[(0, 1.0)])],
            ],
        );
        assert_eq!(message(together), GROUPING_NOT_UNIQUE);
    }

    /// One to one admits one probe series per signature and step.
    #[test]
    fn one_to_one_admits_one_probe_series_per_step() {
        let of = (Op::Add, false, "on(pod)");
        let build: &[Row] = &[(["info", "", "a", ""], ALL)];
        let apart = run(
            of,
            build,
            &[&[
                (["requests", "/x", "a", ""], &[(0, 1.0)]),
                (["requests", "/y", "a", ""], &[(10_000, 1.0)]),
            ]],
        );
        assert_eq!(
            apart.unwrap(),
            [
                out(["", "", "a", ""], &[(0, 2.0)]),
                out(["", "", "a", ""], &[(10_000, 3.0)]),
            ]
        );
        let together = run(
            of,
            build,
            &[&[
                (["requests", "/x", "a", ""], &[(0, 1.0)]),
                (["requests", "/y", "a", ""], &[(0, 1.0)]),
            ]],
        );
        assert_eq!(message(together), MULTIPLE_MATCHES);
    }

    /// The failure reported is the earliest step's, and at one step the
    /// build side's, whatever order the probe rows arrive in.
    #[test]
    fn the_earliest_failure_is_reported_in_any_arrival_order() {
        let of = (Op::Add, false, "on(pod)");
        let build: &[Row] = &[
            (["info", "", "a", "eu"], ALL),
            (["info", "", "a", "us"], &[(20_000, 1.0)]),
        ];
        // A second match at step 1, and the build duplicate at step 2.
        let early: &[Row] = &[
            (["requests", "/x", "a", ""], &[(10_000, 1.0)]),
            (["requests", "/y", "a", ""], &[(10_000, 1.0)]),
        ];
        let late: &[Row] = &[(["requests", "/z", "a", ""], &[(20_000, 1.0)])];
        for probe in [[early, late], [late, early]] {
            assert_eq!(message(run(of, build, &probe)), MULTIPLE_MATCHES);
        }
        // Both at step 2: the duplicate is met first.
        let same: &[Row] = &[
            (["requests", "/x", "a", ""], &[(20_000, 1.0)]),
            (["requests", "/y", "a", ""], &[(20_000, 1.0)]),
        ];
        assert!(message(run(of, build, &[same])).starts_with(DUPLICATE_SERIES));
    }

    /// `on()` is one match group with nothing to key it by.
    #[test]
    fn an_empty_signature_is_one_match_group() {
        let of = (Op::Add, false, "on() group_left()");
        assert!(config(of).signature.is_empty());
        let rows = run(
            of,
            &[(["total", "", "", ""], &[(0, 100.0)])],
            &[&[
                (["requests", "", "a", ""], &[(0, 1.0)]),
                (["requests", "", "b", ""], &[(0, 2.0)]),
            ]],
        )
        .unwrap();
        assert_eq!(
            rows,
            [
                out(["", "", "a", ""], &[(0, 101.0)]),
                out(["", "", "b", ""], &[(0, 102.0)]),
            ]
        );
    }

    #[test]
    fn group_right_swaps_fills_with_operands_but_not_subtraction_order() {
        let build: &[Row] = &[(["limit", "", "a", ""], &[(0, 20.0)])];
        let probe: &[Row] = &[(["used", "/x", "b", ""], &[(0, 2.0)])];
        let of = (
            Op::Sub,
            false,
            "on(pod) group_right() fill_left(5) fill_right(7)",
        );
        assert_eq!(
            run(of, build, &[probe]).unwrap(),
            [
                out(["", "/x", "b", ""], &[(0, 3.0)]),
                out(["", "", "a", ""], &[(0, 13.0)]),
            ]
        );
    }

    /// `fill_right` stands in for the build side wherever it has no
    /// sample: at a step of a signature it knows, and for a signature it
    /// never had. The filled-in side carries only the signature.
    #[test]
    fn a_fill_stands_in_for_the_build_side_as_a_probe_sample_arrives() {
        let of = (Op::Sub, false, "on(pod) group_left(zone) fill_right(0)");
        let rows = run(
            of,
            &[(["limit", "", "a", "eu"], &[(0, 10.0)])],
            &[&[
                (["requests", "/x", "a", ""], &[(0, 5.0), (10_000, 6.0)]),
                (["requests", "/y", "d", ""], &[(0, 7.0)]),
            ]],
        )
        .unwrap();
        assert_eq!(
            rows,
            [
                out(["", "/x", "a", "eu"], &[(0, -5.0)]),
                out(["", "/x", "a", ""], &[(10_000, 6.0)]),
                out(["", "/y", "d", ""], &[(0, 7.0)]),
            ]
        );
    }

    /// `fill_left` stands in for the probe side, which is only known
    /// once the probe side is exhausted: the build samples no probe
    /// sample reached are answered last, under the signature and the
    /// labels the build side lends.
    #[test]
    fn a_fill_stands_in_for_the_probe_side_once_it_is_exhausted() {
        let of = (Op::Sub, false, "on(pod) group_left(zone) fill_left(100)");
        let rows = run(
            of,
            &[
                (["limit", "", "e", "eu"], &[(0, 1.0)]),
                (["limit", "", "a", "us"], &[(0, 2.0), (10_000, 3.0)]),
            ],
            &[&[(["requests", "/x", "a", ""], &[(0, 50.0)])]],
        )
        .unwrap();
        assert_eq!(
            rows,
            [
                out(["", "/x", "a", "us"], &[(0, 48.0)]),
                out(["", "", "e", "eu"], &[(0, 99.0)]),
                out(["", "", "a", "us"], &[(10_000, 97.0)]),
            ]
        );
        // Nothing to stand in for where the build side has no series.
        assert_eq!(
            run(of, &[], &[&[(["requests", "", "a", ""], ALL)]]).unwrap(),
            []
        );
    }

    /// With a fill no step is empty, so a build duplicate fails even
    /// where the probe side has no sample; and a filled pair still has
    /// to land on labels of its own.
    #[test]
    fn a_fill_leaves_the_failures_in_place() {
        let build: &[Row] = &[
            (["limit", "", "a", "eu"], &[(10_000, 1.0)]),
            (["limit", "", "a", "us"], &[(10_000, 1.0)]),
        ];
        let probe: &[&[Row]] = &[&[(["requests", "", "a", ""], &[(0, 5.0)])]];
        assert_eq!(run((Op::Add, false, "on(pod)"), build, probe).unwrap(), []);
        let filled = run((Op::Add, false, "on(pod) fill_right(0)"), build, probe);
        assert!(message(filled).starts_with(DUPLICATE_SERIES));

        let collide: &[&[Row]] = &[&[
            (["requests", "/x", "z", ""], &[(0, 1.0)]),
            (["errors", "/x", "z", ""], &[(0, 1.0)]),
        ]];
        let filled = run(
            (Op::Add, false, "on(pod) group_left() fill_right(0)"),
            &[],
            collide,
        );
        assert_eq!(message(filled), GROUPING_NOT_UNIQUE);
        let filled = run((Op::Add, false, "on(pod) fill_right(0)"), &[], collide);
        assert_eq!(message(filled), MULTIPLE_MATCHES);
    }

    /// More steps than one word of claims holds.
    #[test]
    fn claims_hold_past_one_word_of_steps() {
        let mut claims = Claims::default();
        assert_eq!(claims.claim(b"a", 200, &[0, 64, 199]), None);
        assert_eq!(claims.claim(b"b", 200, &[64]), None);
        assert_eq!(claims.claim(b"a", 200, &[63, 64, 199]), Some(64));
        assert_eq!(claims.claim(b"a", 200, &[199]), Some(199));
        assert_eq!(claims.claim(b"b", 200, &[63]), None);
    }

    #[test]
    fn equal_hashes_do_not_make_distinct_series_collide() {
        for steps in [1, 64, 65] {
            let mut claims = Claims::default();
            for i in 0..128u32 {
                assert_eq!(claims.claim_hashed(7, &i.to_le_bytes(), steps, &[0]), None);
            }
            for i in 0..128u32 {
                assert_eq!(
                    claims.claim_hashed(7, &i.to_le_bytes(), steps, &[0]),
                    Some(0)
                );
            }
            assert_eq!(claims.masks.is_empty(), steps == 1);
        }
    }
}
