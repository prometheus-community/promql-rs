//! A streaming [`SeriesSource`] for production-scale queries: millions of
//! series over a day, far more than `MemorySeriesSource` could hold.
//!
//! The bench must time the engine, not this generator, so nearly every byte a
//! batch carries is built once, before any query runs. Each of [`TEMPLATES`]
//! series templates is a full timeline: 15s scrapes with a per-template phase
//! and per-sample jitter, a counter that resets, and for a quarter of the
//! jobs' templates a scrape gap longer than the 5m window. A series takes the
//! template chosen by a hash of its ID. Native counters reuse one gap-free
//! scrape timeline across jobs, varying bucket populations within each slab.
//!
//! A batch's `samples` column must be zero-copy, but Arrow list offsets only
//! ascend, so rows of several series cannot all point into one copy of their
//! template. Instead each template keeps, per block, `group` back-to-back
//! copies of its block span (a [`Slab`]), and a batch holds up to `group`
//! series of one template in one block: its `samples` column is the slab's
//! entries behind an `Arc` with a slice of the slab's precomputed offsets.
//! `__name__`, `job` and both block columns are slices of precomputed arrays
//! too. Only `series_id` and `instance`, the values that make a series itself,
//! are built per batch, from precomputed views.
//!
//! The source follows `docs/series-source.md`: blocks cut the window-end
//! domain at multiples of `block_ms` as `MemorySeriesSource::blocks` does,
//! each block carries its window of reach-back, and a series' samples come as
//! chunks on its absolute 120-sample grid, as a Prometheus head cuts them.
//! Within a block a series' chunks are contiguous; between series the order
//! follows templates, not labels or IDs.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use datafusion::arrow::array::{
    make_view, ArrayRef, Float64Array, ListArray, RecordBatch, StringViewArray, StructArray,
    TimestampMillisecondArray, UInt64Array,
};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use datafusion::catalog::Session;
use datafusion::error::Result;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::ExecutionPlan;
use promql_engine::histogram::{encode_row, histogram_item};
use promql_engine::series::{
    labels_type, sample_fields, sample_item, schema, schema_with_histograms, Block, SERIES_ID,
};
use promql_engine::{SelectHints, SeriesSource};
use promql_parser::ast::{LabelMatcher, MatchOp};

#[path = "native.rs"]
pub mod native;

pub const METRIC: &str = "http_requests_total";
pub const NATIVE_METRIC: &str = "http_request_duration_seconds";
// Scalars and bucket counts, excluding spans and list offsets.
pub const HISTOGRAM_BYTES: u64 = 45 + 8 * native::BUCKETS as u64;
pub const TEMPLATES: usize = 64;
/// `job` is the template modulo this, so every job mixes four templates.
pub const JOBS: usize = 16;
pub const SCRAPE_MS: i64 = 15_000;
/// Samples per chunk, as Prometheus's head cuts them.
pub const CHUNK: usize = 120;
const NAMES: [&str; 3] = ["__name__", "instance", "job"];

/// One select's span: the query planner widens a range query's start by the
/// window, so `start_ms` is the first step minus it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Grid {
    pub start_ms: i64,
    pub end_ms: i64,
    pub window_ms: i64,
    pub block_ms: i64,
}

fn mix(mut x: u64) -> u64 {
    // splitmix64: cheap, and spreads consecutive IDs over every template.
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub fn template_of(id: u64) -> usize {
    (mix(id) % TEMPLATES as u64) as usize
}

pub fn job_of(template: usize) -> String {
    format!("job-{:02}", template % JOBS)
}

pub fn instance_of(id: u64) -> String {
    format!("i-{id}")
}

/// Template `t`'s samples within `[start_ms, end_ms]`.
///
/// Gaps fall only on templates `0..JOBS`, one per job, so every job has data
/// at every step and the bench can check its output size exactly.
pub fn timeline(t: usize, grid: &Grid) -> (Vec<i64>, Vec<f64>) {
    let h = mix(0x5ca1_e000 ^ t as u64);
    let phase = (h % SCRAPE_MS as u64) as i64;
    let reset_every = 400 + ((h >> 16) % 2000) as usize;
    let increment = 1 + (h >> 32) % 10;
    let span = (grid.end_ms - grid.start_ms).max(1) as u64;
    let gap = (t < JOBS).then(|| {
        let start = grid.start_ms + ((h >> 8) % span) as i64;
        let len = 10 * 60_000 + ((h >> 24) % (30 * 60_000)) as i64;
        start..start + len
    });
    let (mut ts, mut vs) = (Vec::new(), Vec::new());
    let mut v = 0u64;
    for j in 0usize.. {
        let base = grid.start_ms + phase + j as i64 * SCRAPE_MS;
        if base - 250 > grid.end_ms {
            break;
        }
        let r = mix(h ^ j as u64);
        let at = base + (r % 501) as i64 - 250;
        // The counter keeps counting through a failed scrape, as a target does.
        if j > 0 && j % reset_every == 0 {
            v = 0;
        }
        v += increment + (r >> 32) % 3;
        let missed = gap.as_ref().is_some_and(|g| g.contains(&at));
        if !missed && (grid.start_ms..=grid.end_ms).contains(&at) {
            ts.push(at);
            vs.push(v as f64);
        }
    }
    (ts, vs)
}

/// The blocks `MemorySeriesSource::blocks` cuts for this select.
pub fn blocks(grid: &Grid) -> Vec<Block> {
    let mut out = Vec::new();
    let mut start = grid.start_ms + grid.window_ms;
    while start <= grid.end_ms {
        let end = (start.div_euclid(grid.block_ms) + 1) * grid.block_ms;
        out.push(Block {
            start_ms: start,
            end_ms: end,
        });
        start = end;
    }
    out
}

/// One template's block span repeated `group` times, with offsets for every
/// chunk of every copy, so `k` series take the first `k * chunks` rows.
#[derive(Debug)]
struct Slab {
    entries: ArrayRef,
    offsets: OffsetBuffer<i32>,
    chunks: usize,
    samples: usize,
}

impl Slab {
    fn new(ts: &[i64], vs: &[f64], first: usize, group: usize, native: bool) -> Self {
        let n = ts.len();
        let mut bounds = vec![0];
        let mut at = (first / CHUNK + 1) * CHUNK - first;
        while at < n {
            bounds.push(at);
            at += CHUNK;
        }
        bounds.push(n);
        let chunks = if n == 0 { 0 } else { bounds.len() - 1 };
        let mut offsets = Vec::with_capacity(group * chunks + 1);
        offsets.push(0i32);
        for copy in 0..group {
            offsets.extend(bounds[1..=chunks].iter().map(|b| (copy * n + b) as i32));
        }
        let entries = if native {
            let mut samples = Vec::with_capacity(group * n);
            for i in 0..group {
                samples.extend(
                    ts.iter()
                        .enumerate()
                        .map(|(j, &t)| (t, native::histogram_at(i, first + j))),
                );
            }
            encode_row(&samples)
        } else {
            StructArray::new(
                sample_fields(),
                vec![
                    Arc::new(TimestampMillisecondArray::from(ts.repeat(group))),
                    Arc::new(Float64Array::from(vs.repeat(group))),
                ],
                None,
            )
        };
        Self {
            entries: Arc::new(entries),
            offsets: OffsetBuffer::new(offsets.into()),
            chunks,
            samples: n,
        }
    }
}

/// Everything a batch of one select shares that does not depend on the
/// series count: the slabs, the constant label columns and the block columns.
#[derive(Debug)]
pub struct Templates {
    /// Series per batch, and copies per slab.
    group: usize,
    schema: SchemaRef,
    label_fields: Fields,
    item: FieldRef,
    empty_floats: Option<ListArray>,
    blocks: Vec<Block>,
    /// `[template][block]`.
    slabs: Vec<Vec<Slab>>,
    names: StringViewArray,
    /// `[job]`.
    jobs: Vec<StringViewArray>,
    /// `[block]`: start and end columns.
    block_columns: Vec<[ArrayRef; 2]>,
}

impl Templates {
    fn new(grid: Grid, group: usize, native: bool) -> Arc<Self> {
        let names: Vec<String> = NAMES.iter().map(|n| n.to_string()).collect();
        let base = if native {
            schema_with_histograms(&names)
        } else {
            schema(&names)
        };
        let mut fields = base.fields().to_vec();
        fields.push(Arc::new(Field::new(SERIES_ID, DataType::UInt64, false)));
        let schema = Arc::new(Schema::new_with_metadata(fields, base.metadata().clone()));
        let DataType::Struct(label_fields) = labels_type(&names) else {
            unreachable!("labels are a struct")
        };

        let blocks = blocks(&grid);
        // A histogram slab carries 20 bucket counts per sample. Share one
        // gap-free timeline across jobs instead of allocating 64 copies
        // of that payload for each query duration.
        let templates = if native { 1 } else { TEMPLATES };
        let slabs: Vec<Vec<Slab>> = (0..templates)
            .map(|t| {
                let (ts, vs) = timeline(if native { JOBS } else { t }, &grid);
                blocks
                    .iter()
                    .map(|block| {
                        let lo = (block.start_ms - grid.window_ms).max(grid.start_ms);
                        let hi = (block.end_ms - 1).min(grid.end_ms);
                        let a = ts.partition_point(|&x| x < lo);
                        let b = ts.partition_point(|&x| x <= hi);
                        Slab::new(&ts[a..b], &vs[a..b], a, group, native)
                    })
                    .collect()
            })
            .collect();

        let max_rows = group * slabs.iter().flatten().map(|s| s.chunks).max().unwrap_or(0);
        let metric = if native { NATIVE_METRIC } else { METRIC };
        let names_column = StringViewArray::from(vec![metric; max_rows]);
        let empty_floats = native.then(|| {
            ListArray::new(
                sample_item(),
                OffsetBuffer::new_zeroed(max_rows),
                datafusion::arrow::array::new_empty_array(sample_item().data_type()),
                None,
            )
        });
        let jobs = (0..JOBS)
            .map(|j| StringViewArray::from(vec![job_of(j); max_rows]))
            .collect();
        let block_columns = blocks.iter().map(|b| b.columns(max_rows)).collect();

        Arc::new(Self {
            group,
            schema,
            label_fields,
            item: if native {
                histogram_item()
            } else {
                sample_item()
            },
            empty_floats,
            blocks,
            slabs,
            names: names_column,
            jobs,
            block_columns,
        })
    }
}

/// Templates per select span, built on a select's first use. Queries whose
/// selectors read the same span and window share one; a selector that reads
/// another (a `[1m]` window, `@`, `offset`) gets its own rather than samples
/// cut for someone else's window. Every series count shares the library, so
/// the large shapes do not each hold a copy of the same few hundred MB.
#[derive(Debug)]
pub struct Library {
    group: usize,
    block_ms: i64,
    grids: Mutex<HashMap<(Grid, bool), Arc<Templates>>>,
}

impl Library {
    pub fn new(group: usize, block_ms: i64) -> Arc<Self> {
        Arc::new(Self {
            group,
            block_ms,
            grids: Mutex::default(),
        })
    }

    pub fn grid(&self, hints: &SelectHints) -> Grid {
        Grid {
            start_ms: hints.start_ms,
            end_ms: hints.end_ms,
            window_ms: hints.window_ms,
            block_ms: self.block_ms,
        }
    }

    /// Built under the lock, so a binary query's two selects wait for one
    /// build instead of racing two.
    fn templates(&self, hints: &SelectHints, native: bool) -> Arc<Templates> {
        let key = (self.grid(hints), native);
        let mut grids = self.grids.lock().unwrap();
        grids
            .entry(key)
            .or_insert_with(|| Templates::new(key.0, self.group, native))
            .clone()
    }
}

#[derive(Debug)]
struct Pool {
    library: Arc<Library>,
    /// `[partition][template]`: the IDs of that template in that partition.
    ids: Vec<Vec<Vec<u64>>>,
    /// Indexed by ID; every instance value fits a 12-byte inline view.
    instance_views: Vec<u128>,
    /// Logical bytes ingested, including reach-back and repeated selects.
    emitted_bytes: AtomicU64,
}

/// The production-scale source. Construction builds the per-series IDs and
/// instance views; `select` and execution only slice them and the shared
/// [`Templates`].
#[derive(Debug, Clone)]
pub struct Scale(Arc<Pool>);

impl Scale {
    pub fn new(library: &Arc<Library>, series: usize, partitions: usize) -> Self {
        let mut ids = vec![vec![Vec::new(); TEMPLATES]; partitions];
        for id in 0..series as u64 {
            ids[id as usize % partitions][template_of(id)].push(id);
        }
        let instance_views = (0..series as u64)
            .map(|id| {
                let s = instance_of(id);
                assert!(s.len() <= 12, "instance values stay inline");
                make_view(s.as_bytes(), 0, 0)
            })
            .collect();
        Self(Arc::new(Pool {
            library: library.clone(),
            ids,
            instance_views,
            emitted_bytes: AtomicU64::new(0),
        }))
    }

    /// Rows and samples one full select with these hints emits.
    pub fn totals(&self, hints: &SelectHints) -> (u64, u64) {
        let templates = self.0.library.templates(hints, false);
        let (mut rows, mut samples) = (0u64, 0u64);
        for (t, per_block) in templates.slabs.iter().enumerate() {
            let count: u64 = self.0.ids.iter().map(|p| p[t].len() as u64).sum();
            rows += count * per_block.iter().map(|s| s.chunks as u64).sum::<u64>();
            samples += count * per_block.iter().map(|s| s.samples as u64).sum::<u64>();
        }
        (rows, samples)
    }

    pub fn emitted_bytes(&self) -> u64 {
        self.0.emitted_bytes.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl SeriesSource for Scale {
    /// Only the two unfiltered benchmark metrics have backing slabs.
    async fn select(
        &self,
        _state: &dyn Session,
        matchers: &[LabelMatcher],
        hints: SelectHints,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let metric = matchers.first().map_or(METRIC, |m| m.value.as_str());
        assert!(
            matches!(metric, METRIC | NATIVE_METRIC)
                && matchers
                    .iter()
                    .all(|m| m.name == "__name__" && m.op == MatchOp::Equal && m.value == metric),
            "unsupported benchmark selector: {matchers:?}"
        );
        let t = self.0.library.templates(&hints, metric == NATIVE_METRIC);
        let parts = (0..self.0.ids.len())
            .map(|p| {
                Arc::new(Partition {
                    pool: self.0.clone(),
                    t: t.clone(),
                    index: p,
                }) as Arc<dyn PartitionStream>
            })
            .collect();
        Ok(Arc::new(StreamingTableExec::try_new(
            t.schema.clone(),
            parts,
            None,
            [],
            false,
            None,
        )?))
    }
}

#[derive(Debug)]
struct Partition {
    pool: Arc<Pool>,
    t: Arc<Templates>,
    index: usize,
}

impl PartitionStream for Partition {
    fn schema(&self) -> &SchemaRef {
        &self.t.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let pool = self.pool.clone();
        let t = self.t.clone();
        let p = self.index;
        let group = t.group;
        // Block-major, then template, then groups of that template's IDs.
        let batches = (0..t.blocks.len()).flat_map(move |b| {
            let (pool, t) = (pool.clone(), t.clone());
            (0..TEMPLATES).flat_map(move |k| {
                let (pool, t) = (pool.clone(), t.clone());
                let groups = if t.slabs[k % t.slabs.len()][b].chunks == 0 {
                    0
                } else {
                    pool.ids[p][k].len().div_ceil(group)
                };
                (0..groups).map(move |g| {
                    let ids = &pool.ids[p][k];
                    pool.batch(&t, b, k, &ids[g * group..((g + 1) * group).min(ids.len())])
                })
            })
        });
        Box::pin(RecordBatchStreamAdapter::new(
            self.t.schema.clone(),
            futures::stream::iter(batches),
        ))
    }
}

impl Pool {
    fn batch(&self, tm: &Templates, b: usize, t: usize, ids: &[u64]) -> Result<RecordBatch> {
        let slab = &tm.slabs[t % tm.slabs.len()][b];
        let rows = ids.len() * slab.chunks;
        let bytes = if tm.empty_floats.is_some() {
            HISTOGRAM_BYTES
        } else {
            16
        };
        self.emitted_bytes
            .fetch_add((ids.len() * slab.samples) as u64 * bytes, Ordering::Relaxed);
        let samples = ListArray::try_new(
            tm.item.clone(),
            slab.offsets.slice(0, rows),
            slab.entries.clone(),
            None,
        )?;
        // Keep IDs unique across the two metrics even when both are
        // selected by one expression with identical instance labels.
        let metric_bit = u64::from(tm.empty_floats.is_some()) << 63;
        let mut views = Vec::with_capacity(rows);
        let mut series = Vec::with_capacity(rows);
        for &id in ids {
            for _ in 0..slab.chunks {
                views.push(self.instance_views[id as usize]);
                series.push(id | metric_bit);
            }
        }
        let instance =
            StringViewArray::try_new(ScalarBuffer::from(views), Vec::<Buffer>::new(), None)?;
        let labels = StructArray::try_new(
            tm.label_fields.clone(),
            vec![
                Arc::new(tm.names.slice(0, rows)),
                Arc::new(instance),
                Arc::new(tm.jobs[t % JOBS].slice(0, rows)),
            ],
            None,
        )?;
        let [start, end] = &tm.block_columns[b];
        let samples: ArrayRef = Arc::new(samples);
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(tm.schema.fields().len());
        columns.push(Arc::new(labels));
        let histograms = if let Some(empty) = &tm.empty_floats {
            columns.push(Arc::new(empty.slice(0, rows)));
            Some(samples)
        } else {
            columns.push(samples);
            None
        };
        columns.push(start.slice(0, rows));
        columns.push(end.slice(0, rows));
        columns.extend(histograms);
        columns.push(Arc::new(UInt64Array::from(series)));
        Ok(RecordBatch::try_new(tm.schema.clone(), columns)?)
    }
}
