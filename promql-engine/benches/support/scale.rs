//! A streaming [`SeriesSource`] for production-scale queries: millions of
//! series over a day, far more than `MemorySeriesSource` could hold.
//!
//! The bench must time the engine, not this generator, so nearly every byte a
//! batch carries is built once, before any query runs. Each of [`TEMPLATES`]
//! series templates is a full timeline: 15s scrapes with a per-template phase
//! and per-sample jitter, a counter that resets, and for a quarter of the
//! jobs' templates a scrape gap longer than the 5m window. A series takes the
//! template chosen by a hash of its ID.
//!
//! A batch's `samples` column must be zero-copy, but Arrow list offsets only
//! ascend, so rows of several series cannot all point into one copy of their
//! template. Instead each template keeps, per block, `group` back-to-back
//! copies of its block span (a [`Slab`]), and a batch holds up to `group`
//! series of one template in one block: its `samples` column is the slab's
//! entries behind an `Arc` with a slice of the slab's precomputed offsets.
//! `__name__`, `job` and both block columns are slices of precomputed arrays
//! too, the name built once per select. Only `series_id` and `instance`, the values that make a series itself,
//! are built per batch, from precomputed views.
//!
//! [`Layout`] says where `__name__` travels: as a field of `labels`, as the
//! contract has it, or as a top-level `__name__` column beside `labels`, as a
//! columnar store would keep a sorted, run-length-encoded name. The metric
//! name comes from the selector's `__name__` matcher, so two selectors see
//! two metrics over the same series, and a regex selects two names that
//! alternate by template.
//!
//! The source follows `docs/series-source.md`: blocks cut the window-end
//! domain at multiples of `block_ms` as `MemorySeriesSource::blocks` does,
//! each block carries its window of reach-back, and a series' samples come as
//! chunks on its absolute 120-sample grid, as a Prometheus head cuts them.
//! Within a block a series' chunks are contiguous; between series the order
//! follows templates, not labels or IDs.

use std::sync::Arc;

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
use promql_engine::series::{labels_type, sample_fields, sample_item, schema, Block, SERIES_ID};
use promql_engine::{SelectHints, SeriesSource};
use promql_parser::ast::{LabelMatcher, MatchOp};

pub const METRIC: &str = "http_requests_total";
/// The second metric a regex selects, on odd templates.
pub const ERRORS: &str = "http_errors_total";
pub const TEMPLATES: usize = 64;
/// `job` is the template modulo this, so every job mixes four templates.
pub const JOBS: usize = 16;
pub const SCRAPE_MS: i64 = 15_000;
/// Samples per chunk, as Prometheus's head cuts them.
pub const CHUNK: usize = 120;
const NAME: &str = "__name__";

/// Where a batch carries `__name__`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// A field of `labels`, as `docs/series-source.md` specifies.
    Labels,
    /// A top-level `__name__: Utf8View` column; `labels` holds the rest.
    Column,
}

impl Layout {
    pub fn as_str(self) -> &'static str {
        match self {
            Layout::Labels => "labels",
            Layout::Column => "column",
        }
    }
}

/// The one select this source answers: the query planner widens a range
/// query's start by the window, so `start_ms` is the first step minus it.
#[derive(Debug, Clone, Copy)]
pub struct Grid {
    pub start_ms: i64,
    pub end_ms: i64,
    pub window_ms: i64,
    pub block_ms: i64,
}

#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub series: usize,
    /// Series per batch, and copies per slab.
    pub group: usize,
    pub partitions: usize,
    pub grid: Grid,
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
    fn new(ts: &[i64], vs: &[f64], first: usize, group: usize) -> Self {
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
        let entries = StructArray::new(
            sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts.repeat(group))),
                Arc::new(Float64Array::from(vs.repeat(group))),
            ],
            None,
        );
        Self {
            entries: Arc::new(entries),
            offsets: OffsetBuffer::new(offsets.into()),
            chunks,
            samples: n,
        }
    }
}

#[derive(Debug)]
struct Pool {
    shape: Shape,
    /// `[Layout as usize]`.
    schemas: [SchemaRef; 2],
    label_fields: [Fields; 2],
    item: FieldRef,
    blocks: Vec<Block>,
    /// `[template][block]`.
    slabs: Vec<Vec<Slab>>,
    /// `[partition][template]`: the IDs of that template in that partition.
    ids: Vec<Vec<Vec<u64>>>,
    /// Indexed by ID; every instance value fits a 12-byte inline view.
    instance_views: Vec<u128>,
    /// Rows the longest batch has: every shared column is this long.
    max_rows: usize,
    /// `[job]`.
    jobs: Vec<StringViewArray>,
    /// `[block]`: start and end columns.
    block_columns: Vec<[ArrayRef; 2]>,
    rows: u64,
    samples: u64,
}

/// The production-scale source. Construction builds everything a batch
/// shares; `select` and execution only slice it. Both layouts share one
/// pool, so comparing them costs no second copy of the slabs.
#[derive(Debug, Clone)]
pub struct Scale(Arc<Pool>, Layout);

impl Scale {
    pub fn new(shape: Shape) -> Self {
        let grid = shape.grid;
        let layout = |layout: Layout| {
            let names: Vec<String> = match layout {
                Layout::Labels => vec![NAME.into(), "instance".into(), "job".into()],
                Layout::Column => vec!["instance".into(), "job".into()],
            };
            let base = schema(&names);
            let mut fields = base.fields().to_vec();
            if layout == Layout::Column {
                fields.push(Arc::new(Field::new(NAME, DataType::Utf8View, false)));
            }
            fields.push(Arc::new(Field::new(SERIES_ID, DataType::UInt64, false)));
            let schema = Arc::new(Schema::new_with_metadata(fields, base.metadata().clone()));
            let DataType::Struct(label_fields) = labels_type(&names) else {
                unreachable!("labels are a struct")
            };
            (schema, label_fields)
        };
        let (labels_schema, labels_fields) = layout(Layout::Labels);
        let (column_schema, column_fields) = layout(Layout::Column);

        let blocks = blocks(&grid);
        let slabs: Vec<Vec<Slab>> = (0..TEMPLATES)
            .map(|t| {
                let (ts, vs) = timeline(t, &grid);
                blocks
                    .iter()
                    .map(|block| {
                        let lo = (block.start_ms - grid.window_ms).max(grid.start_ms);
                        let hi = (block.end_ms - 1).min(grid.end_ms);
                        let a = ts.partition_point(|&x| x < lo);
                        let b = ts.partition_point(|&x| x <= hi);
                        Slab::new(&ts[a..b], &vs[a..b], a, shape.group)
                    })
                    .collect()
            })
            .collect();

        let mut ids = vec![vec![Vec::new(); TEMPLATES]; shape.partitions];
        for id in 0..shape.series as u64 {
            ids[id as usize % shape.partitions][template_of(id)].push(id);
        }
        let instance_views = (0..shape.series as u64)
            .map(|id| {
                let s = instance_of(id);
                assert!(s.len() <= 12, "instance values stay inline");
                make_view(s.as_bytes(), 0, 0)
            })
            .collect();

        let max_rows = shape.group * slabs.iter().flatten().map(|s| s.chunks).max().unwrap_or(0);
        let jobs = (0..JOBS)
            .map(|j| StringViewArray::from(vec![job_of(j); max_rows]))
            .collect();
        let block_columns = blocks.iter().map(|b| b.columns(max_rows)).collect();

        let mut rows = 0u64;
        let mut samples = 0u64;
        for (t, per_block) in slabs.iter().enumerate() {
            let count: u64 = ids.iter().map(|p| p[t].len() as u64).sum();
            rows += count * per_block.iter().map(|s| s.chunks as u64).sum::<u64>();
            samples += count * per_block.iter().map(|s| s.samples as u64).sum::<u64>();
        }

        Self(
            Arc::new(Pool {
                shape,
                schemas: [labels_schema, column_schema],
                label_fields: [labels_fields, column_fields],
                item: sample_item(),
                blocks,
                slabs,
                ids,
                instance_views,
                max_rows,
                jobs,
                block_columns,
                rows,
                samples,
            }),
            Layout::Labels,
        )
    }

    /// The same series and samples, with `__name__` where `layout` puts it.
    pub fn with_layout(&self, layout: Layout) -> Self {
        Self(self.0.clone(), layout)
    }

    /// Rows one full select emits.
    pub fn rows(&self) -> u64 {
        self.0.rows
    }

    /// Samples one full select emits, reach-back repeats included: what the
    /// engine ingests.
    pub fn samples(&self) -> u64 {
        self.0.samples
    }
}

/// Each template's metric name for this select: the `__name__` equality
/// matcher's value, or for a regex [`METRIC`] on even templates and
/// [`ERRORS`] on odd ones, both of which the regex must match. Every series
/// is selected either way, so `rows` and `samples` hold for any select.
fn metric_names(matchers: &[LabelMatcher]) -> Vec<String> {
    let m = matchers
        .iter()
        .find(|m| m.name == NAME)
        .expect("the bench selects by metric name");
    (0..TEMPLATES)
        .map(|t| match m.op {
            MatchOp::Equal => m.value.clone(),
            MatchOp::RegexEqual => {
                let re = regex::Regex::new(&format!("^(?s:{})$", m.value)).unwrap();
                let name = [METRIC, ERRORS][t % 2];
                assert!(re.is_match(name), "{} must select {name}", m.value);
                name.to_string()
            }
            _ => panic!("unsupported name matcher {m}"),
        })
        .collect()
}

#[async_trait]
impl SeriesSource for Scale {
    async fn select(
        &self,
        _state: &dyn Session,
        matchers: &[LabelMatcher],
        hints: SelectHints,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let grid = self.0.shape.grid;
        assert!(
            (hints.start_ms, hints.end_ms, hints.window_ms)
                == (grid.start_ms, grid.end_ms, grid.window_ms),
            "the slabs are cut for one select: {grid:?}, got {hints:?}"
        );
        // One shared column per template, sliced per batch like `job`.
        let names: Arc<Vec<StringViewArray>> = Arc::new(
            metric_names(matchers)
                .into_iter()
                .map(|n| StringViewArray::from(vec![n; self.0.max_rows]))
                .collect(),
        );
        let parts = (0..self.0.shape.partitions)
            .map(|p| {
                Arc::new(Partition {
                    pool: self.0.clone(),
                    layout: self.1,
                    names: names.clone(),
                    index: p,
                }) as Arc<dyn PartitionStream>
            })
            .collect();
        Ok(Arc::new(StreamingTableExec::try_new(
            self.0.schemas[self.1 as usize].clone(),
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
    layout: Layout,
    /// `[template]`: this select's metric name.
    names: Arc<Vec<StringViewArray>>,
    index: usize,
}

impl PartitionStream for Partition {
    fn schema(&self) -> &SchemaRef {
        &self.pool.schemas[self.layout as usize]
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let pool = self.pool.clone();
        let names = self.names.clone();
        let layout = self.layout;
        let p = self.index;
        let group = pool.shape.group;
        // Block-major, then template, then groups of that template's IDs.
        let batches = (0..pool.blocks.len()).flat_map(move |b| {
            let pool = pool.clone();
            let names = names.clone();
            (0..TEMPLATES).flat_map(move |t| {
                let pool = pool.clone();
                let names = names.clone();
                let groups = if pool.slabs[t][b].chunks == 0 {
                    0
                } else {
                    pool.ids[p][t].len().div_ceil(group)
                };
                (0..groups).map(move |g| {
                    let ids = &pool.ids[p][t];
                    let ids = &ids[g * group..((g + 1) * group).min(ids.len())];
                    pool.batch(layout, b, t, &names[t], ids)
                })
            })
        });
        Box::pin(RecordBatchStreamAdapter::new(
            self.schema().clone(),
            futures::stream::iter(batches),
        ))
    }
}

impl Pool {
    fn batch(
        &self,
        layout: Layout,
        b: usize,
        t: usize,
        name: &StringViewArray,
        ids: &[u64],
    ) -> Result<RecordBatch> {
        let slab = &self.slabs[t][b];
        let rows = ids.len() * slab.chunks;
        let samples = ListArray::try_new(
            self.item.clone(),
            slab.offsets.slice(0, rows),
            slab.entries.clone(),
            None,
        )?;
        let mut views = Vec::with_capacity(rows);
        let mut series = Vec::with_capacity(rows);
        for &id in ids {
            for _ in 0..slab.chunks {
                views.push(self.instance_views[id as usize]);
                series.push(id);
            }
        }
        let instance =
            StringViewArray::try_new(ScalarBuffer::from(views), Vec::<Buffer>::new(), None)?;
        let name: ArrayRef = Arc::new(name.slice(0, rows));
        let job: ArrayRef = Arc::new(self.jobs[t % JOBS].slice(0, rows));
        let labels = match layout {
            Layout::Labels => vec![name.clone(), Arc::new(instance), job],
            Layout::Column => vec![Arc::new(instance), job],
        };
        let labels =
            StructArray::try_new(self.label_fields[layout as usize].clone(), labels, None)?;
        let [start, end] = &self.block_columns[b];
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(labels),
            Arc::new(samples),
            start.slice(0, rows),
            end.slice(0, rows),
        ];
        if layout == Layout::Column {
            columns.push(name);
        }
        columns.push(Arc::new(UInt64Array::from(series)));
        Ok(RecordBatch::try_new(
            self.schemas[layout as usize].clone(),
            columns,
        )?)
    }
}
