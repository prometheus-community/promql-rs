# promql-engine benchmarks

The benchmark targets measure different parts of query evaluation:

- [`kernels.rs`](kernels.rs) times numerical kernels, accumulators, and
  preplanned series evaluation.
- [`engine.rs`](engine.rs) times whole queries and preplanned DataFusion execution.
- [`go_compare.rs`](go_compare.rs) mirrors upstream Prometheus's
  `promql/bench_test.go` (`BenchmarkRangeQuery`, `BenchmarkJoinQuery`, and the
  `group_left` cases of `BenchmarkInfoFunction` at `83962c35`), plus high-series
  scaling (`BenchmarkHighCardQuery` across `1k`, `10k`, and `100k` series per
  metric), with matching `benchfmt` names and `pkg` header so
  `benchstat go.txt rust.txt` compares both engines side-by-side
  (`promql-parser/benches/go_compare.rs` does the same for `BenchmarkParser`).
- [`engine.rs`](engine.rs)'s `EngineQuery` times the queries of
  [`queries.toml`](queries.toml), one per evaluation path in the engine, with
  input from the streaming source in [`support/scale.rs`](support/scale.rs).
  `mise run bench-engine` runs every entry at 10k series over 24h at a 5m step;
  name entries (`rate,sum_by_job`) or a one-off `name=expr` to run only those,
  and `--series 10,100k,2M`, `--range` and `--step` to change the size. Each
  series count has a `source=drain` case that pulls the batches of a `[5m]`
  select without a query, so the generator's share of a query's time reads off
  directly; it should stay near one percent. `mise run bench-engine native_rate`
  measures `histogram_count(rate(http_request_duration_seconds[5m]))` with
  the same series, range, step and CPU controls. `MB/s` counts 16 bytes per
  float or 205 bytes per 20-bucket native histogram, excluding spans and
  list offsets. A `# … peak pool` line just above each
  query case's result gives the DataFusion memory pool's high water. A
  duration `-benchtime` prints extra peak lines during calibration.
  `--cpu` sets source partitions, runtime workers and DataFusion partitions
  alike, half the cores by default; the `-N` suffix records it, and benchstat
  only compares cases of equal width.
  A query path the catalog misses gets an entry there, with the plan text
  that `tests/bench_queries.rs` checks it reaches.
- [`memory.rs`](memory.rs) measures heap use for individual queries, not
  execution time.

`EngineHistogram` in `engine.rs` runs native histogram queries end to end over
1000 series of 300 histograms with 20 buckets each. `EngineHistogramFloats`
runs float queries twice, over a store of floats and over one where one more
series of the metric is a histogram, so that the selection has a `histograms`
column: compare the two `store=` values of one query to see what a float
series pays for sharing a selection with histograms.

The selector and `quantile` cases isolate selection and borrowed bucket reads
from `rate_5m`. `fraction`, `stddev`, `resets_5m` and `sum_by_route` exercise
other readers on the same fixture. Each timing case checks its result type
and sample count before timing. The heap cases use the same input and range:
the last hour at a 30-second step, with 121 evaluations per output series.

```sh
mise run bench -p promql-engine --bench engine -- -- \
  -bench '^BenchmarkEngineHistogram/query=' -benchtime 1s -count 6 -cpu 4 -benchmem
mise run bench -p promql-engine --bench memory -- -- native_histogram
mise run bench -p promql-histogram --bench histogram -- -- \
  -bench '^BenchmarkHistogram' -benchtime 1s -count 6 -cpu 2 -benchmem
```

The source files define benchmark IDs, fixture sizes, query grids, and setup.
Their module comments describe the measurement boundaries.
[Compare benchmark revisions](compare.md) covers baselines and profiles.

## Measurement boundaries

Measurements include different costs depending on the execution path:

| Path | Included | Excluded |
|---|---|---|
| Whole query | Parsing, source selection, planning, execution, and API result processing | Runtime, engine, and stored-input construction |
| Logical planning | Parsing, source selection, and logical planning | Physical planning and execution |
| Raw preplanned execution | State reset, stream creation, execution, output construction, and output drain | Planning and API result processing |
| Prepared API execution | State reset, execution, validation, ordering, and collection | Planning and source selection |

API result processing includes schema validation, empty-row removal,
duplicate-label checks, and result ordering. Raw execution does not perform
those steps. Source generation can also be measured when a fixture generates
chunks as the consumer polls them. Each benchmark defines its setup boundary.

Resident memory cases keep the collected result during the peak and held-memory
readings. Streamed cases drain output and retain at most the current output
batch in the consumer. Streamed output does not imply that input is also
generated on demand.

## Heap accounting

The memory benchmark reports distinct quantities. None is RSS or a DataFusion
reservation.

### Logical payload

Logical payload counts visible float pairs, native histogram scalars, spans,
buckets, custom bounds and UTF-8 label value bytes.
A label repeated on separate rows counts once per occurrence. Offsets, views,
block columns, spare capacity, and headers are excluded.

Streamed cases accumulate total payload processed, not simultaneously retained
results. `largest logical batch` uses the same payload definition.

### Unique retained Arrow capacity

This reading counts result buffer capacities, including offsets, views,
validity buffers, and hidden portions of slices. Buffers are deduplicated by
their base address across the held result. A retained buffer can also belong
to the source, so retained capacity is not exclusive ownership.

The buffer walk runs after allocator readings to exclude its accounting
allocations from query peaks. Schemas, headers, `Arc` control blocks, and `Vec`
overhead are excluded. External buffers without a reported capacity appear
in `external owners`, without an estimated byte count.

Streamed consumers retain no result buffers after the drain. They keep no
address set across batches because allocators can reuse addresses.

### Allocator readings

The allocator reports requested allocation sizes, not size-class overhead:

| Reading | Meaning |
|---|---|
| `process baseline` | All live allocations before the query, including the runtime, engine, resident input, and fixture metadata. |
| `incremental peak` | Maximum live bytes during the query minus the baseline. Includes planning and streamed source generation. |
| `held after` | Live-byte growth on return, with resident results held and before accounting or profile helpers run. |
| `allocation calls` | Successful `alloc`, `alloc_zeroed`, and `realloc` calls. |
| `requested traffic` | Full requested sizes for those calls. A reallocation counts its new size even when it stays in place. |

Allocation traffic is neither bytes copied nor unique retained bytes.
[`support/result_memory.rs`](support/result_memory.rs) defines payload and
buffer accounting. [`support/counting.rs`](support/counting.rs) defines the
allocator readings.

DataFusion reservations estimate accounted memory at executor checkpoints.
Reservation peaks can differ from allocator peaks. Reservations do not promise
preallocation or establish a hard heap bound.

## Measurement limits

A timing difference isolates one cost only when the compared fixtures differ
in that cost alone. Renamed IDs, changed input shapes, or different result
retention can invalidate a comparison. The fixture code is the source for
those details, not historical measurements.

The suite does not establish a general window-only memory bound, count bytes
copied, or prove bounds on scheduling delays or cancellation. Those claims need
capacity tests, allocation attribution, and scheduler integration tests.

## CPU and heap profiles

Timing benchmarks link `benchfmt` with the `pprof` feature. Passing
`-cpuprofile <path>` writes a gzipped pprof CPU profile sampled during the
timed `keep_running` window. Passing `-memprofile <path>`, with optional
`-memprofilerate <bytes>` defaulting to 524288, writes a sampled allocation
profile of `alloc_objects` and `alloc_space` without skewing `B/op` or
`allocs/op`. Collect profiles separately from `benchstat` timing baselines
because in-window sampling and stack unwinding still add overhead to `ns/op`.
Multi-threaded benchmarks in [`engine.rs`](engine.rs) and
[`go_compare.rs`](go_compare.rs) use `benchfmt::ProcessAlloc` instead of
`benchfmt::CountingAlloc` so `B/op` and `allocs/op` include Tokio worker
threads.

The memory benchmark's `heap-profile` feature adds jemalloc profiling for live
retained heap (`inuse_space`), and `MEMORY_HEAP_DIR` selects the output
directory. Resident cases capture the heap with the result held. Streamed cases
capture the output-batch observation with the most live bytes. That observation
can miss an earlier peak during evaluation.

Heap symbolization caches debug information after the first dump. Later cases
in the same process include that memory in their readings. The
[comparison guide](compare.md) runs each heap-profile case in a separate process.
