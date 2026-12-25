# The engine

Companion to [`series-source.md`](series-source.md), which fixes what a store
hands us. Evaluation folds chunks for **one current identity per partition**,
rather than assembling every selected series. The source contract makes one
identity's chunks contiguous within each logical time block. Numerical history
follows the window's sample high water plus a bounded ingestion allowance,
independent of raw chunk length.

## Lineage

Prometheus never materialises a series. `storage.BufferedSeriesIterator` keeps
a ring buffer of the lookback delta (`storage/buffer.go:26-36`),
`matrixIterSlice` walks timestamps and a reused sample slice rather than a
series object (`promql/engine.go:2727-2886`), and
`populateWithDelSeriesIterator` makes chunk boundaries invisible to evaluation
(`tsdb/querier.go:759-791`). Memory depends on the window and identities in
flight, not the age of a series.

Thanos's proxy merges chunk descriptors, not samples
(`pkg/store/proxy_merge.go:145-188`). Its engine likewise uses a per-series ring
buffer, but opening one for every selected series retains cardinality-sized
state (`promql-engine/docs/architecture.md:198-213` there). Our source contract
moves assembly to the store that already knows chunk identities. DataFusion
provides streams of Arrow `RecordBatch`es; every operator consumes and emits
that shape, and a series remains a row from store to result.

The spec is Prometheus at 83962c35, recorded in
`promql-conformance/testdata/prometheus/UPSTREAM.md`, not a local checkout's
HEAD. Kernel comments name the functions they port.

## The evaluation boundary

Each selector issues one `SeriesSource::select` over the query range, widened
by its window and shifted by `offset` or `@`, as Prometheus's
`getTimeRangesForSelector` widens select hints. The source returns an
execution-ready `Arc<dyn ExecutionPlan>`. IDs are mandatory UInt64 or
positive-width FixedSizeBinary, one-to-one with full raw identity. Within each block, an ID's
chunks are consecutive, chronological and partition-colocated; that ID may
recur in later blocks. Order between IDs is unspecified.

`SelectorTable` presents the selection as a `TableScan`. `SeriesSetExec` is a
protected physical leaf over the completed source plan. Outer optimization
cannot remove source-internal merges/exchanges that establish co-location and
chronology. Resetting this leaf also resets the private source plan. The
physical explanation renders that private plan explicitly, while generic
DataFusion visitors stop at the leaf; native source metrics remain accessible
through `SeriesSetExec::source_plan()`.

Selectors and range functions share one typed `SeriesEval` logical boundary
(`series_eval.rs`). It carries a `buffer::Kernel` and `Params`: step grid,
window and modifiers. The extension planner always constructs
`series_eval::exec::SeriesEvalExec`. It ports `evalVectorSelector`,
`rangeEvalTimestampFunctionOverVectorSelector` and `matrixIterSlice` in
Prometheus `promql/engine.go`. Shared execution helpers live in
`series_eval/state.rs`. All supported ID encodings use the same executor;
selectors and range functions are not DataFusion aggregate UDFs.

A top-level range selector in an instant query is different: `matrix::Window`
filters each chunk's referenced sample span and retains the samples' own
timestamps, after Prometheus's `matrixSelector`. It does not evaluate a step grid
or pass through `SeriesEval`; `series::coalesce` joins its evaluated result rows.

Evaluation can prune raw label fields, but always needs the available sample columns, both block edges and ID.
The evaluator emits the requested subset of `labels, floats, block_start, block_end` (plus `histograms` for histogram-producing kernels)
in canonical order; `ProjectionExec` handles computations, aliases and reordering.
Predicates and limits stay above evaluation: a raw chunk is not a result row.

A scalar UDF over `floats` cannot implement range evaluation here. It sees
only one chunk, not all chunks needed by a window. Concatenating a whole series
in the store to satisfy that signature merely moves the unbounded copy down
one layer. The typed evaluator folds chunks directly, retaining numerical
history separately from the source batch. Its current allocation limits are
described below.

## Blocks and transitions

The store cuts time and stamps every row with `block_start` and `block_end`.
All partitions of a selection share those edges. A block answers only steps
whose window end, `t − offset` or `@ − offset`, lies in `[block_start, block_end)`. Its
reach-back samples before `block_start` feed windows, not previous steps.
`SelectHints.window_ms` tells the store how much reach-back to include at each
edge. Each block answers independently; no per-series numerical state crosses
its edge.

`anchored` and `smoothed` read samples outside the window, and those
samples come from the same block. `Params.reach` says how far a step reads
before and after its window. A step's read end, its window end plus the
forward reach, picks its block, and `window_ms` covers the window and both
reaches. A smoothed step near a block's end therefore moves to the next
block, whose reach-back holds the samples on both sides of it. Keyed on the
window end, the samples after it would be in a block that never sees this
step. The buffer's edges, readiness and retirement follow the same read
window.

The executor learns a block's bounds from its first row and holds one current
ID, owned labels and fold. It finishes that fold at an ID change, block change
or EOF. A pending input cursor retains the next unconsumed row while ordinary
completed output fills or waits for its consumer. The next ID is not opened
merely to drain the old one. Output batches have row/sample budgets, except
for one indivisible oversized result row, and downstream demand provides
backpressure. A 32,768-unit poll budget covers ingestion, window-edge movement,
sweep queue pops and evaluated steps. Input and close cursors survive a yield,
including an ID/block transition or EOF. An individual range value calculation
remains indivisible and is charged afterward; this is not wall-clock preemption. There is
no per-block identity map or seen-ID set: source ordering and identity are
trusted, not revalidated on every chunk.

**Batch boundaries mean nothing.** Chunks can span any number of batches and
a series can finish mid-batch. Empty batches do not close it. The current fold
consumes chunks in arrival order; ID/block transitions, not batch boundaries,
decide its lifetime. A whole-series source is the one-block, one-chunk case,
still with mandatory IDs.

An upper `sum by (…)` uses native `AggregateExec` (`aggregate.rs`). Its keys
lead with the block, and each group allocates lanes over its evaluated
span, not unconditionally over the query grid. Block-prefix ordering lets
completed groups emit once all source partitions have passed the block;
native batching and spill can still retain state for multiple blocks. Two
selectors may cut different edges, especially under offsets. Their vector
matching uses evaluated steps, not raw block/ID keys;
existing whole-grid binary matching is not changed by this evaluator work.
[`engine-blocks.md`](engine-blocks.md) walks numerical block edges.

## Kernel state

A kernel reduces one step's window to a value: `range::evaluate` for a range
function, or the instant selector's last eligible sample. The native lane
kernels of `aggregate.rs` combine evaluated per-step partials and are separate.
`buffer::BufferedSeriesIterator`, after Prometheus's
`storage.BufferedSeriesIterator`, owns mutable cursors/history and borrows an
immutable block-local `EvalContext` containing kernel, parameters and cached
step count. One context serves the block; only one fold is open per partition.

Range functions and multi-step selectors retain one window buffer for the
current identity. A one-step selector instead keeps the latest eligible
sample's timestamp and original value, including stale bits, without
sample-history allocation. `timestamp()` checks that original value for
staleness before converting its timestamp; output points still carry the
evaluation step's timestamp.

History owns copied samples, not Arrow slices that would pin the batch's
child buffers, including other series. Ingestion admits at most 256 samples
before checking ready steps and retiring history. Dead prefixes and samples
past the last window end are skipped. With empty history and no range stale
markers or `@`, that bounded slice can be evaluated while borrowed; only its
reachable suffix is copied if more work remains. Stale-containing and second
chunks use the same bounded allowance rather than whole-chunk appends.

A step evaluates as soon as its window cannot change, when its end is at or
before the readiness watermark. An allowance ending inside an equal-timestamp
run cannot finalize that timestamp prematurely. At close, remaining steps drain
under the same work budget. Without eager evaluation, a long one-block source
would accumulate an entire history before its first answer.

History drops samples no later window reaches once at least half its buffer
can retire, following Prometheus's `ReduceDelta` (`storage/buffer.go:67-70`).
`rate`, `increase`, `min_over_time` and `max_over_time` carry a `Sweep` across
steps: counter resets or extremum candidates use absolute sample ordinals, so
trimming the front does not rewrite them. Each step costs the samples entering
and leaving its window, rather than refolding every sample for every lane.
Other functions refold through `range::evaluate`; order-dependent functions
read already chronological history. `anchored` and `smoothed` kernels refold
through `extended::evaluate` without a `Sweep`, because `extendedRate` keeps
no running sum to replay. Each step rereads its whole read window, and
`extended_rate` is about half the CPU of `rate(x[5m] anchored)` over an hour
of 1000 series.

`offset` and `@` move window ends, which determine the answering block. Under
`@`, every step shares one pinned sample window, so one block answers the
whole grid and samples outside that window are not copied. Ordinary range
kernels (`rate`, `*_over_time`, …) reduce that window once and repeat the
value (including an absent result) under the step budget. `predict_linear`
keeps the pinned samples but re-folds at each evaluation timestamp: upstream
anchors the regression on `enh.Ts`, which still moves with the step when `@`
has fixed the window. Overlap is another reason chunks cannot be evaluated
independently and their answers combined.

**Overlap.** Within a block, samples at or before the last timestamp already
seen for the identity are skipped: first chunk wins, following Thanos's
`chunkSeriesIterator` (`pkg/query/iter.go:277-281`). A stale marker claims its
timestamp before range evaluation filters it. The next block starts afresh
because reach-back repeats samples intentionally. Prometheus's block merge
instead unions samples and drops only duplicates (`storage/merge.go:653-656`);
they agree on duplicates, not interleaved nonduplicate timestamps.

## Native histograms

A series' samples are floats, native histograms, or both over time. The store
hands the two types over as sibling list columns
([`series-source.md`](series-source.md#sample-types)), and that split holds
between every pair of operators: `floats` is always there, `histograms` only
where the expression below can answer with one. The planner tracks which, so a
query over floats alone has no `histograms` column anywhere, reads no histogram
code, and plans to the plan it had before the column existed. The plan pins
did not move.

Upstream is the same two-sided shape. `promql.Series` keeps `Floats` and
`Histograms` apart, and every function of `promql/functions.go` opens by
asking which it was given. The Thanos engine's `StepVector` carries
`Samples` and `Histograms` side by side for the same reason
(`execution/model/vector.go`), and merges them where this engine does: inside
the window buffer, and nowhere else.

**One fold, one series.** Evaluation is where the two lists become one series
again. A raw row's floats and histograms are pushed into the fold as
alternating chronological runs, each the longest prefix of one list that
precedes the other's next sample; a row of one type is one run, which is the
float path unchanged. The window buffer holds a histogram's `sum` where a
float's value would be, so staleness is the same bits for both and the
readiness, trimming and overlap logic, which read timestamps, did not change.
Beside it is one more vector, the histogram of each buffered sample, empty
until the series shows one. A float series in a selection that also has
histograms asks once per walk whether that vector is empty, and then runs the
loop a float-only selection runs.

A window retains an Arrow entries array and a row index, not a decoded
`FloatHistogram`. `HistogramRef` borrows the scalar fields, split span columns
and bucket slices directly. Selectors gather the chosen entries with Arrow
`interleave`, replacing only their timestamps. Dead prefixes, future tails
and samples superseded before the next lookup do not enter the window.
With a 15 s scrape under a 5 m step a selector skips nineteen of twenty.

The sweeps (`rate`, `increase`, the extrema) fold floats. The first histogram
of a series drops its sweep, and windows refold from the same cursors, so a
histogram `rate` costs the histograms in its window at every step rather than
those entering and leaving it. Consecutive samples of one series nearly always
share a bucket layout, and `promql-histogram` subtracts, adds and compares two
such histograms bucket by bucket; only layouts that differ are reconciled
through maps. Only a window that holds a histogram goes to `mixed::evaluate`, which ports what each
function does once `samples.Histograms` is not empty. That is one of three
things: compute on the histograms (`rate`, `sum_over_time`, `last_over_time`,
`changes`, …), compute on the floats and pass over the histograms
(`max_over_time`, `stddev_over_time`, `deriv`, `predict_linear`), or answer
nothing for a window holding both (`rate`, `sum_over_time`, `avg_over_time`).

**Above evaluation.** Each operator reads the columns it has semantics for:

| operator | histograms |
|---|---|
| `abs` and the other `simpleFloatFunc`s, `clamp*`, `round`, the date functions, `sort`, `sort_desc`, `scalar`, `min`, `max`, `stddev`, `stdvar` | Passed over: the operator reads `floats`, and its output has no `histograms` column. |
| `histogram_count`, `_sum`, `_avg`, `_stddev`, `_stdvar` | One float per histogram, row by row. Count, sum and average read two scalars and no bucket. |
| `histogram_quantile`, `histogram_fraction` | Native histograms row by row. Where the vector can hold a classic bucket, a float with an `le`, it is grouped by every other label instead, and a label set that is both at one step answers nothing. |
| `timestamp`, `count`, `group`, `absent` | A histogram is one more sample: its float is merged into `floats` first. |
| unary minus, `* scalar`, `/ scalar`, `</`, `>/` | One histogram per histogram. |
| `sum`, `avg` | A Kahan sum of histograms per group and step beside the float sum, and nothing for either where a group holds both types at a step. `avg` switches to a running mean where upstream does, when the sum would overflow. |
| vector-to-vector binary operators | Paired by `binary::histograms`, the same grouping as for floats with upstream's `vectorElemBinop` in full. |
| a range selector as an instant query's result | Both lists, filtered by the same window. |

The histogram aggregation and pairing are ordinary accumulators over maps, not
lanes over the step grid: a histogram is buckets behind a pointer either way.
They are planned only where an operand has the column, and that is also what a
float series pays for sharing a selection with histograms: `sum by` over such a
selection runs the histogram sum and the which-steps-held-a-histogram mark
beside the float sum, over lists that are empty.

**Not ported.**

- *Annotations.* Upstream attaches a warning or an info to most of the cases
  above that answer nothing or pass a sample over, and to arithmetic that
  reconciles custom bucket bounds or meets conflicting counter reset hints.
  The engine has no annotation channel for any query, so the values are
  upstream's and the annotations are absent. `promql-histogram` already
  returns the findings (`ArithmeticOutcome`).
- *Operators the engine lacks for floats too:* `topk`, `bottomk`, `quantile`,
  `count_values`, `quantile_over_time`, subqueries, `label_replace`,
  `label_join`, and `scalar()` as an operand. Histograms do not change that.
- *Two native histograms that differ only in `le`* under `histogram_quantile`
  over a vector that also holds classic buckets: the second is passed over.

## Memory and output ownership

Numerical iteration emits `(timestamp, value)` pairs, a value being a float or
a histogram; the executor owns Arrow row boundaries. A fold handed no vectors
keeps empty/singleton float results inline, and larger float results use
compact timestamp/value vectors without list offsets.
Ordinary output builders bulk-append them and finish one row per identity per
block. There is no per-fold Arrow result array.

Within an output batch a finished identity hands its result vectors and owned
label strings, emptied, to the identity that follows it, which fills them in
place: only a result or label value longer than any before it in the batch
allocates. The stream holds nothing between identities, and an identity closed
at a block edge or at the end of the input is freed and uncharged at once.
Before a batch's arrays are charged, the identity under way, sealed or still
being filled, keeps at most twice the samples it holds, none or one going back
inline, and a label string at most twice its value, so one long identity does
not leave its capacity with the batches after it.

Only one identity's numerical history is retained per source partition,
independent of selection cardinality. History and sweep capacity are
**O(H + 256)**, where H is the fold's live-window sample high water (including
stale samples for selectors). Deferred front retirement, adjacent-window
transitions and geometric vector growth add constant factors. Trimming does
not shrink capacity, so this is a high-water bound, not the current window's
length. Raw chunk length and unreachable future tails do not add a capacity
term.
Current evaluated results add **O(steps answered by the block)**; under `@`
this may be the whole query grid. Budgeted ordinary output (with an
oversized-row exception) and the pending input batch/cursor are separate
retained state. Above evaluation, aggregation allocates each group over its
evaluated timestamp span with geometric left headroom, or shared flat lanes
for a one-step grid. Headroom prevents descending inputs from repeatedly
shifting every existing lane; it remains charged in the capacity estimate.
For ordinary block-local input this is
**O(live groups × steps per block)** rather than each group over the whole query
grid. Native DataFusion batching and spill can retain groups from several blocks;
this is not a guarantee of exactly one block of upper state. Result collection
still holds the full answer. These are state bounds, not a claim that arbitrary
source batches, block grids or final answers have a universal byte limit.

When output needs labels, the fold copies their values once per identity in
schema order. It shares field names and metadata without retaining input arrays.
Samples-only output skips that copy.

A single retained histogram can pin the other series in its source batch.
Window memory includes the handles and the retained Arrow buffers, not just
the selected buckets. Repeated picks share a batch owner; the fold and the
output gather can both charge that owner while their lifetimes overlap.
Computed histograms own their result buckets. Once the batch is emitted the
gather releases the source arrays. Source batch size therefore matters even
for short windows.

A DataFusion reservation charges owned ID/label capacities, numerical state,
compact results and output construction. Raw input and canonical output use
Arrow's native size estimates. Finish checkpoints charge result/output storage
while numerical allocations and owned labels still coexist, before releasing
them. Sweep queue capacity counts even when cleared. Exhaustion is an error,
not a spill/resume path. Reservations are checkpoint estimates, not RSS or
preallocation. Cancellation can synchronously destroy remaining current/output
state. One numerical value fold, binary searches, allocation/compaction, Arrow
bulk append/finish and destruction remain indivisible; the work budget is not
a hard elapsed-time bound.

The engine does not use `arrow::compute::concat` to assemble a whole raw series. Arrow list offsets give
O(1) first/last timestamp reads for a chunk, allowing chunks that cannot reach
the first window to be skipped. Empty chunks are forbidden by the source
contract but safely skipped because they have nothing to fold.

## Physical properties and session flags

`SeriesSetExec` and evaluation report the original width as
`UnknownPartitioning(n)` and only `block_start ASC`. ID contiguity is not an
ASC declaration; no label or ID order is fabricated. Co-location does not
prove a DataFusion-compatible hash distribution, group uniqueness or alignment
with another selection. The evaluator requires only the truthful block prefix,
`UnspecifiedDistribution`, and `benefits_from_input_partitioning = false`.
Output properties are fresh, not inherited source hashes/identity constraints.

Upper aggregation/vector matching establishes its own distribution over
completed series rows. An upper aggregation's hash exchange leads its grouping
key with `block_start`, and order-preserving exchange lets the final aggregate
stream on the block prefix. DataFusion enforces these native requirements.
Raw chunks must not be shuffled just to satisfy session target parallelism.

The engine keeps `repartition_aggregations` on and
`subset_repartition_threshold = 1` for upper aggregation tuning. Round-robin
and file-scan repartitioning stay off: a raw-row or byte-range split can cut
through an identity. Parallelism below evaluation is the source's partition
count and `SelectHints.shard`, never `target_partitions`.

## Delayed name removal

Prometheus runs `promqltest` with `EnableDelayedNameRemoval`: an operator
that drops `__name__` sets the series' `DropName` instead, and
`cleanupMetricLabels` removes `__name__`, `__type__` and `__unit__` once, on
the result. `EngineOptions::delayed_name_removal` turns it on, off by default
as upstream; off, every marking call below drops the metadata at once. The planner carries `DropName` as a flag on each plan node when
all its rows agree, which costs nothing at run time. Where rows can differ,
in `or` over sides that disagree or `label_replace` writing `__name__`, it
becomes the reserved label `__promql_drop_name__` (`"1"` or `""`) in the
`labels` struct, which every operator that copies labels carries without a
new column. Stores never see it.

Functions, unary minus, vector-scalar operators and `bool` comparisons mark.
The planner passes down which metadata labels the operators above can still
read: none at the root or under `absent`, the `by` labels, `__type__` and
`__unit__` under `without` unless listed, and for arithmetic only its match
signature and `group_left` labels, since it drops the rest itself. A marking
call whose input carries none of those drops the metadata at once. Vector-vector arithmetic drops it at once (`changesMetricSchema`), and
other vector-vector results carry `DropName: returnBool`. `sum by (__name__)`
keeps the mark if any member with a sample had it, over the whole row rather
than per step. `label_replace` and `label_join` writing `__name__` clear it.
Otherwise a `promql_drop_name` projection over the root, above a root sort,
applies the cleanup and leaves an empty `__name__` field, which the shape
reads as absent. Only a root sort is planned: a nested one orders nothing.

## Public results and execution APIs

The [query API migration guide](query-api.md) covers breaking call-site changes,
prepared-query reuse, raw streaming and per-execution metrics.

Results leave the evaluator block by block; partitions can finish in any
order. An identity seen in many blocks leaves as one Arrow row per block, each
holding ascending evaluated steps. Collection validates the result schema,
drops empty rows and rejects equal output labels at the same evaluation
timestamp, then sorts by Prometheus's `labels.Compare` and block order without
copying samples. DataFusion's struct label order is not that comparator:
missing labels are `""`, which can reverse sparse-label comparisons.

Explicit `sort`, `sort_desc`, `sort_by_label` and `sort_by_label_desc` set the
order of an instant result; range matrices use label-set order instead.
`Engine::prepare_async` returns a `PreparedQuery` carrying the optimized physical
template and the result-order policy from the logical root, before optimization.
`Engine::execute_async(&prepared)` resets a fresh execution tree for each run,
including protected source-owned exchanges, without selecting or planning again.
Repeated and concurrent executions do not share consumed exchange channels, and
cancellation leaves the template reusable. Sources must honor DataFusion's
execution-state reset contract. `range_query_async` uses this same path.
`instant_query_async` returns `InstantResult` according to the expression's type;
non-string results share reset and finalization, while strings need no plan.
All planning and query entrypoints honor `EngineOptions::parser`, with the
experimental [feature flags](feature-flags.md) off by default.

A root instant sort supplies the result order; a nested sort below a projection
or aggregation does not. This policy is not inferred from physical operator
types. `PreparedQuery::physical_plan()` exposes the template for inspection or raw
streaming. Raw callers must reset it before execution and handle finalization
themselves. Metrics belong to the reset execution tree, not the template.
Public `value_type` and `ValueType` classify the expression without inspecting an
ambiguous unlabelled result row. Async APIs require a Tokio runtime.

## Correctness and measurements

`labelset::finalize` rejects equal output labels at the same evaluation timestamp;
disjoint spans with equal labels remain valid. A shared borrowed row ordering
serves checks and ordinary output slicing. Disjoint time bounds avoid sample
walks, and only connected overlapping spans use a borrowed-head heap. Explicit
instant sorts use sorted indices for checking without reordering their output.
`series::coalesce` concatenates chronological disjoint evaluated spans and merges
interleaved spans by timestamp; it does not change raw-source overlap precedence.
Differential/promqltest coverage runs whole chunks,
realistic chunks and one sample per chunk, also cut into blocks. Literal
selector/range cases, staleness, overlap and modifiers remain numerical
oracles, not just parity through shared kernels. Both supported ID types and
cross-batch/mid-batch transitions need coverage. Arbitrary between-ID order
must not accidentally restore a label/ID ASC requirement.

The expected hot path is current-ID comparison, buffered chunk folding/shared
kernel evaluation and ordinary Arrow output construction, not hash probes,
cardinality-sized drains, raw-series concatenation or selector/range aggregate
state. Benchmark/profile gates need actual measurements; this shape alone
establishes neither speedup nor the five-percent noise-floor comparison.
`AGENTS.md` requires reporting unit, conformance, plan pins, benchmarks and
profile separately. Relative to the base implementation's selector/range
UDAFs under native `AggregateExec`, plan pins now show `SeriesEvalExec` for
every selection and only block ordering at the source/evaluation boundary.
Upper PromQL aggregates still use native `AggregateExec`. Unordered partial
aggregation may use DataFusion's adaptive bypass: each raw evaluated row then
serializes its per-step aggregate state, including compensation and variance
state, rather than forwarding final values. Tests force that path with low
probe thresholds. The evaluator boundary itself is a planner design change,
not a numerical expectation change.

## Non-goals

Series crossing partitions would require a distributed merge. This work adds neither
aggregation fusion, cardinality tables nor runtime source validators.
