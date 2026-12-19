# Working on promql-rs

## Build tools

Run builds and checks through the root `mise.toml` tasks: `mise run build`,
`mise run test`, `mise run lint`, `mise run fmt-check`,
`mise run build-benches`, and `mise run check-upstream`. Compile tasks use
mbx's shared compiler cache; keep target directories separate as described below.
`rust-toolchain.toml` owns the compiler pin. See README.md for installation,
argument forwarding, and benchmark commands.

## The spec

Prometheus at the commit named in `promql-conformance/testdata/prometheus/UPSTREAM.md`
is the spec; a local checkout's HEAD is not. Port by naming the upstream function
(`extrapolatedRate`, `VectorBinop`) in the commit and the doc comment, so a reviewer
reads both side by side. Where Rust and Go disagree on floats, Go wins, with a comment
at the spot.

## Five gates per engine feature

A feature moves through the gates in order, and a gate is green before the next opens.
Each gate catches a different failure, so a skipped gate hides which layer broke. Report
per gate. A pull request that stops before gate 5 names the gate it reached and stays a
draft.

1. **Unit.** The steps of `.github/workflows/ci.yml` before the promqltest allowlist
   check, run locally. The workflow is the list: a copy of it here went stale and
   missed `cargo fmt --check`. Green: all pass, and every new kernel or planner branch
   has a test that fails without it.
2. **Conformance.** The promqltest corpus in `promql-conformance`; the doc comment in
   `tests/promqltest.rs` says what turns CI red. Re-bless with
   `PROMQL_PROMQLTEST_BLESS=1` and commit `SUPPORTED.toml` and `UNSUPPORTED.md` together
   with the code. Green: the gate passes without `BLESS`, and the pass count rose by the
   evals the feature targets. A lower count is a regression to fix.
3. **Plan pins.** `promql-engine/tests/plan.rs` pins the planner's output as insta
   snapshots in `promql-engine/tests/plan/snapshots/`. A changed pin is a design change:
   re-bless it with `cargo insta review` (`INSTA_UPDATE=always mise run test` without
   cargo-insta) in its own commit whose message says why the shape moved. Green: every
   changed pin is explained in that commit.
4. **Benchmarks.** Two passes, each run on the base and the feature revision and compared
   with `benchstat` (`promql-engine/benches/compare.md`).
   - *Screen:* `mise run bench-engine | tee ${rev}.txt` runs every query of
     `promql-engine/benches/queries.toml` at 10k series over 24h, six runs each, in about
     a minute per revision on a laptop. Six runs is the floor: with fewer, `benchstat` cannot mark anything
     significant. Also run the header invocation of any other suite whose code the change
     touches (`kernels`, `promql-parser`, `promql-common`).
   - *Confirm:* rerun each screened case that `benchstat` marks significant and that
     moved beyond the five percent noise floor alone, larger and longer, in alternating
     revision order: `mise run bench-engine <query> --series 10k,100k --count 10`, and
     `--series 2M` or `--range 7d` when the path scales with them. A move that does not
     reproduce is noise; one that does is a finding.
   Green: no confirmed move beyond the noise floor in the wrong direction, and the
   feature's path has an entry in `queries.toml`. Peak heap stays with
   `promql-engine/benches/memory.rs`.
5. **Profile.** Run the feature's bench with `-cpuprofile` and `-memprofile`
   (`promql-engine/benches/README.md`) and read the profile. Green: the hot path is the
   one `docs/engine.md` predicts. Anything else is a finding to fix or to write down.

## Performance and benchmarks

- Write all timing benchmarks with [`benchfmt.rs`](https://github.com/bwplotka/benchfmt.rs)
  using `benchfmt::Suite` and `benchfmt::CountingAlloc`, or `benchfmt::ProcessAlloc`
  when Tokio worker threads allocate, in `harness = false` `[[bench]]` targets with
  `bench = false` on `[lib]` and `[[bin]]` targets. Benchmarks emit Go
  [Benchmark Data Format](https://go.googlesource.com/proposal/+/master/design/14313-benchmark-format.md)
  lines with `ns/op`, `B/op`, and `allocs/op`, plus `MB/s` when `b.set_bytes` is set,
  for [`benchstat`](https://pkg.go.dev/golang.org/x/perf/cmd/benchstat). Do not use
  Criterion or custom timing output formats. Keep `promql-engine/benches/memory.rs` for
  single-pass peak-heap and retained-Arrow-buffer accounting.
- Name benchmarks with `/key=value` sub-benchmark dimensions such as
  `EngineQuery/query=rate/series=10k/range=24h/step=5m`, call `b.report_allocs()`
  and `while b.keep_running()`, and include a `Recommended CLI invocation:` doc comment
  at the top of each benchmark file.
- Performance improvements and hot-path changes require running benchmarks before and
  after the change, screened and confirmed as gate 4 describes, and comparing with
  `benchstat before.txt after.txt`.
- Report benchmark results as a short verdict on the PR's own change, with the raw data
  collapsed beneath it. Read the `benchstat` output first and name only the actual
  changes: cases on a path the PR touches that `benchstat` marks significant (not `~`)
  and that moved beyond the five percent noise floor, each with its absolute before and
  after cost (`3.8ms → 4.9ms`). A move on a path the PR does not touch is machine noise
  until a rerun in alternating revision order reproduces it. When nothing moved, the
  verdict is one line saying so. Below the verdict, put the raw `benchstat` output for the
  cases it names and for the bench that covers each path the PR changes, filtered with
  `benchstat -filter`, in one collapsed `<details>` block with links to the exact
  `before` and `after` commits it measures. The full suites stay out of the PR; if the
  block does not fit in one comment, the filter is too wide. Rerun and update the links
  whenever review changes touch benchmarked code or benchmarks. Review someone else's
  benchmark results the same way.
- Address each actual regression or explain in the PR body why that case is not
  important.
- Reuse allocations in hot paths where possible, such as `Vec::clear`, scratch buffers,
  and reusable Arrow builders. When reusing buffers exposed through APIs or traits,
  document lifetime and copy requirements on the trait or type definition.

## Engine design

- Arrow in, Arrow out: every operator takes `RecordBatch`es and emits `RecordBatch`es,
  and a series stays a row from the store to the result. `docs/series-source.md` is the
  store contract and `docs/engine.md` the engine's shape; read both before adding an
  operator.
- Chunk rows flow end to end: a series may arrive as several rows, and the engine folds
  them where it evaluates. The whole series never exists as one array.
- An operator carries the name of the Prometheus engine function it ports.

## Comments and docs

Write intention, constraints, and what a plausible alternative gets wrong. A sentence a
reader could derive from the adjacent code goes.

## Worktrees

- One absolute `CARGO_TARGET_DIR` per worktree, deleted with it. The conformance binary
  bakes its testdata path in at compile time, so a shared dir reports another
  worktree's results, and a dir reaches 10 to 20 GB.
- Park unfinished work in a WIP commit; the stash stack is shared by every worktree.
- One concern per branch, stacked on `main` or on the branch it needs. Rebase your own
  branch and push it with `--force-with-lease`.
