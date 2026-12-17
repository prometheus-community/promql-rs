// Verus-verified copy of `advance_selector` (promql-engine/src/selector.rs),
// the non-`@` path. Exec code is kept line for line where Verus allows;
// changes are marked CHANGED.
use vstd::prelude::*;
use vstd::float::FloatBitsProperties;

verus! {

pub const STALE_NAN_BITS: u64 = 0x7ff0_0000_0000_0002;

/// The planner's bound (`plan.rs` MAX_TIME_MS).
pub const MAX_TIME_MS: i64 = i64::MAX / 4;

// Floats stay opaque: Verus only knows the bits.
#[verifier::external_body]
pub fn is_stale(v: f64) -> (r: bool)
    ensures r == (v.to_bits_spec() == STALE_NAN_BITS),
{
    v.to_bits() == STALE_NAN_BITS
}

pub uninterp spec fn pick_spec(timestamp: bool, t: i64, v: f64) -> f64;

// CHANGED: `Pick` is a bool; `t as f64 / 1000.0` is trusted, not proved.
#[verifier::external_body]
pub fn pick_of(timestamp: bool, t: i64, v: f64) -> (r: f64)
    ensures r == pick_spec(timestamp, t, v),
{
    if timestamp { t as f64 / 1000.0 } else { v }
}

pub struct WorkBudget {
    pub remaining: usize,
}

impl WorkBudget {
    pub fn take(&mut self) -> (r: bool)
        ensures
            r == (old(self).remaining > 0),
            final(self).remaining == if r { (old(self).remaining - 1) as usize } else { 0usize },
    {
        if self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        true
    }
}

pub struct Params {
    pub start_ms: i64,
    pub end_ms: i64,
    pub step_ms: i64,
    pub window_ms: i64,
    pub offset_ms: i64,
}

impl Params {
    /// What `validate` and `check_selector_bounds` establish.
    pub open spec fn valid(&self) -> bool {
        &&& 0 < self.step_ms
        &&& self.start_ms <= self.end_ms
        &&& -MAX_TIME_MS <= self.start_ms && self.end_ms <= MAX_TIME_MS
        &&& 0 <= self.window_ms <= MAX_TIME_MS
        &&& -MAX_TIME_MS <= self.offset_ms <= MAX_TIME_MS
    }

    pub open spec fn steps(&self) -> int {
        (self.end_ms - self.start_ms) / (self.step_ms as int) + 1
    }

    pub open spec fn step_at(&self, i: int) -> int {
        self.start_ms + i * self.step_ms
    }

    pub open spec fn ref_at(&self, i: int) -> int {
        self.step_at(i) - self.offset_ms
    }
}

pub open spec fn sorted(ts: Seq<i64>) -> bool {
    forall|i: int, j: int| 0 <= i <= j < ts.len() ==> ts[i] <= ts[j]
}

/// One past the latest sample at or before `r`. Defined without assuming
/// order, so the spec says what Prometheus means, not how the walk finds it.
pub open spec fn latest(ts: Seq<i64>, r: int) -> int
    decreases ts.len(),
{
    if ts.len() == 0 {
        0
    } else if ts.last() <= r {
        ts.len() as int
    } else {
        latest(ts.drop_last(), r)
    }
}

/// `vectorSelectorSingle` at step `i`: the latest sample at or before the
/// lookup time, if it lies inside the half-open lookback and is not stale.
pub open spec fn answer(ts: Seq<i64>, vs: Seq<f64>, p: Params, pick: bool, i: int) -> Seq<(i64, f64)> {
    let r = p.ref_at(i);
    let h = latest(ts, r);
    if h > 0 && ts[h - 1] > r - p.window_ms && vs[h - 1].to_bits_spec() != STALE_NAN_BITS {
        seq![(p.step_at(i) as i64, pick_spec(pick, ts[h - 1], vs[h - 1]))]
    } else {
        seq![]
    }
}

/// Everything steps `a..b` emit, in step order.
pub open spec fn answers(ts: Seq<i64>, vs: Seq<f64>, p: Params, pick: bool, a: int, b: int) -> Seq<(i64, f64)>
    decreases b - a,
{
    if b <= a {
        seq![]
    } else {
        answers(ts, vs, p, pick, a, b - 1) + answer(ts, vs, p, pick, b - 1)
    }
}

proof fn lemma_latest_bounds(ts: Seq<i64>, r: int)
    ensures
        0 <= latest(ts, r) <= ts.len(),
        latest(ts, r) > 0 ==> ts[latest(ts, r) - 1] <= r,
    decreases ts.len(),
{
    if ts.len() > 0 && ts.last() > r {
        lemma_latest_bounds(ts.drop_last(), r);
    }
}

/// On sorted samples the walk's partition point is `latest`.
proof fn lemma_partition_is_latest(ts: Seq<i64>, r: int, h: int)
    requires
        sorted(ts),
        0 <= h <= ts.len(),
        forall|i: int| 0 <= i < h ==> ts[i] <= r,
        h < ts.len() ==> ts[h] > r,
    ensures
        latest(ts, r) == h,
    decreases ts.len(),
{
    if ts.len() > 0 && h < ts.len() {
        assert(ts.last() > r);
        let d = ts.drop_last();
        if h < d.len() {
            assert(d[h] == ts[h]);
        }
        lemma_partition_is_latest(d, r, h);
    }
}

proof fn lemma_steps_fit(p: Params, i: int)
    requires
        p.valid(),
        0 <= i < p.steps(),
    ensures
        p.start_ms <= p.step_at(i) <= p.end_ms,
{
    let s = p.step_ms as int;
    let d = p.end_ms - p.start_ms;
    assert(i <= d / s);
    assert(0 <= i * s) by (nonlinear_arith) requires 0 <= i, 0 < s;
    assert(i * s <= (d / s) * s) by (nonlinear_arith) requires i <= d / s, 0 < s;
    assert((d / s) * s <= d) by (nonlinear_arith) requires 0 <= d, 0 < s;
}

proof fn lemma_steps_fit_i128(p: Params)
    requires p.valid(),
    ensures 1 <= p.steps() <= MAX_TIME_MS * 2 + 1,
{
    let s = p.step_ms as int;
    let d = p.end_ms - p.start_ms;
    assert(d / s <= d) by (nonlinear_arith) requires 0 <= d, 1 <= s;
    assert(0 <= d / s) by (nonlinear_arith) requires 0 <= d, 1 <= s;
}

pub struct WindowBuffer {
    pub base: usize,
    pub lo: usize,
    pub hi: usize,
    pub next_step: i128,
    pub last_t: Option<i64>,
}

/// `advance_selector` without `@`. CHANGED: `emit` pushes onto `out`, so the
/// postcondition can name what was emitted; `EvalContext` is unpacked.
pub fn advance_selector(
    it: &mut WindowBuffer,
    p: &Params,
    steps: i128,
    ts: &[i64],
    vs: &[f64],
    pick: bool,
    budget: &mut WorkBudget,
    out: &mut Vec<(i64, f64)>,
)
    requires
        p.valid(),
        steps == p.steps(),
        ts.len() == vs.len(),
        sorted(ts@),
        // `hi` is one past the last sample the previous step read, so
        // every sample before it is at or before this step's lookup time.
        old(it).base <= old(it).hi <= old(it).base + ts.len(),
        old(it).base + ts.len() <= usize::MAX,
        0 <= old(it).next_step <= steps,
        old(it).base <= old(it).lo <= old(it).hi,
        old(it).next_step < steps && old(it).hi > old(it).base
            ==> ts[old(it).hi - old(it).base - 1] <= p.ref_at(old(it).next_step as int),
    ensures
        // Cursors only move forward and stay in bounds.
        old(it).next_step <= final(it).next_step <= steps,
        old(it).hi <= final(it).hi <= final(it).base + ts.len(),
        final(it).base == old(it).base,
        final(it).base <= final(it).lo <= final(it).hi,
        // The steps evaluated emit exactly Prometheus's answer, in order.
        final(out)@ == old(out)@ + answers(ts@, vs@, *p, pick, old(it).next_step as int, final(it).next_step as int),
        // ... and only steps whose lookup time `last_t` has passed.
        final(it).next_step > old(it).next_step ==> final(it).last_t.is_some()
            && p.ref_at(final(it).next_step - 1) <= final(it).last_t.unwrap(),
{
    let last_t = match it.last_t {
        Some(t) => t,
        None => { return; }
    };
    proof { lemma_steps_fit_i128(*p); }
    let ghost next0 = it.next_step as int;
    let ghost out0 = out@;

    let (mut next, mut h) = (it.next_step, it.hi - it.base);
    // CHANGED: `context.step_at(next)` inlined. Past the last step the real
    // code truncates a value it never reads; plain cargo rejects Verus's
    // `#[verifier::truncate]` on an expression, so this skips the cast.
    proof {
        let (n, s) = (next as int, p.step_ms as int);
        assert(0 <= n * s <= 0x4000_0000_0000_0000 * 0x8000_0000_0000_0000) by (nonlinear_arith)
            requires 0 <= n <= 0x4000_0000_0000_0000, 0 < s < 0x8000_0000_0000_0000;
    }
    let mut step = if next < steps { (p.start_ms as i128 + next * p.step_ms as i128) as i64 } else { 0 };
    proof { if next < steps { lemma_steps_fit(*p, next as int); } }
    'steps: while next < steps
        invariant_except_break
            next < steps ==> step == p.step_at(next as int),
            next < steps && h > 0 ==> ts[h - 1] <= p.ref_at(next as int),
            next > next0 ==> h == latest(ts@, p.ref_at(next - 1)),
        invariant
            p.valid(),
            steps == p.steps(),
            0 <= next0,
            ts.len() == vs.len(),
            sorted(ts@),
            next0 <= next <= steps,
            0 <= h <= ts.len(),
            it.base == old(it).base,
            it.hi == old(it).hi,
            old(it).hi - old(it).base <= h,
            next > next0 ==> p.ref_at(next - 1) <= last_t,
            out@ == out0 + answers(ts@, vs@, *p, pick, next0, next as int),
            it.base + ts.len() <= usize::MAX,
        ensures
            next0 <= next <= steps,
            0 <= h <= ts.len(),
            old(it).hi - old(it).base <= h,
            next > next0 ==> p.ref_at(next - 1) <= last_t,
            out@ == out0 + answers(ts@, vs@, *p, pick, next0, next as int),
        decreases steps - next,
    {
        proof { lemma_steps_fit(*p, next as int); }
        let ref_time = step - p.offset_ms;
        if ref_time > last_t {
            break;
        }
        while h < ts.len() && ts[h] <= ref_time
            invariant
                p.valid(),
                steps == p.steps(),
                0 <= next0 <= next < steps,
                next > next0 ==> p.ref_at(next - 1) <= last_t,
                out@ == out0 + answers(ts@, vs@, *p, pick, next0, next as int),
                ts.len() == vs.len(),
                it.base + ts.len() <= usize::MAX,
                0 <= h <= ts.len(),
                old(it).hi - old(it).base <= h,
                sorted(ts@),
                h > 0 ==> ts[h - 1] <= ref_time,
                next > next0 ==> h >= latest(ts@, p.ref_at(next - 1)),
            ensures
                h > 0 ==> ts[h - 1] <= ref_time,
                h < ts.len() ==> ts[h as int] > ref_time,
            decreases ts.len() - h,
        {
            if !budget.take() {
                break 'steps;
            }
            h += 1;
        }
        if !budget.take() {
            break;
        }
        proof {
            // The inner walk stopped at the partition point unless the
            // budget ran out, in which case the loop was left above.
            assert forall|i: int| 0 <= i < h implies ts@[i] <= ref_time by {
                if h > 0 { assert(ts@[i] <= ts@[h - 1]); }
            }
            lemma_partition_is_latest(ts@, ref_time as int, h as int);
            lemma_latest_bounds(ts@, ref_time as int);
        }
        if h > 0 {
            let (t, v) = (ts[h - 1], vs[h - 1]);
            if t > ref_time - p.window_ms && !is_stale(v) {
                out.push((step, pick_of(pick, t, v)));
            }
        }
        next += 1;
        let ghost prev = step;
        step = step.wrapping_add(p.step_ms);
        proof {
            if next < steps {
                lemma_steps_fit(*p, next as int);
                assert(p.step_at(next as int) == p.step_at(next - 1) + p.step_ms) by (nonlinear_arith)
                    requires true;
                assert(step == prev + p.step_ms);
            }
        }
    }
    it.next_step = next;
    it.hi = it.base + h;
    it.lo = if it.hi >= 1 { it.hi - 1 } else { 0 };
    if it.lo < it.base { it.lo = it.base; }
}



} // verus!
