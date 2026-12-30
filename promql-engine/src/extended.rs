//! The `anchored` and `smoothed` range-selector modifiers, for floats:
//! `extendedRate`, `pickOrInterpolateLeft`/`Right`, `interpolate`,
//! `correctForCounterResets` and `pickFirstSampleIndices` in Prometheus's
//! `promql/functions.go`, and `smoothSeries` and `extendFloats` in its
//! `promql/engine.go`, at ccdfcea8.
//!
//! Each step reads samples outside its window: the planner sets
//! [`Reach`](crate::params::Reach) so the store sends them, the buffer
//! keeps them, and [`advance_extended`] hands a step the window *and*
//! its reach, with the window's own bounds alongside. Stale markers are
//! already gone, as `matrixIterSlice` drops them before any of these see
//! a sample.
//!
//! Start timestamps are not read yet. Upstream threads them through every
//! boundary pick since 607f80e3f (prometheus#18966); without them every
//! `isStartTimestampReset*` check is false, and what is left is the path
//! below. A series that carries start timestamps needs that port.

use crate::buffer::{replay_pinned, EvalContext, WindowBuffer, WorkBudget};
use crate::range::{Boundary, Func, RangeOp};

pub use crate::range::Window;

/// One step of `op`, which is one of the [`RangeOp`]s this module owns.
/// `emit` gets the step's value at `step`, or, for [`RangeOp::Extend`],
/// each of the points under its own timestamp.
pub(crate) fn evaluate(op: RangeOp, w: &Window, step: i64, emit: &mut impl FnMut(i64, f64)) {
    if w.ts.is_empty() {
        return;
    }
    let value = match op {
        RangeOp::Bounded(func, boundary) => bounded(func, boundary, w),
        RangeOp::Smooth => smooth(w),
        RangeOp::Extend(boundary) => {
            for (t, v) in extend_floats(w, boundary == Boundary::Smoothed) {
                emit(t, v);
            }
            return;
        }
        RangeOp::Func(_) | RangeOp::PredictLinear(_) | RangeOp::QuantileOverTime(_) => {
            unreachable!("not handled by advance_extended: {op:?}")
        }
    };
    if let Some(v) = value {
        emit(step, v);
    }
}

/// The functions `AnchoredSafeFunctions` and `SmoothedSafeFunctions`
/// admit. The planner rejects every other pairing before it builds a
/// [`RangeOp::Bounded`].
#[inline]
fn bounded(func: Func, boundary: Boundary, w: &Window) -> Option<f64> {
    let smoothed = boundary == Boundary::Smoothed;
    match func {
        Func::Rate => extended_rate(w, smoothed, true, true),
        Func::Increase => extended_rate(w, smoothed, true, false),
        Func::Delta => extended_rate(w, smoothed, false, false),
        // `funcChanges` and `funcResets` without histograms: the same
        // pairwise count, from the anchor on.
        Func::Changes => {
            let first = pick_first_sample_index(w, boundary)?;
            Some(
                w.vs[first..]
                    .windows(2)
                    .filter(|p| p[1] != p[0] && !(p[1].is_nan() && p[0].is_nan()))
                    .count() as f64,
            )
        }
        Func::Resets => {
            let first = pick_first_sample_index(w, boundary)?;
            Some(w.vs[first..].windows(2).filter(|p| p[1] < p[0]).count() as f64)
        }
        _ => unreachable!("{func:?} is not anchored- or smoothed-safe"),
    }
}

/// `pickFirstSampleIndices` for floats alone, as 3828d4c01 left it: where `changes` and
/// `resets` start counting. Under `anchored`, the last sample at or
/// before the window start is the baseline and everything older is
/// skipped; `None` when no sample lies after the window start, which
/// upstream answers with no result rather than zero. Without `anchored`
/// the count starts at the first sample.
fn pick_first_sample_index(w: &Window, boundary: Boundary) -> Option<usize> {
    if boundary != Boundary::Anchored {
        return Some(0);
    }
    let after = w.ts.partition_point(|t| *t <= w.range_start);
    if after == w.ts.len() {
        return None;
    }
    Some(after.saturating_sub(1))
}

/// `extendedRate` for floats: `rate`, `increase` and `delta` once the
/// selector is anchored or smoothed.
///
/// No extrapolation: the result is the difference between values read
/// at the window's bounds. `anchored` takes the last sample at or before
/// the start as the left value; `smoothed` interpolates both bounds from
/// the samples that straddle them.
#[inline]
fn extended_rate(w: &Window, smoothed: bool, is_counter: bool, is_rate: bool) -> Option<f64> {
    let (ts, vs, range_start, range_end) = (w.ts, w.vs, w.range_start, w.range_end);
    let mut last = ts.len() - 1;
    // Both searches run over `[0, last)` as upstream's `sort.Search(last,
    // …)` does, so `first` may be the sample before the window and `last`
    // only moves inwards.
    let first = ts[..last]
        .partition_point(|t| *t <= range_start)
        .saturating_sub(1);
    if smoothed {
        last = ts[..last].partition_point(|t| *t < range_end);
    }
    if ts[last] <= range_start {
        return None;
    }
    // Upstream still answers here if a start timestamp shows a reset
    // inside the lookback (607f80e3f); without one it cannot.
    if smoothed && ts[first] > range_end {
        return None;
    }

    let left = pick_or_interpolate_left(ts, vs, first, range_start, smoothed, is_counter);
    let right = pick_or_interpolate_right(ts, vs, last, range_end, smoothed, is_counter);
    let mut result = right - left;

    if is_counter {
        // Only the samples strictly inside the window are swept: `left`
        // and `right` already account for a reset at either bound. In
        // `isize` because the inner range can be empty with `hi` one below
        // `lo`, where upstream's slice `f[lo:hi+1]` is empty too.
        let lo = first + usize::from(ts[first] <= range_start);
        let hi = last as isize - isize::from(ts[last] >= range_end);
        let inner = if (lo as isize) <= hi {
            &vs[lo..=hi as usize]
        } else {
            &[][..]
        };
        result += correct_for_counter_resets(left, right, inner);
    }
    if is_rate {
        result /= w.range_ms as f64 / 1000.0;
    }
    Some(result)
}

/// `pickOrInterpolateLeft` without start timestamps: the value at the
/// window start. `first` is the last sample at or before it, or the
/// first sample when none is.
#[inline]
fn pick_or_interpolate_left(
    ts: &[i64],
    vs: &[f64],
    first: usize,
    range_start: i64,
    smoothed: bool,
    is_counter: bool,
) -> f64 {
    // At or after the start there is nothing to interpolate from; before
    // it, `first + 1` exists because `first` was searched below `last`.
    if ts[first] >= range_start || !smoothed {
        return vs[first];
    }
    interpolate(
        (ts[first], vs[first]),
        (ts[first + 1], vs[first + 1]),
        range_start,
        is_counter,
    )
}

/// `pickOrInterpolateRight` without start timestamps: the value at the
/// window end. Only `smoothed` can have `last` past the end.
#[inline]
fn pick_or_interpolate_right(
    ts: &[i64],
    vs: &[f64],
    last: usize,
    range_end: i64,
    smoothed: bool,
    is_counter: bool,
) -> f64 {
    if ts[last] <= range_end || last == 0 || !smoothed {
        return vs[last];
    }
    interpolate(
        (ts[last - 1], vs[last - 1]),
        (ts[last], vs[last]),
        range_end,
        is_counter,
    )
}

/// `interpolate`: the straight line between two samples, read at `t`. A
/// counter that dropped between them restarted from zero, so the line
/// starts there instead.
fn interpolate((t1, v1): (i64, f64), (t2, v2): (i64, f64), t: i64, is_counter: bool) -> f64 {
    let y1 = if is_counter && v2 < v1 { 0.0 } else { v1 };
    // Go evaluates `y1 + (y2-y1)*float64(t-p1.T)/float64(p2.T-p1.T)` left
    // to right: the product before the division. Rust's precedence gives
    // the same order; regrouping it would change the last bit.
    y1 + (v2 - y1) * (t - t1) as f64 / (t2 - t1) as f64
}

/// `correctForCounterResets` without start timestamps: the value lost at
/// every drop from `left` through `points` to `right`.
fn correct_for_counter_resets(left: f64, right: f64, points: &[f64]) -> f64 {
    let mut correction = 0.0;
    let mut prev = left;
    for &v in points {
        if v < prev {
            correction += prev;
        }
        prev = v;
    }
    if right < prev {
        correction += prev;
    }
    correction
}

/// The float arm of `smoothSeries` for one step: the series' value at
/// the window end, read from one lookback either side of it. An exact
/// sample is taken as it is; between two samples the line between them
/// (never as a counter: upstream has no metadata to tell); after the last
/// one its value carries forward; before the first there is none.
///
/// A series with no value at any step has an empty row, which result
/// collection drops: a7f6dfeb1 made `smoothSeries` leave it out too.
fn smooth(w: &Window) -> Option<f64> {
    let (ts, vs, at) = (w.ts, w.vs, w.range_end);
    let i = ts.partition_point(|t| *t < at);
    if i < ts.len() && ts[i] == at {
        return Some(vs[i]);
    }
    match i {
        0 => None,
        i if i < ts.len() => Some(interpolate(
            (ts[i - 1], vs[i - 1]),
            (ts[i], vs[i]),
            at,
            false,
        )),
        i => Some(vs[i - 1]),
    }
}

/// `extendFloats`: a bare anchored or smoothed range selector's samples,
/// the window's own framed by points at both bounds. The bounds take the
/// values `extendedRate` would read there, never as a counter; samples
/// on or outside the bounds give way to them.
fn extend_floats(w: &Window, smoothed: bool) -> Vec<(i64, f64)> {
    let (ts, vs, mint, maxt) = (w.ts, w.vs, w.range_start, w.range_end);
    let mut last = ts.len() - 1;
    let mut first = ts[..last].partition_point(|t| *t <= mint).saturating_sub(1);
    if smoothed {
        last = ts[..last].partition_point(|t| *t < maxt);
    }
    // A series selected by its chunk can have no sample in the read
    // window at all; `evaluate` returns before reaching here then, as
    // upstream's early return does. One with samples only up to `mint`
    // is the other empty answer.
    if ts[last] <= mint {
        return Vec::new();
    }
    let left = pick_or_interpolate_left(ts, vs, first, mint, smoothed, false);
    let right = pick_or_interpolate_right(ts, vs, last, maxt, smoothed, false);
    if ts[first] <= mint {
        first += 1;
    }
    let inner = if ts[last] >= maxt {
        &ts[first..last]
    } else {
        &ts[first..=last]
    };
    let mut out = Vec::with_capacity(inner.len() + 2);
    out.push((mint, left));
    out.extend(inner.iter().copied().zip(vs[first..].iter().copied()));
    out.push((maxt, right));
    out
}

/// `@` variant for [`RangeOp::Extend`]: emits the framed window points at
/// their own timestamps in one shot, consuming the single-step instant grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_extend_at(
    it: &mut WindowBuffer,
    context: &EvalContext,
    ts: &[i64],
    vs: &[f64],
    boundary: Boundary,
    at: i64,
    budget: &mut WorkBudget,
    mut emit: impl FnMut(i64, f64),
) {
    debug_assert_eq!(ts.len(), vs.len());
    let p = context.params();
    let mut grid = context.grid_cursor(it.next_step);
    if p.window_ms <= 0 || grid.is_done() {
        return;
    }
    let Some(ready) = it.last_t else {
        return;
    };
    let sb = p.read_bounds(at);
    if !sb.is_ready(ready) || budget.exhausted() {
        return;
    }
    let l = ts.partition_point(|t| *t <= sb.read_start);
    let h = ts.partition_point(|t| *t <= sb.read_end);
    let w = sb.window(&ts[l..h], &vs[l..h], p.window_ms);
    evaluate(RangeOp::Extend(boundary), &w, at, &mut emit);
    budget.account_kernel(h - l);
    grid.consume_all();
    grid.commit(it);
}

/// `@` variant of [`advance_extended`]: evaluates the pinned read window at
/// `at` once when ready, then replays the cached value across the grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_extended_at(
    it: &mut WindowBuffer,
    context: &EvalContext,
    ts: &[i64],
    vs: &[f64],
    op: RangeOp,
    at: i64,
    budget: &mut WorkBudget,
    emit: impl FnMut(i64, f64),
) {
    debug_assert_eq!(ts.len(), vs.len());
    let p = context.params();
    let mut grid = context.grid_cursor(it.next_step);
    if p.window_ms <= 0 || grid.is_done() {
        return;
    }
    let Some(ready) = it.last_t else {
        return;
    };
    let sb = p.read_bounds(at);
    if !sb.is_ready(ready) || budget.exhausted() {
        return;
    }
    let l = ts.partition_point(|t| *t <= sb.read_start);
    let h = ts.partition_point(|t| *t <= sb.read_end);
    let w = sb.window(&ts[l..h], &vs[l..h], p.window_ms);
    let value = *it.pinned_value.get_or_insert_with(|| {
        let mut value = None;
        evaluate(op, &w, at, &mut |_, v| value = Some(v));
        budget.account_kernel(h - l);
        value
    });
    replay_pinned(&mut grid, value, budget, emit);
    grid.commit(it);
}

/// Evaluate the ready steps of an anchored or smoothed kernel: the
/// refolding half of [`crate::range::advance_range`], with the edges
/// moved to the read window.
///
/// There is no `Sweep`. The one `rate` keeps replays
/// `extrapolatedRate`'s running sum, which `extendedRate` does not
/// compute: it reads two bounds and sweeps only the samples between
/// them for resets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_extended(
    it: &mut WindowBuffer,
    context: &EvalContext,
    ts: &[i64],
    vs: &[f64],
    op: RangeOp,
    budget: &mut WorkBudget,
    mut emit: impl FnMut(i64, f64),
) {
    // Hoist `op` dispatch out of the step loop so each kernel avoids the
    // per-step `RangeOp` match and out-of-line `evaluate` call.
    match op {
        RangeOp::Bounded(func, boundary) => match func {
            Func::Rate | Func::Increase | Func::Delta => {
                let smoothed = boundary == Boundary::Smoothed;
                let is_counter = func != Func::Delta;
                let is_rate = func == Func::Rate;
                advance_extended_with(it, context, ts, vs, budget, |w, step| {
                    if let Some(v) = extended_rate(w, smoothed, is_counter, is_rate) {
                        emit(step, v);
                    }
                });
            }
            _ => advance_extended_with(it, context, ts, vs, budget, |w, step| {
                if let Some(v) = bounded(func, boundary, w) {
                    emit(step, v);
                }
            }),
        },
        RangeOp::Smooth => advance_extended_with(it, context, ts, vs, budget, |w, step| {
            if let Some(v) = smooth(w) {
                emit(step, v);
            }
        }),
        RangeOp::Extend(boundary) => {
            let smoothed = boundary == Boundary::Smoothed;
            advance_extended_with(it, context, ts, vs, budget, |w, _| {
                for (t, v) in extend_floats(w, smoothed) {
                    emit(t, v);
                }
            });
        }
        RangeOp::Func(_) | RangeOp::PredictLinear(_) | RangeOp::QuantileOverTime(_) => {
            unreachable!("not handled by advance_extended: {op:?}")
        }
    }
}

#[inline]
fn advance_extended_with(
    it: &mut WindowBuffer,
    context: &EvalContext,
    ts: &[i64],
    vs: &[f64],
    budget: &mut WorkBudget,
    mut eval_step: impl FnMut(&Window, i64),
) {
    debug_assert_eq!(ts.len(), vs.len());
    let p = context.params();
    let mut grid = context.grid_cursor(it.next_step);
    if p.window_ms <= 0 || grid.is_done() {
        return;
    }
    let Some(ready) = it.last_t else {
        return;
    };

    let mut samples = it.sample_cursor();
    while !grid.is_done() {
        let sb = p.read_bounds(grid.ts());
        if !sb.is_ready(ready) || !samples.advance_to(ts, sb.read_start, sb.read_end, budget) {
            break;
        }
        if !budget.take() {
            break;
        }
        let range = samples.range();
        if !range.is_empty() {
            eval_step(
                &sb.window(&ts[range.clone()], &vs[range], p.window_ms),
                grid.ts(),
            );
        }
        budget.account_kernel(samples.len());
        grid.advance();
    }
    samples.commit(it);
    grid.commit(it);
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1000;

    /// A 60s window ending at `range_end`, over samples the caller has
    /// already widened by the reach.
    fn window<'a>(ts: &'a [i64], vs: &'a [f64], range_end: i64) -> Window<'a> {
        Window {
            ts,
            vs,
            range_start: range_end - 60 * S,
            range_end,
            range_ms: 60 * S,
        }
    }

    fn every_10s(first: i64, n: usize) -> Vec<i64> {
        (0..n as i64).map(|i| first + i * 10 * S).collect()
    }

    fn value(op: RangeOp, w: &Window) -> Option<f64> {
        let mut out = None;
        evaluate(op, w, 0, &mut |_, v| out = Some(v));
        out
    }

    fn points(op: RangeOp, w: &Window) -> Vec<(i64, f64)> {
        let mut out = Vec::new();
        evaluate(op, w, 0, &mut |t, v| out.push((t, v)));
        out
    }

    const ANCHORED: Boundary = Boundary::Anchored;
    const SMOOTHED: Boundary = Boundary::Smoothed;

    /// A counter rising by one every 10s over `(40s, 100s]`: anchored on
    /// the 40s sample it rose by exactly 6, where extrapolation from the
    /// first and last sample in the window would have scaled 5 up.
    #[test]
    fn anchored_reads_the_left_bound_off_the_sample_at_or_before_it() {
        let vs: Vec<f64> = (2..=10).map(f64::from).collect();
        let ts = every_10s(20 * S, vs.len());
        let w = window(&ts, &vs, 100 * S);
        assert_eq!(
            value(RangeOp::Bounded(Func::Increase, ANCHORED), &w),
            Some(6.0)
        );
        assert_eq!(
            value(RangeOp::Bounded(Func::Delta, ANCHORED), &w),
            Some(6.0)
        );
        assert_eq!(value(RangeOp::Bounded(Func::Rate, ANCHORED), &w), Some(0.1));
    }

    /// No sample at or before the start: the first one in the window is
    /// the left value, not an extrapolation towards zero.
    #[test]
    fn anchored_without_an_earlier_sample_starts_at_the_first() {
        let (ts, vs) = ([70 * S, 80 * S, 90 * S], [5.0, 6.0, 8.0]);
        let w = window(&ts, &vs, 100 * S);
        assert_eq!(
            value(RangeOp::Bounded(Func::Increase, ANCHORED), &w),
            Some(3.0)
        );
    }

    /// Smoothed interpolates both bounds: 3.5 at 35s and 9.5 at 95s.
    #[test]
    fn smoothed_interpolates_onto_both_bounds() {
        let vs: Vec<f64> = (1..=10).map(f64::from).collect();
        let ts = every_10s(10 * S, vs.len());
        let w = window(&ts, &vs, 95 * S);
        assert_eq!(
            value(RangeOp::Bounded(Func::Increase, SMOOTHED), &w),
            Some(6.0)
        );
        assert_eq!(
            value(RangeOp::Bounded(Func::Delta, SMOOTHED), &w),
            Some(6.0)
        );
        assert_eq!(value(RangeOp::Bounded(Func::Rate, SMOOTHED), &w), Some(0.1));
    }

    /// A reset inside an anchored window: 6 at the bound, a restart at 2
    /// and a climb to 7 is 2 lost to the reset and 5 after it, but only
    /// for the counter functions.
    #[test]
    fn anchored_adds_back_what_a_reset_lost() {
        let vs = [4.0, 5.0, 6.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let ts = every_10s(20 * S, vs.len());
        let w = window(&ts, &vs, 100 * S);
        assert_eq!(
            value(RangeOp::Bounded(Func::Increase, ANCHORED), &w),
            Some(7.0)
        );
        assert_eq!(
            value(RangeOp::Bounded(Func::Rate, ANCHORED), &w),
            Some(7.0 / 60.0)
        );
        assert_eq!(
            value(RangeOp::Bounded(Func::Delta, ANCHORED), &w),
            Some(1.0)
        );
    }

    /// A reset between the two samples a smoothed bound is read from: the
    /// counter restarted from zero, so the line runs from 0 to 1 and the
    /// left bound, halfway, is 0.5; the 5 the counter had is lost before
    /// the window and not added back.
    #[test]
    fn smoothed_interpolates_a_counter_from_zero_across_a_reset() {
        let (ts, vs) = (every_10s(30 * S, 4), [5.0, 1.0, 2.0, 3.0]);
        let w = window(&ts, &vs, 95 * S);
        assert_eq!(
            value(RangeOp::Bounded(Func::Increase, SMOOTHED), &w),
            Some(2.5)
        );
        // `delta` is no counter: the line runs from 5 down to 1.
        assert_eq!(
            value(RangeOp::Bounded(Func::Delta, SMOOTHED), &w),
            Some(0.0)
        );
    }

    /// Samples only before the window, or for smoothed only after it, are
    /// no answer.
    #[test]
    fn a_window_seen_from_one_side_has_no_value() {
        let (ts, vs) = ([10 * S, 20 * S], [1.0, 2.0]);
        let w = window(&ts, &vs, 100 * S);
        assert_eq!(value(RangeOp::Bounded(Func::Rate, ANCHORED), &w), None);
        assert_eq!(value(RangeOp::Bounded(Func::Rate, SMOOTHED), &w), None);
        let (ts, vs) = ([110 * S, 120 * S], [1.0, 2.0]);
        let w = window(&ts, &vs, 100 * S);
        assert_eq!(value(RangeOp::Bounded(Func::Rate, SMOOTHED), &w), None);
    }

    /// `pickFirstSampleIndices`: the anchor is the one sample at or before
    /// the start (20 at 30s), so the drop 10→0 and the rises before it are
    /// not counted, and the drop from the anchor is.
    #[test]
    fn anchored_counts_start_at_the_anchor() {
        let ts = every_10s(10 * S, 6);
        let vs = [10.0, 0.0, 20.0, 10.0, 10.0, 30.0];
        let w = window(&ts, &vs, 90 * S);
        assert_eq!(
            value(RangeOp::Bounded(Func::Changes, ANCHORED), &w),
            Some(2.0)
        );
        assert_eq!(
            value(RangeOp::Bounded(Func::Resets, ANCHORED), &w),
            Some(1.0)
        );
        // Everything at or before the start: nothing to count, not zero.
        let w = window(&ts, &vs, 120 * S);
        assert_eq!(value(RangeOp::Bounded(Func::Changes, ANCHORED), &w), None);
        assert_eq!(value(RangeOp::Bounded(Func::Resets, ANCHORED), &w), None);
    }

    /// `smoothSeries`: exact, between two samples, after the last, and
    /// before the first.
    #[test]
    fn smooth_reads_the_value_at_the_step() {
        let (ts, vs) = ([10 * S, 20 * S], [10.0, 20.0]);
        let at = |t: i64| value(RangeOp::Smooth, &window(&ts, &vs, t));
        assert_eq!(at(10 * S), Some(10.0));
        assert_eq!(at(15 * S), Some(15.0));
        assert_eq!(at(25 * S), Some(20.0));
        assert_eq!(at(5 * S), None);
    }

    /// `extendFloats`: the samples strictly inside the window, framed by
    /// the bound values; a sample on a bound gives way to the bound.
    #[test]
    fn extend_frames_the_window_with_its_bounds() {
        let ts = every_10s(30 * S, 7);
        let vs = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let w = window(&ts, &vs, 95 * S);
        assert_eq!(
            points(RangeOp::Extend(ANCHORED), &w),
            [
                (35 * S, 3.0),
                (40 * S, 4.0),
                (50 * S, 5.0),
                (60 * S, 6.0),
                (70 * S, 7.0),
                (80 * S, 8.0),
                (90 * S, 9.0),
                (95 * S, 9.0)
            ]
        );
        assert_eq!(
            points(RangeOp::Extend(SMOOTHED), &w),
            [
                (35 * S, 3.5),
                (40 * S, 4.0),
                (50 * S, 5.0),
                (60 * S, 6.0),
                (70 * S, 7.0),
                (80 * S, 8.0),
                (90 * S, 9.0),
                (95 * S, 9.0)
            ]
        );
        // On both bounds: 30s and 90s become the frame, as for `posrange`.
        let w = window(&ts[..7], &vs, 90 * S);
        assert_eq!(
            points(RangeOp::Extend(ANCHORED), &w),
            [
                (30 * S, 3.0),
                (40 * S, 4.0),
                (50 * S, 5.0),
                (60 * S, 6.0),
                (70 * S, 7.0),
                (80 * S, 8.0),
                (90 * S, 9.0)
            ]
        );
        // Nothing after the start: no series.
        let w = window(&ts, &vs, 200 * S);
        assert!(points(RangeOp::Extend(ANCHORED), &w).is_empty());
    }
}
