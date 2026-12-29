//! The step grid a subquery evaluates its inner expression on, and in
//! [`eval`] the operator that hands the inner result to the function over it.
//!
//! `inner[1h:1m]` is a range query of its own, and the function over it
//! reads the inner steps as it reads stored samples. The outer steps share
//! one inner grid, wide enough for all their windows, because the inner
//! steps sit on multiples of the subquery's step and not on an outer one:
//! two outer steps then read the same inner step where their windows
//! overlap.

use std::time::Duration;

use promql_parser::ast::SubqueryExpr;

use crate::error::EngineError;
use crate::params::Params;
use crate::plan::{check_steps, check_time_bound, duration_ms, RangeQuery};

pub(crate) mod eval;
#[cfg(test)]
mod tests;

/// The step of `sq`: the one written, or `default` for `[1h:]`.
///
/// A written step below 0.5ms rounds to 0 and stays 0 here. Reading it as
/// "none written" would answer `[1h:0.0001]` on the default step; Go Prometheus
/// divides by that zero and fails the query. `[1h:0]` does take the default:
/// the AST spells it as no step, and the Go Prometheus grammar refuses it where
/// `promql-parser` does not.
pub(crate) fn step_ms(sq: &SubqueryExpr, default: Duration) -> Result<i64, EngineError> {
    if sq.step_secs != 0.0 {
        return duration_ms("the subquery step", sq.step_secs);
    }
    // Saturated rather than refused: `grid` names the limit it is past.
    Ok(i64::try_from(default.as_millis()).unwrap_or(i64::MAX))
}

/// `subqueryEvaluationTimes` of Go Prometheus: the grid that answers `window`,
/// the outer grid with the subquery's range, offset and `@`. `None` where no
/// multiple of `step_ms` falls in it, as in `x[30s:1m]` at 1m30s; `eval` in Go
/// Prometheus then answers with no series and never looks at the inner
/// expression.
///
/// The result is bounded like a caller's range: it is the outer grid of any
/// subquery inside this one, so without the bound a few nested offsets would
/// add up past `i64`.
pub(crate) fn grid(
    window: &Params,
    step_ms: i64,
    lookback_ms: i64,
) -> Result<Option<RangeQuery>, EngineError> {
    if step_ms <= 0 {
        return Err(EngineError::Query(format!(
            "the subquery step must be positive, got {step_ms}ms"
        )));
    }
    check_time_bound("the subquery step", step_ms)?;
    // The outer end need not be an outer step. Reading up to it would
    // evaluate inner steps that no window reaches.
    let outer_steps = (window.end_ms - window.start_ms) / window.step_ms;
    let (after, end_ms) = Params {
        end_ms: window.start_ms + outer_steps * window.step_ms,
        ..*window
    }
    .select_range();
    // `/` truncates toward zero in Go and in Rust, so a negative quotient
    // rounds up and may already be past `after`: test the product rather
    // than always adding a step.
    let mut start_ms = step_ms * (after / step_ms);
    if start_ms <= after {
        start_ms += step_ms;
    }
    check_time_bound("the start of the subquery", start_ms)?;
    check_time_bound("the end of the subquery", end_ms)?;
    if start_ms > end_ms {
        return Ok(None);
    }
    let grid = RangeQuery {
        start_ms,
        end_ms,
        step_ms,
        lookback_ms,
    };
    check_steps("the subquery", &grid)?;
    Ok(Some(grid))
}
