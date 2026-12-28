//! The one deadline of an engine call, from [`EngineOptions::timeout`].
//!
//! [`EngineOptions::timeout`]: super::EngineOptions::timeout

use std::future::Future;
use std::time::Duration;

use tokio::time::{timeout_at, Instant};

use crate::error::{EngineError, QueryPhase};

/// Prometheus sets the same deadline as a context in `query.executionContext`
/// and reads it in `contextDone` (`promql/engine.go` at ccdfcea8). Taken once
/// at the start of a call and passed down, so a slow phase leaves less time to
/// the next one.
#[derive(Debug, Clone, Copy)]
pub(super) struct Deadline(Option<Instant>);

impl Deadline {
    /// A timeout too long for the clock to hold is no limit.
    pub(super) fn after(timeout: Option<Duration>) -> Self {
        Self(timeout.and_then(|timeout| Instant::now().checked_add(timeout)))
    }

    pub(super) fn check(self, phase: QueryPhase) -> Result<(), EngineError> {
        match self.0 {
            Some(at) if Instant::now() >= at => Err(EngineError::Timeout(phase)),
            _ => Ok(()),
        }
    }

    /// Run `work`, or drop it when the deadline passes. Dropping it aborts the
    /// tasks DataFusion spawned for it.
    ///
    /// `timeout_at` polls the work before its timer, so alone it would start
    /// work after the deadline, and accept work that passed it without
    /// yielding. The checks on both sides refuse those. An error from the work
    /// itself is kept: it says more than the timeout does.
    ///
    /// Without a deadline no timer is made. Tokio panics on one in a runtime
    /// built without `enable_time`, which works for an engine with no timeout.
    pub(super) async fn bound<T>(
        self,
        phase: QueryPhase,
        work: impl Future<Output = Result<T, EngineError>>,
    ) -> Result<T, EngineError> {
        let Some(at) = self.0 else {
            return work.await;
        };
        self.check(phase)?;
        let done = timeout_at(at, work)
            .await
            .map_err(|_| EngineError::Timeout(phase))??;
        self.check(phase)?;
        Ok(done)
    }
}
