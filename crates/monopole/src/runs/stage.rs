//! What every stage shares (`runs/stages/__init__.py`): cooperative cancellation, and the
//! stage's store writes, where a conflict caused by a cancel is a cancellation, not a failure.

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Map, Value};

use super::events;
use super::store::{Run, Store, StoreError};

/// How a stage ended other than by success (`StageCancelled`, or any other exception).
#[derive(Debug, Clone, PartialEq)]
pub enum StageError {
    Cancelled,
    Failed(String),
}

impl From<StoreError> for StageError {
    fn from(error: StoreError) -> Self {
        StageError::Failed(error.to_string())
    }
}

pub type StageResult<T> = Result<T, StageError>;

/// One stage's run of one run.
pub struct Context<'a> {
    pub store: &'a Store,
    pub run_id: &'a str,
    pub stage: &'static str,
    pub cancel: &'a AtomicBool,
}

impl Context<'_> {
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// `require_active`: the run while it is still in the stage.
    pub fn require_active(&self) -> StageResult<Run> {
        if self.cancelled() {
            return Err(StageError::Cancelled);
        }
        let Some(run) = self.store.get(self.run_id)? else {
            return Err(StageError::Failed(format!("Run {} not found", self.run_id)));
        };
        if run.status == "cancelled" {
            return Err(StageError::Cancelled);
        }
        if run.status != self.stage {
            return Err(StageError::Failed(format!(
                "Run {} is no longer {}; current status is {}",
                self.run_id, self.stage, run.status
            )));
        }
        Ok(run)
    }

    /// `translate_cancellation`: a store conflict, as a cancellation when the run was
    /// cancelled.
    pub fn translate(&self, error: StoreError) -> StageError {
        let cancelled =
            matches!(self.store.get(self.run_id), Ok(Some(run)) if run.status == "cancelled");
        if self.cancelled() || cancelled {
            return StageError::Cancelled;
        }
        StageError::Failed(error.to_string())
    }

    pub fn record(&self, value: &Value, result: bool) -> StageResult<Run> {
        self.store
            .record_stage(self.run_id, self.stage, value, result)
            .map_err(|error| self.translate(error))
    }

    /// Appends an activity event; a failure to record it never affects the stage.
    pub fn event(&self, phase: &str, message: &str, details: Map<String, Value>) {
        let recorded = events::sanitize(self.stage, phase, message, details)
            .map_err(StoreError::Invalid)
            .and_then(|event| self.store.append_run_event(self.run_id, &event));
        if let Err(error) = recorded {
            eprintln!(
                "Run {} {} activity could not be recorded: {error}",
                self.run_id, self.stage
            );
        }
    }

    /// Runs `work` inside the store's write barrier for the stage.
    pub fn barrier<T>(&self, work: impl FnOnce() -> T) -> StageResult<T> {
        self.require_active()?;
        self.store
            .with_write_barrier(self.run_id, self.stage, work)
            .map_err(|error| self.translate(error))
    }
}

/// A JSON object from `(key, value)` pairs, in order.
pub fn object<const N: usize>(pairs: [(&str, Value); N]) -> Map<String, Value> {
    pairs
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}
