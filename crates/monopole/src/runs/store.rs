//! The run database's writes (`runs/store.py`), schema v12: Python's v11 tables plus
//! `runs.stage_claim`, the daemon instance running a run's active stage, NULL while the stage
//! waits for the daemon. Every write is a compare-and-swap on the row's lifecycle, so a cancel,
//! a second writer, or a stale daemon can't move a run where its status no longer allows.
//!
//! Errors carry the Python store's messages: `Conflict` for `RunStoreConflictError` and its
//! subclasses, `Invalid` for `ValueError`.

use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use monopole_ces::canonical_json::{Style, dumps};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde_json::{Map, Value, json};

pub const SCHEMA_VERSION: i64 = 12;
pub const STAGES: [&str; 3] = ["scoring", "judging", "reflecting"];

/// `json.dumps(value, sort_keys=True)`: the store's JSON columns.
pub const SORTED: Style = Style {
    sort_keys: true,
    ensure_ascii: true,
    indent: None,
    compact: false,
};
/// pydantic's `model_dump_json()`: compact, in field order, UTF-8.
pub const PYDANTIC: Style = Style {
    sort_keys: false,
    ensure_ascii: false,
    indent: None,
    compact: true,
};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'created',
    created_at TEXT NOT NULL,
    auto_run INTEGER NOT NULL DEFAULT 0,
    data_selection TEXT,
    run_config TEXT,
    effective_config TEXT,
    turn_cohort TEXT,
    judging_plan TEXT,
    reflection_input TEXT,
    scoring_progress TEXT,
    scoring_result TEXT,
    scoring_succeeded INTEGER NOT NULL DEFAULT 0,
    judging_progress TEXT,
    judging_result TEXT,
    judging_succeeded INTEGER NOT NULL DEFAULT 0,
    reflecting_progress TEXT,
    reflecting_result TEXT,
    reflecting_succeeded INTEGER NOT NULL DEFAULT 0,
    reflection_review TEXT,
    reflection_review_revision INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    stage_claim TEXT
);
CREATE TABLE IF NOT EXISTS judge_calls (
    run_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    reviewer_position INTEGER NOT NULL,
    requested_model_id TEXT NOT NULL,
    rubric_id TEXT,
    status TEXT NOT NULL,
    reusable INTEGER NOT NULL,
    result_json TEXT,
    audit_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, request_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS run_events (
    run_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    stage TEXT NOT NULL,
    at TEXT NOT NULL,
    phase TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT NOT NULL,
    PRIMARY KEY (run_id, sequence),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
";

#[derive(Debug, Clone, PartialEq)]
pub enum StoreError {
    /// `RunStoreConflictError` (or a subclass): the row's state refused the write.
    Conflict(String),
    /// `ValueError`: the request itself is invalid, or the run doesn't exist.
    Invalid(String),
    /// The database failed, or was written by an incompatible Monopole.
    Database(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::Conflict(text) | StoreError::Invalid(text) | StoreError::Database(text) => {
                f.write_str(text)
            }
        }
    }
}

impl From<rusqlite::Error> for StoreError {
    fn from(error: rusqlite::Error) -> Self {
        StoreError::Database(error.to_string())
    }
}

pub type StoreResult<T> = Result<T, StoreError>;

fn conflict<T>(text: impl Into<String>) -> StoreResult<T> {
    Err(StoreError::Conflict(text.into()))
}

fn invalid<T>(text: impl Into<String>) -> StoreResult<T> {
    Err(StoreError::Invalid(text.into()))
}

/// One `runs` row, with the JSON columns parsed. `data_selection_text` and `run_config_text`
/// keep the stored text, which `start` compares byte for byte.
#[derive(Debug, Clone)]
pub struct Run {
    pub run_id: String,
    pub status: String,
    pub auto_run: bool,
    pub data_selection: Option<Value>,
    pub data_selection_text: Option<String>,
    pub run_config: Option<Value>,
    pub run_config_text: Option<String>,
    pub effective_config: Option<Value>,
    pub turn_cohort: Option<Value>,
    pub judging_plan: Option<Value>,
    pub progress: [Option<Value>; 3],
    pub result: [Option<Value>; 3],
    pub succeeded: [bool; 3],
    pub reflection_review: Option<Value>,
    pub reflection_review_revision: i64,
    pub stage_claim: Option<String>,
    pub reflection_input: Option<Value>,
}

pub fn stage_index(stage: &str) -> Option<usize> {
    STAGES.iter().position(|s| *s == stage)
}

fn successor(stage: &str) -> &'static str {
    match stage {
        "scoring" => "judging",
        "judging" => "reflecting",
        _ => "complete",
    }
}

/// `_TRANSITIONS`.
fn allowed(from: &str, to: &str) -> bool {
    match from {
        "created" => matches!(to, "failed" | "cancelled"),
        "scoring" => matches!(to, "judging" | "failed" | "cancelled"),
        "judging" => matches!(to, "reflecting" | "failed" | "cancelled"),
        "reflecting" => matches!(to, "complete" | "failed" | "cancelled"),
        _ => false,
    }
}

impl Run {
    pub fn is_active(&self) -> bool {
        STAGES.contains(&self.status.as_str())
    }

    /// Whether the active stage's worker returned and finalized successfully.
    pub fn current_stage_succeeded(&self) -> bool {
        match self.status.as_str() {
            "scoring" => self.succeeded[0],
            "judging" => self.succeeded[1],
            "reflecting" | "complete" => self.succeeded[2],
            _ => false,
        }
    }

    pub fn stage_result(&self, stage: &str) -> Option<&Value> {
        stage_index(stage).and_then(|i| self.result[i].as_ref())
    }

    pub fn stage_progress(&self, stage: &str) -> Option<&Value> {
        stage_index(stage).and_then(|i| self.progress[i].as_ref())
    }
}

fn parse(text: Option<String>) -> Option<Value> {
    text.and_then(|t| serde_json::from_str(&t).ok())
}

fn row_to_run(row: &rusqlite::Row) -> rusqlite::Result<Run> {
    let text = |name: &str| row.get::<_, Option<String>>(name);
    let flag = |name: &str| row.get::<_, i64>(name).map(|v| v != 0);
    let data_selection_text = text("data_selection")?;
    let run_config_text = text("run_config")?;
    Ok(Run {
        run_id: row.get("run_id")?,
        status: row.get("status")?,
        auto_run: flag("auto_run")?,
        data_selection: parse(data_selection_text.clone()),
        data_selection_text,
        run_config: parse(run_config_text.clone()),
        run_config_text,
        effective_config: parse(text("effective_config")?),
        turn_cohort: parse(text("turn_cohort")?),
        judging_plan: parse(text("judging_plan")?),
        progress: [
            parse(text("scoring_progress")?),
            parse(text("judging_progress")?),
            parse(text("reflecting_progress")?),
        ],
        result: [
            parse(text("scoring_result")?),
            parse(text("judging_result")?),
            parse(text("reflecting_result")?),
        ],
        succeeded: [
            flag("scoring_succeeded")?,
            flag("judging_succeeded")?,
            flag("reflecting_succeeded")?,
        ],
        reflection_review: parse(text("reflection_review")?),
        reflection_review_revision: row.get("reflection_review_revision")?,
        stage_claim: text("stage_claim")?,
        reflection_input: parse(text("reflection_input")?),
    })
}

/// The run database, opened for writing. One connection behind a lock, as the Python store
/// holds one; stage threads share it.
pub struct Store {
    connection: Mutex<Connection>,
}

/// A run ID as Python makes one: `run-` and 8 hex digits of a random UUID.
fn new_run_id() -> String {
    let mut bytes = [0u8; 4];
    getrandom(&mut bytes);
    format!("run-{}", hex::encode(bytes))
}

pub fn getrandom(bytes: &mut [u8]) {
    use std::io::Read;
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(bytes);
    }
}

pub fn now() -> String {
    monopole_ces::time::DateTime::now().isoformat()
}

/// `_encode_data_selection`'s checks, and its text: `json.dumps(asdict(selection),
/// sort_keys=True)`.
pub fn encode_selection(selection: &Value) -> StoreResult<String> {
    let ids = selection["session_ids"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if ids.is_empty() {
        return invalid("selection must include at least one session");
    }
    let ids: Vec<&str> = ids.iter().filter_map(Value::as_str).collect();
    if ids.iter().any(|id| id.trim().is_empty()) {
        return invalid("selection session IDs must be nonblank");
    }
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != ids.len() {
        return invalid("selection session IDs must be unique");
    }
    let value = json!({
        "since": selection.get("since").cloned().unwrap_or(Value::Null),
        "until": selection.get("until").cloned().unwrap_or(Value::Null),
        "timezone": selection.get("timezone").cloned().unwrap_or(Value::Null),
        "session_ids": ids,
    });
    Ok(dumps(&value, &SORTED))
}

/// `_encode_turn_cohort`'s checks.
fn check_cohort(cohort: &Value) -> StoreResult<()> {
    let turns = cohort["turns"].as_array().filter(|t| !t.is_empty());
    let sessions = cohort["sessions"].as_array().filter(|s| !s.is_empty());
    let Some(turns) = turns else {
        return invalid("turn cohort must contain at least one turn");
    };
    let Some(sessions) = sessions else {
        return invalid("turn cohort must contain at least one session");
    };
    if cohort["turn_count"] != json!(turns.len()) {
        return invalid("turn cohort turn_count does not match turns");
    }
    if cohort["session_count"] != json!(sessions.len()) {
        return invalid("turn cohort session_count does not match sessions");
    }
    if !cohort["cohort_id"]
        .as_str()
        .is_some_and(|id| !id.is_empty())
    {
        return invalid("turn cohort must have a cohort_id");
    }
    let mut traces = std::collections::HashSet::new();
    let mut cases = std::collections::HashSet::new();
    for turn in turns {
        let nonblank = |key: &str| turn[key].as_str().is_some_and(|v| !v.is_empty());
        let case_ids: Vec<&str> = turn["case_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|v| !v.is_empty())
            .collect();
        if !nonblank("trace_id")
            || !nonblank("conversation_id")
            || case_ids.is_empty()
            || turn["case_ids"].as_array().map(Vec::len) != Some(case_ids.len())
        {
            return invalid("turn cohort entries require trace_id, case_ids, and conversation_id");
        }
        let trace = turn["trace_id"].as_str().unwrap_or_default();
        if traces.contains(trace) || case_ids.iter().any(|c| cases.contains(*c)) {
            return invalid("turn cohort entries must be unique");
        }
        if !(turn["model"].is_null() || nonblank("model")) {
            return invalid("turn cohort model must be null or a nonblank string");
        }
        if !turn["model_family"]
            .as_str()
            .is_some_and(|f| !f.trim().is_empty())
        {
            return invalid("turn cohort model family must be a nonblank string");
        }
        traces.insert(trace.to_string());
        cases.extend(case_ids.iter().map(|c| c.to_string()));
    }
    Ok(())
}

/// `_judging_plan_matches_cohort`.
fn plan_matches_cohort(plan: &Value, cohort: &Value) -> bool {
    let (Some(cohort_sessions), Some(cohort_turns)) =
        (cohort["sessions"].as_array(), cohort["turns"].as_array())
    else {
        return false;
    };
    let mut session_turns: Vec<(String, i64)> = Vec::new();
    for session in cohort_sessions {
        let (Some(id), Some(count)) = (
            session["conversation_id"].as_str(),
            session["turn_count"].as_i64(),
        ) else {
            return false;
        };
        if session_turns.iter().any(|(s, _)| s == id) {
            return false;
        }
        session_turns.push((id.to_string(), count));
    }
    let mut turn_sessions: Vec<(String, String)> = Vec::new();
    for turn in cohort_turns {
        let (Some(trace), Some(owner)) =
            (turn["trace_id"].as_str(), turn["conversation_id"].as_str())
        else {
            return false;
        };
        if turn_sessions.iter().any(|(t, _)| t == trace) {
            return false;
        }
        turn_sessions.push((trace.to_string(), owner.to_string()));
    }
    let planned = plan["sessions"].as_array().cloned().unwrap_or_default();
    let planned_turns: usize = planned
        .iter()
        .map(|s| s["turns"].as_array().map_or(0, Vec::len))
        .sum();
    if planned_turns != cohort_turns.len() {
        return false;
    }
    let mut seen: Vec<String> = Vec::new();
    for session in &planned {
        let id = session["conversation_id"].as_str().unwrap_or_default();
        let turns = session["turns"].as_array().cloned().unwrap_or_default();
        let expected_count = session_turns.iter().find(|(s, _)| s == id).map(|(_, c)| *c);
        if seen.iter().any(|s| s == id) || Some(turns.len() as i64) != expected_count {
            return false;
        }
        seen.push(id.to_string());
        let coverage: Vec<&str> = turns
            .iter()
            .filter_map(|t| t["trace_id"].as_str())
            .collect();
        let expected: Vec<&str> = turn_sessions
            .iter()
            .filter(|(_, owner)| owner == id)
            .map(|(t, _)| t.as_str())
            .collect();
        if coverage != expected {
            return false;
        }
        let reviewers = session["reviewers"].as_array().cloned().unwrap_or_default();
        for reviewer in &reviewers {
            match reviewer["status"].as_str() {
                Some("skipped") if !reviewer["window_plan"].is_null() => return false,
                Some("skipped") => {}
                Some("planned") if !reviewer["window_plan"].is_null() => {}
                _ => return false,
            }
        }
        let positions: Vec<i64> = reviewers
            .iter()
            .filter_map(|r| r["position"].as_i64())
            .collect();
        if positions != (1..=reviewers.len() as i64).collect::<Vec<_>>() {
            return false;
        }
    }
    let mut seen_sorted = seen;
    seen_sorted.sort();
    let mut expected: Vec<String> = session_turns.into_iter().map(|(s, _)| s).collect();
    expected.sort();
    seen_sorted == expected
}

/// The `created_at` text a judge call record carries in pydantic's JSON mode (`...Z`), as
/// `datetime.isoformat()` stores it (`+00:00`).
fn stored_time(text: &str) -> String {
    match text.strip_suffix('Z') {
        Some(base) => format!("{base}+00:00"),
        None => text.to_string(),
    }
}

impl Store {
    /// Opens the run database, creating its tables when it is new; refuses one another schema
    /// wrote, since the run database is disposable pre-release state that is never migrated.
    pub fn open(path: &Path) -> StoreResult<Store> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let connection = Connection::open(path)?;
        connection.busy_timeout(Duration::from_millis(5000))?;
        let version: i64 = connection.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        let has_runs: Option<i64> = connection
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'runs'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let fresh = version == 0 && has_runs.is_none();
        if !fresh && version != SCHEMA_VERSION {
            return Err(StoreError::Database(format!(
                "unsupported run database schema: {version}; delete {} to start with an empty \
                 run database",
                path.display()
            )));
        }
        connection.query_row("PRAGMA journal_mode=WAL", [], |_| Ok(()))?;
        connection.execute_batch(&format!(
            "BEGIN IMMEDIATE; {SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;"
        ))?;
        Ok(Store {
            connection: Mutex::new(connection),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Connection> {
        self.connection.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn row(connection: &Connection, run_id: &str) -> StoreResult<Run> {
        connection
            .query_row(
                "SELECT * FROM runs WHERE run_id = ?",
                params![run_id],
                row_to_run,
            )
            .optional()?
            .ok_or_else(|| StoreError::Invalid(format!("Run {run_id} not found")))
    }

    pub fn create(&self) -> StoreResult<Run> {
        let connection = self.lock();
        let run_id = new_run_id();
        connection.execute(
            "INSERT INTO runs (run_id, status, created_at) VALUES (?, 'created', ?)",
            params![run_id, now()],
        )?;
        Self::row(&connection, &run_id)
    }

    pub fn get(&self, run_id: &str) -> StoreResult<Option<Run>> {
        let connection = self.lock();
        match Self::row(&connection, run_id) {
            Ok(run) => Ok(Some(run)),
            Err(StoreError::Invalid(_)) => Ok(None),
            Err(other) => Err(other),
        }
    }

    /// Every run in an active stage, oldest first.
    pub fn list_active(&self) -> StoreResult<Vec<Run>> {
        let connection = self.lock();
        let mut statement = connection.prepare(
            "SELECT * FROM runs WHERE status IN ('scoring', 'judging', 'reflecting') \
             ORDER BY created_at ASC",
        )?;
        let rows = statement.query_map([], row_to_run)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn delete(&self, run_id: &str) -> StoreResult<()> {
        let mut connection = self.lock();
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let run = Self::row(&transaction, run_id)?;
        if run.is_active() {
            return conflict(format!(
                "Run {run_id} is {}; cancel it before deleting",
                run.status
            ));
        }
        for table in ["judge_calls", "run_events", "runs"] {
            transaction.execute(
                &format!("DELETE FROM {table} WHERE run_id = ?"),
                params![run_id],
            )?;
        }
        transaction.commit()?;
        Ok(())
    }

    fn write_created_only(
        &self,
        run_id: &str,
        column: &str,
        value: rusqlite::types::Value,
    ) -> StoreResult<Run> {
        let connection = self.lock();
        let run = Self::row(&connection, run_id)?;
        if run.status != "created" {
            return conflict(lifecycle_message(run_id, &run.status));
        }
        let changed = connection.execute(
            &format!("UPDATE runs SET {column} = ? WHERE run_id = ? AND status = 'created'"),
            params![value, run_id],
        )?;
        if changed != 1 {
            let latest = Self::row(&connection, run_id)?;
            return conflict(lifecycle_message(run_id, &latest.status));
        }
        Self::row(&connection, run_id)
    }

    pub fn save_selection(&self, run_id: &str, selection: &Value) -> StoreResult<Run> {
        let encoded = encode_selection(selection)?;
        self.write_created_only(run_id, "data_selection", encoded.into())
    }

    /// Saves a requested configuration, already validated (`RunConfig`), as pydantic dumps it.
    pub fn save_config(&self, run_id: &str, config: &Value) -> StoreResult<Run> {
        self.write_created_only(run_id, "run_config", dumps(config, &PYDANTIC).into())
    }

    pub fn save_auto_run(&self, run_id: &str, auto_run: bool) -> StoreResult<Run> {
        self.write_created_only(run_id, "auto_run", i64::from(auto_run).into())
    }

    /// Atomically pins the cohort and effective configuration and moves created to scoring,
    /// unclaimed, for the daemon to run.
    pub fn start(
        &self,
        run_id: &str,
        expected_selection: &str,
        expected_config: &str,
        turn_cohort: &Value,
        effective_config: &Value,
    ) -> StoreResult<Run> {
        check_cohort(turn_cohort)?;
        let requested: Value = serde_json::from_str(expected_config).unwrap_or(Value::Null);
        if effective_config["model_catalog_version"] != requested["model_catalog_version"]
            || effective_config["rubric_catalog_version"] != requested["rubric_catalog_version"]
        {
            return invalid("effective configuration does not match requested catalogs");
        }
        let encoded_cohort = dumps(turn_cohort, &SORTED);
        let encoded_effective = dumps(effective_config, &PYDANTIC);
        let connection = self.lock();
        let run = Self::row(&connection, run_id)?;
        if run.status != "created" {
            return conflict(lifecycle_message(run_id, &run.status));
        }
        if run.data_selection_text.as_deref() != Some(expected_selection) {
            return conflict(format!(
                "Run {run_id} data selection changed while pinning inputs"
            ));
        }
        match run.run_config_text.as_deref() {
            None => return invalid("run configuration required before start"),
            Some(text) if text != expected_config => {
                return conflict(format!(
                    "Run {run_id} configuration changed while pinning inputs"
                ));
            }
            Some(_) => {}
        }
        if run.turn_cohort.is_some() || run.effective_config.is_some() {
            return conflict(format!("Run {run_id} immutable inputs are already pinned"));
        }
        let changed = connection.execute(
            "UPDATE runs SET status = 'scoring', turn_cohort = ?, effective_config = ?, \
             stage_claim = NULL WHERE run_id = ? AND status = 'created' AND data_selection = ? \
             AND run_config = ? AND turn_cohort IS NULL AND effective_config IS NULL",
            params![
                encoded_cohort,
                encoded_effective,
                run_id,
                expected_selection,
                expected_config
            ],
        )?;
        if changed != 1 {
            let latest = Self::row(&connection, run_id)?;
            if latest.status != "created" {
                return conflict(lifecycle_message(run_id, &latest.status));
            }
            return conflict(format!("Run {run_id} inputs changed while starting"));
        }
        Self::row(&connection, run_id)
    }

    /// Records a stage's progress (`result` false) or result while the run is still in it.
    pub fn record_stage(
        &self,
        run_id: &str,
        stage: &str,
        value: &Value,
        result: bool,
    ) -> StoreResult<Run> {
        if stage_index(stage).is_none() {
            return invalid("stage must be scoring, judging, or reflecting");
        }
        let field = format!("{stage}_{}", if result { "result" } else { "progress" });
        if !value.is_object() {
            return invalid(format!("{field} must be a mapping"));
        }
        let encoded = dumps(value, &SORTED);
        let connection = self.lock();
        let run = Self::row(&connection, run_id)?;
        if run.status != stage {
            return conflict(format!(
                "Run {run_id} is no longer {stage}; current status is {}",
                run.status
            ));
        }
        if field == "reflecting_result" && run.reflection_review.is_some() {
            return conflict(format!(
                "Reflection review conflict for {run_id}: reflection evidence is immutable after review initialization"
            ));
        }
        let changed = connection.execute(
            &format!("UPDATE runs SET {field} = ? WHERE run_id = ? AND status = ?"),
            params![encoded, run_id, stage],
        )?;
        if changed != 1 {
            return conflict(format!("Run {run_id} changed while writing {field}"));
        }
        Self::row(&connection, run_id)
    }

    /// Pins the reflection input of a reflecting run once (`pin_reflection_input`): an equal
    /// pinned input returns the run, a different one is a conflict.
    pub fn pin_reflection_input(&self, run_id: &str, input: &Value) -> StoreResult<Run> {
        if !input.is_object() {
            return invalid("reflection input must be a mapping");
        }
        let encoded = dumps(input, &SORTED);
        let connection = self.lock();
        let run = Self::row(&connection, run_id)?;
        if run.status != "reflecting" {
            return conflict(format!(
                "Run {run_id} can only pin reflection input while reflecting; current status is {}",
                run.status
            ));
        }
        if let Some(current) = &run.reflection_input {
            if same_value(current, input) {
                return Ok(run);
            }
            return conflict(format!("Run {run_id} reflection input is already pinned"));
        }
        let changed = connection.execute(
            "UPDATE runs SET reflection_input = ? \
             WHERE run_id = ? AND status = 'reflecting' AND reflection_input IS NULL",
            params![encoded, run_id],
        )?;
        if changed != 1 {
            return conflict(format!(
                "Run {run_id} changed while pinning reflection input"
            ));
        }
        Self::row(&connection, run_id)
    }

    /// Marks a returned stage successful and, with `advance`, moves the run to the next stage,
    /// unclaimed, for the daemon to run.
    pub fn finalize_stage_success(
        &self,
        run_id: &str,
        stage: &str,
        advance: bool,
    ) -> StoreResult<Run> {
        if stage_index(stage).is_none() {
            return invalid("stage must be scoring, judging, or reflecting");
        }
        let new_status = if advance { successor(stage) } else { stage };
        let connection = self.lock();
        let run = Self::row(&connection, run_id)?;
        if run.status != stage {
            return conflict(format!(
                "Run {run_id} expected {stage}; current status is {}",
                run.status
            ));
        }
        if run.stage_result(stage).is_none() {
            return conflict(format!(
                "Run {run_id} {stage} cannot finalize without a result"
            ));
        }
        let claim = if advance { ", stage_claim = NULL" } else { "" };
        let changed = connection.execute(
            &format!(
                "UPDATE runs SET {stage}_succeeded = 1, status = ?{claim} \
                 WHERE run_id = ? AND status = ? AND {stage}_result IS NOT NULL"
            ),
            params![new_status, run_id, stage],
        )?;
        if changed != 1 {
            return conflict(format!("Run {run_id} changed while finalizing {stage}"));
        }
        Self::row(&connection, run_id)
    }

    /// Moves a run from `expected` to `new` (Continue), unclaimed. A stage's successor needs
    /// the stage to have finalized successfully.
    pub fn transition(&self, run_id: &str, expected: &str, new: &str) -> StoreResult<Run> {
        if expected == "created" && new == "scoring" {
            return conflict(format!(
                "Run {run_id} must use start() to transition from created to scoring"
            ));
        }
        if !allowed(expected, new) {
            return invalid(format!("Invalid transition: {expected} -> {new}"));
        }
        let guard = if stage_index(expected).is_some() && successor(expected) == new {
            format!(" AND {expected}_succeeded = 1")
        } else {
            String::new()
        };
        let connection = self.lock();
        let changed = connection.execute(
            &format!(
                "UPDATE runs SET status = ?, stage_claim = NULL WHERE run_id = ? AND status = ?{guard}"
            ),
            params![new, run_id, expected],
        )?;
        if changed != 1 {
            let latest = Self::row(&connection, run_id)?;
            if latest.status == expected && !guard.is_empty() {
                return conflict(format!(
                    "Run {run_id} {expected} has not finalized successfully"
                ));
            }
            return conflict(format!(
                "Run {run_id} expected {expected}; current status is {}",
                latest.status
            ));
        }
        Self::row(&connection, run_id)
    }

    pub fn fail(&self, run_id: &str, expected: &str, error: &str) -> StoreResult<Run> {
        if !allowed(expected, "failed") {
            return invalid(format!("Run status {expected} cannot fail"));
        }
        if error.trim().is_empty() {
            return invalid("error must be a nonblank string");
        }
        let connection = self.lock();
        let changed = connection.execute(
            "UPDATE runs SET status = 'failed', error = ? WHERE run_id = ? AND status = ?",
            params![error, run_id, expected],
        )?;
        if changed != 1 {
            let latest = Self::row(&connection, run_id)?;
            return conflict(format!(
                "Run {run_id} expected {expected}; current status is {}",
                latest.status
            ));
        }
        Self::row(&connection, run_id)
    }

    /// Pins the judging plan, checked against the pinned cohort, or accepts the identical plan a
    /// resumed run already pinned.
    pub fn pin_judging_plan(&self, run_id: &str, plan: &Value) -> StoreResult<Run> {
        let connection = self.lock();
        let run = Self::row(&connection, run_id)?;
        if run.status != "judging" {
            return conflict(format!(
                "Run {run_id} can only pin a judging plan while judging; current status is {}",
                run.status
            ));
        }
        let cohort = run.turn_cohort.clone().unwrap_or(Value::Null);
        if !cohort.is_object() || cohort["cohort_id"] != plan["cohort_id"] {
            return conflict(format!(
                "Run {run_id} judging plan cohort does not match its pinned cohort"
            ));
        }
        if !plan_matches_cohort(plan, &cohort) {
            return conflict(format!(
                "Run {run_id} judging plan contents do not match its pinned cohort"
            ));
        }
        if let Some(current) = &run.judging_plan {
            if same_value(current, plan) {
                return Ok(run);
            }
            return conflict(format!("Run {run_id} judging plan is already pinned"));
        }
        let changed = connection.execute(
            "UPDATE runs SET judging_plan = ? WHERE run_id = ? AND status = 'judging' \
             AND judging_plan IS NULL",
            params![dumps(plan, &PYDANTIC), run_id],
        )?;
        if changed != 1 {
            return conflict(format!("Run {run_id} changed while pinning judging plan"));
        }
        Self::row(&connection, run_id)
    }

    /// Inserts one immutable judge call record (`JudgeCallRecord.model_dump(mode="json")`), or
    /// accepts identical content already stored.
    pub fn record_judge_call(&self, run_id: &str, record: &Value) -> StoreResult<()> {
        let mut connection = self.lock();
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let run = Self::row(&transaction, run_id)?;
        if run.status != "judging" {
            return conflict(format!(
                "Run {run_id} can only record judge calls while judging"
            ));
        }
        let request_id = record["request_id"].as_str().unwrap_or_default();
        if let Some(stored) = Self::judge_call(&transaction, run_id, request_id, false)? {
            if !same_call(&stored, record) {
                return conflict(format!(
                    "Run {run_id} judge call already exists with different content: {request_id}"
                ));
            }
            transaction.commit()?;
            return Ok(());
        }
        let result = match &record["result"] {
            Value::Null => None,
            value => Some(dumps(value, &SORTED)),
        };
        transaction.execute(
            "INSERT INTO judge_calls (run_id, request_id, phase, conversation_id, \
             reviewer_position, requested_model_id, rubric_id, status, reusable, result_json, \
             audit_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                run_id,
                request_id,
                record["phase"].as_str(),
                record["conversation_id"].as_str(),
                record["reviewer_position"].as_i64(),
                record["requested_model_id"].as_str(),
                record["rubric_id"].as_str(),
                record["status"].as_str(),
                i64::from(record["reusable"].as_bool().unwrap_or(false)),
                result,
                dumps(&record["audit"], &PYDANTIC),
                stored_time(record["created_at"].as_str().unwrap_or_default()),
            ],
        )?;
        transaction.commit()?;
        Ok(())
    }

    fn judge_call(
        connection: &Connection,
        run_id: &str,
        request_id: &str,
        reusable_only: bool,
    ) -> StoreResult<Option<Value>> {
        let sql = format!(
            "SELECT * FROM judge_calls WHERE run_id = ? AND request_id = ?{}",
            if reusable_only {
                " AND reusable = 1"
            } else {
                ""
            }
        );
        Ok(connection
            .query_row(&sql, params![run_id, request_id], call_from_row)
            .optional()?)
    }

    /// An exact reusable success, never an audit-only call.
    pub fn get_judge_call(&self, run_id: &str, request_id: &str) -> StoreResult<Option<Value>> {
        Self::judge_call(&self.lock(), run_id, request_id, true)
    }

    pub fn list_judge_calls(&self, run_id: &str) -> StoreResult<Vec<Value>> {
        let connection = self.lock();
        let mut statement = connection
            .prepare("SELECT * FROM judge_calls WHERE run_id = ? ORDER BY created_at, rowid")?;
        let rows = statement.query_map(params![run_id], call_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Appends one sanitized event (`super::events::Event`) with the next sequence, keeping only
    /// the newest events of its stage.
    pub fn append_run_event(&self, run_id: &str, event: &super::events::Event) -> StoreResult<i64> {
        let mut connection = self.lock();
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        Self::row(&transaction, run_id)?;
        let sequence: i64 = transaction.query_row(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM run_events WHERE run_id = ?",
            params![run_id],
            |r| r.get(0),
        )?;
        transaction.execute(
            "INSERT INTO run_events (run_id, sequence, stage, at, phase, message, details_json) \
             VALUES (?, ?, ?, ?, ?, ?, ?)",
            params![
                run_id,
                sequence,
                event.stage,
                event.at,
                event.phase,
                event.message,
                dumps(&Value::Object(event.details.clone()), &SORTED)
            ],
        )?;
        let limit = match event.stage {
            "judging" => 1000,
            _ => 100,
        };
        transaction.execute(
            "DELETE FROM run_events WHERE run_id = ? AND stage = ? AND sequence NOT IN \
             (SELECT sequence FROM run_events WHERE run_id = ? AND stage = ? \
             ORDER BY sequence DESC LIMIT ?)",
            params![run_id, event.stage, run_id, event.stage, limit],
        )?;
        transaction.commit()?;
        Ok(sequence)
    }

    /// Runs `work` (external writes, such as Score writes to CES) inside a write transaction
    /// that first checks the run is still in `expected`, so a cancel waits for the writes to
    /// finish instead of landing among them.
    pub fn with_write_barrier<T>(
        &self,
        run_id: &str,
        expected: &str,
        work: impl FnOnce() -> T,
    ) -> StoreResult<T> {
        let mut connection = self.lock();
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let run = Self::row(&transaction, run_id)?;
        if run.status != expected {
            return conflict(format!(
                "Run {run_id} is no longer {expected}; current status is {}",
                run.status
            ));
        }
        let found = work();
        transaction.commit()?;
        Ok(found)
    }

    /// Writes a run's reflection review with compare-and-swap on its revision
    /// (`_write_reflection_review`): `initialize` starts the pending review of a reflecting run
    /// whose evidence is finalized and names a successful candidate; otherwise it replaces the
    /// pending review of a completed run. Each write bumps the revision.
    pub fn write_reflection_review(
        &self,
        run_id: &str,
        review: &Value,
        expected_revision: i64,
        initialize: bool,
    ) -> StoreResult<Run> {
        if expected_revision < 0 {
            return invalid("expected_revision must be a non-negative integer");
        }
        let Some(object) = review.as_object() else {
            return invalid("reflection review must be a JSON object");
        };
        let new_status = object.get("status").and_then(Value::as_str).unwrap_or("");
        if !["pending", "promoted", "partial", "dismissed"].contains(&new_status) {
            return invalid(
                "reflection review status must be one of: dismissed, partial, pending, promoted",
            );
        }
        if initialize && new_status != "pending" {
            return invalid("initial reflection review status must be pending");
        }
        // `json.dumps(dict(review), sort_keys=True)`.
        let encoded = dumps(
            review,
            &Style {
                sort_keys: true,
                ensure_ascii: true,
                indent: None,
                compact: false,
            },
        );
        let mut connection = self.lock();
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let run = Self::row(&transaction, run_id)?;
        let lifecycle = |message: &str| {
            conflict(format!(
                "Reflection review conflict for {run_id}: {message}"
            ))
        };
        let required = if initialize { "reflecting" } else { "complete" };
        if run.status != required {
            return lifecycle(&if initialize {
                format!("run status {} is not reviewable", run.status)
            } else {
                format!(
                    "review mutations require a completed run; current status is {}",
                    run.status
                )
            });
        }
        let revision = run.reflection_review_revision;
        if revision != expected_revision {
            return conflict(format!(
                "Reflection review revision conflict for {run_id}: expected \
                 {expected_revision}, current {revision}"
            ));
        }
        let current_status = run
            .reflection_review
            .as_ref()
            .and_then(|r| r["status"].as_str())
            .map(str::to_string);
        match (&run.reflection_review, initialize) {
            (Some(_), true) => return lifecycle("review is already initialized"),
            (None, false) => return lifecycle("review is not initialized"),
            _ => {}
        }
        if let Some(status) = current_status.as_deref() {
            if ["promoted", "partial", "dismissed"].contains(&status) {
                return lifecycle(&format!("review is already resolved as {status}"));
            }
            if !initialize && status != "pending" {
                return lifecycle("stored review status is invalid");
            }
        }
        if initialize {
            let Some(evidence) = &run.result[2] else {
                return lifecycle("reflection evidence is not finalized");
            };
            let selected = object.get("selected_candidate_id").and_then(Value::as_str);
            let present = evidence["attempts"].as_array().is_some_and(|attempts| {
                attempts.iter().any(|a| {
                    a["status"] == "succeeded"
                        && selected.is_some_and(|id| !id.is_empty() && a["candidate_id"] == id)
                })
            });
            if !present {
                return lifecycle(
                    "selected candidate is not present in finalized reflection evidence",
                );
            }
        }
        let changed = transaction.execute(
            "UPDATE runs SET reflection_review = ?, \
             reflection_review_revision = reflection_review_revision + 1 \
             WHERE run_id = ? AND reflection_review_revision = ? AND status = ?",
            params![encoded, run_id, expected_revision, required],
        )?;
        if changed != 1 {
            return lifecycle("run or reflection evidence changed while writing review");
        }
        let updated = Self::row(&transaction, run_id)?;
        transaction.commit()?;
        Ok(updated)
    }

    /// Cancels a run that is created or in an active stage whose reflection hasn't finalized.
    pub fn cancel_if_safe(&self, run_id: &str) -> StoreResult<Run> {
        let connection = self.lock();
        let changed = connection.execute(
            "UPDATE runs SET status = 'cancelled' WHERE run_id = ? \
             AND status IN ('created', 'scoring', 'judging', 'reflecting') \
             AND reflecting_result IS NULL AND reflection_review IS NULL",
            params![run_id],
        )?;
        if changed != 1 {
            let run = Self::row(&connection, run_id)?;
            let finalizing = run.result[2].is_some() || run.reflection_review.is_some();
            let reason = if finalizing {
                "reflection is finalizing".to_string()
            } else {
                format!("current status is {}", run.status)
            };
            return conflict(format!("Run {run_id} cannot be cancelled because {reason}"));
        }
        Self::row(&connection, run_id)
    }

    /// Claims an unclaimed active run whose stage hasn't finalized, for daemon instance `claim`;
    /// false when another claim, a status change, or a finalized stage came first.
    pub fn claim(&self, run_id: &str, stage: &str, claim: &str) -> StoreResult<bool> {
        if stage_index(stage).is_none() {
            return invalid("stage must be scoring, judging, or reflecting");
        }
        let connection = self.lock();
        let changed = connection.execute(
            &format!(
                "UPDATE runs SET stage_claim = ? WHERE run_id = ? AND status = ? \
                 AND stage_claim IS NULL AND {stage}_succeeded = 0"
            ),
            params![claim, run_id, stage],
        )?;
        Ok(changed == 1)
    }

    /// Hands a run claimed by an earlier daemon back to the queue (recovery found its stage may
    /// run again without repeating paid work).
    pub fn release_claim(&self, run_id: &str, stage: &str, claim: &str) -> StoreResult<bool> {
        let connection = self.lock();
        let changed = connection.execute(
            "UPDATE runs SET stage_claim = NULL WHERE run_id = ? AND status = ? AND stage_claim = ?",
            params![run_id, stage, claim],
        )?;
        Ok(changed == 1)
    }
}

fn lifecycle_message(run_id: &str, status: &str) -> String {
    format!("Run {run_id} can only be configured while created; current status is {status}")
}

fn call_from_row(row: &rusqlite::Row) -> rusqlite::Result<Value> {
    let result: Option<String> = row.get("result_json")?;
    let audit: String = row.get("audit_json")?;
    let created: String = row.get("created_at")?;
    let mut out = Map::new();
    out.insert(
        "request_id".into(),
        json!(row.get::<_, String>("request_id")?),
    );
    out.insert("phase".into(), json!(row.get::<_, String>("phase")?));
    out.insert(
        "conversation_id".into(),
        json!(row.get::<_, String>("conversation_id")?),
    );
    out.insert(
        "reviewer_position".into(),
        json!(row.get::<_, i64>("reviewer_position")?),
    );
    out.insert(
        "requested_model_id".into(),
        json!(row.get::<_, String>("requested_model_id")?),
    );
    out.insert(
        "rubric_id".into(),
        json!(row.get::<_, Option<String>>("rubric_id")?),
    );
    out.insert("status".into(), json!(row.get::<_, String>("status")?));
    out.insert(
        "reusable".into(),
        json!(row.get::<_, i64>("reusable")? != 0),
    );
    out.insert(
        "result".into(),
        result
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null),
    );
    out.insert(
        "audit".into(),
        serde_json::from_str(&audit).unwrap_or(Value::Null),
    );
    let created = match created.strip_suffix("+00:00") {
        Some(base) => format!("{base}Z"),
        None => created,
    };
    out.insert("created_at".into(), json!(created));
    Ok(Value::Object(out))
}

/// Whether two call records hold the same content, as pydantic compares them: datetimes by
/// instant and numbers by value.
fn same_call(a: &Value, b: &Value) -> bool {
    let mut a = a.clone();
    let mut b = b.clone();
    for record in [&mut a, &mut b] {
        if let Some(created) = record["created_at"].as_str() {
            record["created_at"] = json!(stored_time(created));
        }
    }
    same_value(&a, &b)
}

/// Equality as pydantic compares validated values: recursively, numbers by value.
pub fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_value(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, value)| y.get(key).is_some_and(|other| same_value(value, other)))
        }
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, Store) {
        let folder = tempfile::tempdir().unwrap();
        let store = Store::open(&folder.path().join("runs.db")).unwrap();
        (folder, store)
    }

    fn cohort() -> Value {
        json!({
            "schema_version": 3, "cohort_id": "sha256:x", "pinned_at": "2026-01-01T00:00:00+00:00",
            "turn_count": 1, "session_count": 1,
            "turns": [{"trace_id": "t1", "case_ids": ["t1"], "conversation_id": "s1",
                       "started_at": "2026-01-01T00:00:00+00:00", "model": "claude",
                       "model_family": "anthropic", "effort_level": null}],
            "sessions": [{"conversation_id": "s1", "turn_count": 1}],
        })
    }

    fn config() -> Value {
        json!({"model_catalog_version": "m", "rubric_catalog_version": "r"})
    }

    fn started(store: &Store) -> Run {
        let run = store.create().unwrap();
        store
            .save_selection(&run.run_id, &json!({"session_ids": ["s1"]}))
            .unwrap();
        let run = store.save_config(&run.run_id, &config()).unwrap();
        store
            .start(
                &run.run_id,
                run.data_selection_text.as_deref().unwrap(),
                run.run_config_text.as_deref().unwrap(),
                &cohort(),
                &config(),
            )
            .unwrap()
    }

    #[test]
    fn a_new_database_is_schema_12_and_another_schema_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("runs.db");
        drop(Store::open(&path).unwrap());
        let version: i64 = Connection::open(&path)
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, 12);
        Connection::open(&path)
            .unwrap()
            .execute_batch("PRAGMA user_version = 11")
            .unwrap();
        let Err(StoreError::Database(message)) = Store::open(&path) else {
            panic!("a v11 database must be refused");
        };
        assert!(message.starts_with("unsupported run database schema: 11; delete"));
    }

    #[test]
    fn setup_writes_only_while_created_and_start_pins_inputs_unclaimed() {
        let (_folder, store) = store();
        let run = started(&store);
        assert_eq!(run.status, "scoring");
        assert_eq!(run.stage_claim, None);
        assert_eq!(
            run.data_selection_text.as_deref(),
            Some(r#"{"session_ids": ["s1"], "since": null, "timezone": null, "until": null}"#)
        );
        let refused = store.save_auto_run(&run.run_id, true).unwrap_err();
        assert_eq!(
            refused,
            StoreError::Conflict(format!(
                "Run {} can only be configured while created; current status is scoring",
                run.run_id
            ))
        );
    }

    #[test]
    fn start_refuses_a_changed_selection_or_config() {
        let (_folder, store) = store();
        let run = store.create().unwrap();
        let run = store
            .save_selection(&run.run_id, &json!({"session_ids": ["s1"]}))
            .unwrap();
        let run = store.save_config(&run.run_id, &config()).unwrap();
        let error = store
            .start(
                &run.run_id,
                "{}",
                run.run_config_text.as_deref().unwrap(),
                &cohort(),
                &config(),
            )
            .unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("data selection changed while pinning inputs"))
        );
        let error = store
            .start(
                &run.run_id,
                run.data_selection_text.as_deref().unwrap(),
                r#"{"model_catalog_version":"m","rubric_catalog_version":"r","x":1}"#,
                &cohort(),
                &config(),
            )
            .unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("configuration changed while pinning inputs"))
        );
    }

    #[test]
    fn a_claim_is_taken_once_and_released_only_by_its_holder() {
        let (_folder, store) = store();
        let run = started(&store);
        assert!(store.claim(&run.run_id, "scoring", "a").unwrap());
        assert!(!store.claim(&run.run_id, "scoring", "b").unwrap());
        assert!(!store.release_claim(&run.run_id, "scoring", "b").unwrap());
        assert!(store.release_claim(&run.run_id, "scoring", "a").unwrap());
        assert!(store.claim(&run.run_id, "scoring", "b").unwrap());
    }

    #[test]
    fn finalizing_needs_a_result_and_advancing_unclaims_the_next_stage() {
        let (_folder, store) = store();
        let run = started(&store);
        store.claim(&run.run_id, "scoring", "a").unwrap();
        let error = store
            .finalize_stage_success(&run.run_id, "scoring", true)
            .unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("cannot finalize without a result"))
        );
        store
            .record_stage(&run.run_id, "scoring", &json!({"errors": 0}), true)
            .unwrap();
        let held = store
            .finalize_stage_success(&run.run_id, "scoring", false)
            .unwrap();
        assert_eq!(
            (held.status.as_str(), held.stage_claim.as_deref()),
            ("scoring", Some("a"))
        );
        assert!(
            !store.claim(&run.run_id, "scoring", "b").unwrap(),
            "a finalized stage isn't claimed"
        );
        let moved = store.transition(&run.run_id, "scoring", "judging").unwrap();
        assert_eq!(
            (moved.status.as_str(), moved.stage_claim),
            ("judging", None)
        );
        let error = store
            .transition(&run.run_id, "judging", "reflecting")
            .unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("judging has not finalized successfully"))
        );
    }

    #[test]
    fn cancel_refuses_terminal_runs_and_finalizing_reflection() {
        let (_folder, store) = store();
        let run = started(&store);
        assert_eq!(
            store.cancel_if_safe(&run.run_id).unwrap().status,
            "cancelled"
        );
        let error = store.cancel_if_safe(&run.run_id).unwrap_err();
        assert_eq!(
            error,
            StoreError::Conflict(format!(
                "Run {} cannot be cancelled because current status is cancelled",
                run.run_id
            ))
        );
        let error = store
            .record_stage(&run.run_id, "scoring", &json!({}), false)
            .unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("current status is cancelled"))
        );
    }

    #[test]
    fn a_write_barrier_refuses_a_cancelled_run_and_blocks_cancel_until_it_ends() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("runs.db");
        let store = Store::open(&path).unwrap();
        let run = started(&store);
        let other = Store::open(&path).unwrap();
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            store
                .with_write_barrier(&run.run_id, "scoring", || {
                    scope.spawn(|| {
                        other.cancel_if_safe(&run.run_id).unwrap();
                        order.lock().unwrap().push("cancelled");
                    });
                    std::thread::sleep(Duration::from_millis(300));
                    order.lock().unwrap().push("written");
                })
                .unwrap();
        });
        assert_eq!(*order.lock().unwrap(), ["written", "cancelled"]);
        let error = store
            .with_write_barrier(&run.run_id, "scoring", || ())
            .unwrap_err();
        assert!(matches!(error, StoreError::Conflict(_)));
    }

    #[test]
    fn events_get_monotonic_sequences_and_keep_the_newest_per_stage() {
        let (_folder, store) = store();
        let run = started(&store);
        for index in 0..105 {
            let event = super::super::events::sanitize(
                "scoring",
                "turn_scored",
                &format!("Scored turn {index}"),
                Map::new(),
            )
            .unwrap();
            assert_eq!(
                store.append_run_event(&run.run_id, &event).unwrap(),
                index + 1
            );
        }
        let connection = store.lock();
        let (count, low): (i64, i64) = connection
            .query_row(
                "SELECT COUNT(*), MIN(sequence) FROM run_events WHERE run_id = ?",
                params![run.run_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!((count, low), (100, 6));
    }

    #[test]
    fn a_judge_call_is_stored_once_and_different_content_conflicts() {
        let (_folder, store) = store();
        let run = started(&store);
        store
            .record_stage(&run.run_id, "scoring", &json!({}), true)
            .unwrap();
        store
            .finalize_stage_success(&run.run_id, "scoring", true)
            .unwrap();
        let record = json!({
            "request_id": "sha256:a", "phase": "digest", "conversation_id": "s1",
            "reviewer_position": 1, "requested_model_id": "m", "rubric_id": null,
            "status": "succeeded", "reusable": true, "result": {"text": "x"},
            "audit": {"schema_name": "d", "transport_request_count": 1},
            "created_at": "2026-01-01T00:00:00.5Z",
        });
        store.record_judge_call(&run.run_id, &record).unwrap();
        store.record_judge_call(&run.run_id, &record).unwrap();
        assert_eq!(
            store.get_judge_call(&run.run_id, "sha256:a").unwrap(),
            Some(record.clone())
        );
        let mut changed = record;
        changed["result"] = json!({"text": "y"});
        let error = store.record_judge_call(&run.run_id, &changed).unwrap_err();
        assert!(matches!(error, StoreError::Conflict(m) if m.contains("different content")));
    }

    #[test]
    fn a_failure_cannot_overwrite_a_cancellation() {
        let (_folder, store) = store();
        let run = started(&store);
        store.cancel_if_safe(&run.run_id).unwrap();
        let error = store.fail(&run.run_id, "scoring", "boom").unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("current status is cancelled"))
        );
        assert_eq!(store.get(&run.run_id).unwrap().unwrap().status, "cancelled");
        assert!(matches!(
            store.fail(&run.run_id, "scoring", " "),
            Err(StoreError::Invalid(_))
        ));
    }

    #[test]
    fn reflection_input_is_pinned_once_while_reflecting() {
        let (_folder, store) = store();
        let run = started(&store);
        let input = json!({"cohort_id": "sha256:x", "feedback": []});
        let error = store.pin_reflection_input(&run.run_id, &input).unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.contains("only pin reflection input while reflecting"))
        );
        store
            .lock()
            .execute(
                "UPDATE runs SET status = 'reflecting' WHERE run_id = ?",
                params![run.run_id],
            )
            .unwrap();
        store.pin_reflection_input(&run.run_id, &input).unwrap();
        // The identical input again is accepted; different input is refused.
        store.pin_reflection_input(&run.run_id, &input).unwrap();
        let error = store
            .pin_reflection_input(&run.run_id, &json!({"cohort_id": "sha256:y"}))
            .unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("reflection input is already pinned"))
        );
        assert!(matches!(
            store.pin_reflection_input(&run.run_id, &json!([])),
            Err(StoreError::Invalid(_))
        ));
    }

    #[test]
    fn delete_removes_a_finished_run_with_its_rows_and_refuses_an_active_one() {
        let (_folder, store) = store();
        let run = started(&store);
        let error = store.delete(&run.run_id).unwrap_err();
        assert!(
            matches!(error, StoreError::Conflict(m) if m.ends_with("cancel it before deleting"))
        );
        let event =
            super::super::events::sanitize("scoring", "turn_scored", "Scored", Map::new()).unwrap();
        store.append_run_event(&run.run_id, &event).unwrap();
        store.cancel_if_safe(&run.run_id).unwrap();
        store.delete(&run.run_id).unwrap();
        assert!(store.get(&run.run_id).unwrap().is_none());
        let events: i64 = store
            .lock()
            .query_row(
                "SELECT COUNT(*) FROM run_events WHERE run_id = ?",
                params![run.run_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(events, 0);
        assert!(
            store.delete(&run.run_id).is_err(),
            "a missing run is refused"
        );
    }
}
