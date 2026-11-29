//! Monopole's CES reads (`ces_client.py`): sessions' turn rows newest first, each session's own
//! turn rows, a session's Cases with its subagents, Scorer names, and Scores as feedback-shaped
//! records, the shape the analysis code takes.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use serde_json::{Map, Value, json};

use crate::canonical_json::{INDENTED_ASCII, dumps};
use crate::catalog::{
    Catalog, DETAILS_SUFFIX, Names, not_rating, outcome_tags, rubric_of, run_concurrently,
};
use crate::client::{CesClient, CesError, Listing, QUERY_SLOTS};
use crate::sessions::{
    SessionView, SubagentIndex, SubagentSpan, child_ids, session_tree, session_view,
};
use crate::time::DateTime;

/// A turn's row is its first Case; subagent turns carry an agent ID and are left out.
pub const FIRST_STEP: &str = "i.step_index = 0 AND i.agent_id = null";
/// Bounds one search filter's length: about 70 bytes per session.
pub const SESSIONS_PER_SEARCH: usize = 50;
/// The turn Case input fields a Score record reads, and the session that groups the turn.
pub const RECORD_INPUT: [&str; 4] = [
    "session_trajectory_id",
    "started_at",
    "config_version",
    "git_branch",
];

/// Python's `json.dumps(text)`: a JSON string with non-ASCII escaped.
fn quoted(text: &str) -> String {
    dumps(&json!(text), &INDENTED_ASCII)
}

/// A rows/search filter for one session's turns.
pub fn turns_of(session_id: &str) -> String {
    format!(
        "{FIRST_STEP} AND i.session_trajectory_id = {}",
        quoted(session_id)
    )
}

/// A rows/search filter for several sessions' turns. CES has no IN operator.
pub fn turns_of_any(session_ids: &[String]) -> String {
    let either: Vec<String> = session_ids
        .iter()
        .map(|sid| format!("i.session_trajectory_id = {}", quoted(sid)))
        .collect();
    format!("{FIRST_STEP} AND ({})", either.join(" OR "))
}

/// The CES Scorers a turn row read selects: every turn scorer's value Scorer, then the details
/// Scorer of each one `details` accepts.
pub fn turn_scorer_columns(catalog: &Catalog, details: impl Fn(&str) -> bool) -> Vec<String> {
    let names: Vec<&String> = catalog
        .scorers
        .iter()
        .filter(|(_, r)| r.spec.target_kind() == "case")
        .map(|(n, _)| n)
        .collect();
    let mut columns: Vec<String> = names.iter().map(|n| (*n).clone()).collect();
    columns.extend(
        names
            .iter()
            .filter(|n| details(n))
            .map(|n| format!("{n}{DETAILS_SUFFIX}")),
    );
    columns
}

/// Session IDs in first-seen order with their rows.
pub type ByTrajectory = Vec<(String, Vec<Value>)>;

pub struct Reads<'a> {
    pub client: &'a CesClient,
    pub catalog: &'a Catalog,
    pub names: &'a Names,
}

impl Reads<'_> {
    fn search_path(&self) -> String {
        format!(
            "/evaluations/{}/rows/search",
            self.catalog.turns_evaluation_id
        )
    }

    fn sessions_path(&self) -> String {
        format!(
            "/evaluations/{}/trajectory-rows",
            self.catalog.sessions_evaluation_id
        )
    }

    /// The turn rows read while finding sessions with a turn in the window, by session, newest
    /// activity first, and whether they are all of those sessions' turn rows
    /// (`recent_turn_rows`). CES can't range-compare strings, so turns are read newest first
    /// and the read stops at the first one before `since`.
    pub fn recent_turn_rows(
        &self,
        since: Option<DateTime>,
        until: Option<DateTime>,
        limit: Option<usize>,
        columns: Option<&Value>,
    ) -> Result<(ByTrajectory, bool), CesError> {
        let mut seen: HashMap<String, Vec<Value>> = HashMap::new();
        let mut found: Vec<String> = Vec::new();
        let mut body = json!({"filter": FIRST_STEP, "order_by": "i.started_at desc"});
        if let Some(columns) = columns {
            body["columns"] = columns.clone();
        }
        let mut complete = true;
        self.client
            .pages(&self.search_path(), Listing::Search(&body), true, |page| {
                for row in page["rows"].as_array().into_iter().flatten() {
                    let started = row["input"]["started_at"]
                        .as_str()
                        .and_then(DateTime::parse);
                    let session = row["input"]["session_trajectory_id"]
                        .as_str()
                        .filter(|s| !s.is_empty());
                    if let Some(session) = session {
                        seen.entry(session.into()).or_default().push(row.clone());
                    }
                    let Some(started) = started else { continue };
                    if since.is_some_and(|since| started < since) {
                        complete = false;
                        return false;
                    }
                    if let Some(session) = session
                        && until.is_none_or(|until| started <= until)
                    {
                        if !found.iter().any(|f| f == session) {
                            found.push(session.into());
                        }
                        if limit.is_some_and(|limit| found.len() >= limit) {
                            complete = false;
                            return false;
                        }
                    }
                }
                true
            })?;
        let rows = found
            .into_iter()
            .map(|sid| {
                let rows = seen.remove(&sid).unwrap_or_default();
                (sid, rows)
            })
            .collect();
        Ok((rows, complete))
    }

    /// Each session's own turn rows with their Scores, or only `columns` (`session_turn_rows`):
    /// one search per SESSIONS_PER_SEARCH sessions; a CES whose filters lack OR (400) gets one
    /// search per session.
    pub fn session_turn_rows(
        &self,
        session_ids: &[String],
        columns: Option<&Value>,
    ) -> Result<ByTrajectory, CesError> {
        let path = self.search_path();
        let search = |filter: String| -> Result<Vec<Value>, CesError> {
            let mut body = json!({"filter": filter});
            if let Some(columns) = columns {
                body["columns"] = columns.clone();
            }
            self.client
                .rows(&path, Listing::Search(&body), None, "rows", true)
        };
        let batches: Vec<&[String]> = session_ids.chunks(SESSIONS_PER_SEARCH).collect();
        match in_slots(&batches, |batch| search(turns_of_any(batch))) {
            Ok(found) => {
                let mut by: ByTrajectory = session_ids
                    .iter()
                    .map(|s| (s.clone(), Vec::new()))
                    .collect();
                for row in found.into_iter().flatten() {
                    if let Some(sid) = row["input"]["session_trajectory_id"].as_str()
                        && let Some(slot) = by.iter_mut().find(|(s, _)| s == sid)
                    {
                        slot.1.push(row);
                    }
                }
                Ok(dedupe(by))
            }
            Err(error) if error.status() == Some(400) => {
                let found = in_slots(session_ids, |sid| search(turns_of(sid)))?;
                Ok(dedupe(session_ids.iter().cloned().zip(found).collect()))
            }
            Err(error) => Err(error),
        }
    }

    /// The Scorer version's name, or None when CES has no such version (not remembered, since
    /// a version made later must still resolve).
    pub fn scorer_name(
        &self,
        scorer_id: &str,
        version_id: &str,
    ) -> Result<Option<String>, CesError> {
        if let Some(name) = self.names.get(scorer_id, version_id) {
            return Ok(Some(name));
        }
        match self
            .client
            .get(&format!("/scorers/{scorer_id}/versions/{version_id}"))
        {
            Ok(found) => {
                let name = found["name"].as_str().unwrap_or_default().to_string();
                self.names.insert(scorer_id, version_id, &name);
                Ok(Some(name))
            }
            Err(error) if error.status() == Some(404) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Targets' Scores as feedback-shaped records, newest turn first (`_score_records`).
    pub fn score_records(
        &self,
        targets: &[(String, Value, Vec<Value>)],
    ) -> Result<Vec<Value>, CesError> {
        for (_, _, scores) in targets {
            for score in scores {
                self.scorer_name(
                    score["scorer_id"].as_str().unwrap_or_default(),
                    score["scorer_version_id"].as_str().unwrap_or_default(),
                )?;
            }
        }
        let mut records: Vec<Value> = targets
            .iter()
            .flat_map(|(id, input, scores)| score_record(id, input, scores, self.names))
            .collect();
        let key = |record: &Value| -> String {
            match &record["payload"]["details"]["turn_started_at"] {
                Value::String(text) => text.clone(),
                _ => String::new(),
            }
        };
        records.sort_by_key(|record| std::cmp::Reverse(key(record)));
        Ok(records)
    }

    /// The Scores on these sessions and their turns, as feedback-shaped records
    /// (`cohort_scores`): every turn Scorer's value and details on each session's turn rows,
    /// then each session Trajectory's Scores.
    pub fn cohort_scores(&self, session_ids: &[String]) -> Result<Vec<Value>, CesError> {
        let columns = json!({
            "input": RECORD_INPUT,
            "score": turn_scorer_columns(self.catalog, |_| true),
        });
        let turn_rows = self.session_turn_rows(session_ids, Some(&columns))?;
        let mut targets = turn_targets(&turn_rows);
        targets.extend(self.session_targets(session_ids, false)?);
        self.score_records(&targets)
    }

    /// The Scores already-read turn rows carry, as records (`turn_row_scores`).
    pub fn turn_row_scores(&self, turn_rows: &ByTrajectory) -> Result<Vec<Value>, CesError> {
        self.score_records(&turn_targets(turn_rows))
    }

    /// (Trajectory ID, root Case input, Score rows) for every session Trajectory
    /// (`_session_targets` without `wanted`).
    pub fn all_session_targets(&self) -> Result<Vec<(String, Value, Vec<Value>)>, CesError> {
        let params = [("filter".to_string(), "depth = 0".to_string())];
        let rows = self.client.rows(
            &self.sessions_path(),
            Listing::Get(&params),
            None,
            "rows",
            true,
        )?;
        Ok(rows.iter().map(session_target).collect())
    }

    /// One session Trajectory's row, and with `subagents` every subagent row below it; nothing
    /// when CES has no such session (`_session_rows`).
    pub fn session_rows(
        &self,
        trajectory_id: &str,
        subagents: bool,
    ) -> Result<Vec<Value>, CesError> {
        let path = self.sessions_path();
        let mut rows = match self.client.send(
            "GET",
            &format!("{path}/{trajectory_id}"),
            &[],
            None,
            None,
            true,
            false,
        ) {
            Ok(row) => vec![row],
            Err(error) if error.status() == Some(404) => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        if subagents {
            let params = [(
                "filter".to_string(),
                format!("i.session_trajectory_id = {}", quoted(trajectory_id)),
            )];
            rows.extend(
                self.client
                    .rows(&path, Listing::Get(&params), None, "rows", true)?,
            );
        }
        Ok(rows)
    }

    /// The wanted sessions' targets, read concurrently, with subagents when asked.
    pub fn session_targets(
        &self,
        wanted: &[String],
        subagents: bool,
    ) -> Result<Vec<(String, Value, Vec<Value>)>, CesError> {
        let found = run_concurrently(wanted, |t| self.session_rows(t, subagents))?;
        Ok(found.iter().flatten().map(session_target).collect())
    }

    /// Score rows on session Trajectories, by Trajectory ID (`session_scores`).
    pub fn session_scores(
        &self,
        trajectory_ids: &[String],
        subagents: bool,
    ) -> Result<HashMap<String, Vec<Value>>, CesError> {
        let mut unique: Vec<String> = Vec::new();
        for id in trajectory_ids {
            if !unique.contains(id) {
                unique.push(id.clone());
            }
        }
        Ok(self
            .session_targets(&unique, subagents)?
            .into_iter()
            .map(|(t, _, scores)| (t, scores))
            .collect())
    }

    /// Turn and session Scores, newest turn first, as records (`read_all_scores`). With
    /// `limit`, only the newest turns and their sessions' Scores; without `outcome_details`,
    /// outcome Scorers' records carry only the tag their value implies.
    pub fn read_all_scores(
        &self,
        limit: Option<usize>,
        outcome_details: bool,
    ) -> Result<Vec<Value>, CesError> {
        let columns = turn_scorer_columns(self.catalog, |name| {
            outcome_details || outcome_tags(name).is_none()
        });
        let body = json!({
            "filter": FIRST_STEP,
            "order_by": "i.started_at desc",
            "columns": {"input": RECORD_INPUT, "score": columns},
        });
        let turn_rows = self.client.rows(
            &self.search_path(),
            Listing::Search(&body),
            limit,
            "rows",
            true,
        )?;
        let mut targets: Vec<(String, Value, Vec<Value>)> = turn_rows
            .iter()
            .map(|r| (str_of(&r["case_id"]), r["input"].clone(), scores_of(r)))
            .collect();
        let sessions: HashSet<String> = turn_rows
            .iter()
            .map(|r| {
                r["input"]["session_trajectory_id"]
                    .as_str()
                    .unwrap_or("\0none")
                    .to_string()
            })
            .collect();
        targets.extend(
            self.all_session_targets()?
                .into_iter()
                .filter(|t| limit.is_none() || sessions.contains(&t.0)),
        );
        self.score_records(&targets)
    }

    /// The Cases of one Trajectory, root left out.
    pub fn trajectory_cases(&self, trajectory_id: &str) -> Result<Vec<Value>, CesError> {
        self.client.rows(
            &format!("/trajectories/{trajectory_id}/cases"),
            Listing::Get(&[]),
            None,
            "cases",
            false,
        )
    }

    /// The Cases of these subagent Trajectories and every one below them, level by level, and
    /// the spans of those `counts` covers, which aren't read (`_descendants`).
    pub fn descendants(
        &self,
        roots: Vec<String>,
        session_id: &str,
        counts: Option<&SubagentCounts>,
    ) -> Result<(ByTrajectory, HashMap<String, SubagentSpan>), CesError> {
        let mut children: ByTrajectory = Vec::new();
        let mut spans: HashMap<String, SubagentSpan> = HashMap::new();
        let mut level = roots;
        loop {
            let mut unique: Vec<String> = Vec::new();
            for c in level {
                if !unique.contains(&c) && !children.iter().any(|(k, _)| *k == c) {
                    unique.push(c);
                }
            }
            if unique.is_empty() {
                break;
            }
            if let Some(counts) = counts {
                for c in &unique {
                    if let Some(span) = counts.span(self, session_id, c)? {
                        spans.insert(c.clone(), span);
                    }
                }
            }
            let unread: Vec<String> = unique
                .iter()
                .filter(|c| !spans.contains_key(*c))
                .cloned()
                .collect();
            let read = run_concurrently(&unread, |c| self.trajectory_cases(c))?;
            let read: HashMap<String, Vec<Value>> = unread.into_iter().zip(read).collect();
            for c in &unique {
                children.push((c.clone(), read.get(c).cloned().unwrap_or_default()));
            }
            level = unique
                .iter()
                .flat_map(|child| {
                    let cases = &children.iter().find(|(k, _)| k == child).unwrap().1;
                    child_ids(cases)
                })
                .collect();
        }
        Ok((children, spans))
    }

    /// S's Cases plus every subagent below it, as turns (`read_session`); with `counts`, a
    /// subagent they cover takes its type and tool-call count from them instead of being read.
    pub fn read_session(
        &self,
        trajectory_id: &str,
        counts: Option<&SubagentCounts>,
    ) -> Result<SessionView, CesError> {
        let cases = self.trajectory_cases(trajectory_id)?;
        let (children, spans) = self.descendants(child_ids(&cases), trajectory_id, counts)?;
        Ok(session_view(trajectory_id, &cases, &children, &spans))
    }

    /// S's Cases as turns, with each subagent S launched named but not read, so it has no type
    /// or tool calls (`read_session(subagents=False)`); None when CES has no such Trajectory.
    pub fn session_turns_or_none(
        &self,
        trajectory_id: &str,
    ) -> Result<Option<SessionView>, CesError> {
        let cases = match self.trajectory_cases(trajectory_id) {
            Ok(cases) => cases,
            Err(error) if error.status() == Some(404) => return Ok(None),
            Err(error) => return Err(error),
        };
        let children: ByTrajectory = child_ids(&cases)
            .into_iter()
            .map(|child| (child, Vec::new()))
            .collect();
        Ok(Some(session_view(
            trajectory_id,
            &cases,
            &children,
            &HashMap::new(),
        )))
    }

    /// S read in full, and each subagent Trajectory below S as its own view, for scoring
    /// (`read_session_tree`).
    pub fn read_session_tree(
        &self,
        trajectory_id: &str,
    ) -> Result<(SessionView, Vec<SessionView>), CesError> {
        let cases = self.trajectory_cases(trajectory_id)?;
        let (children, _) = self.descendants(child_ids(&cases), trajectory_id, None)?;
        Ok(session_tree(trajectory_id, &cases, &children))
    }

    /// The input of the Case the Trajectory starts from (`root_case_input`). Listing a
    /// Trajectory's Cases leaves its root out, so this reads the Trajectory, then the Case.
    pub fn root_case_input(&self, trajectory_id: &str) -> Result<Value, CesError> {
        let trajectory = self.client.get(&format!("/trajectories/{trajectory_id}"))?;
        let root = match &trajectory["root_case_id"] {
            Value::String(id) => id.clone(),
            other => crate::canonical_json::dumps(other, &crate::canonical_json::PRINTED),
        };
        let case = self.client.get(&format!("/cases/{root}"))?;
        Ok(match case.get("input") {
            Some(input) if truthy(input) => input.clone(),
            _ => json!({}),
        })
    }

    /// Session Trajectories with a turn that started in the window, newest first
    /// (`find_sessions`).
    pub fn find_sessions(
        &self,
        since: Option<DateTime>,
        until: Option<DateTime>,
        limit: Option<usize>,
    ) -> Result<Vec<String>, CesError> {
        let columns = json!({"input": ["session_trajectory_id", "started_at"]});
        let (found, _) = self.recent_turn_rows(since, until, limit, Some(&columns))?;
        Ok(found.into_iter().map(|(sid, _)| sid).collect())
    }

    /// Scores on each turn of one session, keyed by the turn's first Case ID (`turn_scores`).
    /// Without `details`, only the value Scores, which tell which Scorers scored the turn.
    pub fn turn_scores(
        &self,
        trajectory_id: &str,
        details: bool,
    ) -> Result<HashMap<String, Vec<Value>>, CesError> {
        let mut body = json!({"filter": turns_of(trajectory_id)});
        if !details {
            body["columns"] = json!({"score": turn_scorer_columns(self.catalog, |_| false)});
        }
        let rows = self.client.rows(
            &self.search_path(),
            Listing::Search(&body),
            None,
            "rows",
            true,
        )?;
        Ok(rows
            .iter()
            .map(|row| (str_of(&row["case_id"]), scores_of(row)))
            .collect())
    }

    /// The session, or None when CES has no such Trajectory (`session_or_none`).
    pub fn session_or_none(
        &self,
        trajectory_id: &str,
        counts: Option<&SubagentCounts>,
    ) -> Result<Option<SessionView>, CesError> {
        match self.read_session(trajectory_id, counts) {
            Ok(view) => Ok(Some(view)),
            Err(error) if error.status() == Some(404) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Save an EvaluationQuery definition and return its ID; a replay returns the same ID.
    pub fn create_query(
        &self,
        evaluation_id: &str,
        body: &Value,
        key: &str,
    ) -> Result<String, CesError> {
        let made = self.client.post(
            &format!("/evaluations/{evaluation_id}/queries"),
            body,
            Some(key),
        )?;
        Ok(str_of(&made["evaluation_query_id"]))
    }

    /// Every result row of the query, or its first `limit`.
    pub fn query_results(
        &self,
        evaluation_id: &str,
        query_id: &str,
        limit: Option<usize>,
    ) -> Result<Vec<Value>, CesError> {
        self.client.rows(
            &format!("/evaluations/{evaluation_id}/queries/{query_id}/results"),
            Listing::Get(&[]),
            limit,
            "rows",
            true,
        )
    }

    /// The Dataset's Trajectory listing and its Case counts by session, agent ID, and kind
    /// (`subagent_index`).
    pub fn subagent_index(&self) -> Result<SubagentIndex, CesError> {
        let first = self
            .catalog
            .scorers
            .iter()
            .filter(|(_, r)| r.spec.target_kind() == "case")
            .min_by(|a, b| a.0.cmp(&b.0))
            .map(|(_, r)| r.version_id.clone())
            .unwrap_or_default();
        let group_by: Vec<Value> = ["session_trajectory_id", "agent_id", "kind"]
            .iter()
            .map(|name| json!({"kind": "dataset_field", "source": "input", "name": name}))
            .collect();
        let body = json!({
            "name": "monopole subagent cases by kind",
            "definition": {
                "v": 2,
                "target_kind": "case",
                "group_by": group_by,
                "metrics": [{"name": "cases", "scorer_version_id": first, "aggregation": "count"}],
            },
        });
        let evaluation = self.catalog.turns_evaluation_id.clone();
        let (listing, rows) = std::thread::scope(|scope| {
            let listing = scope.spawn(|| {
                self.client.rows(
                    &format!("/datasets/{}/trajectories", self.catalog.dataset_id),
                    Listing::Get(&[]),
                    None,
                    "trajectories",
                    false,
                )
            });
            let rows = crate::keys::query_key(&evaluation, &body);
            let rows = self
                .create_query(&evaluation, &body, &rows)
                .and_then(|id| self.query_results(&evaluation, &id, None));
            (listing.join().expect("a listing thread"), rows)
        });
        let trajectories: HashMap<String, Value> = listing?
            .into_iter()
            .map(|t| (str_of(&t["trajectory_id"]), t))
            .collect();
        let mut cases: HashMap<(String, String), Map<String, Value>> = HashMap::new();
        for row in rows? {
            let group = row["group"].as_array().cloned().unwrap_or_default();
            if let [session, Value::String(agent), kind] = group.as_slice() {
                let kind = match kind {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                };
                cases
                    .entry((str_of(session), agent.clone()))
                    .or_default()
                    .insert(kind, row["targets"].clone());
            }
        }
        Ok(SubagentIndex::new(&trajectories, cases))
    }
}

/// Each subagent's type and tool-call count, read on first use and shared by every session
/// read given it (`SubagentCounts`).
#[derive(Default)]
pub struct SubagentCounts {
    index: Mutex<Option<SubagentIndex>>,
}

impl SubagentCounts {
    pub fn span(
        &self,
        reads: &Reads,
        session_id: &str,
        child: &str,
    ) -> Result<Option<SubagentSpan>, CesError> {
        let mut index = self.index.lock().unwrap();
        if index.is_none() {
            *index = Some(reads.subagent_index()?);
        }
        Ok(index.as_ref().unwrap().span(session_id, child))
    }
}

/// `work` on each item from QUERY_SLOTS threads at once, results in item order. The first
/// failure, in item order, is returned, and no item starts after any failure.
pub fn in_slots<T: Sync, R: Send>(
    items: &[T],
    work: impl Fn(&T) -> Result<R, CesError> + Sync,
) -> Result<Vec<R>, CesError> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
    let found: Vec<std::sync::Mutex<Option<Result<R, CesError>>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..QUERY_SLOTS.min(items.len()) {
            scope.spawn(|| {
                while !failed.load(Ordering::SeqCst) {
                    let at = next.fetch_add(1, Ordering::SeqCst);
                    let Some(item) = items.get(at) else { break };
                    let result = work(item);
                    if result.is_err() {
                        failed.store(true, Ordering::SeqCst);
                    }
                    *found[at].lock().unwrap() = Some(result);
                }
            });
        }
    });
    let mut results = Vec::with_capacity(items.len());
    for slot in found {
        match slot.into_inner().unwrap() {
            Some(result) => results.push(result?),
            None => break,
        }
    }
    Ok(results)
}

/// A session named twice keeps its first place, as Python's dict does.
fn dedupe(by: ByTrajectory) -> ByTrajectory {
    let mut out: ByTrajectory = Vec::new();
    for (sid, rows) in by {
        match out.iter_mut().find(|(s, _)| *s == sid) {
            Some(slot) => slot.1 = rows,
            None => out.push((sid, rows)),
        }
    }
    out
}

fn str_of(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

fn scores_of(row: &Value) -> Vec<Value> {
    row["scores"].as_array().cloned().unwrap_or_default()
}

fn session_target(row: &Value) -> (String, Value, Vec<Value>) {
    let input = match &row["root_case"]["input"] {
        Value::Object(map) if !map.is_empty() => Value::Object(map.clone()),
        _ => json!({}),
    };
    (
        str_of(&row["trajectory"]["trajectory_id"]),
        input,
        scores_of(row),
    )
}

/// (turn Case ID, Case input, Score rows) for each turn row.
pub fn turn_targets(turn_rows: &ByTrajectory) -> Vec<(String, Value, Vec<Value>)> {
    turn_rows
        .iter()
        .flat_map(|(_, rows)| rows.iter())
        .map(|r| (str_of(&r["case_id"]), r["input"].clone(), scores_of(r)))
        .collect()
}

pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn or_value(value: Option<&Value>, fallback: Value) -> Value {
    match value {
        Some(found) if truthy(found) => found.clone(),
        _ => fallback,
    }
}

/// One target's Scores as feedback-shaped records (`_score_record`).
pub fn score_record(
    target_id: &str,
    case_input: &Value,
    scores: &[Value],
    names: &Names,
) -> Vec<Value> {
    let mut values: Vec<(String, Value)> = Vec::new();
    let mut details: Vec<(String, Value)> = Vec::new();
    let mut ids: HashMap<String, Value> = HashMap::new();
    fn put(list: &mut Vec<(String, Value)>, name: String, value: Value) {
        match list.iter_mut().find(|(n, _)| *n == name) {
            Some(slot) => slot.1 = value,
            None => list.push((name, value)),
        }
    }
    for score in scores {
        let Some(name) = names.get(
            score["scorer_id"].as_str().unwrap_or_default(),
            score["scorer_version_id"].as_str().unwrap_or_default(),
        ) else {
            continue;
        };
        if let Some(base) = name.strip_suffix(DETAILS_SUFFIX) {
            put(&mut details, base.to_string(), score["value"].clone());
        } else {
            put(&mut values, name.clone(), score["value"].clone());
            ids.insert(name, score["score_id"].clone());
        }
    }
    let mut records = Vec::new();
    for (name, value) in values {
        if not_rating(&name) {
            continue;
        }
        let is_rating = matches!(value, Value::Bool(_) | Value::Number(_));
        if !is_rating {
            continue;
        }
        let own = details.iter().find(|(n, _)| *n == name).map(|(_, v)| v);
        let mut extra = match own {
            Some(Value::Object(map)) => Value::Object(map.clone()),
            _ => json!({}),
        };
        if own.is_none()
            && let Some((failure, success)) = outcome_tags(&name)
        {
            let one = match &value {
                Value::Bool(b) => *b,
                Value::Number(n) => n.as_f64() == Some(1.0),
                _ => false,
            };
            let tag = if one { success } else { Some(failure) };
            extra = json!({"tags": tag.map_or(vec![], |t| vec![t]), "granularity": "turn"});
        }
        let mut detail = match extra.get("details") {
            Some(Value::Object(map)) if !map.is_empty() => map.clone(),
            _ => Map::new(),
        };
        for (key, field) in [
            ("config_version", "config_version"),
            ("git_branch", "git_branch"),
            ("turn_started_at", "started_at"),
        ] {
            if !detail.contains_key(key) {
                detail.insert(
                    key.into(),
                    case_input.get(field).cloned().unwrap_or(Value::Null),
                );
            }
        }
        detail.insert("ces_scorer".into(), json!(name));
        let rating = match &value {
            Value::Bool(b) => json!(if *b { 1.0 } else { 0.0 }),
            other => other.clone(),
        };
        let mut payload = Map::new();
        payload.insert(
            "scorer_version".into(),
            extra.get("scorer_version").cloned().unwrap_or(json!("v1")),
        );
        payload.insert("rating".into(), rating);
        payload.insert("tags".into(), or_value(extra.get("tags"), json!([])));
        payload.insert("reason".into(), or_value(extra.get("reason"), json!("")));
        payload.insert(
            "granularity".into(),
            extra.get("granularity").cloned().unwrap_or(Value::Null),
        );
        let scored_at = detail.get("scored_at").filter(|v| truthy(v)).cloned();
        payload.insert("details".into(), Value::Object(detail));
        if let Some(confidence) = extra.get("confidence").filter(|v| !v.is_null()) {
            payload.insert("confidence".into(), confidence.clone());
        }
        if let Some(scored_at) = scored_at {
            payload.insert("scored_at".into(), scored_at);
        }
        records.push(json!({
            "id": ids.get(&name).cloned().unwrap_or(Value::Null),
            "feedback_type": format!("weave_agent_signals.{}", rubric_of(&name)),
            "target_id": target_id,
            "payload": payload,
        }));
    }
    records
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn in_slots_keeps_order_runs_two_at_once_and_stops_at_a_failure() {
        let (running, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let items: Vec<usize> = (0..12).collect();
        let found = in_slots(&items, |n| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(5 * (12 - *n as u64)));
            running.fetch_sub(1, Ordering::SeqCst);
            Ok(n * 10)
        })
        .unwrap();
        assert_eq!(found, (0..12).map(|n| n * 10).collect::<Vec<_>>());
        assert_eq!(most.load(Ordering::SeqCst), QUERY_SLOTS);

        let started = AtomicUsize::new(0);
        let failed = in_slots(&items, |n| {
            started.fetch_add(1, Ordering::SeqCst);
            match n {
                3 => Err(CesError::Transport("three".into())),
                5 => Err(CesError::Transport("five".into())),
                _ => {
                    std::thread::sleep(Duration::from_millis(20));
                    Ok(*n)
                }
            }
        });
        assert!(matches!(failed, Err(CesError::Transport(t)) if t == "three"));
        assert!(started.load(Ordering::SeqCst) < items.len());
    }
}
