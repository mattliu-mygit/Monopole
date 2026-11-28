//! Scorers that need every turn of a Trajectory, a session's or a subagent's
//! (`scorers/session.py`): the last test run and failed builds, measurements (turns, tokens,
//! working seconds), and the session's dimensions (repo, branch, day).

use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::{SessionView, ToolSpan, TurnSpan};
use monopole_ces::time::DateTime;
use serde_json::{Map, Value, json};

use super::outcome::{
    OUTCOME_SCORER_VERSION, Outcome, extract_outcomes, stored_outcomes, turn_calls,
};
use super::py::{self, Py};
use crate::patterns::round_to;

pub const SESSION_TESTS: &str = "outcome.session_tests_passed";
pub const SESSION_BUILDS: &str = "outcome.session_no_failed_builds";
const DIMENSION_FIELDS: [&str; 3] = ["repo", "git_branch", "day"];
const GIT_TIMEOUT: Duration = Duration::from_secs(2);
/// Git reads `host:path` as SSH when no slash comes before the colon.
static SCP_LIKE: LazyLock<Py> = LazyLock::new(|| Py::new(r"^(?:[^@/:]+@)?[^/:]+:(?P<path>.+)$", 0));

/// The first of the latest, as Python's `max` keeps it.
fn latest(times: impl IntoIterator<Item = DateTime>) -> Option<DateTime> {
    let mut best: Option<DateTime> = None;
    for time in times {
        if best.is_none_or(|b| time > b) {
            best = Some(time);
        }
    }
    best
}

/// The turns a whole-Trajectory Score was computed from (`scored_turns`).
pub fn scored_turns(trajectory: &SessionView) -> Value {
    let turns = &trajectory.turns;
    json!({
        "count": turns.len(),
        "last_turn_id": turns.last().map(|t| t.trace_id.clone()),
        "last_turn_ended_at": latest(turns.iter().filter_map(|t| t.ended_at)).map(|t| t.isoformat()),
    })
}

/// Every tool call in turn order, each turn's own and its subagents' sorted by start time.
fn tool_calls(session: &SessionView) -> Vec<&ToolSpan> {
    let mut calls = Vec::new();
    for turn in &session.turns {
        let mut found = turn_calls(turn);
        found.sort_by_key(|c| c.started_at);
        calls.extend(found);
    }
    calls
}

pub fn score_session_outcomes(session: &SessionView) -> Result<Vec<Score>, String> {
    let outcomes = extract_outcomes(tool_calls(session))?;
    let mut scores = Vec::new();
    let tests: Vec<_> = outcomes
        .iter()
        .filter_map(|o| match o {
            Outcome::Test(run) => Some(run),
            _ => None,
        })
        .collect();
    if let Some(last) = tests.last() {
        let failed = tests.iter().filter(|t| !t.success()).count();
        let ok = last.success();
        let mut meta = Map::new();
        meta.insert("last_run".into(), last.to_dict());
        meta.insert("runs".into(), json!(tests.len()));
        meta.insert("failed_runs".into(), json!(failed));
        scores.push(Score {
            scorer: SESSION_TESTS.into(),
            value: ScoreValue::Bool(ok),
            tags: vec![if ok { "tests_passed" } else { "tests_failed" }.into()],
            metadata: meta,
            granularity: "session",
            confidence: Some(1.0),
            reason: format!(
                "last of {} test runs ({}) {}",
                tests.len(),
                last.framework,
                if ok { "passed" } else { "failed" }
            ),
            version: OUTCOME_SCORER_VERSION,
        });
    }
    let builds: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Build { .. }))
        .collect();
    if !builds.is_empty() {
        let failed: Vec<&Outcome> = builds
            .iter()
            .copied()
            .filter(|o| matches!(o, Outcome::Build { success: false, .. }))
            .collect();
        let mut meta = Map::new();
        meta.insert("runs".into(), json!(builds.len()));
        meta.insert("failed".into(), json!(stored_outcomes(&failed, |_| true)));
        meta.insert("failed_count".into(), json!(failed.len()));
        scores.push(Score {
            scorer: SESSION_BUILDS.into(),
            value: ScoreValue::Bool(failed.is_empty()),
            tags: vec![
                if failed.is_empty() {
                    "builds_passed"
                } else {
                    "build_failure"
                }
                .into(),
            ],
            metadata: meta,
            granularity: "session",
            confidence: Some(1.0),
            reason: format!("{} of {} builds failed", failed.len(), builds.len()),
            version: OUTCOME_SCORER_VERSION,
        });
    }
    Ok(scores)
}

fn measure(name: &str, value: f64, reason: String, metadata: Map<String, Value>) -> Score {
    Score {
        scorer: name.into(),
        value: ScoreValue::Number(value),
        tags: vec![],
        metadata,
        granularity: "session",
        confidence: Some(1.0),
        reason,
        version: "v1",
    }
}

/// Seconds inside these timed turns, each counting only its time after every earlier turn
/// ended, so overlaps count once (`_working_seconds`).
fn working_seconds(turns: &[&TurnSpan]) -> f64 {
    let mut seconds = 0.0;
    let mut last: Option<DateTime> = None;
    for turn in turns {
        let ended = turn.ended_at.expect("timed turns");
        let start = match last {
            None => turn.started_at,
            Some(l) => turn.started_at.max(l),
        };
        seconds += f64::max(0.0, (ended.micros - start.micros) as f64 / 1e6);
        last = Some(match last {
            None => ended,
            Some(l) => l.max(ended),
        });
    }
    seconds
}

/// Python's `f"{value:.0f}"`: ties to even on the exact binary value.
fn fixed0(value: f64) -> String {
    format!("{value:.0}")
}

pub fn score_session_measures(session: &SessionView) -> Vec<Score> {
    let turns = &session.turns;
    let own: i64 = turns.iter().map(|t| t.input_tokens + t.output_tokens).sum();
    let below: i64 = turns
        .iter()
        .flat_map(|t| &t.subagents)
        .map(|s| s.tokens.unwrap_or(0))
        .sum();
    let mut token_meta = Map::new();
    token_meta.insert("own_tokens".into(), json!(own));
    token_meta.insert("subagent_tokens".into(), json!(below));
    let mut scores = vec![
        measure(
            "measure.turns",
            turns.len() as f64,
            format!("{} turns", turns.len()),
            Map::new(),
        ),
        measure(
            "measure.tokens",
            (own + below) as f64,
            format!("{} tokens ({below} in subagents)", own + below),
            token_meta,
        ),
    ];
    let timed: Vec<&TurnSpan> = turns.iter().filter(|t| t.ended_at.is_some()).collect();
    if !timed.is_empty() {
        let seconds = working_seconds(&timed);
        let mut meta = Map::new();
        meta.insert("timed_turns".into(), json!(timed.len()));
        scores.push(measure(
            "measure.duration_s",
            round_to(seconds, 3),
            format!("{} s across {} timed turns", fixed0(seconds), timed.len()),
            meta,
        ));
    }
    scores
}

/// A string's stripped text, or None when empty or not a string (`_text`).
fn text(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(py::strip)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
}

/// Git's output in `cwd`, or None when it fails, times out, or isn't installed.
fn git(cwd: &str, args: &[&str]) -> Option<String> {
    let mut child = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let started = Instant::now();
    loop {
        match child.try_wait().ok()? {
            Some(_) => break,
            None if started.elapsed() > GIT_TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    let done = child.wait_with_output().ok()?;
    let out = py::strip(&String::from_utf8_lossy(&done.stdout)).to_string();
    (done.status.success() && !out.is_empty()).then_some(out)
}

/// The repository path in a hosted remote URL, or None for a local path (`remote_path`).
pub fn remote_path(url: &str) -> Result<Option<String>, String> {
    let path = if url.contains("://") {
        let mut rest: String = url
            .trim_start_matches(|c: char| c <= ' ')
            .chars()
            .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
            .collect();
        if let Some(i) = rest.find(':')
            && i > 0
            && rest.as_bytes()[0].is_ascii_alphabetic()
            && rest[..i]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
        {
            rest = rest[i + 1..].to_string();
        }
        let mut netloc = "";
        let mut after = rest.as_str();
        if let Some(stripped) = rest.strip_prefix("//") {
            let end = stripped.find(['/', '?', '#']).unwrap_or(stripped.len());
            netloc = &stripped[..end];
            after = &stripped[end..];
            if netloc.contains('[') != netloc.contains(']') {
                return Err("Invalid IPv6 URL".into());
            }
        }
        let after = after.split('#').next().unwrap();
        let after = after.split('?').next().unwrap();
        let hostinfo = netloc.rsplit('@').next().unwrap();
        let hostname = match hostinfo.split_once('[') {
            Some((_, bracketed)) => bracketed.split(']').next().unwrap(),
            None => hostinfo.split(':').next().unwrap(),
        };
        if hostname.is_empty() {
            return Ok(None);
        }
        after.to_string()
    } else {
        match SCP_LIKE.search(url) {
            Some(found) => found.groups[0].unwrap().to_string(),
            None => return Ok(None),
        }
    };
    let trimmed = path.trim_matches('/');
    let trimmed = trimmed.strip_suffix(".git").unwrap_or(trimmed);
    let trimmed = trimmed.trim_end_matches('/');
    Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
}

/// A directory's repo, or why it couldn't be found.
type Repo = Result<Option<String>, String>;

static REPOS: LazyLock<Mutex<HashMap<String, Repo>>> = LazyLock::new(Default::default);

/// The adapter's `repo` for a session whose root Case predates it, lowercased: the `origin`
/// path or checkout folder in a git checkout, else the directory's own folder name
/// (`repo_identity`). Asked once per directory per process.
pub fn repo_identity(cwd: Option<&str>) -> Result<Option<String>, String> {
    let Some(text) = cwd.and_then(|c| text(&json!(c))) else {
        return Ok(None);
    };
    if let Some(found) = REPOS.lock().unwrap().get(&text) {
        return found.clone();
    }
    let found = (|| {
        let name = if let Some(top) = git(&text, &["rev-parse", "--show-toplevel"]) {
            let remote = git(&text, &["remote", "get-url", "origin"]);
            let from_remote = match remote {
                Some(remote) => remote_path(&remote)?,
                None => None,
            };
            from_remote.unwrap_or_else(|| top.rsplit('/').next().unwrap_or_default().to_string())
        } else {
            let trimmed = text.trim_end_matches(['\\', '/']);
            trimmed
                .rsplit(['\\', '/'])
                .next()
                .unwrap_or_default()
                .to_string()
        };
        let lower = name.to_lowercase();
        Ok((!lower.is_empty()).then_some(lower))
    })();
    REPOS.lock().unwrap().insert(text, found.clone());
    found
}

/// Each dimension's (value, source) for a session, from its root Case's input
/// (`session_dimensions`): the adapter's fields when set, else derived.
pub fn session_dimensions(
    session: &SessionView,
    root: &Value,
) -> Result<Vec<(String, String, &'static str)>, String> {
    let timed: Vec<DateTime> = session
        .turns
        .iter()
        .filter(|t| t.ended_at.is_some())
        .map(|t| t.started_at)
        .collect();
    let repo = repo_identity(root.get("cwd").and_then(Value::as_str))?;
    let branch = session
        .turns
        .iter()
        .find_map(|t| t.git_branch.as_ref().and_then(|b| text(&json!(b))));
    let day = text(root.get("started_at").unwrap_or(&Value::Null))
        .and_then(|t| DateTime::parse(&t))
        .map(|d| d.utc_date())
        .or_else(|| timed.first().map(DateTime::utc_date));
    let derived = [repo, branch, day];
    let mut found = Vec::new();
    for (field, derived) in DIMENSION_FIELDS.iter().zip(derived) {
        if let Some(value) = text(root.get(*field).unwrap_or(&Value::Null)) {
            found.push((field.to_string(), value, "root_case"));
        } else if let Some(value) = derived {
            found.push((field.to_string(), value, "derived"));
        }
    }
    Ok(found)
}

/// One string Score per dimension, `dim.<field>`.
pub fn score_dimensions(dimensions: &[(String, String, &'static str)]) -> Vec<Score> {
    dimensions
        .iter()
        .map(|(field, value, source)| {
            let mut meta = Map::new();
            meta.insert("source".into(), json!(source));
            Score {
                scorer: format!("dim.{field}"),
                value: ScoreValue::Text(value.clone()),
                tags: vec![],
                metadata: meta,
                granularity: "session",
                confidence: None,
                reason: if *source == "root_case" {
                    format!("{field} from the root Case")
                } else {
                    format!("{field} derived from the session's Cases")
                },
                version: "v1",
            }
        })
        .collect()
}
