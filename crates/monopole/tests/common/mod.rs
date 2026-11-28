//! Black-box test harness: a state folder and a run database (schema v12, as the run store
//! creates it) in a temporary folder, and the built binary run against them. Runs are written
//! straight into the database in the shapes the stages store (ported from
//! `tests/plugin/fixtures.py`).
#![allow(dead_code)]

pub mod inference;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use rusqlite::Connection;
use serde_json::{Map, Value, json};

pub const SCHEMA_V12: &str = include_str!("../fixtures/schema-v12.sql");
pub const SESSION: &str = "01a1ad64-7d00-75f7-b10f-e2e0471fdf58";
pub const CREATED_AT: &str = "2026-11-05T22:00:00+00:00";

pub struct Plugin {
    pub folder: tempfile::TempDir,
}

pub struct Ran {
    pub code: i32,
    pub out: String,
    pub err: String,
}

impl Ran {
    pub fn json(&self) -> Value {
        assert_eq!(self.code, 0, "stderr: {}", self.err);
        serde_json::from_str(&self.out).expect("the action prints JSON")
    }

    /// The fingerprint on `--print`'s last line.
    pub fn fingerprint(&self) -> String {
        assert_eq!(self.code, 0, "stderr: {}", self.err);
        let last = self.out.trim().lines().last().unwrap();
        let found = last
            .strip_prefix("fingerprint: ")
            .expect("a fingerprint line");
        assert_eq!(found.len(), 64);
        found.to_string()
    }
}

impl Plugin {
    /// An empty state folder and a new run database.
    pub fn new() -> Plugin {
        let plugin = Plugin::bare();
        let connection = Connection::open(plugin.db()).unwrap();
        connection.execute_batch(SCHEMA_V12).unwrap();
        plugin
    }

    /// An empty state folder and no run database yet.
    pub fn bare() -> Plugin {
        let folder = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(folder.path().join("home")).unwrap();
        Plugin { folder }
    }

    pub fn db(&self) -> PathBuf {
        self.folder.path().join("runs.db")
    }

    pub fn state(&self) -> PathBuf {
        self.folder.path().join("state").join("monopole")
    }

    pub fn write_state(&self, name: &str, value: &Value) {
        std::fs::create_dir_all(self.state()).unwrap();
        std::fs::write(self.state().join(name), value.to_string()).unwrap();
    }

    pub fn run(&self, args: &[&str]) -> Ran {
        self.run_with(args, &[])
    }

    /// `run` with more environment variables.
    pub fn run_with(&self, args: &[&str], env: &[(&str, &str)]) -> Ran {
        let output: Output = self.command(args, env).output().unwrap();
        ran(output)
    }

    /// `run_with`, with `input` on stdin.
    pub fn run_input(&self, args: &[&str], env: &[(&str, &str)], input: &str) -> Ran {
        use std::io::Write;
        let mut child = self
            .command(args, env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        ran(child.wait_with_output().unwrap())
    }

    /// The binary with the test's state folder, home, and run database, not started yet.
    pub fn command(&self, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_monopole"));
        command
            .args(args)
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", self.folder.path().join("home"))
            .env("XDG_STATE_HOME", self.folder.path().join("state"))
            .env("WEAVE_AGENT_SIGNALS_RUN_DB", self.db())
            .env("TZ", "UTC")
            .envs(env.iter().copied())
            .stdin(std::process::Stdio::null());
        command
    }

    pub fn add_run(&self, run_id: &str, status: &str, created_at: &str, columns: Value) {
        add_run(&self.db(), run_id, status, created_at, columns);
    }

    pub fn sql(&self, statement: &str) {
        Connection::open(self.db())
            .unwrap()
            .execute_batch(statement)
            .unwrap();
    }

    pub fn run_ids(&self) -> Vec<String> {
        let connection = Connection::open(self.db()).unwrap();
        let mut statement = connection
            .prepare("SELECT run_id FROM runs ORDER BY run_id")
            .unwrap();
        statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    }
}

pub fn ran(output: Output) -> Ran {
    Ran {
        code: output.status.code().unwrap_or(-1),
        out: String::from_utf8(output.stdout).unwrap(),
        err: String::from_utf8(output.stderr).unwrap(),
    }
}

pub fn add_run(db: &Path, run_id: &str, status: &str, created_at: &str, columns: Value) {
    let connection = Connection::open(db).unwrap();
    connection
        .execute(
            "INSERT INTO runs (run_id, status, created_at) VALUES (?, ?, ?)",
            (run_id, status, created_at),
        )
        .unwrap();
    for (column, value) in columns.as_object().unwrap() {
        let sql = format!("UPDATE runs SET {column} = ? WHERE run_id = ?");
        match value {
            Value::String(text) => connection.execute(&sql, (text, run_id)),
            Value::Number(number) => connection.execute(&sql, (number.as_i64(), run_id)),
            Value::Null => connection.execute(&sql, (None::<String>, run_id)),
            other => connection.execute(&sql, (other.to_string(), run_id)),
        }
        .unwrap();
    }
}

/// Merges the columns of several fixture parts.
pub fn columns(parts: &[Value]) -> Value {
    let mut merged = Map::new();
    for part in parts {
        for (key, value) in part.as_object().unwrap() {
            merged.insert(key.clone(), value.clone());
        }
    }
    Value::Object(merged)
}

pub fn judges() -> Value {
    json!([
        {"id": "wandb:DeepSeek-V4.1-Flash", "label": "DeepSeek V4.1 Flash", "provider": "wandb"},
        {"id": "codex:gpt-5.6-sol", "label": "GPT-5.6 Sol", "provider": "codex"},
    ])
}

pub fn rubrics() -> Value {
    json!([
        {"id": "judge.verification", "label": "Verification Discipline"},
        {"id": "judge.session_outcome", "label": "Session Outcome Quality"},
    ])
}

/// A run whose setup pinned one session and whose scoring finished.
pub fn started(prompt: Option<&str>, turns: i64) -> Value {
    let details = match prompt {
        Some(prompt) => json!([{"user_input": prompt}]),
        None => json!([]),
    };
    json!({
        "data_selection": {"session_ids": [SESSION], "since": null, "until": null, "timezone": null},
        "effective_config": {
            "models": {
                "judges": judges(),
                "proposal_writer": {"label": "GLM 5.3"},
                "proposal_evaluator": {"label": "DeepSeek V4.1 Flash"},
            },
            "rubrics": rubrics(),
        },
        "turn_cohort": {
            "session_count": 1,
            "turn_count": turns,
            "sessions": [{"conversation_id": SESSION, "turn_count": turns}],
        },
        "scoring_result": {
            "status_message": "Scoring complete: 12 scores written.",
            "turn_details": details,
        },
        "scoring_succeeded": 1,
    })
}

pub fn started_default() -> Value {
    started(Some("Fix the flaky login test"), 12)
}

pub fn judged(ratings: (f64, f64)) -> Value {
    let summaries: Vec<Value> = rubrics()
        .as_array()
        .unwrap()
        .iter()
        .zip([ratings.0, ratings.1])
        .map(|(rubric, rating)| {
            json!({
                "rubric": rubric["id"], "conversation_id": SESSION,
                "rating": rating, "review_status": "complete",
            })
        })
        .collect();
    json!({
        "judging_result": {"status_message": "Judging complete", "attempt_summaries": summaries},
        "judging_succeeded": 1,
    })
}

pub const JUDGING_FAILURE: &str = "Session Outcome Quality failed: DeepSeek V4.1 Flash failed \
    ValueError after 28 provider requests: unknown evidence IDs: [\"e224\"]";

pub fn failed_judging() -> Value {
    json!({
        "judging_result": {
            "status_message": JUDGING_FAILURE,
            "attempt_summaries": [{
                "rubric": "judge.session_outcome", "conversation_id": SESSION,
                "rating": null, "review_status": "failed",
            }],
            "failure_details": [{"rubric": "judge.session_outcome", "message": JUDGING_FAILURE}],
        },
        "error": "1 rubric(s) failed and 0 were not evaluable",
    })
}

/// A reflection whose best of two candidates scored 0.35 against the current 0.15.
pub fn reflected(challenge: Value, review: Option<&str>) -> Value {
    let mut parts = json!({
        "reflecting_result": {
            "evaluations": [
                {"target_id": "baseline", "score": 0.15, "rationale": "The current bundle is long."},
                {"target_id": "candidate-a", "score": 0.35,
                 "rationale": "Targets outcome.command and outcome.test. It also trims prose."},
                {"target_id": "candidate-b", "score": 0.2, "rationale": "Small gain."},
            ],
            "recommended_candidate_id": null,
            "provisional_candidate_id": "candidate-a",
            "baseline_won": true,
            "reason": null,
            "challenge": challenge,
        },
        "reflecting_succeeded": 1,
    });
    if let Some(review) = review {
        parts["reflection_review"] = json!({"status": review, "draft": null});
    }
    parts
}

/// Writes executable shell scripts into `<folder>/bin` and returns a PATH that finds them first.
pub fn fake_bin(folder: &Path, scripts: &[(&str, &str)]) -> String {
    use std::os::unix::fs::PermissionsExt;
    let bin = folder.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    for (name, text) in scripts {
        let path = bin.join(name);
        std::fs::write(&path, text).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    format!("{}:/usr/bin:/bin", bin.display())
}

/// A local stand-in for W&B Inference and OpenAI's `GET /models`: each path prefix answers its
/// status, and every request's first line and headers are kept.
pub struct HttpStub {
    pub base: String,
    pub seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    statuses: std::sync::Arc<std::sync::Mutex<Vec<(String, u16)>>>,
}

impl HttpStub {
    pub fn start(statuses: &[(&str, u16)]) -> HttpStub {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let statuses = std::sync::Arc::new(std::sync::Mutex::new(
            statuses
                .iter()
                .map(|(prefix, status)| (prefix.to_string(), *status))
                .collect::<Vec<_>>(),
        ));
        let (kept, answers) = (seen.clone(), statuses.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    request.push_str(&line);
                }
                let path = request.split(' ').nth(1).unwrap_or("").to_string();
                let status = answers
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|(prefix, _)| path.starts_with(prefix.as_str()))
                    .map_or(404, |(_, status)| *status);
                kept.lock().unwrap().push(request);
                let body = "{\"data\": []}";
                let mut stream = stream;
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        HttpStub {
            base,
            seen,
            statuses,
        }
    }

    pub fn set(&self, prefix: &str, status: u16) {
        let mut statuses = self.statuses.lock().unwrap();
        statuses.retain(|(known, _)| known != prefix);
        statuses.push((prefix.to_string(), status));
    }

    /// The environment that points Monopole's W&B Inference and OpenAI checks here.
    pub fn env(&self) -> Vec<(&'static str, String)> {
        vec![
            (
                "MONOPOLE_TEST_INFERENCE_BASE",
                format!("{}/wandb/v1", self.base),
            ),
            (
                "MONOPOLE_TEST_OPENAI_BASE",
                format!("{}/openai/v1", self.base),
            ),
        ]
    }

    pub fn requests(&self) -> Vec<String> {
        self.seen.lock().unwrap().clone()
    }
}
