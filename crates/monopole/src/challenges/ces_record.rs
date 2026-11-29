//! A decided challenge in CES (`runs/challenges/ces_record.py`): both arms' sessions logged
//! through weave-agent-adapter into the `ab-arms` Dataset, a Comparison of their session
//! Cases, and the verdict as an `ab.verdict` Score on it. The Comparison key and the verdict's
//! pass ID are the challenge ID, so recording the same challenge again replays them.
//!
//! CES is a record of the challenge, not part of it: a failure keeps the result unrecorded.

use std::io::Write;
use std::time::Duration;

use monopole_ces::catalog::{Kind, ScorerSpec, add_scorers};
use monopole_ces::reads::Reads;
use monopole_ces::score::{Score, ScoreValue};
use serde_json::{Map, Value, json};

use super::contracts::{ChallengeCesRecord, ChallengeResult, ChallengeStatus, Harness, Winner};

pub const ARMS_DATASET: &str = "ab-arms";

/// `VERDICT`.
pub fn verdict_spec() -> ScorerSpec {
    ScorerSpec {
        name: "ab.verdict".into(),
        value_type: "number",
        granularity: "comparison",
        description: Some(
            "Paired A/B verification: 1 when B (the candidate) wins, 0.5 for a tie, 0 when A wins"
                .into(),
        ),
        binary: false,
        kind: Kind::Rating,
    }
}

/// Where the record goes: arm sessions logged, a Comparison made, a verdict Score written.
pub trait Sink {
    fn log_transcript(&self, harness: Harness, transcript: &str) -> Result<String, String>;
    fn create_comparison(
        &self,
        members: &[(&str, &str)],
        key: &str,
        attributes: Value,
    ) -> Result<String, String>;
    fn write_verdict(
        &self,
        pass_id: &str,
        comparison_id: &str,
        verdict: Score,
    ) -> Result<String, String>;
}

/// The arm's session file logged with `weave-agent-adapter evaluations log-transcript`; its
/// session Case ID.
pub fn log_transcript(harness: Harness, transcript: &str) -> Result<String, String> {
    let path = std::env::var("PATH").unwrap_or_default();
    log_transcript_on(&path, harness, transcript)
}

/// `log_transcript`, finding the adapter on `path`.
fn log_transcript_on(path: &str, harness: Harness, transcript: &str) -> Result<String, String> {
    // The daemon inherits Prompting Time's PATH, which can lack the adapter's folder.
    if !crate::catalog::which("weave-agent-adapter", path) {
        return Err(format!(
            "weave-agent-adapter not found on PATH ({path}); install it or link it into \
             ~/.local/bin"
        ));
    }
    let mut file = tempfile::Builder::new()
        .suffix(".jsonl")
        .tempfile()
        .map_err(|e| e.to_string())?;
    file.write_all(transcript.as_bytes())
        .map_err(|e| e.to_string())?;
    let path = file.path().to_string_lossy().into_owned();
    let adapter_harness = match harness {
        Harness::Codex => "codex",
        Harness::Claude => "claude-code",
    };
    let argv = [
        "weave-agent-adapter",
        "evaluations",
        "log-transcript",
        "--harness",
        adapter_harness,
        "--file",
        &path,
        "--dataset",
        ARMS_DATASET,
    ];
    let done = super::process::run(&argv, None, None, Duration::from_secs(300))?;
    if done.code != Some(0) {
        // A failed adapter command says why only on stderr.
        let tail: String = done
            .stderr
            .trim()
            .chars()
            .rev()
            .take(500)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        return Err(format!(
            "weave-agent-adapter exited {:?}: {tail}",
            done.code
        ));
    }
    let parsed: Value = serde_json::from_str(&done.stdout).map_err(|e| e.to_string())?;
    parsed["session_case_id"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| "weave-agent-adapter printed no session_case_id".into())
}

/// The sink over one CES connection.
pub struct CesSink<'a> {
    pub reads: Reads<'a>,
}

impl Sink for CesSink<'_> {
    fn log_transcript(&self, harness: Harness, transcript: &str) -> Result<String, String> {
        log_transcript(harness, transcript)
    }

    fn create_comparison(
        &self,
        members: &[(&str, &str)],
        key: &str,
        attributes: Value,
    ) -> Result<String, String> {
        let members: Vec<Value> = members
            .iter()
            .map(|(case, role)| json!({"case_id": case, "role": role}))
            .collect();
        let body = json!({"comparisons": [{"members": members, "attributes": attributes}]});
        let made = self
            .reads
            .client
            .post("/comparisons", &body, Some(key))
            .map_err(|e| e.to_string())?;
        made["comparison_ids"][0]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| "CES returned no comparison ID".into())
    }

    fn write_verdict(
        &self,
        pass_id: &str,
        comparison_id: &str,
        verdict: Score,
    ) -> Result<String, String> {
        let catalog = add_scorers(
            self.reads.client,
            self.reads.catalog.clone(),
            &[verdict_spec()],
            self.reads.names,
        )
        .map_err(|e| e.to_string())?;
        let reads = Reads {
            client: self.reads.client,
            catalog: &catalog,
            names: self.reads.names,
        };
        let ids = reads
            .write_scores(pass_id, "comparison", comparison_id, &[verdict])
            .map_err(|e| e.to_string())?;
        ids.first()
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "CES returned no Score ID".into())
    }
}

/// `record_challenge`: the result with its CES record, or unchanged when it has no verdict or
/// no arm sessions.
pub fn record_challenge(
    result: &ChallengeResult,
    sink: &dyn Sink,
) -> Result<ChallengeResult, String> {
    let (Some(baseline), Some(candidate)) = (&result.baseline, &result.candidate) else {
        return Ok(result.clone());
    };
    let (Some(a), Some(b)) = (&baseline.session_transcript, &candidate.session_transcript) else {
        return Ok(result.clone());
    };
    if result.status != ChallengeStatus::Complete || a.is_empty() || b.is_empty() {
        return Ok(result.clone());
    }
    let harness = result.execution.harness;
    let baseline_case = sink.log_transcript(harness, a)?;
    let candidate_case = sink.log_transcript(harness, b)?;
    let comparison_id = sink.create_comparison(
        &[(&baseline_case, "A"), (&candidate_case, "B")],
        &format!("ab-comparison-v1:{}", result.challenge_id),
        json!({"challenge_id": result.challenge_id, "candidate_id": result.candidate_id}),
    )?;
    // A judge that found the task invalid is forced to a tie, which is not a vote for one.
    let valid: Vec<_> = result.judges.iter().filter(|j| j.task_valid).collect();
    let agreeing = valid.iter().filter(|j| j.winner == result.winner).count();
    let invalid = result.judges.len() - valid.len();
    let value = match result.winner {
        Winner::Candidate => 1.0,
        Winner::Tie => 0.5,
        Winner::Baseline => 0.0,
    };
    let mut metadata = Map::new();
    metadata.insert("challenge_id".into(), json!(result.challenge_id));
    metadata.insert("candidate_id".into(), json!(result.candidate_id));
    metadata.insert(
        "judge_winners".into(),
        json!(
            result
                .judges
                .iter()
                .map(|j| j.winner.name())
                .collect::<Vec<_>>()
        ),
    );
    let mut reason = format!(
        "{agreeing} of {} judges chose {}",
        valid.len(),
        result.winner.name()
    );
    if invalid > 0 {
        reason.push_str(&format!("; {invalid} found the task invalid"));
    }
    let verdict = Score {
        scorer: "ab.verdict".into(),
        value: ScoreValue::Number(value),
        tags: vec![result.winner.name().into()],
        metadata,
        granularity: "comparison",
        confidence: None,
        reason,
        version: "v1",
    };
    let verdict_score_id = sink.write_verdict(&result.challenge_id, &comparison_id, verdict)?;
    let mut recorded = result.clone();
    recorded.ces_record = Some(ChallengeCesRecord {
        baseline_case_id: baseline_case,
        candidate_case_id: candidate_case,
        comparison_id,
        verdict_score_id,
    });
    Ok(recorded)
}

/// `record_challenge`, except a failure keeps the result without a record and with the failure
/// as its `ces_error`, so the run shows it without failing.
pub fn record_safely(result: ChallengeResult, sink: &dyn Sink) -> ChallengeResult {
    match record_challenge(&result, sink) {
        Ok(recorded) => recorded,
        Err(error) => {
            eprintln!(
                "challenge {} was not recorded in CES: {error}",
                result.challenge_id
            );
            ChallengeResult {
                ces_error: Some(error),
                ..result
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::challenges::contracts::tests::{judge, result};
    use std::sync::Mutex;

    #[derive(Default)]
    struct Recorded {
        calls: Mutex<Vec<Value>>,
        fail: bool,
    }

    impl Sink for Recorded {
        fn log_transcript(&self, harness: Harness, transcript: &str) -> Result<String, String> {
            if self.fail {
                return Err("weave-agent-adapter exited Some(1): not signed in".into());
            }
            self.calls
                .lock()
                .unwrap()
                .push(json!(["log", harness.name(), transcript]));
            Ok(format!("case-{transcript}"))
        }
        fn create_comparison(
            &self,
            members: &[(&str, &str)],
            key: &str,
            attributes: Value,
        ) -> Result<String, String> {
            self.calls
                .lock()
                .unwrap()
                .push(json!(["comparison", members, key, attributes]));
            Ok("comparison-1".into())
        }
        fn write_verdict(
            &self,
            pass_id: &str,
            comparison_id: &str,
            verdict: Score,
        ) -> Result<String, String> {
            let value = match verdict.value {
                ScoreValue::Number(n) => n,
                _ => -1.0,
            };
            self.calls.lock().unwrap().push(json!([
                "verdict",
                pass_id,
                comparison_id,
                value,
                verdict.tags,
                verdict.reason,
                verdict.metadata
            ]));
            Ok("score-1".into())
        }
    }

    fn with_sessions(mut result: ChallengeResult) -> ChallengeResult {
        result.baseline.as_mut().unwrap().session_transcript = Some("a".into());
        result.candidate.as_mut().unwrap().session_transcript = Some("b".into());
        result
    }

    #[test]
    fn a_decided_challenge_logs_both_arms_compares_them_and_scores_the_verdict() {
        let sink = Recorded::default();
        let decided = with_sessions(result(Winner::Candidate));
        let recorded = record_challenge(&decided, &sink).unwrap();
        let id = &decided.challenge_id;
        assert_eq!(
            Value::Array(sink.calls.into_inner().unwrap()),
            json!([
                ["log", "codex", "a"], ["log", "codex", "b"],
                ["comparison", [["case-a", "A"], ["case-b", "B"]], format!("ab-comparison-v1:{id}"),
                 {"challenge_id": id, "candidate_id": "candidate-1"}],
                ["verdict", id, "comparison-1", 1.0, ["candidate"], "1 of 1 judges chose candidate",
                 {"challenge_id": id, "candidate_id": "candidate-1", "judge_winners": ["candidate"]}],
            ])
        );
        let record = recorded.ces_record.unwrap();
        assert_eq!(
            (
                record.comparison_id.as_str(),
                record.verdict_score_id.as_str()
            ),
            ("comparison-1", "score-1")
        );
        assert_eq!(recorded.challenge_id, decided.challenge_id);
    }

    #[test]
    fn a_challenge_without_a_verdict_or_sessions_is_not_recorded() {
        let sink = Recorded::default();
        let unlogged = result(Winner::Candidate);
        assert_eq!(record_challenge(&unlogged, &sink).unwrap(), unlogged);
        assert!(sink.calls.lock().unwrap().is_empty());
    }

    #[test]
    fn a_missing_adapter_names_the_path_searched_and_how_to_fix_it() {
        let empty = tempfile::tempdir().unwrap();
        let path = empty.path().to_string_lossy().into_owned();
        assert_eq!(
            log_transcript_on(&path, Harness::Codex, "a").unwrap_err(),
            format!(
                "weave-agent-adapter not found on PATH ({path}); install it or link it into \
                 ~/.local/bin"
            )
        );
    }

    #[test]
    fn a_recording_failure_keeps_the_result_without_a_record_and_with_the_failure() {
        let sink = Recorded {
            fail: true,
            ..Default::default()
        };
        let kept = record_safely(with_sessions(result(Winner::Candidate)), &sink);
        assert_eq!(kept.ces_record, None);
        assert_eq!(
            kept.ces_error.as_deref(),
            Some("weave-agent-adapter exited Some(1): not signed in")
        );
        assert_eq!(kept.status, ChallengeStatus::Complete);
    }

    #[test]
    fn a_judge_that_found_the_task_invalid_is_not_counted_as_agreeing() {
        let sink = Recorded::default();
        let mut decided = with_sessions(result(Winner::Tie));
        let mut invalid = judge(Winner::Tie, 2);
        invalid.task_valid = false;
        invalid.task_invalid_reason = Some("unfair".into());
        decided.judges.push(invalid);
        record_challenge(&decided, &sink).unwrap();
        let calls = sink.calls.into_inner().unwrap();
        assert_eq!(calls[3][3], json!(0.5));
        assert_eq!(
            calls[3][5],
            "1 of 1 judges chose tie; 1 found the task invalid"
        );
    }
}
