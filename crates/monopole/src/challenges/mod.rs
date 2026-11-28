//! The paired A/B check (`runs/challenges/`): when reflection proposes a provisional bundle B,
//! an evaluator model authors one fresh task from the evaluation digest, both the baseline A
//! and B run it in identical Smol sandboxes, and a blinded judge panel decides. Only a complete
//! challenge that B wins recommends B.
#![allow(dead_code)]

pub mod contracts;
pub mod environment;
pub mod inference;
pub mod preparation;
pub mod process;
pub mod tar;
pub mod workspace;

use monopole_eval::judges::http::{ErrorKind, InferenceError};

/// How a challenge step ended other than with its result.
#[derive(Debug, Clone, PartialEq)]
pub enum Failure {
    /// The run was cancelled (`InferenceCancelled`, `ChallengeCancelled`).
    Cancelled,
    /// An authored requirement the workspace or sandbox can't meet (`TaskPreflightError`).
    Preflight(String),
    /// Anything else, with a safe message.
    Error(String),
}

impl From<String> for Failure {
    fn from(text: String) -> Failure {
        Failure::Error(text)
    }
}

impl From<InferenceError> for Failure {
    fn from(error: InferenceError) -> Failure {
        if error.kind == ErrorKind::Cancelled {
            return Failure::Cancelled;
        }
        let text = match &error.message {
            Some(message) if !message.is_empty() => format!("{error}: {message}"),
            _ => error.to_string(),
        };
        Failure::Error(text)
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::Cancelled => f.write_str("paired challenge cancelled"),
            Failure::Preflight(text) | Failure::Error(text) => f.write_str(text),
        }
    }
}

/// `_safe_error`: one line of at most 500 characters.
pub fn safe_error(text: &str) -> String {
    process::excerpt(text)
}
pub mod ces_record;
pub mod runtime;
pub mod service;
pub mod smol;

#[cfg(test)]
mod golden {
    //! The Python-generated corpus (scripts/golden_challenges.py): contract IDs, workspace
    //! digests and archives, and every planner, author, and judge message of two scripted
    //! challenges, identical byte for byte.

    use std::sync::Mutex;

    use monopole_eval::judges::http::{Activity, InferenceError};
    use monopole_eval::judges::inference::{JsonSchemaSpec, JudgeResponse, Message};
    use monopole_eval::judges::review::ChatClient;
    use serde_json::{Map, Value, json};

    use super::contracts::{Arm, ArmResult, AuthoredTask, ChallengeResult, Contract};
    use super::environment::{self, RuntimeFile};
    use super::inference::Rubric;
    use super::service::{Challenge, Pair, PairRunner, run_challenge};
    use super::workspace::{ArmSnapshots, WorkspaceFile, WorkspaceSnapshot};
    use super::{Failure, smol};

    struct Client {
        answers: Mutex<Vec<Value>>,
        calls: Mutex<Vec<Value>>,
    }

    impl ChatClient for Client {
        fn chat_json(
            &self,
            model: &str,
            messages: &[Message],
            _temperature: f64,
            max_tokens: i64,
            schema: &JsonSchemaSpec,
            _reasoning: &str,
            _activity: Activity,
        ) -> Result<(Map<String, Value>, JudgeResponse), InferenceError> {
            let messages: Vec<Value> = messages
                .iter()
                .map(|m| json!({"role": m.role, "content": m.content}))
                .collect();
            self.calls.lock().unwrap().push(json!({
                "model": model, "max_tokens": max_tokens, "schema": schema.name, "messages": messages,
            }));
            let answer = self.answers.lock().unwrap().remove(0);
            Ok((
                answer.as_object().cloned().unwrap(),
                JudgeResponse {
                    content: String::new(),
                    model: "claude-sonnet-5".into(),
                    output_mode: "json_schema",
                    schema_name: None,
                    schema_fallback_reason: None,
                    transport_request_count: 1,
                    raw_output_digest: String::new(),
                    usage: json!({"input_tokens": 7, "output_tokens": 3})
                        .as_object()
                        .cloned()
                        .unwrap(),
                    response_diagnostics: vec![],
                },
            ))
        }

        fn abort(&self) {}

        fn backend(&self) -> Option<&str> {
            Some("claude")
        }
    }

    struct Runner(ArmResult, ArmResult);

    impl PairRunner for Runner {
        fn preflight(
            &self,
            _: &WorkspaceSnapshot,
            _: &AuthoredTask,
            _: &environment::CapturedEnvironment,
            _: &(dyn Fn() -> bool + Sync),
        ) -> Result<(), Failure> {
            Ok(())
        }
        fn run_pair(
            &self,
            _: &Pair,
            _: &(dyn Fn() -> bool + Sync),
        ) -> Result<(ArmResult, ArmResult), Failure> {
            Ok((self.0.clone(), self.1.clone()))
        }
    }

    fn files(spec: &[(String, String, u32)]) -> Vec<WorkspaceFile> {
        spec.iter()
            .map(|(p, t, m)| WorkspaceFile::new(p, t.as_bytes().to_vec(), *m).unwrap())
            .collect()
    }

    fn model(id: &str, role: &str, max_input: i64, counter: &str, position: Option<i64>) -> Value {
        let mut found = json!({
            "id": id, "provider": "claude", "provider_model": format!("{id}-p"),
            "supported_roles": [role], "max_input_tokens": max_input, "token_counter": counter,
        });
        if let Some(position) = position {
            found["position"] = json!(position);
        }
        found
    }

    fn golden() -> Value {
        serde_json::from_str(include_str!("../../tests/fixtures/challenges-golden.json")).unwrap()
    }

    #[test]
    fn workspace_archives_and_task_text_match_python() {
        let golden = golden();
        let spec = vec![
            ("a.txt".to_string(), "one\n".to_string(), 0o644),
            ("bin/run.sh".into(), "#!/bin/sh\n".into(), 0o755),
            (
                format!("{}/long.txt", "d".repeat(120)),
                "long\n".into(),
                0o600,
            ),
            ("caf\u{e9}/\u{fc}.md".into(), "\u{fc}\n".into(), 0o644),
        ];
        let snapshot = WorkspaceSnapshot::new(files(&spec)).unwrap();
        assert_eq!(snapshot.digest, golden["snapshot_digest"]);
        let sha = |bytes: &[u8]| {
            use sha2::Digest;
            hex::encode(sha2::Sha256::digest(bytes))
        };
        assert_eq!(sha(&snapshot.archive()), golden["archive_sha256"]);
        let config = RuntimeFile::new("/root/.codex/config.toml", b"x".to_vec(), 0o600).unwrap();
        let other = RuntimeFile::new("/etc/a", vec![], 0o644).unwrap();
        let runtime = smol::tests_support::runtime_archive(&[&config, &other]);
        assert_eq!(sha(&runtime), golden["runtime_archive_sha256"]);
        let task = AuthoredTask::from_value(&golden["scenarios"][0]["result"]["task"]).unwrap();
        assert_eq!(smol::task_text(&task), golden["task_text"]);
    }

    #[test]
    fn challenges_send_and_decide_exactly_as_python() {
        for case in golden()["scenarios"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let counter = case["counter"].as_str().unwrap();
            let max_input = case["max_input"].as_i64().unwrap();
            let mut common: Vec<(String, String, u32)> = vec![
                (
                    "task/src/app.py".into(),
                    "print('h\u{e9}llo')\n".into(),
                    0o644,
                ),
                ("README.md".into(), "readme\n".into(), 0o644),
            ];
            common.extend(
                (0..90).map(|i| (format!("task/src/m{i:03}.py"), format!("x = {i}\n"), 0o644)),
            );
            let with = |text: &str| {
                let mut spec = common.clone();
                spec.push(("AGENTS.md".into(), text.into(), 0o644));
                WorkspaceSnapshot::new(files(&spec)).unwrap()
            };
            let baseline = with("Always run the focused tests first.\nKeep diffs small.\n");
            let candidate = with(
                "Always run the focused tests first.\nVerify with pytest -q before finishing.\n",
            );
            let authoring = WorkspaceSnapshot::new(files(&common)).unwrap();
            assert_eq!(baseline.digest, case["baseline_digest"], "{name}");
            assert_eq!(candidate.digest, case["candidate_digest"], "{name}");
            assert_eq!(authoring.digest, case["authoring_digest"], "{name}");
            let global = RuntimeFile::new(
                "/root/.codex/AGENTS.md",
                b"global rules for the agent\n".to_vec(),
                0o644,
            )
            .unwrap();
            let cohort = json!({"turns": [{"model": "gpt-5.6-sol", "model_family": "openai", "effort_level": "high"}]});
            let env = [("PATH", "/usr/bin"), ("HOME", "/root")]
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .into();
            let config =
                RuntimeFile::new("/root/.codex/config.toml", b"model='x'\n".to_vec(), 0o600)
                    .unwrap();
            let captured = environment::capture(&environment::Inputs {
                cohort: &cohort,
                workspace_digest: &authoring.digest,
                image: &format!("img@sha256:{}", "a".repeat(64)),
                image_digest: &format!("sha256:{}", "a".repeat(64)),
                timeout_seconds: 900,
                runtime_env: &env,
                runtime_files: &[config],
                network_enabled: true,
                version_reader: &|_| Ok("codex-cli 0.144.1".into()),
            })
            .unwrap();
            assert_eq!(captured.identity.to_value(), case["execution"], "{name}");
            let arms_json = case["arms"].as_array().unwrap();
            let runner = Runner(
                ArmResult::from_value(&arms_json[0]).unwrap(),
                ArmResult::from_value(&arms_json[1]).unwrap(),
            );
            assert_eq!(runner.0.arm, Arm::Baseline);
            let arms = ArmSnapshots {
                baseline,
                candidate,
                authoring: authoring.clone(),
                baseline_runtime_files: vec![],
                candidate_runtime_files: vec![global],
            };
            let calls = case["author_calls"].as_array().unwrap();
            let task_answers: Vec<Value> = calls
                .iter()
                .skip(1)
                .enumerate()
                .map(|(index, _)| {
                    json!({"prompt": "Fix the app.", "goal": "It prints.", "judging_criteria": ["Prints."],
                        "start_checks": ["App present."],
                        "required_files": [if index == 0 { "missing.py" } else { "task/src/app.py" }],
                        "required_executables": ["python"], "requires_git_metadata": false})
                })
                .collect();
            let mut author_answers = vec![case["plan"].clone()];
            author_answers.extend(task_answers);
            let author = Client {
                answers: Mutex::new(author_answers),
                calls: Mutex::new(vec![]),
            };
            let judges: Vec<Client> = case["judge_answers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| Client {
                    answers: Mutex::new(vec![a.clone()]),
                    calls: Mutex::new(vec![]),
                })
                .collect();
            let clients: Vec<&dyn ChatClient> =
                judges.iter().map(|c| c as &dyn ChatClient).collect();
            let panel: Vec<Value> = (1..=judges.len() as i64)
                .map(|i| model(&format!("judge-{i}"), "judge", max_input, counter, Some(i)))
                .collect();
            let rubrics: Vec<Rubric> = ["judge.verification", "judge.tool_choice"]
                .iter()
                .map(|id| {
                    let r = monopole_eval::judges::sliding::current_rubric(id).unwrap();
                    Rubric {
                        scorer_name: id.to_string(),
                        description: r.description.clone(),
                        system_prompt: r.system_prompt.clone(),
                    }
                })
                .collect();
            let result = run_challenge(&Challenge {
                candidate_id: &format!("candidate-{name}"),
                coaching_digest: "# Coaching Digest\n\n- **judge.verification**: mean=0.40",
                authoring: &authoring,
                arms: &arms,
                environment: &captured,
                author: &model("author", "proposal_evaluator", max_input, counter, None),
                judges: &panel,
                rubrics: &rubrics,
                author_client: &author,
                judge_clients: &clients,
                runner: &runner,
                prepare_pair: None,
                resolve_revision: &|_| unreachable!(),
                cancelled: &|| false,
                sandbox_executables: &["python".into(), "git".into()],
            })
            .unwrap();
            let found = Value::Array(author.calls.into_inner().unwrap());
            for (index, (f, e)) in found.as_array().unwrap().iter().zip(calls).enumerate() {
                assert_eq!(f, e, "{name}: author call {index}");
            }
            assert_eq!(&found, &case["author_calls"], "{name}");
            for (index, judge) in judges.into_iter().enumerate() {
                assert_eq!(
                    Value::Array(judge.calls.into_inner().unwrap()),
                    case["judge_calls"][index],
                    "{name}: judge {index}"
                );
            }
            assert_eq!(result.to_value(), case["result"], "{name}: result");
            assert_eq!(
                ChallengeResult::from_value(&case["result"]).unwrap(),
                result
            );
        }
    }
}
