//! The reflection stage (`runs/stages/reflection.py`, `runs/reflection.py`): proposals for the
//! managed instruction files from one pinned cohort's evaluation feedback, written and scored
//! by separate pinned models in a native port of GEPA's loop.

pub mod engine;
pub mod gepa;
pub mod proposals;
pub mod pyjson;
pub mod stage;

#[cfg(test)]
mod golden {
    //! The Python-generated corpus (scripts/golden_reflection.py): reflection over the real
    //! `gepa` loop against scripted writer and evaluator answers. The port must make the same
    //! calls, emit the same events, and persist the same record or fail the same way. One
    //! scenario departs from Python on purpose: `unadmitted_locator`, where Python ended
    //! reflection and Monopole rejects the attempt.

    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use monopole_eval::judges::http::{Activity, ErrorKind, InferenceError};
    use monopole_eval::judges::inference::{JsonSchemaSpec, JudgeResponse, Message};
    use monopole_eval::judges::review::ChatClient;
    use serde_json::{Map, Value, json};

    use super::engine::{self, Inputs, ReflectionError};
    use crate::targets::LocatorError;

    struct Fake<'a> {
        role: &'static str,
        answers: Mutex<Vec<Value>>,
        calls: &'a Mutex<Vec<Value>>,
        cancel: &'a AtomicBool,
        backend: Option<String>,
    }

    fn response(content: String, answer: &Value) -> JudgeResponse {
        JudgeResponse {
            content,
            model: answer["model"].as_str().unwrap().to_string(),
            output_mode: "json_object",
            schema_name: None,
            schema_fallback_reason: None,
            transport_request_count: 1,
            raw_output_digest: String::new(),
            usage: answer["usage"].as_object().cloned().unwrap_or_default(),
            response_diagnostics: Vec::new(),
        }
    }

    impl ChatClient for Fake<'_> {
        fn chat_json(
            &self,
            model: &str,
            messages: &[Message],
            temperature: f64,
            max_tokens: i64,
            schema: &JsonSchemaSpec,
            reasoning: &str,
            _activity: Activity,
        ) -> Result<(Map<String, Value>, JudgeResponse), InferenceError> {
            let messages: Vec<Value> = messages
                .iter()
                .map(|m| json!({"role": m.role, "content": m.content}))
                .collect();
            self.calls.lock().unwrap().push(json!({
                "role": self.role, "model": model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens,
                "schema": schema.name, "reasoning": reasoning,
            }));
            let answer = self.answers.lock().unwrap().remove(0);
            if answer["then_cancel"] == true {
                self.cancel.store(true, Ordering::SeqCst);
            }
            let failure = |kind| InferenceError::new(kind, 1);
            match answer["raise"].as_str() {
                Some("status") => {
                    let mut error =
                        failure(ErrorKind::Status(answer["status"].as_u64().unwrap() as u16));
                    error.provider_error_message =
                        answer["provider_message"].as_str().map(str::to_string);
                    return Err(error);
                }
                Some("cancelled") => return Err(failure(ErrorKind::Cancelled)),
                Some("runtime") => {
                    let mut error = failure(ErrorKind::Other("RuntimeError"));
                    error.message = answer["message"].as_str().map(str::to_string);
                    return Err(error);
                }
                Some("context") => return Err(failure(ErrorKind::ContextExceeded)),
                _ => {}
            }
            if let Some(content) = answer["content"].as_str() {
                let parsed = serde_json::from_str::<Value>(content)
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                return Ok((parsed, response(content.to_string(), &answer)));
            }
            let parsed = answer["parsed"].as_object().cloned().unwrap();
            Ok((parsed, response(String::new(), &answer)))
        }

        fn abort(&self) {}

        fn backend(&self) -> Option<&str> {
            self.backend.as_deref()
        }
    }

    fn golden() -> Value {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/reflection-golden.json"
        ))
        .unwrap()
    }

    #[test]
    fn json_loads_matches_python() {
        for case in golden()["json_corpus"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let found = match super::pyjson::loads(text) {
                Ok(value) => json!({"ok": value}),
                Err(error) => json!({"error": error}),
            };
            let mut expected = case.clone();
            expected.as_object_mut().unwrap().remove("text");
            assert_eq!(found, expected, "{text:?}");
        }
    }

    /// Runs one scenario against its scripted writer and evaluator: the calls they received,
    /// the events reflection emitted, and `{"record": ...}` or `{"error": ...}`.
    fn run_scenario(golden: &Value, scenario: &Value) -> (Value, Value, Value) {
        let admitted: Vec<String> = golden["admitted"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let resolve = |locator: &str, _create: bool| -> Result<(), LocatorError> {
            if locator.starts_with("skills:") && !locator.ends_with("/SKILL.md") {
                return Err(LocatorError::Value(
                    "skill locators must be <skill>/SKILL.md".into(),
                ));
            }
            if !admitted.iter().any(|a| a == locator) {
                return Err(LocatorError::Key(locator.into()));
            }
            Ok(())
        };
        let calls = Mutex::new(Vec::new());
        let events = Mutex::new(Vec::new());
        let cancel = AtomicBool::new(false);
        let fake = |role, key: &str, backend: &Value| Fake {
            role,
            answers: Mutex::new(scenario[key].as_array().unwrap().clone()),
            calls: &calls,
            cancel: &cancel,
            backend: backend.as_str().map(str::to_string),
        };
        let writer = fake("writer", "writer_answers", &scenario["writer_backend"]);
        let evaluator = fake("evaluator", "evaluator_answers", &Value::Null);
        let feedback = scenario["feedback"].as_array().unwrap().clone();
        let inputs = Inputs {
            baseline: &scenario["baseline"],
            feedback: &feedback,
            coaching_text: scenario["coaching_text"].as_str().unwrap(),
            scope_policy: &golden["scope"],
            writer: &golden["writer"],
            evaluator: &golden["evaluator"],
            writer_client: &writer,
            evaluator_client: &evaluator,
            resolve: &resolve,
            candidate_budget: scenario["budget"].as_i64().unwrap(),
            progress: &|event| events.lock().unwrap().push(event),
            cancelled: &|| cancel.load(Ordering::SeqCst),
        };
        let outcome = match engine::run(&inputs) {
            Ok(record) => json!({"record": record}),
            Err(error) => {
                let (kind, message) = match error {
                    ReflectionError::Cancelled => {
                        ("ReflectionCancelled", "Reflection cancelled".to_string())
                    }
                    ReflectionError::Evaluation(m) => ("ReflectionEvaluationError", m),
                    ReflectionError::Invalid(m) => ("ValueError", m),
                };
                json!({"error": {"type": kind, "message": message}})
            }
        };
        (
            Value::Array(calls.into_inner().unwrap()),
            Value::Array(events.into_inner().unwrap()),
            outcome,
        )
    }

    fn scenario(golden: &Value, name: &str) -> Value {
        golden["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == name)
            .unwrap()
            .clone()
    }

    /// A writer that names a locator no registry entry admits made an invalid proposal: the
    /// attempt is rejected with the locator named, the writer is asked to correct it, and the
    /// next attempt still runs, as specs/04 says of invalid proposals. In run-e1644700 a
    /// writer told "update locator is absent" answered with an unadmitted create, and
    /// reflection failed with only "Proposal writer failed: 'markdown:this-repo/CLAUDE_2.md'".
    #[test]
    fn an_unadmitted_locator_rejects_the_attempt_and_reflection_continues() {
        let golden = golden();
        let (calls, events, outcome) =
            run_scenario(&golden, &scenario(&golden, "unadmitted_locator"));
        let rejected = events
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["phase"] == "candidate_rejected")
            .expect("a candidate_rejected event");
        assert_eq!(
            rejected["message"],
            "Rejected candidate 1: locator is not admitted by the target registry: file:nowhere"
        );
        let second_writer_call = calls
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["role"] == "writer")
            .nth(1)
            .expect("a second writer call");
        let correction = second_writer_call["messages"][1]["content"]
            .as_str()
            .unwrap();
        assert!(
            correction.contains("locator is not admitted by the target registry: file:nowhere"),
            "{correction}"
        );
        assert!(outcome.get("record").is_some(), "{outcome}");
    }

    #[test]
    fn reflection_matches_python_over_real_gepa() {
        let golden = golden();
        for scenario in golden["scenarios"].as_array().unwrap() {
            let name = scenario["name"].as_str().unwrap();
            let (found_calls, found_events, outcome) = run_scenario(&golden, scenario);
            let expected_calls = &scenario["calls"];
            for (index, (found, expected)) in found_calls
                .as_array()
                .unwrap()
                .iter()
                .zip(expected_calls.as_array().unwrap())
                .enumerate()
            {
                assert_eq!(found, expected, "{name}: call {index}");
            }
            assert_eq!(&found_calls, expected_calls, "{name}: calls");
            for (index, (found, expected)) in found_events
                .as_array()
                .unwrap()
                .iter()
                .zip(scenario["events"].as_array().unwrap())
                .enumerate()
            {
                assert_eq!(found, expected, "{name}: event {index}");
            }
            assert_eq!(found_events, scenario["events"], "{name}: events");
            let key = if scenario.get("record").is_some() {
                "record"
            } else {
                "error"
            };
            assert_eq!(outcome[key], scenario[key], "{name}: {key}");
        }
    }
}
