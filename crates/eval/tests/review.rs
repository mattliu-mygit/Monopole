//! The Python-generated corpus (scripts/golden_review.py): one session's fixed-panel review
//! against a scripted fake client must make exactly the requests Python made and produce the
//! same Scores, execution errors, call records, and activity events.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use monopole_ces::canonical_json::{Style, dumps};
use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::{SessionView, session_tree};
use monopole_eval::judges::http::{Activity, ErrorKind, InferenceError};
use monopole_eval::judges::inference::{JsonSchemaSpec, JudgeResponse, Message};
use monopole_eval::judges::review::{ChatClient, JudgeError, SessionReview};
use monopole_eval::judges::windowing::Policy;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const CANONICAL: Style = Style {
    sort_keys: true,
    ensure_ascii: false,
    indent: None,
    compact: true,
};

fn canonical(value: &Value) -> String {
    dumps(value, &CANONICAL)
}

fn session(entry: &Value) -> SessionView {
    let children: Vec<(String, Vec<Value>)> = entry[2]
        .as_object()
        .unwrap()
        .iter()
        .map(|(c, cases)| (c.clone(), cases.as_array().unwrap().clone()))
        .collect();
    session_tree(
        entry[0].as_str().unwrap(),
        entry[1].as_array().unwrap(),
        &children,
    )
    .0
}

fn policy(dump: &Value) -> Policy {
    Policy {
        large_model_threshold_tokens: dump["large_model_threshold_tokens"].as_i64().unwrap(),
        digest_max_tokens: dump["digest_max_tokens"].as_i64().unwrap(),
        finding_max_tokens: dump["finding_max_tokens"].as_i64().unwrap(),
        overlap_turns: dump["overlap_turns"].as_i64().unwrap(),
        max_chunks: dump["max_chunks"].as_i64().unwrap(),
    }
}

fn mode(text: &str) -> &'static str {
    match text {
        "json_schema" => "json_schema",
        "json_object_fallback" => "json_object_fallback",
        _ => "json_object",
    }
}

fn response(found: &Value) -> JudgeResponse {
    JudgeResponse {
        content: found["content"].as_str().unwrap().into(),
        model: found["model"].as_str().unwrap().into(),
        output_mode: mode(found["output_mode"].as_str().unwrap()),
        schema_name: found["schema_name"].as_str().map(str::to_string),
        schema_fallback_reason: None,
        transport_request_count: found["transport_request_count"].as_u64().unwrap() as u32,
        raw_output_digest: found["raw_output_digest"].as_str().unwrap().into(),
        usage: found["usage"].as_object().unwrap().clone(),
        response_diagnostics: found["response_diagnostics"].as_array().unwrap().clone(),
    }
}

/// Replays Python's answers by request digest; a request Python never made is a mismatch.
struct Replay<'a> {
    answers: &'a Map<String, Value>,
    asked: &'a Mutex<Vec<String>>,
    aborted: AtomicBool,
}

impl ChatClient for Replay<'_> {
    fn chat_json(
        &self,
        model: &str,
        messages: &[Message],
        temperature: f64,
        max_tokens: i64,
        schema: &JsonSchemaSpec,
        reasoning: &str,
        activity: Activity,
    ) -> Result<(Map<String, Value>, JudgeResponse), InferenceError> {
        if self.aborted.load(Ordering::SeqCst) {
            return Err(InferenceError::new(ErrorKind::Cancelled, 1));
        }
        let key = hex::encode(Sha256::digest(
            canonical(&json!({
                "model": model,
                "messages": messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "schema_name": schema.name,
                "schema": schema.schema,
                "reasoning": reasoning,
            }))
            .as_bytes(),
        ));
        let Some(spec) = self.answers.get(&key) else {
            panic!("a request Python never made: {model} {}", schema.name);
        };
        self.asked.lock().unwrap().push(key);
        if spec.get("transport_event").is_some() {
            activity(
                json!({"phase": "transport_retry", "message": "fake retry", "model": model, "request_attempt": 2}),
            );
        }
        if let Some(ok) = spec.get("ok") {
            return Ok((ok.as_object().unwrap().clone(), response(&spec["response"])));
        }
        let error = &spec["error"];
        let count = error["transport_request_count"]
            .as_u64()
            .or(error["count"].as_u64())
            .unwrap_or(0) as u32;
        let kind = match error["kind"].as_str().unwrap() {
            "output" => {
                let found = response(&error["response"]);
                let mut failure =
                    InferenceError::new(ErrorKind::OutputExceeded, found.transport_request_count);
                failure.response = Some(Box::new(found));
                return Err(failure);
            }
            "context" => ErrorKind::ContextExceeded,
            "status" => ErrorKind::Status(402),
            _ => ErrorKind::Other("RuntimeError"),
        };
        let mut failure = InferenceError::new(kind, count);
        failure.provider_error_code = error["code"].as_str().map(str::to_string);
        failure.provider_error_message = error["message"].as_str().map(str::to_string);
        if !error["response"].is_null() {
            failure.response = Some(Box::new(response(&error["response"])));
        }
        Err(failure)
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

fn mask(mut value: Value, key: &str) -> Value {
    value[key] = json!("<time>");
    value
}

fn score_dump(score: &Score) -> Value {
    let ScoreValue::Number(value) = score.value else {
        panic!("judge Scores are numbers")
    };
    json!({
        "scorer": score.scorer,
        "value": value,
        "tags": score.tags,
        "granularity": score.granularity,
        "reason": score.reason,
        "metadata": mask(Value::Object(score.metadata.clone()), "scored_at"),
        "confidence": score.confidence,
        "version": score.version,
    })
}

fn sorted(values: Vec<Value>) -> Vec<Value> {
    let mut keyed: Vec<(String, Value)> = values.into_iter().map(|v| (canonical(&v), v)).collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, v)| v).collect()
}

/// `race_free` in scripts/golden_review.py: with two rubrics, which digests first is a race.
fn race_free(mut result: Value, rubric_count: usize) -> Value {
    if rubric_count < 2 {
        return result;
    }
    fn attempts(found: &mut Value) {
        for attempt in found.as_array_mut().unwrap() {
            let attempt = attempt.as_object_mut().unwrap();
            attempt.shift_remove("usage");
            attempt.shift_remove("transport_request_count");
            for step in attempt["steps"].as_array_mut().unwrap() {
                if step["phase"] == "digest" {
                    step.as_object_mut().unwrap().shift_remove("reused");
                }
            }
        }
    }
    let body = if result.get("execution").is_some() {
        &mut result["execution"]
    } else {
        &mut result
    };
    for score in body
        .get_mut("scores")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        attempts(&mut score["metadata"]["attempts"]);
    }
    for failure in body
        .get_mut("failures")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        attempts(&mut failure[3]);
    }
    for rubric in body
        .get_mut("not_evaluable")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        attempts(&mut rubric[1]);
    }
    result
}

#[test]
fn session_reviews_match_python() {
    let golden: Value = serde_json::from_str(include_str!("fixtures/review-golden.json")).unwrap();
    let sessions: Vec<SessionView> = golden["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .map(session)
        .collect();
    for scenario in golden["scenarios"].as_array().unwrap() {
        let name = scenario["name"].as_str().unwrap();
        let answers = scenario["answers"].as_object().unwrap();
        let asked = Mutex::new(Vec::new());
        let judges = scenario["judges"].as_array().unwrap();
        let replays: Vec<Replay> = judges
            .iter()
            .map(|_| Replay {
                answers,
                asked: &asked,
                aborted: AtomicBool::new(false),
            })
            .collect();
        let clients: HashMap<String, &dyn ChatClient> = judges
            .iter()
            .zip(&replays)
            .map(|(j, r)| (j["id"].as_str().unwrap().to_string(), r as &dyn ChatClient))
            .collect();
        let stored: Mutex<BTreeMap<String, Value>> = Mutex::new(
            scenario["preloaded"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| (r["request_id"].as_str().unwrap().to_string(), r.clone()))
                .collect(),
        );
        let records = Mutex::new(Vec::new());
        let events = Mutex::new(Vec::new());
        let options = &scenario["options"];
        let load = |id: &str| Ok(stored.lock().unwrap().get(id).cloned());
        let record = |call: Value| {
            if options["recorder_fails"] == call["phase"] {
                return Err("FakeError".to_string());
            }
            records
                .lock()
                .unwrap()
                .push(mask(call.clone(), "created_at"));
            stored
                .lock()
                .unwrap()
                .entry(call["request_id"].as_str().unwrap().to_string())
                .or_insert(call);
            Ok(())
        };
        let cancelled = options["cancelled"] == json!(true);
        let cancel = move || cancelled;
        let activity = |event: Value| events.lock().unwrap().push(event);
        let run_policy = policy(&scenario["policy"]);
        let index = scenario["session"].as_u64().unwrap() as usize;
        let review = SessionReview {
            session: &sessions[index],
            clients: &clients,
            rubrics: scenario["rubrics"].as_array().unwrap(),
            judges,
            plan: &scenario["plan"],
            policy: &run_policy,
            load: &load,
            record: &record,
            cancel_requested: &cancel,
            activity: Some(&activity),
        };
        let result = match review.run() {
            Ok(scores) => json!({"scores": scores.iter().map(score_dump).collect::<Vec<_>>()}),
            Err(error @ JudgeError::Execution { .. }) => {
                let message = error.to_string();
                let JudgeError::Execution {
                    scores,
                    failures,
                    not_evaluable,
                } = error
                else {
                    unreachable!()
                };
                json!({"execution": {
                    "message": message,
                    "scores": scores.iter().map(score_dump).collect::<Vec<_>>(),
                    "failures": failures.iter().map(|f| json!([f.rubric, f.message, f.error_type, f.attempts])).collect::<Vec<_>>(),
                    "not_evaluable": not_evaluable.iter().map(|n| json!([n.rubric, n.attempts])).collect::<Vec<_>>(),
                }})
            }
            Err(JudgeError::Cancelled) => json!({"cancelled": true}),
            Err(JudgeError::Invalid(text)) => json!({"invalid": text}),
        };
        let result = race_free(result, scenario["rubrics"].as_array().unwrap().len());
        assert_eq!(result, scenario["result"], "{name}: result");
        let records = sorted(records.into_inner().unwrap());
        assert_eq!(json!(records), scenario["records"], "{name}: records");
        let events = sorted(events.into_inner().unwrap());
        assert_eq!(json!(events), scenario["events"], "{name}: events");
        let mut asked = asked.into_inner().unwrap();
        asked.sort();
        let mut expected: Vec<String> = answers.keys().cloned().collect();
        expected.sort();
        assert_eq!(asked, expected, "{name}: requests");
    }
}
