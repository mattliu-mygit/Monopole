//! The Python-recorded corpus (scripts/golden_http_inference.py): for each scripted sequence of
//! provider answers from a local stand-in, the Rust HTTP judge client must send the same
//! requests, wait the same delays, emit the same activity events, and return the same result or
//! error as Python's `InferenceClient.chat_json`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use monopole_eval::judges::http::HttpJudge;
use monopole_eval::judges::inference::{JsonSchemaSpec, JudgeResponse, Message};
use regex::Regex;
use serde_json::{Value, json};

type Shared<T> = Arc<Mutex<T>>;

fn stub(answers: Shared<Vec<Value>>, seen: Shared<Vec<Value>>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (answers, seen) = (answers.clone(), seen.clone());
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                loop {
                    let mut first = String::new();
                    if reader.read_line(&mut first).unwrap_or(0) == 0 {
                        return;
                    }
                    let path = first.split(' ').nth(1).unwrap_or("").to_string();
                    let (mut length, mut auth, mut project) = (0, Value::Null, Value::Null);
                    loop {
                        let mut line = String::new();
                        reader.read_line(&mut line).unwrap();
                        if line == "\r\n" || line.is_empty() {
                            break;
                        }
                        let (name, value) = line.trim_end().split_once(": ").unwrap();
                        match name.to_lowercase().as_str() {
                            "content-length" => length = value.parse().unwrap(),
                            "authorization" => auth = json!(value),
                            "openai-project" => project = json!(value),
                            _ => {}
                        }
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    seen.lock().unwrap().push(json!({"path": path, "authorization": auth, "project": project, "body": body}));
                    let answer = answers.lock().unwrap().remove(0);
                    let mut stream = stream.try_clone().unwrap();
                    if answer["close"] == true {
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        return;
                    }
                    let data = match answer.get("json") {
                        Some(value) => value.to_string(),
                        None => answer["text"].as_str().unwrap().to_string(),
                    };
                    let mut head = format!(
                        "HTTP/1.1 {} X\r\nContent-Length: {}\r\n",
                        answer["status"],
                        data.len()
                    );
                    for (key, value) in answer["headers"].as_object().into_iter().flatten() {
                        head.push_str(&format!("{key}: {}\r\n", value.as_str().unwrap()));
                    }
                    let _ = stream.write_all(format!("{head}\r\n{data}").as_bytes());
                }
            });
        }
    });
    base
}

fn dump(response: &JudgeResponse) -> Value {
    json!({
        "content": response.content,
        "model": response.model,
        "usage": response.usage,
        "output_mode": response.output_mode,
        "schema_name": response.schema_name,
        "schema_fallback_reason": response.schema_fallback_reason,
        "transport_request_count": response.transport_request_count,
        "raw_output_digest": response.raw_output_digest,
        "response_diagnostics": response.response_diagnostics,
    })
}

#[test]
fn http_judge_client_matches_python() {
    let golden: Value =
        serde_json::from_str(include_str!("fixtures/http-inference-golden.json")).unwrap();
    let answers: Shared<Vec<Value>> = Arc::default();
    let seen: Shared<Vec<Value>> = Arc::default();
    let base = stub(answers.clone(), seen.clone());
    // SAFETY: this test binary's only test sets these before any client reads them.
    unsafe {
        std::env::set_var("MONOPOLE_TEST_INFERENCE_BASE", format!("{base}/wandb/v1"));
        std::env::set_var("MONOPOLE_TEST_OPENAI_BASE", format!("{base}/openai/v1"));
        std::env::set_var("WANDB_API_KEY", "wandb-key");
        std::env::set_var("OPENAI_API_KEY", "openai-key");
    }
    let s = &golden["schema"];
    let schema = JsonSchemaSpec {
        name: s["name"].as_str().unwrap().into(),
        schema: s["schema"].clone(),
        examples: s["examples"].as_array().unwrap().clone(),
    };
    let seconds = Regex::new(r"\d+\.\ds\b").unwrap();
    for case in golden["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let sleeps: Shared<Vec<f64>> = Arc::default();
        let recorded = sleeps.clone();
        let client = HttpJudge::new(case["backend"].as_str().unwrap(), "team", "evals")
            .unwrap()
            .with_sleep(move |s| recorded.lock().unwrap().push(s));
        seen.lock().unwrap().clear();
        let events: Mutex<Vec<Value>> = Mutex::default();
        let activity = |mut event: Value| {
            let map = event.as_object_mut().unwrap();
            map.remove("elapsed_seconds");
            if let Some(Value::String(message)) = map.get("message") {
                let masked = seconds.replace_all(message, "<s>").into_owned();
                map.insert("message".into(), json!(masked));
            }
            events.lock().unwrap().push(event);
        };
        let mut results = Vec::new();
        for call in case["calls"].as_array().unwrap() {
            *answers.lock().unwrap() = call.as_array().unwrap().clone();
            let found = client.chat_json(
                case["model"].as_str().unwrap(),
                &[Message::new("user", "Return a verdict.")],
                0.2,
                100,
                case["schema"].as_bool().unwrap().then_some(&schema),
                case["reasoning"].as_str().unwrap(),
                &activity,
            );
            results.push(match found {
                Ok((parsed, response)) => {
                    json!({"ok": {"parsed": parsed, "response": dump(&response)}})
                }
                Err(error) => {
                    let mut found = json!({
                        "type": error.type_name(),
                        "transport_request_count": error.transport_request_count,
                        "provider_error_code": error.provider_error_code,
                        "provider_error_message": error.provider_error_message,
                    });
                    if let monopole_eval::judges::http::ErrorKind::Status(status) = error.kind {
                        found["status"] = json!(status);
                    }
                    if let Some(response) = &error.response {
                        found["response"] = dump(response);
                    }
                    json!({"error": found})
                }
            });
        }
        assert_eq!(Value::Array(results), case["results"], "{name}: results");
        assert_eq!(
            Value::Array(seen.lock().unwrap().clone()),
            case["requests"],
            "{name}: requests"
        );
        assert_eq!(
            json!(*sleeps.lock().unwrap()),
            case["sleeps"],
            "{name}: sleeps"
        );
        assert_eq!(
            Value::Array(events.into_inner().unwrap()),
            case["events"],
            "{name}: events"
        );
    }
}
