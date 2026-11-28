//! A chat-completions stand-in that answers every sliding-judging request validly from its
//! prompt; a window request whose prompt holds `fail_text` gets an HTTP 400.
#![allow(dead_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

fn allowed(text: &str, name: &str) -> Vec<Value> {
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name}: ")))
        .map(|list| serde_json::from_str(list).unwrap())
        .unwrap_or_default()
}

fn answer(phase: &str, user: &str) -> Value {
    match phase {
        // Reflection: one proposal for CLAUDE.md, scored no better than the baseline.
        "reflection_proposal" => json!({"schema_version": 3, "changes": [
            {"action": "update", "locator": "file:claude", "content": "Run the tests first.\n"}]}),
        "reflection_bundle_evaluation" => json!({"score": 0.4, "rationale": "No measurable gain."}),
        "chunk_digest" => {
            json!({"text": format!("The agent worked on {} characters.", user.len())})
        }
        "window_findings" => {
            let labels = allowed(user, "ALLOWED_FINDING_EVIDENCE_IDS");
            let findings: Vec<Value> = labels
                .first()
                .map(|_| {
                    json!({"finding_id": "a", "polarity": "negative",
                           "observation": "Skipped the check.",
                           "evidence_ids": labels.iter().take(2).collect::<Vec<_>>(),
                           "quote": null})
                })
                .into_iter()
                .collect();
            json!({ "findings": findings })
        }
        _ => {
            let ids = allowed(user, "ALLOWED_FINDING_IDS");
            if ids.is_empty() {
                return json!({"status": "insufficient_evidence", "score": null,
                              "rationale": "Nothing to go on.", "finding_ids": [],
                              "feedback": null});
            }
            json!({"status": "scored", "score": 0.75, "rationale": "Reviewed.",
                   "finding_ids": [ids[0]],
                   "feedback": {"success": "Ran the tests.", "problem": "Skipped a check.",
                                "desired_behavior": "Rerun the suite."}})
        }
    }
}

/// A chat-completions stand-in; a window request whose prompt holds `fail_text` gets a 400.
pub struct Inference {
    pub url: String,
    pub seen: Arc<Mutex<Vec<Value>>>,
}

impl Inference {
    pub fn start(fail_text: Option<&'static str>) -> Inference {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let kept = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let seen = kept.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut length = 0;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            return;
                        }
                        if line == "\r\n" {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':')
                            && name.eq_ignore_ascii_case("content-length")
                        {
                            length = value.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0; length];
                    if reader.read_exact(&mut body).is_err() {
                        return; // an aborted request
                    }
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    seen.lock().unwrap().push(body.clone());
                    let phase = body["response_format"]["json_schema"]["name"]
                        .as_str()
                        .unwrap_or_default();
                    let user: Vec<&str> = body["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|m| m["role"] == "user")
                        .filter_map(|m| m["content"].as_str())
                        .collect();
                    let user = user.join("\n");
                    let (status, reply) = match fail_text {
                        Some(text) if phase == "window_findings" && user.contains(text) => (
                            "400 Bad Request",
                            json!({"error": {"message": "bad request", "code": "invalid_request"}}),
                        ),
                        _ => (
                            "200 OK",
                            json!({"id": "chat-1", "model": body["model"],
                                   "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant",
                                                            "content": answer(phase, &user).to_string()}}],
                                   "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                             "total_tokens": 120}}),
                        ),
                    };
                    let data = reply.to_string();
                    let mut stream = stream;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
                        data.len()
                    );
                });
            }
        });
        Inference { url, seen }
    }
}
