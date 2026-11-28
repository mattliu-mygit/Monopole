//! The client against a local stand-in for CES that replays recorded exchanges in order and
//! fails on any request that differs from the recording: method, path, Idempotency-Key, body.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use monopole_ces::client::{CesClient, CesError};
use serde_json::{Value, json};

struct Exchange {
    method: &'static str,
    path: String,
    key: Option<String>,
    body: Option<Value>,
    status: u16,
    headers: Vec<(&'static str, &'static str)>,
    response: Value,
}

/// Serves `exchanges` in order on 127.0.0.1 and returns the base URL and what it saw.
fn serve(exchanges: Vec<Exchange>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let mismatches = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&mismatches);
    thread::spawn(move || {
        for expected in exchanges {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let mut parts = line.split_whitespace();
            let (method, path) = (
                parts.next().unwrap().to_string(),
                parts.next().unwrap().to_string(),
            );
            let (mut length, mut key) = (0usize, None);
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header.trim().is_empty() {
                    break;
                }
                let (name, value) = header.split_once(':').unwrap();
                match name.to_ascii_lowercase().as_str() {
                    "content-length" => length = value.trim().parse().unwrap(),
                    "idempotency-key" => key = Some(value.trim().to_string()),
                    _ => {}
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let body: Option<Value> = (length > 0).then(|| serde_json::from_slice(&body).unwrap());
            if method != expected.method
                || path != expected.path
                || key != expected.key
                || body != expected.body
            {
                seen.lock()
                    .unwrap()
                    .push(format!("{method} {path} key={key:?} body={body:?}"));
            }
            let text = expected.response.to_string();
            let extra: String = expected
                .headers
                .iter()
                .map(|(n, v)| format!("{n}: {v}\r\n"))
                .collect();
            write!(
                stream,
                "HTTP/1.1 {} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n{text}",
                expected.status,
                text.len()
            )
            .unwrap();
        }
    });
    (base, mismatches)
}

const BASE: &str = "/v1/namespaces/wandb/scopes/team%2Fproject";

#[test]
fn a_create_retries_a_503_with_its_key_and_honors_retry_after() {
    let scores = json!([{"scorer_id": "s-1", "value": 0.5}]);
    let key = monopole_ces::keys::score_key("pass-1", "case", "c-1", &scores);
    let body = json!({"scores": scores});
    let exchange = |status, response| Exchange {
        method: "POST",
        path: format!("{BASE}/scores"),
        key: Some(key.clone()),
        body: Some(body.clone()),
        status,
        headers: if status == 503 {
            vec![("Retry-After", "3")]
        } else {
            vec![]
        },
        response,
    };
    let (url, mismatches) = serve(vec![
        exchange(503, json!({"error": {"code": "storage_capacity_exceeded"}})),
        exchange(200, json!({"score_ids": ["sc-1"]})),
    ]);
    let waits = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&waits);
    let client = CesClient::new(&url, "team/project", "key")
        .with_sleep(move |wait| recorded.lock().unwrap().push(wait));

    let answer = client.post("/scores", &body, Some(&key)).unwrap();

    assert_eq!(answer, json!({"score_ids": ["sc-1"]}));
    assert_eq!(*waits.lock().unwrap(), vec![Duration::from_secs(3)]);
    assert!(
        mismatches.lock().unwrap().is_empty(),
        "{:?}",
        mismatches.lock().unwrap()
    );
}

#[test]
fn a_4xx_is_returned_at_once_without_retrying() {
    let (url, mismatches) = serve(vec![Exchange {
        method: "GET",
        path: format!("{BASE}/cases/missing"),
        key: None,
        body: None,
        status: 404,
        headers: vec![],
        response: json!({"error": {"code": "not_found"}}),
    }]);
    let client = CesClient::new(&url, "team/project", "key").with_sleep(|_| panic!("no retry"));

    match client.get("/cases/missing") {
        Err(CesError::Status { status: 404, .. }) => {}
        other => panic!("expected a 404, got {other:?}"),
    }
    assert!(mismatches.lock().unwrap().is_empty());
}

/// Live CES GETs recorded read-only (never writes) into a private file outside the repository,
/// since they hold real sessions: `MONOPOLE_CES_RECORDED=<file> cargo test -- --ignored`.
/// Each recorded GET must be requested exactly as recorded and decode to the recorded JSON.
#[test]
#[ignore = "needs MONOPOLE_CES_RECORDED, a private recording"]
fn recorded_live_gets_replay_with_no_request_mismatch() {
    let path =
        std::env::var("MONOPOLE_CES_RECORDED").expect("MONOPOLE_CES_RECORDED names a recording");
    let recording: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let scope = recording["scope"].as_str().unwrap().to_string();
    let base = format!(
        "/v1/namespaces/wandb/scopes/{}",
        monopole_ces::client::quote(&scope)
    );
    let recorded: Vec<Value> = recording["exchanges"].as_array().unwrap().clone();
    let exchanges = recorded
        .iter()
        .map(|exchange| Exchange {
            method: "GET",
            path: exchange["path"].as_str().unwrap().to_string(),
            key: None,
            body: None,
            status: exchange["status"].as_u64().unwrap() as u16,
            headers: vec![],
            response: exchange["response"].clone(),
        })
        .collect();
    let (url, mismatches) = serve(exchanges);
    let client = CesClient::new(&url, &scope, "key").with_sleep(|_| panic!("no retry"));
    for exchange in &recorded {
        let path = exchange["path"]
            .as_str()
            .unwrap()
            .strip_prefix(&base)
            .unwrap();
        assert_eq!(client.get(path).unwrap(), exchange["response"]);
    }
    assert!(
        mismatches.lock().unwrap().is_empty(),
        "{:?}",
        mismatches.lock().unwrap()
    );
}
