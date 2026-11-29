//! W&B and OpenAI strict JSON schemas reject `uniqueItems`, so the HTTP judge client strips it
//! from the schema it sends; callers enforce uniqueness on the parsed answer. A rejected schema
//! would push the call into unconstrained JSON mode, where small models drop required fields.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use monopole_eval::judges::http::HttpJudge;
use monopole_eval::judges::inference::{JsonSchemaSpec, Message};
use serde_json::{Value, json};

/// A provider stand-in that records each request body and answers one completion.
fn stub(seen: Arc<Mutex<Vec<Value>>>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let mut length = 0;
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.trim_end().split_once(": ")
                    && name.eq_ignore_ascii_case("content-length")
                {
                    length = value.parse().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            seen.lock()
                .unwrap()
                .push(serde_json::from_slice(&body).unwrap());
            let data = json!({
                "model": "m",
                "choices": [{"message": {"content": "{\"tags\": [\"a\"]}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
            .to_string();
            let mut stream = stream;
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{data}",
                    data.len()
                )
                .as_bytes(),
            );
        }
    });
    base
}

#[test]
fn strict_schema_requests_omit_unique_items() {
    let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
    let base = stub(seen.clone());
    // SAFETY: this test binary's only test sets these before any client reads them.
    unsafe {
        std::env::set_var("MONOPOLE_TEST_INFERENCE_BASE", format!("{base}/wandb/v1"));
        std::env::set_var("MONOPOLE_TEST_OPENAI_BASE", format!("{base}/openai/v1"));
        std::env::set_var("WANDB_API_KEY", "wandb-key");
        std::env::set_var("OPENAI_API_KEY", "openai-key");
    }
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "tags": {
                "type": "array", "maxItems": 4, "uniqueItems": true,
                "items": {"type": "string", "minLength": 1},
            },
            // A property that happens to be named after the keyword is still a property.
            "uniqueItems": {"type": "boolean"},
        },
        "required": ["tags", "uniqueItems"],
    });
    let spec = JsonSchemaSpec {
        name: "tagged".into(),
        schema: schema.clone(),
        examples: vec![],
    };
    let mut expected = schema;
    expected["properties"]["tags"]
        .as_object_mut()
        .unwrap()
        .remove("uniqueItems");
    for backend in ["wandb", "openai"] {
        seen.lock().unwrap().clear();
        let client = HttpJudge::new(backend, "team", "evals").unwrap();
        client
            .chat_json(
                "openai/gpt-oss-20b",
                &[Message::new("user", "Tag it.")],
                0.0,
                100,
                Some(&spec),
                "default",
                &|_| {},
            )
            .unwrap();
        let bodies = seen.lock().unwrap();
        assert_eq!(bodies.len(), 1, "{backend}");
        assert_eq!(
            bodies[0]["response_format"]["json_schema"]["schema"], expected,
            "{backend}"
        );
    }
}
