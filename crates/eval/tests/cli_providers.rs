//! The Python-generated record (scripts/golden_cli_providers.py) of what the claude, codex, and
//! devin CLIs receive from the confined CLI judge, and what it makes of their answers: the Rust
//! judge must give the same stand-in CLI (fixtures/fake-judge-cli) the same argv, environment,
//! working folder, stdin, prompt/schema/config files, and HOME, from a parent environment holding
//! secrets and proxies, and leave the same files behind. Devin's prompts since gained a no-tools
//! first line (`DEVIN_NO_TOOLS`), and Devin's calls a workspace folder of their own
//! (`workspace/call-X`), both edited into the record by hand.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use monopole_eval::judges::cli::{CliError, CliJudge, Paths, Provider};
use monopole_eval::judges::inference::{JsonSchemaSpec, Message};
use regex::Regex;
use serde_json::{Value, json};

const FAKE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fake-judge-cli");

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/cli-providers-golden.json")).unwrap()
}

fn source_env(tmp: &str, home: &str, bin: &str) -> BTreeMap<String, String> {
    [
        ("PATH", format!("{bin}:/usr/bin:/bin")),
        ("HOME", home.into()),
        ("USER", "judge".into()),
        ("LANG", "en_US.UTF-8".into()),
        ("TMPDIR", tmp.into()),
        ("SHELL", "/bin/zsh".into()),
        ("LC_ALL", String::new()),
        ("OPENAI_API_KEY", "sk-secret".into()),
        ("ANTHROPIC_API_KEY", "secret".into()),
        ("WANDB_API_KEY", "wandb-secret".into()),
        ("HTTPS_PROXY", "http://proxy:8080".into()),
        ("CLAUDE_CONFIG_DIR", format!("{home}/claude-config")),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

fn setup(tmp: &Path, answers: &[Value]) {
    let (home, bin) = (tmp.join("home"), tmp.join("bin"));
    std::fs::create_dir_all(home.join(".codex")).unwrap();
    std::fs::write(home.join(".codex/auth.json"), r#"{"token": "codex"}"#).unwrap();
    std::fs::create_dir_all(home.join(".local/share/devin")).unwrap();
    std::fs::write(
        home.join(".local/share/devin/credentials.toml"),
        "token = 'devin'\n",
    )
    .unwrap();
    std::fs::create_dir_all(bin.join("answers")).unwrap();
    for name in ["claude", "codex", "devin"] {
        std::fs::copy(FAKE, bin.join(name)).unwrap();
    }
    for (index, found) in answers.iter().enumerate() {
        let k = index + 1;
        std::fs::write(
            bin.join(format!("answers/{k}.out")),
            found["out"].as_str().unwrap(),
        )
        .unwrap();
        std::fs::write(
            bin.join(format!("answers/{k}.err")),
            found["err"].as_str().unwrap(),
        )
        .unwrap();
        std::fs::write(
            bin.join(format!("answers/{k}.code")),
            found["code"].to_string(),
        )
        .unwrap();
    }
}

fn mask(text: &str, tmp: &Path) -> String {
    let resolved = tmp.canonicalize().unwrap().display().to_string();
    let plain = tmp.display().to_string();
    let mut roots = vec![resolved, plain];
    roots.sort_by_key(|r| std::cmp::Reverse(r.len()));
    let mut text = text.to_string();
    for root in roots {
        text = text.replace(&root, "<TMP>");
    }
    let text = Regex::new(r"prompt-[A-Za-z0-9_]+\.")
        .unwrap()
        .replace_all(&text, "prompt-X.");
    let text = Regex::new(r"/call-[A-Za-z0-9_]+")
        .unwrap()
        .replace_all(&text, "/call-X");
    Regex::new(r"\.judge-output-schema-[A-Za-z0-9_]+")
        .unwrap()
        .replace_all(&text, ".judge-output-schema-X")
        .into_owned()
}

fn dumps(bin: &Path, tmp: &Path) -> Vec<Value> {
    let root = bin.join("dump");
    let mut numbers: Vec<u32> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().parse().unwrap())
        .collect();
    numbers.sort();
    numbers
        .into_iter()
        .map(|n| {
            let folder = root.join(n.to_string());
            let mut call = serde_json::Map::new();
            for part in [
                "name", "argv", "env", "cwd", "stdin", "prompt", "schema", "config", "home",
            ] {
                if let Ok(text) = std::fs::read_to_string(folder.join(part)) {
                    call.insert(part.into(), json!(mask(&text, tmp)));
                }
            }
            let argv: Vec<String> = call["argv"]
                .as_str()
                .unwrap()
                .split('\0')
                .map(str::to_string)
                .collect();
            call.insert("argv".into(), json!(argv[..argv.len() - 1]));
            let env: Vec<&str> = call["env"]
                .as_str()
                .unwrap()
                .lines()
                .filter(|l| {
                    !["_=", "SHLVL=", "PWD=", "OLDPWD="]
                        .iter()
                        .any(|p| l.starts_with(p))
                })
                .collect();
            call.insert("env".into(), json!(env));
            let links = std::fs::read_to_string(folder.join("links")).unwrap();
            call.insert("links".into(), json!(mask(&links, tmp)));
            Value::Object(call)
        })
        .collect()
}

fn left(tmp: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let mut stack = vec![tmp.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let relative = path.strip_prefix(tmp).unwrap();
            if relative
                .components()
                .any(|c| matches!(c.as_os_str().to_str(), Some("dump" | "answers")))
            {
                continue;
            }
            found.push(mask(&relative.display().to_string(), tmp));
            if path.is_dir() && !path.is_symlink() {
                stack.push(path);
            }
        }
    }
    found.sort();
    found
}

#[test]
fn every_provider_gets_what_python_gives_it() {
    let golden = golden();
    let spec = JsonSchemaSpec {
        name: "judge".into(),
        schema: golden["schema"].clone(),
        examples: golden["examples"].as_array().unwrap().clone(),
    };
    let elapsed = Regex::new(r"after \d+\.\ds").unwrap();
    for scenario in golden["scenarios"].as_array().unwrap() {
        let name = scenario["name"].as_str().unwrap();
        let folder = tempfile::tempdir().unwrap();
        let tmp = folder.path();
        setup(tmp, scenario["answers"].as_array().unwrap());
        let (home, bin) = (tmp.join("home"), tmp.join("bin"));
        let mut judge =
            CliJudge::new(Provider::parse(scenario["provider"].as_str().unwrap()).unwrap());
        judge.paths = Paths::under(&home);
        judge.timeout = 30.0;
        judge.retry_base_delay = Duration::ZERO;
        judge.source_env = source_env(
            &tmp.display().to_string(),
            &home.display().to_string(),
            &bin.display().to_string(),
        );
        let messages: Vec<Message> = scenario["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| Message::new(m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
            .collect();
        let schema = scenario["schema"].as_bool().unwrap().then_some(&spec);
        let events = std::sync::Mutex::new(Vec::new());
        let record = |event: Value| events.lock().unwrap().push(event);
        let found = judge.chat_json(
            scenario["model"].as_str().unwrap(),
            &messages,
            schema,
            &record,
        );
        let result = match found {
            Ok((parsed, response)) => json!({
                "parsed": parsed,
                "content": response.content,
                "output_mode": response.output_mode,
                "schema_name": response.schema_name,
                "schema_fallback_reason": response.schema_fallback_reason,
                "transport_request_count": response.transport_request_count,
                "raw_output_digest": response.raw_output_digest,
            }),
            Err(CliError::Process {
                message,
                provider_issue,
                request_count,
            }) => json!({
                "error": message,
                "provider_issue": provider_issue,
                "transport_request_count": request_count,
            }),
            Err(other) => panic!("{name}: {other}"),
        };
        assert_eq!(result, scenario["result"], "{name}: result");
        let events: Vec<Value> = events
            .into_inner()
            .unwrap()
            .into_iter()
            .map(|mut event| {
                let event_map = event.as_object_mut().unwrap();
                assert!(event_map.remove("elapsed_seconds").unwrap().is_f64());
                let message = event_map["message"].as_str().unwrap();
                let message = elapsed.replace(message, "after Ns").into_owned();
                event_map.insert("message".into(), json!(message));
                event
            })
            .collect();
        assert_eq!(json!(events), scenario["events"], "{name}: events");
        let calls = dumps(&bin, tmp);
        let want = scenario["calls"].as_array().unwrap();
        assert_eq!(calls.len(), want.len(), "{name}: calls");
        for (index, (got, want)) in calls.iter().zip(want).enumerate() {
            for (key, value) in want.as_object().unwrap() {
                assert_eq!(&got[key], value, "{name}: call {index} {key}");
            }
            assert_eq!(
                got.as_object().unwrap().len(),
                want.as_object().unwrap().len()
            );
        }
        assert_eq!(json!(left(tmp)), scenario["left"], "{name}: files left");
    }
}

#[test]
fn cancelling_stops_the_cli_and_its_children_at_once() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::Ordering;

    let folder = tempfile::tempdir().unwrap();
    let (home, bin) = (folder.path().join("home"), folder.path().join("bin"));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&bin).unwrap();
    let script = bin.join("claude");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nsleep 30 &\necho $! > {}\nsleep 30\n",
            folder.path().join("child").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut judge = CliJudge::new(Provider::Claude);
    judge.paths = Paths::under(&home);
    judge.source_env = source_env(
        "/tmp",
        &home.display().to_string(),
        &bin.display().to_string(),
    );
    let judge = std::sync::Arc::new(judge);
    let cancelling = judge.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        cancelling.cancel.store(true, Ordering::SeqCst);
    });
    let started = std::time::Instant::now();

    let found = judge.chat_json(
        "claude-opus-5",
        &[Message::new("user", "hi")],
        None,
        &|_| {},
    );

    assert!(matches!(found, Err(CliError::Cancelled)), "{found:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    let child = std::fs::read_to_string(folder.path().join("child")).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let alive = std::process::Command::new("kill")
        .args(["-0", child.trim()])
        .status()
        .unwrap()
        .success();
    assert!(!alive, "the CLI's background child was stopped with it");
}

#[test]
fn a_devin_call_killed_before_its_export_still_deletes_its_session_and_workspace() {
    use std::os::unix::fs::PermissionsExt;

    let folder = tempfile::tempdir().unwrap();
    let tmp = folder.path();
    setup(tmp, &[]);
    let (home, bin) = (tmp.join("home"), tmp.join("bin"));
    // `devin -p` runs past the timeout and writes no export; `devin list` names this call's
    // session and one another call started in another folder; `devin rm` notes what it deletes.
    let script = bin.join("devin");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\ncase \"$1\" in\n  list) printf '[{{\"id\": \"mine\", \"working_directory\": \"%s\"}}, {{\"id\": \"other\", \"working_directory\": \"%s/workspace/call-other\"}}]' \"$(pwd -P)\" \"$HOME/..\" ;;\n  rm) echo \"$2\" >> {rm} ;;\n  *) exec sleep 30 ;;\nesac\n",
            rm = tmp.join("removed").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut judge = CliJudge::new(Provider::Devin);
    judge.paths = Paths::under(&home);
    judge.timeout = 0.5;
    judge.retry_base_delay = Duration::ZERO;
    judge.source_env = source_env(
        &tmp.display().to_string(),
        &home.display().to_string(),
        &bin.display().to_string(),
    );

    let found = judge.chat_json(
        "claude-opus-5",
        &[Message::new("user", "hi")],
        None,
        &|_| {},
    );

    assert!(found.is_err(), "{found:?}");
    // One session for each attempt: the first and its retries.
    let removed = std::fs::read_to_string(tmp.join("removed")).unwrap();
    assert!(
        !removed.is_empty() && removed.lines().all(|l| l == "mine"),
        "{removed}"
    );
    let devin_root = home.join(".devin-judge");
    assert_eq!(
        std::fs::read_dir(devin_root.join("workspace"))
            .unwrap()
            .count(),
        0
    );
    assert_eq!(
        std::fs::read_dir(devin_root.join("prompts"))
            .unwrap()
            .count(),
        0
    );
}
