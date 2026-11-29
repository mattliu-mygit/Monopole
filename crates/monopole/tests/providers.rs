//! `check-providers`, `set-key`, `sign-in`, `sign-in-code`, and `sign-in-cancel` (ported from
//! `tests/plugin/test_providers.py`, `test_keys.py`, `test_signin.py`, and the key-restart cases
//! of `test_restart.py`). Fake `claude`, `codex`, and `devin` scripts stand in for the CLIs and a
//! local HTTP stand-in for W&B Inference and OpenAI; no real login or provider call runs.

mod common;

use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};

const CLAUDE_IN: &str =
    "#!/bin/sh\necho '{\"loggedIn\": true, \"authMethod\": \"claude.ai\"}'\nexit 1\n";
const CODEX_IN: &str = "#!/bin/sh\necho 'Logged in using ChatGPT'\n";
const DEVIN_OUT: &str =
    "#!/bin/sh\necho 'Error: Not logged in. Run devin auth login' >&2\nexit 1\n";

fn by_id(result: &Value) -> serde_json::Map<String, Value> {
    result["providers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p["id"].as_str().unwrap().to_string(), p.clone()))
        .collect()
}

fn states(result: &Value) -> Value {
    Value::Object(
        by_id(result)
            .into_iter()
            .map(|(id, p)| (id, p["state"].clone()))
            .collect(),
    )
}

fn env_refs<'a>(pairs: &'a [(&'static str, String)]) -> Vec<(&'static str, &'a str)> {
    pairs.iter().map(|(k, v)| (*k, v.as_str())).collect()
}

#[test]
fn each_provider_is_checked_the_way_its_research_found_reliable() {
    let plugin = Plugin::new();
    let path = fake_bin(
        plugin.folder.path(),
        &[
            ("claude", CLAUDE_IN),
            ("codex", CODEX_IN),
            ("devin", DEVIN_OUT),
        ],
    );
    let stub = HttpStub::start(&[("/wandb", 200), ("/openai", 401)]);
    let mut env = stub.env();
    env.extend([
        ("PATH", path),
        ("WANDB_API_KEY", "wandb-key".into()),
        ("WANDB_ENTITY", "team".into()),
        ("WANDB_PROJECT", "evals".into()),
        ("OPENAI_API_KEY", "openai-key".into()),
    ]);
    let result = plugin
        .run_with(&["check-providers"], &env_refs(&env))
        .json();
    assert_eq!(
        states(&result),
        json!({"claude": "signed_in", "codex": "signed_in", "devin": "signed_out", "wandb": "signed_in", "openai": "signed_out"})
    );
    let found = by_id(&result);
    assert_eq!(
        found["codex"]["detail"],
        "Codex checks only its saved login file, so an expired login still reads as signed in."
    );
    assert_eq!(
        found["devin"]["detail"],
        "Error: Not logged in. Run devin auth login"
    );
    assert_eq!(found["openai"]["detail"], "The key was refused (HTTP 401)");
    assert_eq!(found["wandb"]["title"], "W&B Inference");
    let requests = stub.requests();
    let wandb = requests
        .iter()
        .find(|r| r.starts_with("GET /wandb/v1/models "))
        .unwrap()
        .to_lowercase();
    assert!(wandb.contains("authorization: bearer wandb-key"), "{wandb}");
    assert!(wandb.contains("openai-project: team/evals"), "{wandb}");
    let saved: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("providers.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(saved, result);
    let mut shown = plugin.run(&["providers"]).json();
    shown.as_object_mut().unwrap().remove("sign_in");
    assert_eq!(shown, result);
    // Each CLI ran in judging's isolated environment: Codex and Devin got their judge homes.
    assert!(
        plugin
            .folder
            .path()
            .join("home/.codex-judge/sandbox/home")
            .is_dir()
    );
    assert!(
        plugin
            .folder
            .path()
            .join("home/.devin-judge/home/.config/devin/config.json")
            .is_file()
    );
}

#[test]
fn missing_programs_keys_and_unexpected_answers() {
    let plugin = Plugin::new();
    let path = fake_bin(
        plugin.folder.path(),
        &[
            ("claude", "#!/bin/sh\necho '{}'\n"),
            ("codex", "#!/bin/sh\necho 'Not logged in'\nexit 1\n"),
        ],
    );
    // No devin anywhere on this PATH, and no W&B or OpenAI key.
    let path = path.replace(":/usr/bin:/bin", ":/bin");
    let stub = HttpStub::start(&[]);
    let mut env = stub.env();
    env.push(("PATH", path));
    let result = plugin
        .run_with(&["check-providers"], &env_refs(&env))
        .json();
    assert_eq!(
        states(&result),
        json!({"claude": "signed_in", "codex": "signed_out", "devin": "not_installed", "wandb": "no_key", "openai": "no_key"})
    );
    let found = by_id(&result);
    assert_eq!(found["codex"]["detail"], "Not logged in");
    assert_eq!(found["devin"]["detail"], "devin is not on PATH");
    assert_eq!(found["openai"]["detail"], "OPENAI_API_KEY is not set");
    assert!(stub.requests().is_empty());

    // A key the service answers 500 for is unknown, not signed out.
    stub.set("/wandb", 500);
    env.push(("WANDB_API_KEY", "k".into()));
    let result = plugin
        .run_with(&["check-providers"], &env_refs(&env))
        .json();
    let wandb = &by_id(&result)["wandb"];
    assert_eq!(wandb["state"], "unknown");
    assert!(
        wandb["detail"]
            .as_str()
            .unwrap()
            .ends_with("answered HTTP 500")
    );
}

/// `claude auth status` signed out (Claude Code 2.x): pretty-printed JSON on stdout, exit 1.
const CLAUDE_OUT: &str = "#!/bin/sh\ncat <<'EOF'\n{\n  \"loggedIn\": false,\n  \"authMethod\": \"none\",\n  \"apiProvider\": \"firstParty\"\n}\nEOF\nexit 1\n";

#[test]
fn signed_out_claude_reads_its_json_instead_of_showing_a_brace() {
    let plugin = Plugin::new();
    let path = fake_bin(plugin.folder.path(), &[("claude", CLAUDE_OUT)]);
    let stub = HttpStub::start(&[]);
    let mut env = stub.env();
    env.push(("PATH", path));
    let result = plugin
        .run_with(&["check-providers"], &env_refs(&env))
        .json();
    let claude = &by_id(&result)["claude"];
    assert_eq!(claude["state"], "signed_out");
    assert_eq!(
        claude["detail"],
        "Not logged in. Run claude auth login to authenticate."
    );
}

#[test]
fn a_cli_that_does_not_answer_is_unknown_after_the_timeout() {
    let plugin = Plugin::new();
    let path = fake_bin(
        plugin.folder.path(),
        &[("claude", "#!/bin/sh\nexec sleep 30\n")],
    );
    let stub = HttpStub::start(&[]);
    let mut env = stub.env();
    env.push(("PATH", path));
    let started = Instant::now();
    let result = plugin
        .run_with(&["check-providers"], &env_refs(&env))
        .json();
    assert!(started.elapsed() < Duration::from_secs(20));
    let claude = &by_id(&result)["claude"];
    assert_eq!(claude["state"], "unknown");
    assert_eq!(
        claude["detail"],
        "claude auth status did not answer in 10 s"
    );
}

const NETRC: &str = "machine github.com\n  login octocat\n  password gh-token\n\nmachine api.wandb.ai login matt password old-key\n\nmacdef init\nmachine api.wandb.ai inside a macro stays\n\ndefault login anonymous password guest\n";

/// A plugin whose provider checks find nothing installed and hit only the stand-in.
fn key_plugin(statuses: &[(&str, u16)]) -> (Plugin, HttpStub, Vec<(&'static str, String)>) {
    let plugin = Plugin::new();
    let stub = HttpStub::start(statuses);
    let mut env = stub.env();
    env.extend([
        ("PATH", "/nonexistent".to_string()),
        ("WANDB_ENTITY", "team".into()),
        ("WANDB_PROJECT", "evals".into()),
    ]);
    (plugin, stub, env)
}

fn netrc(plugin: &Plugin) -> std::path::PathBuf {
    plugin.folder.path().join("home/.netrc")
}

fn mode(path: &std::path::Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn a_wandb_key_that_works_replaces_only_the_api_wandb_ai_entry() {
    let (plugin, stub, env) = key_plugin(&[("/wandb", 200)]);
    let env = env_refs(&env);
    std::fs::write(netrc(&plugin), NETRC).unwrap();
    std::fs::set_permissions(netrc(&plugin), std::fs::Permissions::from_mode(0o644)).unwrap();
    let staged = plugin.run_with(
        &["stage-key", "--item", "wandb", "--key", "new-key-123"],
        &env,
    );
    assert_eq!(staged.json(), json!({"format": 1, "staged": "wandb"}));
    assert!(stub.requests().is_empty());

    let saved = plugin.run_with(&["set-key", "--item", "wandb"], &env);
    assert!(!saved.out.contains("new-key-123"));
    let saved = saved.json();
    assert_eq!(
        saved["saved"],
        "Saved in the api.wandb.ai entry of ~/.netrc."
    );
    assert_eq!(saved["providers"]["providers"].as_array().unwrap().len(), 5);
    assert!(!plugin.state().join("staged-wandb-key").exists());
    assert_eq!(
        std::fs::read_to_string(netrc(&plugin)).unwrap(),
        NETRC.replace("password old-key", "password new-key-123")
    );
    assert_eq!(mode(&netrc(&plugin)), 0o600);
    let request = stub.requests()[0].to_lowercase();
    assert!(request.starts_with("get /wandb/v1/models "));
    assert!(request.contains("authorization: bearer new-key-123"));
    assert!(request.contains("openai-project: team/evals"));
    // The provider check after saving reads the new key from ~/.netrc.
    assert_eq!(stub.requests().len(), 2);
    assert!(stub.requests()[1].contains("Bearer new-key-123"));
}

#[test]
fn a_wandb_key_is_appended_when_netrc_has_no_entry_or_no_file() {
    let (plugin, _stub, env) = key_plugin(&[("/wandb", 200)]);
    let env = env_refs(&env);
    assert_eq!(
        plugin
            .run_input(&["set-key", "--item", "wandb"], &env, "first-key\n")
            .code,
        0
    );
    assert_eq!(
        std::fs::read_to_string(netrc(&plugin)).unwrap(),
        "machine api.wandb.ai\n  login user\n  password first-key\n"
    );
    std::fs::write(netrc(&plugin), "machine github.com login a password b").unwrap();
    assert_eq!(
        plugin
            .run_input(&["set-key", "--item", "wandb"], &env, "second-key")
            .code,
        0
    );
    assert_eq!(
        std::fs::read_to_string(netrc(&plugin)).unwrap(),
        "machine github.com login a password b\nmachine api.wandb.ai\n  login user\n  password second-key\n"
    );
}

#[test]
fn a_wandb_key_goes_in_the_last_of_several_entries_and_wandb_api_key_still_wins() {
    let (plugin, _stub, env) = key_plugin(&[("/wandb", 200)]);
    let text = "machine api.wandb.ai login first password one\nmachine github.com login a password \"quoted gh token\"\nmachine api.wandb.ai login last password two\n";
    std::fs::write(netrc(&plugin), text).unwrap();
    let mut env = env;
    env.push(("WANDB_API_KEY", "from-env".into()));
    let saved = plugin.run_input(&["set-key", "--item", "wandb"], &env_refs(&env), "new-key");
    assert_eq!(
        saved.json()["saved"],
        "Saved in the api.wandb.ai entry of ~/.netrc. WANDB_API_KEY is set in Monopole's environment and still wins over ~/.netrc."
    );
    assert_eq!(
        std::fs::read_to_string(netrc(&plugin)).unwrap(),
        text.replace("password two", "password new-key")
    );
}

#[test]
fn a_refused_key_saves_nothing_and_the_held_copy_is_gone() {
    let (plugin, _stub, env) = key_plugin(&[("/wandb", 401)]);
    let env = env_refs(&env);
    std::fs::write(netrc(&plugin), NETRC).unwrap();
    assert_eq!(
        plugin
            .run_with(&["stage-key", "--item", "wandb", "--key", "bad-key"], &env)
            .code,
        0
    );
    let refused = plugin.run_with(&["set-key", "--item", "wandb"], &env);
    assert_eq!(refused.code, 1);
    assert!(
        refused
            .err
            .contains("refused the key (HTTP 401); nothing saved"),
        "{}",
        refused.err
    );
    assert!(!refused.err.contains("bad-key"));
    assert_eq!(std::fs::read_to_string(netrc(&plugin)).unwrap(), NETRC);
    assert!(!plugin.state().join("staged-wandb-key").exists());
}

#[test]
fn a_wandb_key_is_refused_when_the_edit_would_change_more_than_the_password() {
    let (plugin, _stub, env) = key_plugin(&[("/wandb", 200)]);
    let env = env_refs(&env);
    for text in [
        "machine api.wandb.ai login u password \"old key\"\n",
        "machine api.wandb.ai login u password ol\\ d\n",
        "machine api.wandb.ai login u password old\nmachine other login a password \"x machine api.wandb.ai password y\"\n",
        "#foo machine api.wandb.ai login a password old\n",
        "machine api.wandb.ai login u bogus x\n",
    ] {
        std::fs::write(netrc(&plugin), text).unwrap();
        assert_eq!(
            plugin
                .run_with(&["stage-key", "--item", "wandb", "--key", "new-key"], &env)
                .code,
            0
        );
        let refused = plugin.run_with(&["set-key", "--item", "wandb"], &env);
        assert_eq!(refused.code, 1, "{text}");
        assert!(
            refused
                .err
                .contains("Edit ~/.netrc by hand; nothing saved."),
            "{}",
            refused.err
        );
        assert!(!refused.err.contains("new-key"));
        assert_eq!(std::fs::read_to_string(netrc(&plugin)).unwrap(), text);
    }
}

#[test]
fn an_openai_key_goes_to_a_600_file_that_every_action_exports() {
    let (plugin, stub, env) = key_plugin(&[("/openai", 200)]);
    let env = env_refs(&env);
    let saved = plugin.run_input(&["set-key", "--item", "openai"], &env, "sk-test-key\n");
    let saved = saved.json();
    assert_eq!(
        saved["saved"],
        "Saved in Monopole's state folder. Monopole isn't running; it uses the key when it starts."
    );
    let file = plugin.state().join("openai-key");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "sk-test-key\n");
    assert_eq!(mode(&file), 0o600);
    assert!(stub.requests()[0].starts_with("GET /openai/v1/models "));
    // The check after saving, and every later action, reads the saved key.
    assert_eq!(by_id(&saved["providers"])["openai"]["state"], "signed_in");
    let later = plugin.run_with(&["check-providers"], &env).json();
    assert_eq!(by_id(&later)["openai"]["state"], "signed_in");
    assert!(
        stub.requests()
            .last()
            .unwrap()
            .contains("Bearer sk-test-key")
    );
}

#[test]
fn an_empty_key_or_one_with_spaces_is_refused() {
    let (plugin, stub, env) = key_plugin(&[("/openai", 200)]);
    let env = env_refs(&env);
    assert_eq!(
        plugin
            .run_with(&["stage-key", "--item", "openai", "--key", "  "], &env)
            .code,
        1
    );
    assert_eq!(
        plugin
            .run_with(&["stage-key", "--item", "openai", "--key", "a b"], &env)
            .code,
        1
    );
    assert!(!plugin.state().join("staged-openai-key").exists());
    // Prompting Time gives set-key no stdin, so with nothing held it has no key.
    let refused = plugin.run_with(&["set-key", "--item", "openai"], &env);
    assert_eq!(refused.code, 1);
    assert!(refused.err.contains("No key given"));
    assert!(stub.requests().is_empty());
}

#[test]
fn set_key_ignores_a_held_key_the_page_abandoned() {
    let (plugin, stub, env) = key_plugin(&[("/openai", 200)]);
    let env = env_refs(&env);
    assert_eq!(
        plugin
            .run_with(&["stage-key", "--item", "openai", "--key", "sk-old"], &env)
            .code,
        0
    );
    let held = plugin.state().join("staged-openai-key");
    let old = std::time::SystemTime::now() - Duration::from_secs(301);
    std::fs::File::options()
        .write(true)
        .open(&held)
        .unwrap()
        .set_modified(old)
        .unwrap();
    let refused = plugin.run_with(&["set-key", "--item", "openai"], &env);
    assert_eq!(refused.code, 1);
    assert!(refused.err.contains("No key given"));
    assert!(!held.exists());
    assert!(stub.requests().is_empty());
}

/// A stand-in monopole-run: its command line names monopole-run, and SIGUSR1 writes `got`.
fn lock_holder(plugin: &Plugin) -> std::process::Child {
    let script = plugin.folder.path().join("monopole-run");
    let got = plugin.folder.path().join("got");
    std::fs::write(
        &script,
        "#!/bin/bash\ntrap 'echo usr1 > \"$1\"; exit 0' USR1\nwhile true; do sleep 0.05; done\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let child = std::process::Command::new(&script)
        .arg(&got)
        .spawn()
        .unwrap();
    let lock = plugin.state().join("run.lock");
    std::fs::create_dir_all(&lock).unwrap();
    std::fs::write(lock.join("pid"), format!("{}\n", child.id())).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    child
}

fn wait_for(condition: impl Fn() -> bool, seconds: u64) {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_new_openai_key_asks_the_lock_holder_to_restart() {
    let (plugin, _stub, env) = key_plugin(&[("/openai", 200)]);
    let env = env_refs(&env);
    let mut holder = lock_holder(&plugin);
    // The daemon defers the restart until no stage runs, so a running stage doesn't matter.
    plugin.add_run(
        "run-1",
        "judging",
        CREATED_AT,
        columns(&[started_default(), json!({"auto_run": 1})]),
    );
    let saved = plugin.run_input(&["set-key", "--item", "openai"], &env, "sk-2");
    assert_eq!(
        saved.json()["saved"],
        "Saved in Monopole's state folder. Monopole restarts to use the key once no run stage is running."
    );
    wait_for(|| plugin.folder.path().join("got").exists(), 5);
    let _ = holder.wait();
}

#[test]
fn a_pid_file_naming_another_program_holds_no_lock() {
    let (plugin, _stub, env) = key_plugin(&[("/openai", 200)]);
    let env = env_refs(&env);
    let mut other = std::process::Command::new("bash")
        .args(["-c", "sleep 30", "monopole-run-helper"])
        .spawn()
        .unwrap();
    let lock = plugin.state().join("run.lock");
    std::fs::create_dir_all(&lock).unwrap();
    std::fs::write(lock.join("pid"), format!("{}\n", other.id())).unwrap();
    let saved = plugin.run_input(&["set-key", "--item", "openai"], &env, "sk-1");
    other.kill().unwrap();
    let _ = other.wait();
    assert_eq!(
        saved.json()["saved"],
        "Saved in Monopole's state folder. Monopole isn't running; it uses the key when it starts."
    );
}

const FAKE_CLAUDE: &str = "#!/bin/sh\necho \"Opening browser to sign in...\"\necho \"If the browser didn't open, visit: https://claude.com/cai/oauth/authorize?code=true&state=abc\"\nprintf \"Paste code here if prompted > \"\nread code\necho \"$code\" > \"$FAKE_OUT\"\necho \"Login successful.\"\n";
const FAKE_CODEX_FAILS: &str = "#!/bin/sh\necho \"Starting local login server on http://localhost:1455\"\necho \"Error: login was not completed\" >&2\nexit 1\n";
const FAKE_CODEX_DEVICE: &str = "#!/bin/sh\n[ \"$*\" = \"login --device-auth\" ] || exit 2\necho \"Follow these steps to sign in with ChatGPT using device code authorization:\"\necho\necho \"1. Open this link in your browser and sign in to your account\"\nprintf \"   \\033[94mhttps://auth.openai.com/codex/device\\033[0m\\n\"\necho\necho \"2. Enter this one-time code \\033[90m(expires in 15 minutes)\\033[0m\"\nprintf \"   \\033[94mBUT6-0M8K4\\033[0m\\n\"\nwhile [ ! -e \"$FAKE_OUT\" ]; do sleep 0.02; done\necho \"Successfully logged in\"\n";
const FAKE_WAITS: &str =
    "#!/bin/sh\n[ \"$1\" = models ] && exit 0\necho \"Waiting for the browser...\"\nsleep 30\n";

/// A plugin whose claude, codex, and devin are the fake login scripts; their status commands
/// answer the provider check the same way, so it runs nothing real either.
fn clis(codex: &str) -> (Plugin, Vec<(&'static str, String)>) {
    let plugin = Plugin::new();
    let path = fake_bin(
        plugin.folder.path(),
        &[
            ("claude", FAKE_CLAUDE),
            ("codex", codex),
            ("devin", FAKE_WAITS),
        ],
    );
    let out = plugin
        .folder
        .path()
        .join("typed-code")
        .display()
        .to_string();
    let stub = HttpStub::start(&[]);
    let mut env = stub.env();
    std::mem::forget(stub);
    env.extend([("PATH", path), ("FAKE_OUT", out)]);
    (plugin, env)
}

fn sign_in_state(plugin: &Plugin) -> Value {
    std::fs::read_to_string(plugin.state().join("sign-in.json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or(Value::Null)
}

/// Starts a confirmed sign-in in the background and waits until it is waiting.
fn start_sign_in(plugin: &Plugin, env: &[(&str, &str)], args: &[&str]) -> std::process::Child {
    let mut print = vec!["sign-in"];
    print.extend(args);
    print.push("--print");
    let fingerprint = plugin.run_with(&print, env).fingerprint();
    let mut run = vec!["sign-in"];
    run.extend(args);
    run.extend(["--expect", fingerprint.as_str()]);
    let child = plugin
        .command(&run, env)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| sign_in_state(plugin)["state"] == "waiting", 5);
    child
}

fn finished(child: std::process::Child) -> Value {
    let done = ran(child.wait_with_output().unwrap());
    done.json()
}

#[test]
fn codex_sign_in_confirms_with_the_warning_and_print_runs_nothing() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let printed = plugin.run_with(&["sign-in", "--item", "codex", "--print"], &env);
    printed.fingerprint();
    let request: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("sign-in-request.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        request,
        json!({
            "action": "sign-in",
            "provider": "Codex",
            "runs": "codex login",
            "waits": "until the browser sign-in finishes, at most 10 min",
            "warning": "Starting sign-in removes the current Codex login, even if you cancel.",
        })
    );
    assert_eq!(sign_in_state(&plugin), Value::Null);
    assert_eq!(plugin.run(&["providers"]).json()["sign_in"], Value::Null);
}

#[test]
fn claude_sign_in_shows_the_link_takes_a_pasted_code_and_rechecks_providers() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let child = start_sign_in(&plugin, &env, &["--item", "claude"]);
    wait_for(|| sign_in_state(&plugin)["asks_for_code"] == true, 5);
    let waiting = plugin.run(&["providers"]).json()["sign_in"].clone();
    assert_eq!(
        waiting["link"],
        "https://claude.com/cai/oauth/authorize?code=true&state=abc"
    );
    assert_eq!(waiting["state"], "waiting");
    let sent = plugin.run_with(
        &["sign-in-code", "--item", "claude", "--code", "abc123"],
        &env,
    );
    assert_eq!(sent.json(), json!({"format": 1, "sent": true}));
    let done = finished(child);
    assert_eq!(
        std::fs::read_to_string(plugin.folder.path().join("typed-code")).unwrap(),
        "abc123\n"
    );
    assert!(!plugin.state().join("sign-in-code").exists());
    assert_eq!(done["sign_in"]["state"], "signed_in");
    assert!(
        done["sign_in"]["message"]
            .as_str()
            .unwrap()
            .ends_with("Login successful.")
    );
    assert_eq!(done["providers"]["providers"].as_array().unwrap().len(), 5);
    assert_eq!(sign_in_state(&plugin)["state"], "signed_in");
}

#[test]
fn a_login_that_exits_non_zero_reads_as_failed_with_its_last_line() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let fingerprint = plugin
        .run_with(&["sign-in", "--item", "codex", "--print"], &env)
        .fingerprint();
    for _ in 0..2 {
        let done = plugin
            .run_with(
                &["sign-in", "--item", "codex", "--expect", &fingerprint],
                &env,
            )
            .json();
        assert_eq!(done["sign_in"]["state"], "failed");
        assert_eq!(
            done["sign_in"]["message"],
            "codex login exited with 1: Error: login was not completed"
        );
    }
}

#[test]
fn cancel_stops_the_waiting_login() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let child = start_sign_in(&plugin, &env, &["--item", "devin"]);
    let started = Instant::now();
    let cancelling = plugin.run_with(&["sign-in-cancel", "--item", "devin"], &env);
    assert_eq!(cancelling.json(), json!({"format": 1, "cancelling": true}));
    let done = finished(child);
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(done["sign_in"]["state"], "cancelled");
    assert_eq!(done["sign_in"]["message"], "You cancelled the sign-in.");
}

#[test]
fn a_login_that_never_finishes_stops_at_the_timeout() {
    let (plugin, mut env) = clis(FAKE_CODEX_FAILS);
    env.push(("MONOPOLE_TEST_SIGN_IN_TIMEOUT", "0.3".into()));
    let env = env_refs(&env);
    let fingerprint = plugin
        .run_with(&["sign-in", "--item", "devin", "--print"], &env)
        .fingerprint();
    let done = plugin
        .run_with(
            &["sign-in", "--item", "devin", "--expect", &fingerprint],
            &env,
        )
        .json();
    assert_eq!(done["sign_in"]["state"], "timed_out");
    assert_eq!(
        done["sign_in"]["message"],
        "The sign-in didn't finish in 0 s."
    );
}

#[test]
fn a_code_or_cancel_needs_a_waiting_sign_in_for_that_provider() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let refused = plugin.run_with(&["sign-in-code", "--item", "claude", "--code", "abc"], &env);
    assert_eq!(refused.code, 1);
    assert!(
        refused
            .err
            .contains("No Claude sign-in is waiting for a code")
    );
    assert_eq!(
        plugin
            .run_with(&["sign-in-cancel", "--item", "codex"], &env)
            .code,
        1
    );
    assert!(!plugin.state().join("sign-in-code").exists());
    let spaced = plugin.run_with(&["sign-in-code", "--item", "claude", "--code", "a b"], &env);
    assert!(
        spaced
            .err
            .contains("Paste the code as one word, with no spaces.")
    );
}

#[test]
fn a_second_sign_in_is_refused_while_one_waits() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let child = start_sign_in(&plugin, &env, &["--item", "devin"]);
    let fingerprint = plugin
        .run_with(&["sign-in", "--item", "claude", "--print"], &env)
        .fingerprint();
    let refused = plugin.run_with(
        &["sign-in", "--item", "claude", "--expect", &fingerprint],
        &env,
    );
    assert_eq!(refused.code, 1);
    assert!(refused.err.contains("Another sign-in is waiting"));
    plugin.run_with(&["sign-in-cancel", "--item", "devin"], &env);
    assert_eq!(finished(child)["sign_in"]["state"], "cancelled");
}

#[test]
fn a_sign_in_whose_process_is_gone_reads_as_stopped() {
    let plugin = Plugin::new();
    plugin.write_state(
        "sign-in.json",
        &json!({"provider": "claude", "state": "waiting", "pid": 999_999_999}),
    );
    let shown = plugin.run(&["providers"]).json();
    assert_eq!(shown["sign_in"]["state"], "stopped");
}

#[test]
fn codex_device_code_sign_in_shows_the_link_and_the_code() {
    let (plugin, env) = clis(FAKE_CODEX_DEVICE);
    let env = env_refs(&env);
    let child = start_sign_in(&plugin, &env, &["--item", "codex", "--device-auth"]);
    let request: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("sign-in.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(request["provider"], "codex");
    wait_for(|| sign_in_state(&plugin)["device_code"].is_string(), 5);
    let waiting = sign_in_state(&plugin);
    assert_eq!(waiting["link"], "https://auth.openai.com/codex/device");
    assert_eq!(waiting["device_code"], "BUT6-0M8K4");
    assert_eq!(waiting["asks_for_code"], false);
    std::fs::write(plugin.folder.path().join("typed-code"), "entered").unwrap();
    assert_eq!(finished(child)["sign_in"]["state"], "signed_in");
}

#[test]
fn only_codex_signs_in_with_a_device_code() {
    let (plugin, env) = clis(FAKE_CODEX_FAILS);
    let env = env_refs(&env);
    let refused = plugin.run_with(
        &["sign-in", "--item", "claude", "--device-auth", "--print"],
        &env,
    );
    assert_eq!(refused.code, 1);
    assert!(
        refused
            .err
            .contains("Only Codex signs in with a device code")
    );
}
