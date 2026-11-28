//! The Python-generated corpus (scripts/golden_netrc.py): Python's netrc parse, `set-key`'s
//! password edit, and its safety check, for each synthetic ~/.netrc text.

use monopole_ces::netrc::{EditRefused, checked_with_key, parse, with_key};
use serde_json::{Value, json};

#[test]
fn netrc_reads_and_edits_match_python() {
    let golden: Value = serde_json::from_str(include_str!("fixtures/netrc-golden.json")).unwrap();
    for case in golden["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let parsed = match parse(text) {
            Ok(found) => json!({
                "hosts": found.hosts.iter().map(|(host, (l, a, p))| (host.clone(), json!([l, a, p]))).collect::<serde_json::Map<_, _>>(),
                "macros": found.macros,
            }),
            Err(error) => json!({"error": [error.msg, error.lineno]}),
        };
        assert_eq!(parsed, case["parsed"], "parse {text:?}");
        assert_eq!(
            with_key(text, "api.wandb.ai", "new-key"),
            case["with_key"].as_str().unwrap(),
            "with_key {text:?}"
        );
        let checked = match checked_with_key(text, "api.wandb.ai", "new-key") {
            Ok(new) => json!({"ok": new}),
            Err(EditRefused::Unsafe) => {
                json!({"refused": "Monopole can't edit this ~/.netrc safely. Edit ~/.netrc by hand; nothing saved."})
            }
            Err(EditRefused::Unreadable(error)) => {
                json!({"refused": format!("~/.netrc doesn't parse ({}, line {}). Edit ~/.netrc by hand; nothing saved.", error.msg, error.lineno)})
            }
        };
        assert_eq!(checked, case["checked"], "checked {text:?}");
    }
}
