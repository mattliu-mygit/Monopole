//! The writer's proposal contract (`runs/proposals.py`): parsing its closed JSON, the canonical
//! transport text, and applying it to baseline A as candidate bundle B.

use monopole_ces::canonical_json;
use serde_json::{Value, json};

use crate::targets::{LocatorError, bundle_snapshot, target_snapshot};
use monopole_eval::judges::inference::JsonSchemaSpec;

/// One file the proposal creates or replaces.
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub action: String,
    pub locator: String,
    pub content: String,
}

/// Why a proposal was refused, as the Python exception the writer boundary catches: a
/// `ValueError` or `TypeError` rejects the attempt, a `KeyError` (a locator no registry entry
/// admits) ends reflection.
#[derive(Debug, Clone, PartialEq)]
pub enum ProposalError {
    /// `json.JSONDecodeError`, with its text.
    Decode(String),
    /// `ValueError`.
    Value(String),
    /// `KeyError(locator)`.
    Key(String),
    /// `_DuplicateRevisionError`: the bundle repeats an earlier candidate's revision.
    Duplicate(String),
}

impl ProposalError {
    pub fn type_name(&self) -> &'static str {
        match self {
            ProposalError::Decode(_) => "JSONDecodeError",
            ProposalError::Value(_) => "ValueError",
            ProposalError::Key(_) => "KeyError",
            ProposalError::Duplicate(_) => "_DuplicateRevisionError",
        }
    }

    /// `str(error)`; a `KeyError` prints its key's repr.
    pub fn text(&self) -> String {
        match self {
            ProposalError::Decode(text)
            | ProposalError::Value(text)
            | ProposalError::Duplicate(text) => text.clone(),
            ProposalError::Key(locator) => py_repr(locator),
        }
    }
}

/// Python's `repr` of a string.
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn value_error(text: impl Into<String>) -> ProposalError {
    ProposalError::Value(text.into())
}

/// The response schema the writer answers in (`REFLECTION_PROPOSAL_SCHEMA`).
pub fn schema() -> JsonSchemaSpec {
    let change = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "action": {"type": "string", "enum": ["create", "update"]},
            "locator": {"type": "string", "minLength": 1},
            "content": {"type": "string"},
        },
        "required": ["action", "locator", "content"],
    });
    JsonSchemaSpec {
        name: "reflection_proposal".into(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "schema_version": {"const": 3, "type": "integer"},
                "changes": {"type": "array", "items": change, "minItems": 1},
            },
            "required": ["schema_version", "changes"],
        }),
        examples: vec![json!({
            "schema_version": 3,
            "changes": [{
                "action": "update",
                "locator": "file:project-agents",
                "content": "Complete replacement content for AGENTS.md",
            }],
        })],
    }
}

fn same_keys(object: &serde_json::Map<String, Value>, keys: &[&str]) -> bool {
    object.len() == keys.len() && keys.iter().all(|key| object.contains_key(*key))
}

fn is_python_int(value: &Value) -> bool {
    matches!(value, Value::Number(n) if n.is_i64() || n.is_u64())
}

/// `parse_candidate_proposal`: the changes, sorted by locator.
pub fn parse(text: &str) -> Result<Vec<Change>, ProposalError> {
    let value = super::pyjson::loads(text).map_err(ProposalError::Decode)?;
    let Some(object) = value
        .as_object()
        .filter(|o| same_keys(o, &["schema_version", "changes"]))
    else {
        return Err(value_error(
            "reflection proposal must contain exactly schema_version and changes",
        ));
    };
    if !is_python_int(&object["schema_version"]) || object["schema_version"] != 3 {
        return Err(value_error(
            "reflection proposal schema_version must be integer 3",
        ));
    }
    let Some(raw) = object["changes"].as_array() else {
        return Err(value_error("reflection proposal changes must be a list"));
    };
    let mut changes = Vec::new();
    for item in raw {
        let Some(change) = item
            .as_object()
            .filter(|o| same_keys(o, &["action", "locator", "content"]))
        else {
            return Err(value_error(
                "proposal changes must contain exactly action, locator, and content",
            ));
        };
        let action = match change["action"].as_str() {
            Some(action @ ("create" | "update")) => action.to_string(),
            _ => return Err(value_error("proposal action must be create or update")),
        };
        let locator = match change["locator"].as_str() {
            Some(locator) if !locator.is_empty() => locator.to_string(),
            _ => return Err(value_error("proposal locator must be a non-empty string")),
        };
        let Some(content) = change["content"].as_str() else {
            return Err(value_error(format!("{action} requires string content")));
        };
        changes.push(Change {
            action,
            locator,
            content: content.to_string(),
        });
    }
    changes.sort_by(|a, b| a.locator.cmp(&b.locator));
    if changes
        .windows(2)
        .any(|pair| pair[0].locator == pair[1].locator)
    {
        return Err(value_error("proposal locators must be unique"));
    }
    Ok(changes)
}

/// `serialize_candidate_proposal`: the canonical transport text.
pub fn serialize(changes: &[Change]) -> String {
    let mut sorted: Vec<&Change> = changes.iter().collect();
    sorted.sort_by(|a, b| a.locator.cmp(&b.locator));
    let changes: Vec<Value> = sorted
        .iter()
        .map(|c| json!({"action": c.action, "locator": c.locator, "content": c.content}))
        .collect();
    canonical_json::to_string(&json!({"schema_version": 3, "changes": changes}))
}

/// `materialize_candidate_proposal`: baseline A with every change applied, validated against A
/// and the registry (`resolve`).
pub fn materialize(
    changes: &[Change],
    baseline: &Value,
    resolve: &dyn Fn(&str, bool) -> Result<(), LocatorError>,
) -> Result<Value, ProposalError> {
    if changes.is_empty() {
        return Err(value_error(
            "writer proposal must contain at least one effective change",
        ));
    }
    let targets: Vec<Value> = baseline["targets"].as_array().cloned().unwrap_or_default();
    let find = |locator: &str| targets.iter().find(|t| t["locator"] == locator);
    for change in changes {
        let target = find(&change.locator);
        let exists = target.is_some_and(|t| t["exists"] == true);
        if change.action == "create" && exists {
            return Err(value_error(format!(
                "create locator already exists in baseline A: {}",
                change.locator
            )));
        }
        if change.action == "update" && !exists {
            return Err(value_error(format!(
                "update locator is absent from baseline A: {}",
                change.locator
            )));
        }
        if change.action == "update" && target.is_some_and(|t| t["content"] == change.content) {
            return Err(value_error(format!(
                "update must change baseline A content: {}",
                change.locator
            )));
        }
        resolve(&change.locator, change.action == "create").map_err(|error| match error {
            LocatorError::Key(locator) => ProposalError::Key(locator),
            LocatorError::Value(text) => ProposalError::Value(text),
        })?;
    }
    let mut candidate = targets.clone();
    for change in changes {
        let mut snapshot = target_snapshot(&change.locator, Some(change.content.clone()));
        match candidate
            .iter_mut()
            .find(|t| t["locator"] == change.locator)
        {
            Some(existing) => {
                snapshot["kind"] = existing["kind"].clone();
                snapshot["display_name"] = existing["display_name"].clone();
                snapshot["path"] = existing["path"].clone();
                *existing = with_revision(snapshot);
            }
            None => candidate.push(snapshot),
        }
    }
    let bundle = bundle_snapshot(candidate, baseline["scope"].clone());
    if bundle["revision"] == baseline["revision"] {
        return Err(value_error(
            "writer proposal must produce a changed candidate bundle",
        ));
    }
    Ok(bundle)
}

/// A target's revision over its kind, locator, existence, and content (`TargetSnapshot`).
fn with_revision(mut target: Value) -> Value {
    target["revision"] = json!(crate::targets::revision_hash(&json!({
        "kind": target["kind"], "locator": target["locator"],
        "exists": target["exists"], "content": target["content"],
    })));
    target
}
