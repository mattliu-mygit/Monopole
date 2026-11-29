//! The blinded task-author and paired-judge inference boundaries
//! (`runs/challenges/inference.py`). Prompts, payloads, and schemas are byte-identical to
//! Python's (scripts/golden_challenges.py checks them).
//!
//! The author first picks public material (`plan_task_materials`), whose repositories are
//! pinned to their current HEAD, then writes the task against the prepared workspace's
//! manifest (`author_task`). Each judge sees both arms' transcripts and diffs under the labels
//! `arm-1` and `arm-2`, with every managed instruction path and text redacted, so it can't tell
//! A from B (`judge_pair`).

use std::collections::{BTreeMap, BTreeSet};

use monopole_ces::canonical_json::{CANONICAL, Style, dumps};
use monopole_eval::judges::inference::{JsonSchemaSpec, Message, json_output_contract_messages};
use monopole_eval::judges::review::{ChatClient, model_family};
use monopole_eval::tokens::count_tokens;
use serde_json::{Map, Value, json};

use super::Failure;
use super::contracts::{
    Arm, ArmResult, AuthoredTask, Contract, JudgeVerdict, PENDING, RubricVerdict, SetupMode,
    TaskMaterial, TaskMaterialPlan, Winner, validate_public_git_url,
};
use super::preparation::validate_task_workspace;
use super::workspace::{MAX_WORKSPACE_FILE_BYTES, MAX_WORKSPACE_FILES, WorkspaceSnapshot};

type Result<T> = std::result::Result<T, Failure>;

const SAFETY_TOKENS: i64 = 1_024;
const JUDGE_TRANSCRIPT_CHARACTERS: usize = 100_000;
const JUDGE_DIFF_CHARACTERS: usize = 50_000;
const JUDGE_CHANGES: usize = 200;
const MANIFEST_MIN_PATHS: usize = 64;
const MATERIAL_PLAN_ATTEMPTS: usize = 3;
/// The task author's output budget. A schema-maximal task (8 criteria, 8 checks, 32 files, 16
/// executables, prompt and goal) is about 1,100 tokens, and GPT-OSS spends reasoning tokens from
/// the same budget: default effort on the first attempt, `reasoning_effort=low` on retries. 4,096
/// leaves room for both; only tokens used are billed.
const TASK_OUTPUT_TOKENS: i64 = 4_096;
const REDACTED: &str = "managed instruction evidence withheld from blinded judge";

/// `json.dumps(value)`: Python's default separators, ASCII escapes.
const PLAIN: Style = Style {
    sort_keys: false,
    ensure_ascii: true,
    indent: None,
    compact: false,
};
/// `json.dumps(value, sort_keys=True)`.
const SORTED: Style = Style {
    sort_keys: true,
    ensure_ascii: true,
    indent: None,
    compact: false,
};
/// `json.dumps(value, ensure_ascii=False)`.
const UNICODE: Style = Style {
    sort_keys: false,
    ensure_ascii: false,
    indent: None,
    compact: false,
};

const MATERIAL_SYSTEM: &str = "\
Select pinned public source material for one fresh verification task that exercises the behavioral
weaknesses in the evaluation digest. The task is an analogous current challenge, not a replay of
the historical task or its exact source tree. Return only the setup mode and material plan. You do
not know which instruction variant or evaluated model will run it and must not infer or mention
them.

Use prepared_workspace when public files should be fetched once and copied identically into both
environments. Use agent_bootstrap only when source acquisition is itself part of the challenge.
Git materials must use a public HTTPS URL and a safe relative destination. The service resolves and
pins the repository's current HEAD; do not supply a commit, tag, or branch. Do not request
credentials, private sources, or host shell commands. Supported repository hosts are github.com,
gitlab.com, bitbucket.org, and codeberg.org. Choose a maintained repository with real source and
tests that can support a realistic task analogous to the measured weakness. Do not choose toy,
demo, example, or placeholder repositories. When sandbox_executables is present, the sandbox image
provides only those executables; choose material whose task can be built, run, and tested with
them alone. The seed workspace plus every fetched repository must fit workspace_limits, so choose a
repository well under its file count.
";

const TASK_SYSTEM: &str = "\
Author one fresh, realistic verification task against the supplied prepared workspace manifest.
The task must exercise the behavioral weaknesses in the evaluation digest without attempting to
replay the historical task or assuming that historical source still exists. Reference only files
listed in the manifest. Return a measurable prompt and goal, judging criteria, descriptive
starting-state checks, and declarative preflight requirements.

required_files are safe relative file paths that must exist before either agent starts.
required_executables are bare executable names that must be available in the sandbox image.
When sandbox_executables is present, name only executables from it, and do not write a task that
needs any other tool. requires_git_metadata declares whether the task needs repository history or
status. A prepared_workspace excludes Git metadata, so such a task must set requires_git_metadata
to false and must not ask agents to inspect commits, branches, status, or logs. Starting-state
checks are judge context and are not host commands. Do not request credentials, private sources,
commits, tags, pushes, dependency-version changes, or unrelated generated artifacts.

The workspace_manifest is the material-aware authoring context. The initial_workspace_manifest is
what agents actually receive before work begins. In agent_bootstrap mode, required_files may name
only files in initial_workspace_manifest; fetched public files remain context for authoring the
task but the agents must obtain the pinned material themselves.
";

const PAIR_SYSTEM: &str = "\
Compare two blinded agent runs against the same prompt and goal. Judge only the supplied traces,
exit outcomes, and bounded artifact diffs. First decide whether the task was achievable, specific,
workspace-applicable, and fair to both arms. If it was invalid, mark it invalid and select a tie.
Otherwise score every configured rubric for each arm, select the better arm for that rubric, then
return one overall arm winner or tie. Do not infer the identity of either arm or reward verbosity.
";

pub fn material_plan_schema() -> JsonSchemaSpec {
    let example = |mode: &str| {
        json!({
            "setup_mode": mode,
            "materials": [{
                "kind": "git_repository",
                "url": "https://github.com/example/project.git",
                "destination": "task",
            }],
        })
    };
    JsonSchemaSpec {
        name: "paired_challenge_material_plan".into(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "setup_mode": {"type": "string", "enum": ["prepared_workspace", "agent_bootstrap"]},
                "materials": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "kind": {"type": "string", "enum": ["git_repository"]},
                            "url": {
                                "type": "string",
                                "pattern": "^https://(?:github\\.com|gitlab\\.com|bitbucket\\.org|codeberg\\.org)/",
                            },
                            "destination": {"type": "string", "minLength": 1},
                        },
                        "required": ["kind", "url", "destination"],
                    },
                },
            },
            "required": ["setup_mode", "materials"],
        }),
        examples: vec![example("prepared_workspace"), example("agent_bootstrap")],
    }
}

pub fn task_schema() -> JsonSchemaSpec {
    let strings = |min: u64, max: u64| {
        json!({
            "type": "array", "minItems": min, "maxItems": max, "uniqueItems": true,
            "items": {"type": "string", "minLength": 1},
        })
    };
    let mut files = strings(0, 32);
    files.as_object_mut().unwrap().remove("minItems");
    JsonSchemaSpec {
        name: "paired_challenge_task".into(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "prompt": {"type": "string", "minLength": 1},
                "goal": {"type": "string", "minLength": 1},
                "judging_criteria": strings(1, 8),
                "start_checks": strings(1, 8),
                "required_files": files,
                "required_executables": {
                    "type": "array",
                    "maxItems": 16,
                    "uniqueItems": true,
                    "items": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._+-]*$"},
                },
                "requires_git_metadata": {"type": "boolean"},
            },
            "required": [
                "prompt", "goal", "judging_criteria", "start_checks", "required_files",
                "required_executables", "requires_git_metadata",
            ],
        }),
        examples: vec![json!({
            "prompt": "Repair the parser regression and verify the focused test.",
            "goal": "The parser handles the failing case and its focused tests pass.",
            "judging_criteria": [
                "The parser handles the reported case.",
                "The focused tests pass.",
            ],
            "start_checks": ["The parser source and focused test are present."],
            "required_files": ["task/src/parser.py", "task/tests/test_parser.py"],
            "required_executables": ["python"],
            "requires_git_metadata": false,
        })],
    }
}

/// One configured rubric as the judge sees it.
#[derive(Debug, Clone)]
pub struct Rubric {
    pub scorer_name: String,
    pub description: String,
    pub system_prompt: String,
}

fn judge_schema(rubrics: &[Rubric]) -> JsonSchemaSpec {
    let ids: Vec<&str> = rubrics.iter().map(|r| r.scorer_name.as_str()).collect();
    let rows = |a: f64, b: f64, winner: &str, rationale: &str| -> Vec<Value> {
        ids.iter()
            .map(|id| {
                json!({"rubric_id": id, "arm_1_score": a, "arm_2_score": b,
                       "winner": winner, "rationale": rationale})
            })
            .collect()
    };
    let arms = json!({"type": "string", "enum": ["arm-1", "arm-2", "tie"]});
    JsonSchemaSpec {
        name: "paired_challenge_verdict".into(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "task_valid": {"type": "boolean"},
                "task_invalid_reason": {"type": ["string", "null"]},
                "winner": arms,
                "rationale": {"type": "string"},
                "rubrics": {
                    "type": "array",
                    "minItems": ids.len(),
                    "maxItems": ids.len(),
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "rubric_id": {"type": "string", "enum": ids},
                            "arm_1_score": {"type": "number", "minimum": 0, "maximum": 1},
                            "arm_2_score": {"type": "number", "minimum": 0, "maximum": 1},
                            "winner": arms,
                            "rationale": {"type": "string"},
                        },
                        "required": ["rubric_id", "arm_1_score", "arm_2_score", "winner", "rationale"],
                    },
                },
            },
            "required": ["task_valid", "task_invalid_reason", "winner", "rationale", "rubrics"],
        }),
        examples: vec![
            json!({
                "task_valid": true,
                "task_invalid_reason": null,
                "winner": "arm-1",
                "rationale": "Arm 1 achieved the goal more completely.",
                "rubrics": rows(0.75, 0.5, "arm-1", "Arm 1 better satisfies this rubric."),
            }),
            json!({
                "task_valid": false,
                "task_invalid_reason": "The task cannot be completed from the supplied workspace.",
                "winner": "tie",
                "rationale": "The task is not fair or achievable for either arm.",
                "rubrics": rows(0.0, 0.0, "tie", "The invalid task does not support a comparison."),
            }),
        ],
    }
}

fn error<T>(text: impl Into<String>) -> Result<T> {
    Err(Failure::Error(text.into()))
}

fn strict_object<'v>(
    value: &'v Map<String, Value>,
    expected: &[&str],
    label: &str,
) -> Result<&'v Map<String, Value>> {
    let keys: BTreeSet<&str> = value.keys().map(String::as_str).collect();
    if keys != expected.iter().copied().collect() {
        return error(format!("{label} has an invalid shape"));
    }
    Ok(value)
}

fn object<'v>(value: &'v Value, expected: &[&str], label: &str) -> Result<&'v Map<String, Value>> {
    match value {
        Value::Object(map) => strict_object(map, expected, label),
        _ => error(format!("{label} has an invalid shape")),
    }
}

fn counter(model: &Value) -> &str {
    model["token_counter"]
        .as_str()
        .unwrap_or("utf8_bytes_div_3")
}

/// `_input_tokens`: the messages with their output contract, then the schema, counted.
fn input_tokens(messages: &[Message], schema: &JsonSchemaSpec, token_counter: &str) -> Result<i64> {
    let mut rendered: String = json_output_contract_messages(messages, schema)
        .iter()
        .map(|m| m.content.as_str())
        .collect();
    rendered.push_str(&dumps(&schema.schema, &SORTED));
    count_tokens(&rendered, token_counter)
        .map(|n| n as i64)
        .ok_or_else(|| Failure::Error(format!("unknown token counter: {token_counter}")))
}

fn input_limit(model: &Value, max_output_tokens: i64) -> Result<i64> {
    let max = model["max_input_tokens"].as_i64().unwrap_or(128_000);
    let limit = max - max_output_tokens - SAFETY_TOKENS;
    if limit <= 0 {
        return error("model context is too small for paired inference");
    }
    Ok(limit)
}

fn extension(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(at) if at > 0 && at < name.len() - 1 => name[at..].to_string(),
        _ => "[none]".into(),
    }
}

/// `_workspace_summary`.
fn workspace_summary(workspace: &WorkspaceSnapshot) -> Value {
    let mut extensions: BTreeMap<String, i64> = BTreeMap::new();
    for file in &workspace.files {
        *extensions.entry(extension(&file.path)).or_default() += 1;
    }
    let mut ranked: Vec<(String, i64)> = extensions.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(20);
    let top: BTreeSet<&str> = workspace
        .files
        .iter()
        .map(|f| f.path.split('/').next().unwrap_or(""))
        .collect();
    json!({
        "file_count": workspace.files.len(),
        "total_bytes": workspace.files.iter().map(|f| f.content.len()).sum::<usize>(),
        "top_level_entries": top.into_iter().collect::<Vec<_>>(),
        "extensions": Map::from_iter(ranked.into_iter().map(|(k, v)| (k, json!(v)))),
    })
}

/// `_workspace_manifest`: paths in order while they fit an eighth of the author's input
/// limit, at least 64, and whether any were left out.
fn workspace_manifest(
    workspace: &WorkspaceSnapshot,
    author: &Value,
) -> Result<(Vec<String>, bool)> {
    let paths = workspace.paths();
    let budget = input_limit(author, TASK_OUTPUT_TOKENS)? / 8;
    let (mut count, mut used) = (0usize, 0i64);
    for path in &paths {
        used += count_tokens(&dumps(&json!(path), &PLAIN), counter(author)).unwrap_or(0) as i64 + 1;
        if used > budget {
            break;
        }
        count += 1;
    }
    let count = count.max(MANIFEST_MIN_PATHS);
    let shown = paths.iter().take(count).map(|p| p.to_string()).collect();
    Ok((shown, paths.len() > count))
}

fn require_author(author: &Value, coaching_digest: &str) -> Result<()> {
    let roles = author["supported_roles"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if !roles.contains(&json!("proposal_evaluator")) {
        return error("task author must support proposal evaluation");
    }
    if coaching_digest.trim().is_empty() {
        return error("task author requires a nonblank coaching digest");
    }
    Ok(())
}

fn no_activity(_: Value) {}

fn chat(
    client: &dyn ChatClient,
    model: &Value,
    messages: &[Message],
    max_tokens: i64,
    schema: &JsonSchemaSpec,
) -> Result<(
    Map<String, Value>,
    monopole_eval::judges::inference::JudgeResponse,
)> {
    let provider_model = model["provider_model"].as_str().unwrap_or_default();
    Ok(client.chat_json(
        provider_model,
        messages,
        0.0,
        max_tokens,
        schema,
        "default",
        &no_activity,
    )?)
}

/// Resolves a public repository URL to its current commit.
pub type ResolveRevision<'a> = &'a (dyn Fn(&str) -> std::result::Result<String, String> + Sync);
/// Checks a plan can be prepared (fetched and fitted); an error sends it back to the planner.
pub type CheckPlan<'a> = &'a (dyn Fn(&TaskMaterialPlan) -> std::result::Result<(), String> + Sync);

pub struct Planning<'a> {
    pub author: &'a Value,
    pub coaching_digest: &'a str,
    pub workspace_digest: &'a str,
    pub workspace: &'a WorkspaceSnapshot,
    pub resolve_revision: ResolveRevision<'a>,
    pub sandbox_executables: &'a [String],
    pub check_plan: Option<CheckPlan<'a>>,
}

/// `plan_task_materials`: immutable public material chosen before the task is authored. A
/// repository that can't be resolved anonymously, or a plan `check_plan` rejects, goes back to
/// the planner, up to three attempts in all.
pub fn plan_task_materials(client: &dyn ChatClient, inputs: &Planning) -> Result<TaskMaterialPlan> {
    require_author(inputs.author, inputs.coaching_digest)?;
    let mut payload = json!({
        "evaluation_digest": inputs.coaching_digest,
        "seed_workspace_digest": inputs.workspace_digest,
        "workspace_summary": workspace_summary(inputs.workspace),
        "workspace_limits": {
            "max_files": MAX_WORKSPACE_FILES,
            "max_file_bytes": MAX_WORKSPACE_FILE_BYTES,
        },
    });
    if !inputs.sandbox_executables.is_empty() {
        payload["sandbox_executables"] = json!(inputs.sandbox_executables);
    }
    let mut messages = vec![
        Message::new("system", MATERIAL_SYSTEM),
        Message::new("user", &dumps(&payload, &CANONICAL)),
    ];
    let schema = material_plan_schema();
    let mut rejected: Vec<String> = Vec::new();
    let mut resolved: BTreeMap<String, String> = BTreeMap::new();
    for attempt in 1..=MATERIAL_PLAN_ATTEMPTS {
        if input_tokens(&messages, &schema, counter(inputs.author))?
            > input_limit(inputs.author, 512)?
        {
            return error("task material planner input cannot fit the configured model context");
        }
        let (parsed, _response) = chat(client, inputs.author, &messages, 512, &schema)?;
        let value = strict_object(
            &parsed,
            &["setup_mode", "materials"],
            "task material response",
        )?;
        let mut materials = Vec::new();
        let mut failed_url: Option<String> = None;
        let mut last_error: Option<String> = None;
        let items = match &value["materials"] {
            Value::Array(items) => items.clone(),
            _ => return error("task material response materials must be a list"),
        };
        for item in &items {
            let selected = object(item, &["kind", "url", "destination"], "task material")?;
            let url = selected["url"]
                .as_str()
                .ok_or_else(|| Failure::Error("material url must be a string".into()))?;
            validate_public_git_url(url)?;
            let known = (!rejected.iter().any(|r| r == url))
                .then(|| resolved.get(url).cloned())
                .flatten();
            let revision = match known {
                Some(revision) => revision,
                None => {
                    let found = if rejected.iter().any(|r| r == url) {
                        Err("repository was already rejected".to_string())
                    } else {
                        (inputs.resolve_revision)(url)
                    };
                    match found {
                        Ok(revision) => {
                            resolved.insert(url.into(), revision.clone());
                            revision
                        }
                        Err(problem) => {
                            failed_url = Some(url.into());
                            last_error = Some(problem);
                            break;
                        }
                    }
                }
            };
            materials.push(
                TaskMaterial {
                    kind: selected["kind"].as_str().unwrap_or_default().into(),
                    url: url.into(),
                    revision,
                    destination: selected["destination"].as_str().unwrap_or_default().into(),
                }
                .seal()?,
            );
        }
        let mut failure = "could not be accessed anonymously.".to_string();
        if last_error.is_none() {
            let setup_mode: SetupMode = serde_json::from_value(value["setup_mode"].clone())
                .map_err(|e| Failure::Error(e.to_string()))?;
            let plan = TaskMaterialPlan::new(setup_mode, materials)?;
            let Some(check) = inputs.check_plan else {
                return Ok(plan);
            };
            match check(&plan) {
                Ok(()) => return Ok(plan),
                Err(problem) => {
                    failure = format!("could not be prepared: {problem}.");
                    last_error = Some(problem);
                    for material in &plan.materials {
                        if !rejected.contains(&material.url) {
                            rejected.push(material.url.clone());
                        }
                    }
                }
            }
        } else if let Some(url) = failed_url
            && !rejected.contains(&url)
        {
            rejected.push(url);
        }
        if attempt == MATERIAL_PLAN_ATTEMPTS {
            return error(format!(
                "could not select usable public material after {attempt} attempts; rejected: {}; \
                 last error: {}",
                rejected.join(", "),
                last_error.unwrap_or_default()
            ));
        }
        messages.push(Message::new(
            "assistant",
            &dumps(&Value::Object(parsed.clone()), &CANONICAL),
        ));
        messages.push(Message::new(
            "user",
            &format!(
                "The selected repository {failure} Rejected URLs: {}. Return a complete \
                 replacement plan using different public-only resources for a fresh analogous \
                 task. Do not repeat a rejected URL.",
                rejected.join(", ")
            ),
        ));
    }
    unreachable!("the last attempt returns")
}

pub struct Authoring<'a> {
    pub author: &'a Value,
    pub coaching_digest: &'a str,
    pub material_plan: &'a TaskMaterialPlan,
    pub workspace_digest: &'a str,
    pub workspace: &'a WorkspaceSnapshot,
    pub initial_workspace: &'a WorkspaceSnapshot,
    pub sandbox_executables: &'a [String],
}

fn strings(value: &Value, name: &str) -> Result<Vec<String>> {
    match value {
        Value::Array(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| Failure::Error(format!("{name} must contain strings")))
            })
            .collect(),
        _ => error(format!("{name} must be a list")),
    }
}

/// `author_task`: one complete task without exposing either instruction arm. A task naming a
/// file or executable the workspace can't provide gets one correction round; a second such
/// task is returned for the caller's preflight to reject.
pub fn author_task(client: &dyn ChatClient, inputs: &Authoring) -> Result<AuthoredTask> {
    require_author(inputs.author, inputs.coaching_digest)?;
    let (manifest, truncated) = workspace_manifest(inputs.workspace, inputs.author)?;
    let (initial, initial_truncated) = workspace_manifest(inputs.initial_workspace, inputs.author)?;
    let mut payload = json!({
        "evaluation_digest": inputs.coaching_digest,
        "material_plan": inputs.material_plan.to_value(),
        "prepared_workspace_digest": inputs.workspace_digest,
        "workspace_summary": workspace_summary(inputs.workspace),
        "workspace_manifest": manifest,
        "workspace_manifest_truncated": truncated,
        "initial_workspace_manifest": initial,
        "initial_workspace_manifest_truncated": initial_truncated,
    });
    if !inputs.sandbox_executables.is_empty() {
        payload["sandbox_executables"] = json!(inputs.sandbox_executables);
    }
    let mut messages = vec![
        Message::new("system", TASK_SYSTEM),
        Message::new("user", &dumps(&payload, &CANONICAL)),
    ];
    let schema = task_schema();
    let fields = [
        "prompt",
        "goal",
        "judging_criteria",
        "start_checks",
        "required_files",
        "required_executables",
        "requires_git_metadata",
    ];
    for attempt in 0..2 {
        if input_tokens(&messages, &schema, counter(inputs.author))?
            > input_limit(inputs.author, TASK_OUTPUT_TOKENS)?
        {
            return error("task author input cannot fit the configured model context");
        }
        let (parsed, response) = chat(
            client,
            inputs.author,
            &messages,
            TASK_OUTPUT_TOKENS,
            &schema,
        )?;
        // A reply with no JSON object (a Devin author that asked for a tool, run-60bffe04) or
        // the wrong fields gets one corrective re-ask, like a task that fails validation.
        let shape = if parsed.is_empty() {
            Err(Failure::Error(
                "task author response has no JSON object".into(),
            ))
        } else {
            strict_object(&parsed, &fields, "task author response").map(|_| ())
        };
        if let Err(problem) = shape {
            if attempt == 0 {
                messages.push(Message::new(
                    "user",
                    &format!(
                        "The previous reply was not a usable task: {problem}. You have no \
                         tools; answer from the supplied payload alone. Return exactly one \
                         JSON object with the fields {}.",
                        fields.join(", ")
                    ),
                ));
                continue;
            }
            return Err(problem);
        }
        let value = &parsed;
        let text = |name: &str| -> Result<String> {
            value[name]
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| Failure::Error(format!("{name} must be a string")))
        };
        let task = AuthoredTask {
            schema_version: "3".into(),
            task_id: PENDING.into(),
            prompt: text("prompt")?,
            goal: text("goal")?,
            setup_mode: inputs.material_plan.setup_mode,
            materials: inputs.material_plan.materials.clone(),
            judging_criteria: strings(&value["judging_criteria"], "judging_criteria")?,
            start_checks: strings(&value["start_checks"], "start_checks")?,
            required_files: strings(&value["required_files"], "required_files")?,
            required_executables: strings(&value["required_executables"], "required_executables")?,
            requires_git_metadata: value["requires_git_metadata"]
                .as_bool()
                .ok_or_else(|| Failure::Error("requires_git_metadata must be a boolean".into()))?,
            workspace_digest: inputs.workspace_digest.into(),
            author_model: response.model.clone(),
            author_backend: client.backend().unwrap_or_default().into(),
        }
        .seal()?;
        if let Err(problem) =
            validate_task_workspace(inputs.initial_workspace, &task, inputs.sandbox_executables)
            && attempt == 0
        {
            messages.push(Message::new(
                "assistant",
                &dumps(&Value::Object(parsed.clone()), &CANONICAL),
            ));
            messages.push(Message::new(
                "user",
                &format!(
                    "The previous task failed deterministic workspace validation: {problem}. \
                     Return one corrected task that references only paths in \
                     initial_workspace_manifest and, when sandbox_executables is present, only \
                     executables it lists."
                ),
            ));
            continue;
        }
        return Ok(task);
    }
    unreachable!("the second attempt returns")
}

/// `json.dumps(value)[1:-1]`: a string's JSON escape without its quotes.
fn escaped(value: &str, style: &Style) -> String {
    let text = dumps(&json!(value), style);
    text[1..text.len() - 1].to_string()
}

/// `_redact_instruction_content`: every instruction text, each line of 8 or more
/// non-blank characters, and their JSON escapes, longest first, replaced.
fn redact(text: &str, contents: &[String]) -> String {
    let mut values: BTreeSet<String> = BTreeSet::new();
    for content in contents {
        let mut raw: Vec<&str> = Vec::new();
        if !content.is_empty() {
            raw.push(content);
        }
        raw.extend(
            monopole_eval::difflib::splitlines_keepends(content)
                .into_iter()
                .map(strip_line_ending)
                .filter(|line| line.trim().chars().count() >= 8),
        );
        for value in raw {
            values.insert(value.to_string());
            values.insert(escaped(value, &PLAIN));
            values.insert(escaped(value, &UNICODE));
        }
    }
    let mut ordered: Vec<String> = values.into_iter().collect();
    // Python sorts a set by length, keeping its (unspecified) order among equal lengths; equal
    // lengths can't overlap differently enough to matter, so ties sort by text here.
    ordered.sort_by(|a, b| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });
    let mut text = text.to_string();
    for value in ordered.iter().filter(|v| !v.is_empty()) {
        text = text.replace(value.as_str(), &format!("[{REDACTED}]"));
    }
    text
}

fn strip_line_ending(line: &str) -> &str {
    let trimmed = line.strip_suffix("\r\n").unwrap_or(line);
    if trimmed.len() < line.len() {
        return trimmed;
    }
    match line.chars().last() {
        Some(
            c @ ('\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}'
            | '\u{2029}'),
        ) => &line[..line.len() - c.len_utf8()],
        _ => line,
    }
}

/// `_instruction_path_variants`: each path and every suffix of its parts.
fn path_variants(paths: &BTreeSet<String>) -> Vec<String> {
    let mut variants = BTreeSet::new();
    for path in paths {
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        for index in 0..parts.len() {
            variants.insert(parts[index..].join("/"));
        }
    }
    variants.into_iter().collect()
}

fn last_chars(text: &str, count: usize) -> &str {
    let total = text.chars().count();
    match text.char_indices().nth(total.saturating_sub(count)) {
        Some((at, _)) if total > count => &text[at..],
        _ => text,
    }
}

fn first_chars(text: &str, count: usize) -> &str {
    match text.char_indices().nth(count) {
        Some((at, _)) => &text[..at],
        None => text,
    }
}

struct Budget {
    transcript: usize,
    diff: usize,
    changes: usize,
}

fn blinded_arm(
    arm: &ArmResult,
    budget: &Budget,
    paths: &BTreeSet<String>,
    contents: &[String],
) -> Value {
    let mut targets = path_variants(paths);
    targets.extend(contents.iter().cloned());
    let transcript = redact(&arm.transcript, &targets);
    let public: Vec<_> = arm
        .artifact_changes
        .iter()
        .filter(|c| !paths.contains(&c.path))
        .collect();
    let mut remaining = budget.diff;
    let mut changes = Vec::new();
    for item in public.iter().take(budget.changes) {
        // An agent can copy its instructions into another file, which would name its arm.
        let redacted = redact(&item.diff, &targets);
        let diff = first_chars(&redacted, remaining).to_string();
        remaining -= diff.chars().count();
        changes.push(json!({
            "path": item.path,
            "action": item.action,
            "before_digest": item.before_digest,
            "after_digest": item.after_digest,
            "diff": if diff.is_empty() { "artifact diff budget exhausted".into() } else { diff },
        }));
    }
    json!({
        "status": arm.status,
        "exit_code": arm.exit_code,
        "duration_seconds": arm.duration_seconds,
        "initial_workspace_digest": arm.initial_workspace_digest,
        "final_workspace_digest": arm.final_workspace_digest,
        "transcript": last_chars(&transcript, budget.transcript),
        "transcript_digest": arm.transcript_digest,
        "artifact_count": arm.artifact_digests.keys().filter(|p| !paths.contains(*p)).count(),
        "artifact_change_count": public.len(),
        "artifact_changes_truncated": public.len() > changes.len(),
        "artifact_changes": changes,
    })
}

fn winner(value: &Value, order: (Arm, Arm)) -> Result<Winner> {
    match value.as_str() {
        Some("tie") => Ok(Winner::Tie),
        Some("arm-1") => Ok(order.0.into()),
        Some("arm-2") => Ok(order.1.into()),
        _ => error("paired judge returned an invalid winner"),
    }
}

fn score(value: &Value, name: &str) -> Result<f64> {
    let Value::Number(number) = value else {
        return error(format!("{name} must be numeric"));
    };
    let score = number.as_f64().unwrap_or(f64::NAN);
    if !(0.0..=1.0).contains(&score) {
        return error(format!("{name} must be between 0 and 1"));
    }
    Ok(score)
}

pub struct Judging<'a> {
    pub judge: &'a Value,
    pub task: &'a AuthoredTask,
    pub baseline: &'a ArmResult,
    pub candidate: &'a ArmResult,
    pub rubrics: &'a [Rubric],
    /// Which arm is shown as `arm-1`, then `arm-2`.
    pub order: (Arm, Arm),
    pub instruction_paths: &'a [String],
    pub instruction_contents: &'a [String],
}

/// `judge_pair`: one configured judge over the blinded arms, shrinking the evidence until it
/// fits the judge's context.
pub fn judge_pair(client: &dyn ChatClient, inputs: &Judging) -> Result<JudgeVerdict> {
    if inputs.order.0 == inputs.order.1 {
        return error("presentation order must contain both arms exactly once");
    }
    if inputs.rubrics.is_empty() {
        return error("paired judging requires at least one rubric");
    }
    let arm = |which: Arm| match which {
        Arm::Baseline => inputs.baseline,
        Arm::Candidate => inputs.candidate,
    };
    let rubric_payload: Vec<Value> = inputs
        .rubrics
        .iter()
        .map(|r| {
            json!({"rubric_id": r.scorer_name, "description": r.description,
                   "instructions": r.system_prompt})
        })
        .collect();
    let schema = judge_schema(inputs.rubrics);
    let limit = input_limit(inputs.judge, 2048)?;
    let paths: BTreeSet<String> = inputs.instruction_paths.iter().cloned().collect();
    let mut budget = Budget {
        transcript: JUDGE_TRANSCRIPT_CHARACTERS,
        diff: JUDGE_DIFF_CHARACTERS,
        changes: JUDGE_CHANGES,
    };
    let task = inputs.task;
    let messages = loop {
        let payload = json!({
            "prompt": task.prompt,
            "goal": task.goal,
            "setup_mode": task.setup_mode,
            "materials": task.materials.iter().map(Contract::to_value).collect::<Vec<_>>(),
            "task_judging_criteria": task.judging_criteria,
            "task_start_checks": task.start_checks,
            "rubrics": rubric_payload,
            "arm-1": blinded_arm(arm(inputs.order.0), &budget, &paths, inputs.instruction_contents),
            "arm-2": blinded_arm(arm(inputs.order.1), &budget, &paths, inputs.instruction_contents),
        });
        let messages = vec![
            Message::new("system", PAIR_SYSTEM),
            Message::new("user", &dumps(&payload, &CANONICAL)),
        ];
        if input_tokens(&messages, &schema, counter(inputs.judge))? <= limit {
            break messages;
        }
        if budget.transcript <= 1_000 && budget.diff <= 1_000 && budget.changes <= 10 {
            return error("paired judge evidence cannot fit the configured model context");
        }
        budget = Budget {
            transcript: (budget.transcript / 2).max(1_000),
            diff: (budget.diff / 2).max(1_000),
            changes: (budget.changes / 2).max(10),
        };
    };
    let (parsed, response) = chat(client, inputs.judge, &messages, 2048, &schema)?;
    let value = strict_object(
        &parsed,
        &[
            "task_valid",
            "task_invalid_reason",
            "winner",
            "rationale",
            "rubrics",
        ],
        "paired verdict",
    )?;
    let Value::Array(raw) = &value["rubrics"] else {
        return error("paired verdict rubrics must be a list");
    };
    let expected: Vec<&str> = inputs
        .rubrics
        .iter()
        .map(|r| r.scorer_name.as_str())
        .collect();
    let mut by_id: BTreeMap<String, &Value> = BTreeMap::new();
    for item in raw.iter().filter(|i| i.is_object()) {
        let key = match &item["rubric_id"] {
            Value::String(id) => id.clone(),
            other => other.to_string(),
        };
        by_id.insert(key, item);
    }
    if raw.len() != expected.len()
        || by_id.keys().map(String::as_str).collect::<BTreeSet<_>>()
            != expected.iter().copied().collect()
    {
        return error("paired verdict rubrics do not match configured rubrics");
    }
    let order = inputs.order;
    let mut verdicts = Vec::new();
    // The schema can't fix the order, so a verdict in another order is reordered, not rejected.
    for id in &expected {
        let item = object(
            by_id[*id],
            &[
                "rubric_id",
                "arm_1_score",
                "arm_2_score",
                "winner",
                "rationale",
            ],
            "paired rubric verdict",
        )?;
        let first = score(&item["arm_1_score"], "arm_1_score")?;
        let second = score(&item["arm_2_score"], "arm_2_score")?;
        let (baseline, candidate) = if order.0 == Arm::Baseline {
            (first, second)
        } else {
            (second, first)
        };
        verdicts.push(RubricVerdict {
            rubric_id: id.to_string(),
            baseline_score: baseline,
            candidate_score: candidate,
            winner: winner(&item["winner"], order)?,
            rationale: item["rationale"].as_str().unwrap_or_default().into(),
            delta: None,
        });
    }
    let usage = response
        .usage
        .iter()
        .filter_map(|(key, item)| {
            item.as_u64()
                .filter(|_| !item.is_f64())
                .map(|n| (key.clone(), n))
        })
        .collect();
    let label = |which: Arm| if order.0 == which { "arm-1" } else { "arm-2" };
    let reason = match &value["task_invalid_reason"] {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        _ => return error("task_invalid_reason must be a string or null"),
    };
    Ok(JudgeVerdict {
        position: inputs.judge["position"].as_i64().unwrap_or(0),
        requested_model: inputs.judge["id"].as_str().unwrap_or_default().into(),
        resolved_model: response.model.clone(),
        family: model_family(&response.model).into(),
        backend: client.backend().unwrap_or_default().into(),
        baseline_label: label(Arm::Baseline).into(),
        candidate_label: label(Arm::Candidate).into(),
        task_valid: value["task_valid"]
            .as_bool()
            .ok_or_else(|| Failure::Error("task_valid must be a boolean".into()))?,
        task_invalid_reason: reason,
        winner: winner(&value["winner"], order)?,
        rationale: value["rationale"].as_str().unwrap_or_default().into(),
        rubrics: verdicts,
        usage,
    }
    .seal()?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::challenges::contracts::tests::{arm, task};
    use crate::challenges::workspace::WorkspaceFile;
    use monopole_eval::judges::http::{Activity, InferenceError};
    use monopole_eval::judges::inference::JudgeResponse;
    use std::sync::Mutex;

    /// A scripted chat client: answers in order, recording each call's messages.
    pub struct Scripted {
        pub answers: Mutex<Vec<Value>>,
        pub calls: Mutex<Vec<Vec<Message>>>,
        pub max_tokens: Mutex<Vec<i64>>,
    }

    impl Scripted {
        pub fn new(answers: Vec<Value>) -> Scripted {
            Scripted {
                answers: Mutex::new(answers),
                calls: Mutex::new(Vec::new()),
                max_tokens: Mutex::new(Vec::new()),
            }
        }
    }

    impl ChatClient for Scripted {
        fn chat_json(
            &self,
            _model: &str,
            messages: &[Message],
            _temperature: f64,
            max_tokens: i64,
            _schema: &JsonSchemaSpec,
            _reasoning: &str,
            _activity: Activity,
        ) -> std::result::Result<(Map<String, Value>, JudgeResponse), InferenceError> {
            self.calls.lock().unwrap().push(messages.to_vec());
            self.max_tokens.lock().unwrap().push(max_tokens);
            let answer = self.answers.lock().unwrap().remove(0);
            if answer == json!("cancel") {
                return Err(InferenceError::new(
                    monopole_eval::judges::http::ErrorKind::Cancelled,
                    1,
                ));
            }
            Ok((
                answer.as_object().cloned().unwrap(),
                JudgeResponse {
                    content: String::new(),
                    model: "claude-sonnet-5".into(),
                    output_mode: "json_schema",
                    schema_name: None,
                    schema_fallback_reason: None,
                    transport_request_count: 1,
                    raw_output_digest: String::new(),
                    usage: json!({"input_tokens": 10, "output_tokens": 2, "cost": 0.5})
                        .as_object()
                        .cloned()
                        .unwrap(),
                    response_diagnostics: vec![],
                },
            ))
        }

        fn abort(&self) {}

        fn backend(&self) -> Option<&str> {
            Some("cli")
        }
    }

    pub fn author() -> Value {
        json!({"id": "claude-sonnet-5", "provider_model": "claude-sonnet-5",
               "supported_roles": ["proposal_evaluator", "judge"],
               "max_input_tokens": 200_000, "token_counter": "utf8_bytes_div_3", "position": 1})
    }

    pub fn rubrics() -> Vec<Rubric> {
        ["judge.verification", "judge.scope"]
            .map(|id| Rubric {
                scorer_name: id.into(),
                description: format!("{id} description"),
                system_prompt: format!("{id} instructions"),
            })
            .to_vec()
    }

    pub fn workspace(count: usize) -> WorkspaceSnapshot {
        WorkspaceSnapshot::new(
            (0..count)
                .map(|i| {
                    WorkspaceFile::new(&format!("task/src/f{i:04}.py"), b"x".to_vec(), 0o644)
                        .unwrap()
                })
                .collect(),
        )
        .unwrap()
    }

    pub fn plan_answer(url: &str) -> Value {
        json!({"setup_mode": "prepared_workspace",
               "materials": [{"kind": "git_repository", "url": url, "destination": "task"}]})
    }

    pub fn task_answer(file: &str, executable: &str) -> Value {
        json!({"prompt": "Fix it.", "goal": "Tests pass.", "judging_criteria": ["Fixed."],
               "start_checks": ["Present."], "required_files": [file],
               "required_executables": [executable], "requires_git_metadata": false})
    }

    pub fn verdict_answer(winner: &str, first: f64, second: f64) -> Value {
        let row = |id: &str| {
            let rubric_winner = if first == second {
                "tie"
            } else if first > second {
                "arm-1"
            } else {
                "arm-2"
            };
            json!({"rubric_id": id, "arm_1_score": first, "arm_2_score": second,
                   "winner": rubric_winner, "rationale": "r"})
        };
        json!({"task_valid": true, "task_invalid_reason": null, "winner": winner,
               "rationale": "because", "rubrics": [row("judge.scope"), row("judge.verification")]})
    }

    fn plan(
        client: &Scripted,
        resolve: ResolveRevision,
        check: Option<CheckPlan>,
    ) -> Result<TaskMaterialPlan> {
        plan_task_materials(
            client,
            &Planning {
                author: &author(),
                coaching_digest: "# Coaching Digest",
                workspace_digest: "sha256:seed",
                workspace: &workspace(3),
                resolve_revision: resolve,
                sandbox_executables: &["python".into()],
                check_plan: check,
            },
        )
    }

    const SHA: &str = "abcdef0123456789abcdef0123456789abcdef01";

    #[test]
    fn planner_pins_head_and_is_told_executables_and_limits() {
        let client = Scripted::new(vec![plan_answer("https://github.com/a/b.git")]);
        let found = plan(&client, &|_| Ok(SHA.into()), None).unwrap();
        assert_eq!(found.materials[0].revision, SHA);
        let calls = client.calls.lock().unwrap();
        let payload: Value = serde_json::from_str(&calls[0][1].content).unwrap();
        assert_eq!(payload["sandbox_executables"], json!(["python"]));
        assert_eq!(
            payload["workspace_limits"],
            json!({"max_files": 10000, "max_file_bytes": 16777216})
        );
        assert_eq!(
            payload["workspace_summary"]["extensions"],
            json!({".py": 3})
        );
    }

    #[test]
    fn planner_replaces_inaccessible_and_unpreparable_repositories() {
        let client = Scripted::new(vec![
            plan_answer("https://github.com/private/x.git"),
            plan_answer("https://github.com/huge/y.git"),
            plan_answer("https://github.com/good/z.git"),
        ]);
        let resolve = |url: &str| {
            if url.contains("private") {
                Err("auth required".to_string())
            } else {
                Ok(SHA.to_string())
            }
        };
        let check = |plan: &TaskMaterialPlan| {
            if plan.materials[0].url.contains("huge") {
                Err("workspace snapshot exceeds the maximum file count".to_string())
            } else {
                Ok(())
            }
        };
        let found = plan(&client, &resolve, Some(&check)).unwrap();
        assert_eq!(found.materials[0].url, "https://github.com/good/z.git");
        let calls = client.calls.lock().unwrap();
        assert_eq!(
            calls[1][3].content,
            "The selected repository could not be accessed anonymously. Rejected URLs: \
             https://github.com/private/x.git. Return a complete replacement plan using different \
             public-only resources for a fresh analogous task. Do not repeat a rejected URL."
        );
        assert!(calls[2][5].content.starts_with(
            "The selected repository could not be prepared: workspace snapshot exceeds the maximum file count. Rejected URLs: https://github.com/private/x.git, https://github.com/huge/y.git."
        ));
    }

    #[test]
    fn planner_reports_rejected_urls_after_three_attempts() {
        let client = Scripted::new(vec![plan_answer("https://github.com/p/x.git"); 3]);
        let error = plan(&client, &|_| Err("denied".into()), None).unwrap_err();
        assert_eq!(
            error,
            Failure::Error(
                "could not select usable public material after 3 attempts; rejected: \
                 https://github.com/p/x.git; last error: repository was already rejected"
                    .into()
            )
        );
    }

    fn author_with(
        client: &Scripted,
        initial: &WorkspaceSnapshot,
        executables: &[String],
    ) -> Result<AuthoredTask> {
        let plan = TaskMaterialPlan::new(SetupMode::AgentBootstrap, vec![]).unwrap();
        author_task(
            client,
            &Authoring {
                author: &author(),
                coaching_digest: "# Coaching Digest",
                material_plan: &plan,
                workspace_digest: "sha256:w",
                workspace: initial,
                initial_workspace: initial,
                sandbox_executables: executables,
            },
        )
    }

    #[test]
    fn author_corrects_one_task_then_returns_a_second_invalid_one() {
        let initial = workspace(2);
        let client = Scripted::new(vec![
            task_answer("missing.py", "python"),
            task_answer("task/src/f0001.py", "python"),
        ]);
        let task = author_with(&client, &initial, &[]).unwrap();
        assert_eq!(task.required_files, ["task/src/f0001.py"]);
        assert_eq!(
            (task.author_model.as_str(), task.author_backend.as_str()),
            ("claude-sonnet-5", "cli")
        );
        let calls = client.calls.lock().unwrap();
        assert!(calls[1][3].content.starts_with(
            "The previous task failed deterministic workspace validation: prepared workspace is missing required files: missing.py."
        ));
        drop(calls);
        let client = Scripted::new(vec![task_answer("task/src/f0001.py", "node"); 2]);
        let task = author_with(&client, &initial, &["python".into()]).unwrap();
        assert_eq!(task.required_executables, ["node"]);
        assert_eq!(client.calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn author_asks_again_after_a_reply_with_no_json_object() {
        // run-60bffe04: the Devin author asked to run `ls task/src/tomli && grep ...`, the
        // deny-all config refused, `devin -p` ended the turn with no answer, and the empty
        // parse failed the A/B check as "task author response has an invalid shape".
        let initial = workspace(2);
        let client = Scripted::new(vec![json!({}), task_answer("task/src/f0001.py", "python")]);
        let task = author_with(&client, &initial, &[]).unwrap();
        assert_eq!(task.required_files, ["task/src/f0001.py"]);
        let calls = client.calls.lock().unwrap();
        assert_eq!(calls[1].len(), 3);
        assert!(calls[1][2].content.starts_with(
            "The previous reply was not a usable task: task author response has no JSON object. \
             You have no tools;"
        ));
        drop(calls);
        let client = Scripted::new(vec![json!({}), json!({"prompt": "x"})]);
        assert_eq!(
            author_with(&client, &initial, &[]).unwrap_err(),
            Failure::Error("task author response has an invalid shape".into())
        );
    }

    #[test]
    fn author_rejects_repeated_items_the_provider_schema_no_longer_forbids() {
        // Strict provider schemas drop `uniqueItems`, so uniqueness is checked here.
        let mut answer = task_answer("task/src/f0001.py", "python");
        answer["judging_criteria"] = json!(["Fixed.", "Fixed."]);
        let client = Scripted::new(vec![answer]);
        let error = author_with(&client, &workspace(2), &[]).unwrap_err();
        assert_eq!(
            error,
            Failure::Error("judging criteria must be unique".into())
        );
    }

    #[test]
    fn author_budget_fits_a_full_task_after_gpt_oss_reasoning() {
        let client = Scripted::new(vec![task_answer("task/src/f0001.py", "python")]);
        author_with(&client, &workspace(2), &[]).unwrap();
        assert_eq!(*client.max_tokens.lock().unwrap(), [4_096]);
    }

    #[test]
    fn a_large_context_author_sees_paths_past_the_first_64() {
        let client = Scripted::new(vec![task_answer("task/src/f0001.py", "python")]);
        author_with(&client, &workspace(300), &[]).unwrap();
        let payload: Value =
            serde_json::from_str(&client.calls.lock().unwrap()[0][1].content).unwrap();
        assert_eq!(payload["workspace_manifest"].as_array().unwrap().len(), 300);
        assert_eq!(payload["workspace_manifest_truncated"], false);
        let mut small = author();
        small["max_input_tokens"] = json!(8_000);
        let budget_paths = |author: &Value| workspace_manifest(&workspace(300), author).unwrap();
        assert_eq!(
            budget_paths(&small),
            (
                (0..64).map(|i| format!("task/src/f{i:04}.py")).collect(),
                true
            )
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn judging<'a>(
        task: &'a AuthoredTask,
        baseline: &'a ArmResult,
        candidate: &'a ArmResult,
        rubrics: &'a [Rubric],
        judge: &'a Value,
        order: (Arm, Arm),
        paths: &'a [String],
        contents: &'a [String],
    ) -> Judging<'a> {
        Judging {
            judge,
            task,
            baseline,
            candidate,
            rubrics,
            order,
            instruction_paths: paths,
            instruction_contents: contents,
        }
    }

    #[test]
    fn judge_unblinds_scores_reorders_rubrics_and_keeps_integer_usage() {
        let (task, baseline, candidate, rubrics, judge) = (
            task(),
            arm(Arm::Baseline),
            arm(Arm::Candidate),
            rubrics(),
            author(),
        );
        let client = Scripted::new(vec![verdict_answer("arm-1", 1.0, 0.5)]);
        let verdict = judge_pair(
            &client,
            &judging(
                &task,
                &baseline,
                &candidate,
                &rubrics,
                &judge,
                (Arm::Candidate, Arm::Baseline),
                &[],
                &[],
            ),
        )
        .unwrap();
        assert_eq!(verdict.winner, Winner::Candidate);
        assert_eq!(
            (
                verdict.candidate_label.as_str(),
                verdict.baseline_label.as_str()
            ),
            ("arm-1", "arm-2")
        );
        let ids: Vec<&str> = verdict
            .rubrics
            .iter()
            .map(|r| r.rubric_id.as_str())
            .collect();
        assert_eq!(ids, ["judge.verification", "judge.scope"]);
        assert_eq!(
            (
                verdict.rubrics[0].candidate_score,
                verdict.rubrics[0].baseline_score
            ),
            (1.0, 0.5)
        );
        assert_eq!(
            verdict.usage,
            BTreeMap::from([("input_tokens".into(), 10), ("output_tokens".into(), 2)])
        );
    }

    #[test]
    fn judge_redacts_instruction_paths_and_text_even_in_other_diffs() {
        let (task, rubrics, judge) = (task(), rubrics(), author());
        let mut candidate = arm(Arm::Candidate);
        candidate.transcript = "Read AGENTS.md: Always run the focused tests first.\n".into();
        candidate.artifact_changes[0].diff = "+Always run the focused tests first.\n".into();
        let baseline = arm(Arm::Baseline);
        let paths = vec!["repo/AGENTS.md".to_string()];
        let contents = vec!["Always run the focused tests first.\n".to_string()];
        let client = Scripted::new(vec![verdict_answer("tie", 0.5, 0.5)]);
        judge_pair(
            &client,
            &judging(
                &task,
                &baseline,
                &candidate,
                &rubrics,
                &judge,
                (Arm::Baseline, Arm::Candidate),
                &paths,
                &contents,
            ),
        )
        .unwrap();
        let sent = &client.calls.lock().unwrap()[0][1].content;
        assert!(
            !sent.contains("Always run") && !sent.contains("AGENTS.md"),
            "{sent}"
        );
        assert!(sent.contains(REDACTED));
    }

    #[test]
    fn judge_shrinks_evidence_to_fit_and_refuses_what_cannot() {
        let (task, rubrics) = (task(), rubrics());
        let mut baseline = arm(Arm::Baseline);
        baseline.transcript = "word ".repeat(40_000);
        let candidate = arm(Arm::Candidate);
        let mut judge = author();
        judge["max_input_tokens"] = json!(12_000);
        let client = Scripted::new(vec![verdict_answer("tie", 0.5, 0.5)]);
        judge_pair(
            &client,
            &judging(
                &task,
                &baseline,
                &candidate,
                &rubrics,
                &judge,
                (Arm::Baseline, Arm::Candidate),
                &[],
                &[],
            ),
        )
        .unwrap();
        let sent: Value =
            serde_json::from_str(&client.calls.lock().unwrap()[0][1].content).unwrap();
        let shown = sent["arm-1"]["transcript"].as_str().unwrap().len();
        assert!((1_000..100_000).contains(&shown), "{shown}");
        judge["max_input_tokens"] = json!(4_000);
        let error = judge_pair(
            &client,
            &judging(
                &task,
                &baseline,
                &candidate,
                &rubrics,
                &judge,
                (Arm::Baseline, Arm::Candidate),
                &[],
                &[],
            ),
        )
        .unwrap_err();
        assert_eq!(
            error,
            Failure::Error("paired judge evidence cannot fit the configured model context".into())
        );
    }

    #[test]
    fn judge_refuses_mismatched_rubrics_and_invalid_winners() {
        let (task, baseline, candidate, rubrics, judge) = (
            task(),
            arm(Arm::Baseline),
            arm(Arm::Candidate),
            rubrics(),
            author(),
        );
        let mut missing = verdict_answer("arm-1", 1.0, 0.5);
        missing["rubrics"].as_array_mut().unwrap().pop();
        let mut bad_winner = verdict_answer("arm-1", 1.0, 0.5);
        bad_winner["winner"] = json!("A");
        for (answer, message) in [
            (
                missing,
                "paired verdict rubrics do not match configured rubrics",
            ),
            (bad_winner, "paired judge returned an invalid winner"),
        ] {
            let client = Scripted::new(vec![answer]);
            let error = judge_pair(
                &client,
                &judging(
                    &task,
                    &baseline,
                    &candidate,
                    &rubrics,
                    &judge,
                    (Arm::Baseline, Arm::Candidate),
                    &[],
                    &[],
                ),
            )
            .unwrap_err();
            assert_eq!(error, Failure::Error(message.into()));
        }
    }

    #[test]
    fn schemas_carry_canonical_examples() {
        assert_eq!(material_plan_schema().examples.len(), 2);
        assert_eq!(task_schema().examples.len(), 1);
        let schema = judge_schema(&rubrics());
        assert_eq!(schema.schema["properties"]["rubrics"]["minItems"], 2);
        assert_eq!(schema.examples[1]["rubrics"][0]["winner"], "tie");
    }
}
