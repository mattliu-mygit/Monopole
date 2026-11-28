//! The judge's deterministic view of one turn's raw evidence (`judges/windowing.py`
//! `render_raw_turn` and `compact_tool_text`). Its text is hashed into plan digests and counted
//! for capacity, so it must match Python's byte for byte; lengths and slices count characters,
//! as Python's do.

use std::collections::HashSet;
use std::sync::LazyLock;

use monopole_ces::canonical_json::{Style, dumps};
use monopole_ces::sessions::{ToolSpan, TurnSpan};
use monopole_ces::time::DateTime;
use regex::Regex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const TOOL_TEXT_LIMIT: usize = 12_000;
const HEAD_CHARACTERS: usize = 3_500;
const TAIL_CHARACTERS: usize = 3_500;
const DIAGNOSTIC_CHARACTERS: usize = 3_500;

static DIAGNOSTIC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)traceback|exception|error|failed|failure|warning|assert|exit(?:ed)?\s*(?:code|status)?",
    )
    .expect("a valid pattern")
});

/// `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
fn value(value: Value) -> String {
    const STYLE: Style = Style {
        sort_keys: true,
        ensure_ascii: false,
        indent: None,
        compact: true,
    };
    dumps(&value, &STYLE)
}

fn timestamp(value: Option<DateTime>) -> Value {
    value.map_or(Value::Null, |value| json!(value.isoformat()))
}

fn chars(text: &str) -> usize {
    text.chars().count()
}

/// The text from character `start` to character `end`.
fn slice(text: &str, start: usize, end: usize) -> String {
    text.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

/// Python's `str.strip()`: Unicode whitespace from both ends.
fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn diagnostic_excerpts(text: &str, max_characters: usize) -> String {
    let mut excerpts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut used = 0;
    for found in DIAGNOSTIC.find_iter(text) {
        let line_start = text[..found.start()].rfind('\n').map_or(0, |at| at + 1);
        let line_end = text[found.end()..]
            .find('\n')
            .map_or(text.len(), |at| found.end() + at);
        let mut line = strip(&text[line_start..line_end]).to_string();
        if chars(&line) > 500 {
            let relative = chars(&text[line_start..found.start()]);
            let start = relative.saturating_sub(200);
            line = slice(&line, start, start + 500);
        }
        if line.is_empty() || seen.contains(&line) {
            continue;
        }
        let addition = chars(&line) + usize::from(!excerpts.is_empty());
        if used + addition > max_characters {
            break;
        }
        seen.insert(line.clone());
        excerpts.push(line);
        used += addition;
    }
    excerpts.join("\n")
}

/// A deterministic bounded judge view of one tool input or result.
pub fn compact_tool_text(text: &str) -> String {
    let length = chars(text);
    if length <= TOOL_TEXT_LIMIT {
        return text.to_string();
    }
    let head = slice(text, 0, HEAD_CHARACTERS);
    let tail = slice(text, length - TAIL_CHARACTERS, length);
    let middle = slice(text, HEAD_CHARACTERS, length - TAIL_CHARACTERS);
    let diagnostics = diagnostic_excerpts(&middle, DIAGNOSTIC_CHARACTERS);
    let marker = format!(
        "[... compacted tool text; original_chars={length}; middle_chars={}; sha256={} ...]",
        chars(&middle),
        hex::encode(Sha256::digest(text.as_bytes()))
    );
    let mut sections = vec![head, marker];
    if !diagnostics.is_empty() {
        sections.extend([
            "[diagnostic excerpts]".to_string(),
            diagnostics,
            "[/diagnostic excerpts]".to_string(),
        ]);
    }
    sections.push(tail.clone());
    let compacted = sections.join("\n");
    if chars(&compacted) > TOOL_TEXT_LIMIT {
        return slice(&compacted, 0, TOOL_TEXT_LIMIT - TAIL_CHARACTERS) + &tail;
    }
    compacted
}

fn render_tool(tool: &ToolSpan, indent: &str) -> Vec<String> {
    vec![
        format!("{indent}Tool [evidence_id={}]", tool.span_id),
        format!("{indent}  name: {}", value(json!(tool.tool_name))),
        format!("{indent}  status: {}", value(json!(tool.status_code))),
        format!(
            "{indent}  started_at: {}",
            value(timestamp(Some(tool.started_at)))
        ),
        format!("{indent}  ended_at: {}", value(timestamp(tool.ended_at))),
        format!(
            "{indent}  arguments: {}",
            value(json!(compact_tool_text(&tool.arguments)))
        ),
        format!(
            "{indent}  result: {}",
            value(json!(compact_tool_text(&tool.result)))
        ),
    ]
}

/// All captured turn evidence, rendered deterministically without model identity.
pub fn render_raw_turn(turn: &TurnSpan, position: usize) -> String {
    let mut lines = vec![
        format!("## Turn {position} [evidence_id={}]", turn.trace_id),
        format!("trace_id: {}", value(json!(turn.trace_id))),
        format!("conversation_id: {}", value(json!(turn.conversation_id))),
        format!("status: {}", value(json!(turn.status_code))),
        format!("started_at: {}", value(timestamp(Some(turn.started_at)))),
        format!("ended_at: {}", value(timestamp(turn.ended_at))),
        format!("input_tokens: {}", turn.input_tokens),
        format!("output_tokens: {}", turn.output_tokens),
        format!("cache_read_tokens: {}", turn.cache_read_tokens),
        format!("config_version: {}", value(json!(turn.config_version))),
        format!("git_branch: {}", value(json!(turn.git_branch))),
        format!("effort_level: {}", value(json!(turn.effort_level))),
        format!("session_id: {}", value(json!(turn.session_id))),
        format!("steering_count: {}", turn.steering_count),
        format!("denial_count: {}", turn.denial_count),
        format!("tool_error_count: {}", turn.tool_error_count),
        format!("user_input: {}", value(json!(turn.user_input))),
        format!("assistant_output: {}", value(json!(turn.assistant_output))),
        format!("events ({}):", turn.events.len()),
    ];
    for (index, event) in turn.events.iter().enumerate() {
        lines.extend([
            format!("  Event {}", index + 1),
            format!("    name: {}", value(json!(event.name))),
            format!("    timestamp: {}", value(timestamp(event.timestamp))),
        ]);
    }
    lines.push(format!("chat_spans ({}):", turn.chat_spans.len()));
    for chat in &turn.chat_spans {
        lines.extend([
            format!("  Chat [evidence_id={}]", chat.span_id),
            format!("    input_tokens: {}", chat.input_tokens),
            format!("    output_tokens: {}", chat.output_tokens),
            format!("    cache_read_tokens: {}", chat.cache_read_tokens),
            format!("    cache_creation_tokens: {}", chat.cache_creation_tokens),
            format!("    finish_reason: {}", value(json!(chat.finish_reason))),
        ]);
    }
    lines.push(format!("tool_calls ({}):", turn.tool_calls.len()));
    for tool in &turn.tool_calls {
        lines.extend(render_tool(tool, "  "));
    }
    lines.push(format!("subagents ({}):", turn.subagents.len()));
    for subagent in &turn.subagents {
        lines.extend([
            format!("  Subagent [evidence_id={}]", subagent.span_id),
            format!("    agent_type: {}", value(json!(subagent.agent_type))),
            format!(
                "    internal_tool_calls_omitted: {}",
                subagent.tool_call_count()
            ),
        ]);
    }
    lines.join("\n")
}
