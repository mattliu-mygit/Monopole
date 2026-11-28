//! The terminal commands `inspect`, `analyze`, and `reflect` (`cli.py`). Each prints what the
//! Python command printed; `analyze` shares its formatters with the `trends` and `insights`
//! actions.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;

use monopole_ces::canonical_json::python_float_repr;
use monopole_ces::catalog::Catalog;
use monopole_ces::reads::SubagentCounts;
use monopole_ces::sessions::SessionView;
use monopole_eval::difflib::{SequenceMatcher, splitlines_keepends};
use monopole_eval::patterns::{
    coaching_digest, eligible, percent, record_coaching_digest, short_history, short_history_text,
    stat_leaderboard, trends,
};
use monopole_eval::queries::{Ordered, Queries, QueryScorer, QueryState, SessionSuccess};
use monopole_eval::scorers::py;
use serde_json::{Value, json};

use crate::analysis::{Insights, insight_report, render};
use crate::catalog::{model_catalog, which};
use crate::ces::with_ces;
use crate::failure::{Failure, Result, configuration};
use crate::targets::Registry;

/// Dimensions `analyze --segments` can group sessions by, each a `dim.<field>` session Score.
pub const SEGMENT_FIELDS: [&str; 3] = ["repo", "git_branch", "day"];

/// Python's `repr` of a JSON value, as `str` of a list or dict shows its items.
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) if n.is_f64() => python_float_repr(n.as_f64().unwrap_or_default()),
        Value::Number(n) => n.to_string(),
        Value::String(text) => py::repr(text),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py::repr(k), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `str` of a JSON value.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_repr(other),
    }
}

/// Python's `f"{text:Ns}"`: padded on the right to `width` characters.
fn pad(text: &str, width: usize) -> String {
    let count = text.chars().count();
    format!("{text}{}", " ".repeat(width.saturating_sub(count)))
}

/// Python's `f"{value:,.Nf}"`.
fn grouped(value: f64, decimals: usize) -> String {
    let text = format!("{value:.decimals$}");
    let (sign, digits) = text
        .strip_prefix('-')
        .map_or(("", text.as_str()), |rest| ("-", rest));
    let (whole, fraction) = digits.split_once('.').map_or((digits, ""), |(w, f)| (w, f));
    let mut out = String::new();
    for (index, digit) in whole.chars().enumerate() {
        if index > 0 && (whole.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    if fraction.is_empty() {
        format!("{sign}{out}")
    } else {
        format!("{sign}{out}.{fraction}")
    }
}

// ---- inspect -------------------------------------------------------------------------------

fn print_scores(out: &mut String, catalog: &Catalog, rows: &[Value]) {
    let names = catalog.by_scorer_id();
    let mut values: Vec<(String, Value)> = Vec::new();
    let mut details: HashMap<String, Value> = HashMap::new();
    for row in rows {
        let scorer_id = row["scorer_id"].as_str().unwrap_or_default().to_string();
        let (name, is_details) = names.get(&scorer_id).cloned().unwrap_or((scorer_id, false));
        let value = row.get("value").cloned().unwrap_or(Value::Null);
        if is_details {
            details.insert(name, value);
        } else {
            match values.iter_mut().find(|(n, _)| *n == name) {
                Some(slot) => slot.1 = value,
                None => values.push((name, value)),
            }
        }
    }
    if values.is_empty() {
        out.push_str("    (no scores)\n");
    }
    values.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, value) in values {
        let extra = details
            .get(&name)
            .filter(|e| py::truthy(e))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let reason = match extra.get("reason") {
            Some(reason) if py::truthy(reason) => format!("  \"{}\"", py_str(reason)),
            _ => String::new(),
        };
        let tags = extra.get("tags").cloned().unwrap_or_else(|| json!([]));
        let _ = writeln!(
            out,
            "    {}  rating={}  tags={}{reason}",
            pad(&name, 30),
            py_str(&value),
            py_str(&tags)
        );
    }
}

fn print_session(
    out: &mut String,
    catalog: &Catalog,
    session: &SessionView,
    turn_rows: &HashMap<String, Vec<Value>>,
    session_rows: &[Value],
    show_scores: bool,
) {
    let tokens: i64 = session
        .turns
        .iter()
        .map(|t| t.input_tokens + t.output_tokens)
        .sum();
    let _ = writeln!(out, "Session {}", session.conversation_id);
    let _ = writeln!(out, "  Turns: {}", session.turns.len());
    let _ = writeln!(out, "  Tokens: {tokens}");
    if show_scores {
        out.push_str("  Session scores:\n");
        print_scores(out, catalog, session_rows);
    }
    for (i, t) in session.turns.iter().enumerate() {
        let _ = writeln!(
            out,
            "  [{i}] {}  status={} steer={} deny={} err={} tools={} subagents={} role={}",
            t.trace_id.chars().take(12).collect::<String>(),
            t.status_code,
            t.steering_count,
            t.denial_count,
            t.tool_error_count,
            t.tool_calls.len(),
            t.subagents.len(),
            t.trace_role
        );
        if show_scores {
            print_scores(out, catalog, turn_rows.get(&t.trace_id).map_or(&[], |r| r));
        }
    }
}

/// `inspect`; returns the exit code.
pub fn inspect(recent: Option<usize>, session: Option<&str>, scores: bool) -> Result<i32> {
    let session = session.filter(|s| !s.is_empty());
    if session.is_none() && recent.unwrap_or(0) == 0 {
        println!("Specify --recent N or --session SESSION_TRAJECTORY_ID");
        return Ok(1);
    }
    let text = with_ces(|connection| {
        let reads = connection.reads();
        let ids = match session {
            Some(id) => vec![id.to_string()],
            None => reads.find_sessions(None, None, recent)?,
        };
        // The listing shows each turn's subagent count, so counts stand in for their Cases.
        let counts = SubagentCounts::default();
        let mut sessions = Vec::new();
        for id in &ids {
            if let Some(found) = reads.session_or_none(id, Some(&counts))? {
                sessions.push(found);
            }
        }
        let session_rows = if scores {
            reads.session_scores(&ids, false)?
        } else {
            HashMap::new()
        };
        let mut out = String::new();
        for session in &sessions {
            let turn_rows = if scores {
                reads.turn_scores(&session.conversation_id, true)?
            } else {
                HashMap::new()
            };
            print_session(
                &mut out,
                &connection.catalog,
                session,
                &turn_rows,
                session_rows
                    .get(&session.conversation_id)
                    .map_or(&[], |r| r),
                scores,
            );
        }
        Ok(out)
    })?;
    print!("{text}");
    Ok(0)
}

// ---- analyze -------------------------------------------------------------------------------

pub struct Analyze {
    pub limit: usize,
    pub ab: bool,
    pub trends: bool,
    pub coaching: bool,
    pub subagents: bool,
    pub judges: bool,
    pub segments: Option<String>,
}

/// Measurements the summary divides by successes, with their units and decimals.
const PER_SUCCESS: [(&str, &str, usize, bool); 3] = [
    ("measure.tokens", "tokens", 0, true),
    ("measure.turns", "turns", 1, false),
    ("measure.duration_s", "s", 0, true),
];

fn print_success(out: &mut String, success: &Ordered<SessionSuccess>) {
    out.push_str(
        "\nSession success by config (a session succeeds when its last test run passed; per \
         success is what every session that ran tests spent, over the successes):\n\n",
    );
    let mut configs: Vec<&(String, SessionSuccess)> = success.0.iter().collect();
    configs.sort_by(|a, b| a.0.cmp(&b.0));
    for (config, found) in configs {
        let Some(rate) = found.rate() else {
            let _ = writeln!(
                out,
                "  Config: {config}  no session ran tests ({} sessions)",
                found.untested
            );
            continue;
        };
        let (lo, hi) = found.ci();
        let tested = found.passed + found.failed;
        let _ = writeln!(
            out,
            "  Config: {config}  success {} ({} of {tested}, CI {}–{})  no test run: {}",
            percent(rate),
            found.passed,
            percent(lo),
            percent(hi),
            found.untested
        );
        let spend: Vec<String> = PER_SUCCESS
            .iter()
            .filter_map(|(measure, unit, decimals, thousands)| {
                let value = found.per_success(measure)?;
                let shown = if *thousands {
                    grouped(value, *decimals)
                } else {
                    format!("{value:.decimals$}")
                };
                Some(format!("{shown} {unit}"))
            })
            .collect();
        let _ = writeln!(
            out,
            "    per success: {}",
            if spend.is_empty() {
                "no success yet".to_string()
            } else {
                spend.join(", ")
            }
        );
    }
    out.push('\n');
}

fn score_analysis(
    out: &mut String,
    q: &Queries,
    args: &Analyze,
    digest: bool,
    session_scorers: &dyn Fn() -> Result<Vec<QueryScorer>>,
) -> Result<()> {
    // Summaries, the A/B leaderboard, and session and turn trends come from CES queries over
    // every Score; coaching examples from the Scores on the newest `--limit` turns.
    let summary = args.ab || digest;
    let scorers = session_scorers()?;
    let mut stats = q.config_stats(&scorers)?;
    let success = if summary {
        Some(q.session_success_by_config()?)
    } else {
        None
    };
    if args.trends || digest {
        stats.days = Some(q.session_day_stats(&scorers)?);
        let Some(turn_days) = q.turn_day_stats()? else {
            return Err(crate::scoring::dataset_without_day(true));
        };
        stats.turn_days = Some(turn_days);
    }
    let feedback = if digest {
        q.reads.read_all_scores(Some(args.limit), false)?
    } else {
        Vec::new()
    };
    if stats.by_config.is_empty() && feedback.is_empty() {
        out.push_str("No scored feedback found.\n");
        return Ok(());
    }
    if let Some(success) = success.filter(|s| !s.is_empty()) {
        print_success(out, &success);
    }
    if args.ab {
        let results = stat_leaderboard(&stats);
        if results.is_empty() {
            out.push_str("No A/B data (no Scores found).\n");
        } else {
            let _ = writeln!(
                out,
                "\nA/B Leaderboard ({} config versions):\n",
                results.len()
            );
            for r in &results {
                let _ = writeln!(
                    out,
                    "  Config: {}  ({} evaluated targets)",
                    r.config_version, r.evaluated_target_count
                );
                let mut scores: Vec<_> = r.scores.0.iter().collect();
                scores.sort_by(|a, b| a.0.cmp(&b.0));
                for (scorer, s) in scores {
                    let (lo, hi) = s.ci;
                    let flag = if s.confident() { "" } else { "  ⚠ low n" };
                    match s.pass_rate() {
                        Some(rate) => {
                            let _ = writeln!(
                                out,
                                "    {} {} pass  (n={}, CI {}–{}){flag}",
                                pad(scorer, 35),
                                percent(rate),
                                s.count,
                                percent(lo),
                                percent(hi)
                            );
                        }
                        None => {
                            let bound = if s.conservative { ", conservative" } else { "" };
                            let _ = writeln!(
                                out,
                                "    {} mean={:.2}  (n={}, CI {lo:.2}–{hi:.2}{bound}){flag}",
                                pad(scorer, 35),
                                s.mean,
                                s.count
                            );
                        }
                    }
                }
                out.push('\n');
            }
        }
    }
    if args.trends {
        let regressions = trends(&stats);
        if regressions.is_empty() {
            out.push_str("No significant trends detected.\n");
        } else {
            let _ = writeln!(out, "\nTrends ({} detected):\n", regressions.len());
            for r in &regressions {
                let arrow = if r.regression { "↓" } else { "↑" };
                let mark = if r.significant { "" } else { "  (tentative)" };
                let _ = writeln!(
                    out,
                    "  {arrow} {} {:.2} → {:.2} ({:+.2}, n={}){mark}",
                    pad(&r.scorer, 35),
                    r.older_mean,
                    r.recent_mean,
                    r.delta,
                    r.sample_count
                );
            }
        }
        for scorer in short_history(&stats) {
            let _ = writeln!(out, "  {} {}", pad(&scorer, 37), short_history_text());
        }
    }
    if digest {
        let _ = writeln!(out, "{}", coaching_digest(&feedback, &stats));
    }
    Ok(())
}

/// `analyze`; returns the exit code.
pub fn analyze(args: &Analyze) -> Result<i32> {
    let insights = args.subagents || args.judges || args.segments.is_some();
    let digest = args.coaching || !(args.ab || args.trends || insights);
    let text = with_ces(|connection| {
        let q = Queries {
            reads: connection.reads(),
            state: Mutex::new(QueryState::default()),
        };
        // One read of the Scorers the sessions Evaluation selects, which is a PATCH.
        let cell: std::cell::OnceCell<Vec<QueryScorer>> = std::cell::OnceCell::new();
        let session_scorers = || -> Result<Vec<QueryScorer>> {
            if let Some(found) = cell.get() {
                return Ok(found.clone());
            }
            let found = q.session_scorers()?;
            Ok(cell.get_or_init(|| found).clone())
        };
        let mut out = String::new();
        if args.ab || args.trends || digest {
            score_analysis(&mut out, &q, args, digest, &session_scorers)?;
        }
        if insights {
            let asked = Insights {
                subagents: args.subagents,
                judges: args.judges,
                segments: args.segments.as_deref(),
            };
            let (tables, notes) = insight_report(&q, &asked, &session_scorers)?;
            let _ = writeln!(out, "{}", render(&tables, &notes));
        }
        Ok(out)
    })?;
    print!("{text}");
    Ok(0)
}

// ---- reflect -------------------------------------------------------------------------------

pub struct Reflect {
    pub limit: usize,
    pub model: Option<String>,
    pub proposal_evaluator_model: Option<String>,
    pub candidate_budget: i64,
    pub target_registry: String,
    pub entity: Option<String>,
    pub project: Option<String>,
}

fn find_model<'a>(catalog: &'a Value, id: &str) -> Option<&'a Value> {
    catalog["available_models"]
        .as_array()?
        .iter()
        .find(|m| m["id"] == json!(id))
}

fn supports(model: &Value, role: &str) -> bool {
    model["supported_roles"]
        .as_array()
        .is_some_and(|roles| roles.contains(&json!(role)))
}

/// The writer and evaluator, each resolved through the model catalog
/// (`_resolve_reflection_models`).
fn reflection_models(args: &Reflect) -> Result<(Value, Value)> {
    let path = std::env::var("PATH").unwrap_or_default();
    let catalog = model_catalog(|executable| which(executable, &path));
    let writer_id = args.model.clone().or_else(|| {
        catalog["recommended_proposal_model"]
            .as_str()
            .map(str::to_string)
    });
    let writer = writer_id
        .as_deref()
        .and_then(|id| find_model(&catalog, id))
        .filter(|m| supports(m, "proposal_writer"));
    let Some(writer) = writer else {
        return Err(configuration(format!(
            "Unknown or unavailable proposal model: {}",
            writer_id.as_deref().unwrap_or("None")
        )));
    };
    let evaluator_id = args.proposal_evaluator_model.clone().or_else(|| {
        catalog["proposal_evaluator_preferences"][0]
            .as_str()
            .map(str::to_string)
    });
    let Some(evaluator_id) = evaluator_id else {
        return Err(configuration("Model catalog has no proposal evaluator"));
    };
    let Some(evaluator) = find_model(&catalog, &evaluator_id) else {
        return Err(configuration(format!(
            "Unknown proposal evaluator: {evaluator_id}"
        )));
    };
    if !supports(evaluator, "proposal_evaluator") {
        return Err(configuration(format!(
            "Model {evaluator_id} does not support proposal evaluation"
        )));
    }
    Ok((writer.clone(), evaluator.clone()))
}

/// `difflib.unified_diff`'s lines, each ending in a newline (`_render_bundle_diff` adds one to
/// a last line without).
fn diff_lines(before: &str, after: &str, fromfile: &str, tofile: &str) -> String {
    let (a, b) = (splitlines_keepends(before), splitlines_keepends(after));
    let mut lines: Vec<String> = Vec::new();
    for group in SequenceMatcher::new(&a, &b).grouped_opcodes(3) {
        if lines.is_empty() {
            lines.push(format!("--- {fromfile}\n"));
            lines.push(format!("+++ {tofile}\n"));
        }
        let (first, last) = (group[0], group[group.len() - 1]);
        lines.push(format!(
            "@@ -{} +{} @@\n",
            monopole_eval::difflib::unified_range(first.1, last.2),
            monopole_eval::difflib::unified_range(first.3, last.4)
        ));
        for (tag, i1, i2, j1, j2) in group {
            if tag == "equal" {
                lines.extend(a[i1..i2].iter().map(|l| format!(" {l}")));
                continue;
            }
            if tag == "replace" || tag == "delete" {
                lines.extend(a[i1..i2].iter().map(|l| format!("-{l}")));
            }
            if tag == "replace" || tag == "insert" {
                lines.extend(b[j1..j2].iter().map(|l| format!("+{l}")));
            }
        }
    }
    lines
        .into_iter()
        .map(|l| if l.ends_with('\n') { l } else { l + "\n" })
        .collect()
}

/// An auditable unified diff for every changed bundle target (`_render_bundle_diff`).
fn bundle_diff(past: &Value, proposed: &Value) -> Result<String> {
    let actions = crate::review::compare(past, proposed).map_err(Failure::Other)?;
    let content = |snapshot: &Value| {
        if snapshot["exists"] == true {
            snapshot["content"].as_str().unwrap_or_default().to_string()
        } else {
            String::new()
        }
    };
    Ok(actions
        .iter()
        .map(|action| {
            diff_lines(
                &content(&action.before),
                &content(&action.after),
                &format!("A/{}", action.locator),
                &format!("B/{}", action.locator),
            )
        })
        .collect())
}

/// `reflect`: a preview-only proposal; returns the exit code.
pub fn reflect(args: &Reflect) -> Result<i32> {
    let records =
        with_ces(|connection| Ok(connection.reads().read_all_scores(Some(args.limit), true)?))?;
    let feedback: Vec<Value> = records.into_iter().filter(eligible).collect();
    if feedback.is_empty() {
        println!("No eligible scored feedback found. Run 'score' or 'judge' first.");
        return Ok(0);
    }
    let coaching = record_coaching_digest(&feedback);
    println!("Current state:");
    println!("{coaching}");
    println!();

    let registry = Registry::load(&args.target_registry).map_err(Failure::Other)?;
    let baseline = registry.capture().map_err(Failure::Other)?;
    let existing: Vec<&str> = baseline["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t["exists"] == true)
        .filter_map(|t| t["locator"].as_str())
        .collect();
    if existing.is_empty() {
        println!("No managed instruction targets found in the configured registry");
        return Ok(2);
    }
    println!(
        "Found {} managed target(s): {}",
        existing.len(),
        existing.join(", ")
    );
    let (writer, evaluator) = reflection_models(args)?;
    println!(
        "Running reflection (proposal_writer={}, proposal_evaluator={}, candidate_budget={})...",
        writer["id"].as_str().unwrap_or_default(),
        evaluator["id"].as_str().unwrap_or_default(),
        args.candidate_budget
    );
    println!();

    let (entity, project) =
        crate::judge::inference_project(args.entity.as_deref(), args.project.as_deref());
    let writer_client = crate::judge::make_client(&writer, &entity, &project)?;
    let evaluator_client = crate::judge::make_client(&evaluator, &entity, &project)?;
    let resolve =
        |locator: &str, create: bool| registry.resolve_locator(locator, create).map(|_| ());
    let record = crate::runs::reflection::engine::run(&crate::runs::reflection::engine::Inputs {
        baseline: &baseline,
        feedback: &feedback,
        coaching_text: &coaching,
        scope_policy: &registry.contract_manifest(),
        writer: &writer,
        evaluator: &evaluator,
        writer_client: writer_client.as_ref(),
        evaluator_client: evaluator_client.as_ref(),
        resolve: &resolve,
        candidate_budget: args.candidate_budget,
        progress: &|_| {},
        cancelled: &|| false,
    })
    .map_err(|error| {
        use crate::runs::reflection::engine::ReflectionError;
        match error {
            ReflectionError::Cancelled => Failure::Other("Reflection was cancelled".into()),
            ReflectionError::Evaluation(text) | ReflectionError::Invalid(text) => {
                Failure::Other(text)
            }
        }
    })?;

    let evaluations = record["evaluations"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let score_of = |target: &str| {
        evaluations
            .iter()
            .find(|e| e["target_id"] == json!(target))
            .and_then(|e| e["score"].as_f64())
    };
    let baseline_score = score_of("baseline").unwrap_or_default();
    let generated: Vec<&Value> = record["attempts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|a| a["status"] == "succeeded" && a["candidate_id"].is_string())
        .collect();
    match record["recommended_candidate_id"].as_str() {
        None => {
            if !generated.is_empty() {
                let noun = if generated.len() == 1 {
                    "candidate"
                } else {
                    "candidates"
                };
                println!("Generated {} {noun}.", generated.len());
            }
            println!(
                "Kept the current baseline because none of the generated candidates scored \
                 higher."
            );
        }
        Some(recommended) => {
            let Some(selected) = generated
                .iter()
                .position(|c| c["candidate_id"] == json!(recommended))
            else {
                return Err(Failure::Other(
                    "Reflection recommendation is missing from its candidates".into(),
                ));
            };
            if generated.len() > 1 {
                println!(
                    "Generated {} candidates, best is #{}:",
                    generated.len(),
                    selected + 1
                );
                for (i, candidate) in generated.iter().enumerate() {
                    let marker = if i == selected { " *" } else { "" };
                    let id = candidate["candidate_id"].as_str().unwrap_or_default();
                    let delta = score_of(id).unwrap_or_default() - baseline_score;
                    println!(
                        "  #{} model={} score_delta={delta:+.3}{marker}",
                        i + 1,
                        candidate["resolved_model"].as_str().unwrap_or_default()
                    );
                }
                println!();
            }
            println!(
                "{}",
                bundle_diff(&record["baseline"], &generated[selected]["bundle"])?
            );
        }
    }
    println!(
        "\nStandalone reflect is preview-only; this proposal is not saved. Start a Run to \
         generate its own proposal for review and promotion."
    );
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_formats() {
        assert_eq!(grouped(1234567.4, 0), "1,234,567");
        assert_eq!(grouped(-1234.56, 0), "-1,235");
        assert_eq!(grouped(999.0, 0), "999");
        assert_eq!(pad("ab", 4), "ab  ");
        assert_eq!(
            py_repr(&json!({"a": [1, 0.5, true, null, "it's"]})),
            r#"{'a': [1, 0.5, True, None, "it's"]}"#
        );
        assert_eq!(py_str(&json!(["x"])), "['x']");
        assert_eq!(py_str(&json!("x")), "x");
    }

    #[test]
    fn diff_lines_end_each_line() {
        assert_eq!(
            diff_lines("a\nb", "a\nc", "A/x", "B/x"),
            "--- A/x\n+++ B/x\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n"
        );
        assert_eq!(diff_lines("same", "same", "A/x", "B/x"), "");
    }
}
