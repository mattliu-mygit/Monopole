//! The `score`, `backfill`, and `monitor` tools (`ces_commands.score`/`backfill`, `cli.monitor`,
//! `alerts.py`, `plugin/tools.py`): deterministic Scores written to CES under one pass, and
//! regression alerts. Each prints, into its tool output, what the Python command printed and
//! logged at warning level, in the same order.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use monopole_ces::canonical_json::{Style, dumps};
use monopole_ces::reads::Reads;
use monopole_ces::score::Score;
use monopole_ces::sessions::{TurnSpan, session_is_evaluable};
use monopole_ces::time::DateTime;
use monopole_eval::patterns::{config_latest, config_regressions, trends};
use monopole_eval::queries::{Queries, QueryState};
use monopole_eval::scorers::outcome::classify_value;
use monopole_eval::scorers::session::{scored_turns, session_dimensions};
use monopole_eval::scorers::{py, score_session, score_trajectory, score_turn};
use serde_json::{Value, json};

use crate::ces::{Connection, ces_settings, with_ces, with_fresh_ces};
use crate::confirm;
use crate::failure::{Failure, Result, refused};
use crate::state::state_dir;

/// The pass every Score of one command is written under: a fresh UUID, or, for tests that
/// compare request bodies with Python's, WEAVE_AGENT_SIGNALS_PASS_ID.
pub fn pass_id() -> String {
    if let Ok(fixed) = std::env::var("WEAVE_AGENT_SIGNALS_PASS_ID")
        && !fixed.is_empty()
    {
        return fixed;
    }
    let mut bytes = [0u8; 16];
    if let Ok(mut random) = std::fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut random, &mut bytes);
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        bytes = (nanos ^ u128::from(std::process::id()) << 64).to_le_bytes();
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex = hex::encode(bytes);
    format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

fn short(id: &str) -> String {
    id.chars().take(12).collect()
}

/// Where a run prints: a tool's buffer, which holds what it printed and logged in order, or
/// the terminal, where logged warnings go to stderr as Python's logging printed them.
enum Out<'a> {
    Buffer(&'a mut String),
    Terminal,
}

impl Out<'_> {
    fn line(&mut self, text: impl AsRef<str>) {
        match self {
            Out::Buffer(buffer) => {
                buffer.push_str(text.as_ref());
                buffer.push('\n');
            }
            Out::Terminal => println!("{}", text.as_ref()),
        }
    }

    /// A line Python logged at warning level.
    fn warn(&mut self, text: impl AsRef<str>) {
        match self {
            Out::Buffer(_) => self.line(text),
            Out::Terminal => eprintln!("{}", text.as_ref()),
        }
    }
}

#[derive(Default)]
struct Stats {
    turns: usize,
    sessions: usize,
    subagents: usize,
    scored: usize,
    written: usize,
    skipped: usize,
    errors: usize,
    bash_commands: usize,
    bash_classified: usize,
    tags: Vec<String>,
}

impl Stats {
    /// Counts the turn's Bash commands, and those the outcome scorers classify. A `command`
    /// that is truthy but not text stops the command, as Python's `.split` on it does.
    fn count_bash(&mut self, turn: &TurnSpan) -> Result<()> {
        for call in turn.tool_calls.iter().filter(|c| c.tool_name == "Bash") {
            self.bash_commands += 1;
            let command = match py::loads(&call.arguments) {
                Some(Value::Object(args)) => args.get("command").cloned().unwrap_or(json!("")),
                _ => continue,
            };
            if py::truthy(&command)
                && classify_value(&command)
                    .map_err(|e| Failure::Exception(format!("AttributeError: {e}")))?
                    .is_some()
            {
                self.bash_classified += 1;
            }
        }
        Ok(())
    }
}

struct Writer<'a> {
    reads: Reads<'a>,
    pass_id: String,
    force: bool,
}

impl Writer<'_> {
    fn write(
        &self,
        stats: &mut Stats,
        kind: &str,
        target: &str,
        scores: &[Score],
        have: &HashSet<String>,
    ) -> std::result::Result<(), String> {
        stats.scored += scores.len();
        let todo: Vec<Score> = scores
            .iter()
            .filter(|s| self.force || !have.contains(&s.scorer))
            .cloned()
            .collect();
        stats.skipped += scores.len() - todo.len();
        self.reads
            .write_scores(&self.pass_id, kind, target, &todo)
            .map_err(|e| e.to_string())?;
        stats.written += todo.len();
        stats.tags.extend(todo.iter().flat_map(|s| s.tags.clone()));
        Ok(())
    }
}

/// Scores each session's turns in the window, then the session, its whole-Trajectory Scores,
/// and each subagent Trajectory below it (`_score_sessions`). Without `force`, a Scorer that
/// already has a Score on its target is skipped, except a whole-Trajectory Scorer whose Score
/// recorded other turns than the Trajectory has now.
fn score_sessions(
    connection: &Connection,
    session_ids: &[String],
    since: DateTime,
    until: Option<DateTime>,
    force: bool,
    limit: Option<usize>,
    out: &mut Out,
) -> Result<Stats> {
    let reads = connection.reads();
    let catalog = &connection.catalog;
    let writer = Writer {
        reads: connection.reads(),
        pass_id: pass_id(),
        force,
    };
    let mut stats = Stats::default();
    let have_sessions = if force {
        HashMap::new()
    } else {
        reads.session_scores(session_ids, true)?
    };
    let none: Vec<Value> = Vec::new();
    for sid in session_ids {
        if limit.is_some_and(|l| stats.turns >= l) {
            break;
        }
        let (session, subagents) = match reads.read_session_tree(sid) {
            Ok(found) => found,
            Err(error) => {
                stats.errors += 1;
                out.warn(format!("Error reading session {}: {error}", short(sid)));
                continue;
            }
        };
        if !session_is_evaluable(&session.turns) {
            continue;
        }
        let have_turns = if force {
            HashMap::new()
        } else {
            match reads.turn_scores(sid, false) {
                Ok(found) => found,
                Err(error) => {
                    out.warn(format!("Could not read existing Scores for {sid}: {error}"));
                    stats.errors += 1;
                    continue;
                }
            }
        };
        for turn in &session.turns {
            if turn.started_at < since || until.is_some_and(|u| turn.started_at > u) {
                continue;
            }
            if limit.is_some_and(|l| stats.turns >= l) {
                break;
            }
            stats.turns += 1;
            stats.count_bash(turn)?;
            let scored = score_turn(turn).and_then(|mut scores| {
                for s in &mut scores {
                    s.stamp(
                        turn.config_version.as_deref(),
                        turn.git_branch.as_deref(),
                        Some(&turn.started_at),
                    );
                }
                let have = catalog.scored(have_turns.get(&turn.trace_id).unwrap_or(&none));
                writer.write(&mut stats, "case", &turn.trace_id, &scores, &have)
            });
            if let Err(error) = scored {
                stats.errors += 1;
                out.warn(format!(
                    "Error scoring turn {}: {error}",
                    short(&turn.trace_id)
                ));
            }
        }
        let dimensions = reads
            .root_case_input(sid)
            .map_err(|e| e.to_string())
            .and_then(|root| session_dimensions(&session, &root));
        let dimensions = match dimensions {
            Ok(found) => found,
            Err(error) => {
                stats.errors += 1;
                out.warn(format!(
                    "Could not read the root Case of {}: {error}",
                    short(sid)
                ));
                continue;
            }
        };
        // The session's Scores, then the whole-Trajectory Scores of it and each subagent, all
        // stamped with the session's config and branch and sliced by the session's dimensions.
        for (index, view) in std::iter::once(&session).chain(&subagents).enumerate() {
            let is_session = index == 0;
            let scored = score_trajectory(view, &dimensions).and_then(|mut whole| {
                let turns = scored_turns(view);
                for s in &mut whole {
                    s.metadata.insert("scored_turns".into(), turns.clone());
                }
                let mut scores = if is_session {
                    score_session(view)?
                } else {
                    Vec::new()
                };
                scores.extend(whole.iter().cloned());
                let run_time = view.turns.first().map(|t| t.started_at);
                for s in &mut scores {
                    s.stamp(
                        session.config_version.as_deref(),
                        session.git_branch.as_deref(),
                        run_time.as_ref(),
                    );
                }
                let tid = &view.conversation_id;
                let rows = have_sessions.get(tid).unwrap_or(&none);
                let recorded = catalog.recorded(rows);
                let changed: HashSet<&String> = whole
                    .iter()
                    .filter(|s| {
                        recorded
                            .get(&s.scorer)
                            .and_then(|d| d.get("scored_turns"))
                            .unwrap_or(&Value::Null)
                            != &turns
                    })
                    .map(|s| &s.scorer)
                    .collect();
                let have: HashSet<String> = catalog
                    .scored(rows)
                    .into_iter()
                    .filter(|s| !changed.contains(s))
                    .collect();
                writer.write(&mut stats, "trajectory", tid, &scores, &have)?;
                Ok(scores.is_empty())
            });
            match scored {
                Ok(_) if is_session => stats.sessions += 1,
                Ok(false) => stats.subagents += 1,
                Ok(true) => {}
                Err(error) => {
                    stats.errors += 1;
                    out.warn(format!(
                        "Error scoring Trajectory {}: {error}",
                        short(&view.conversation_id)
                    ));
                }
            }
        }
    }
    Ok(stats)
}

/// Python's `Counter(tags).most_common(10)` as `k=v` pairs.
fn top_tags(tags: &[String]) -> String {
    let mut counts: Vec<(&String, usize)> = Vec::new();
    for tag in tags {
        match counts.iter_mut().find(|(t, _)| *t == tag) {
            Some(entry) => entry.1 += 1,
            None => counts.push((tag, 1)),
        }
    }
    counts.sort_by_key(|a| std::cmp::Reverse(a.1));
    counts
        .iter()
        .take(10)
        .map(|(t, c)| format!("{t}={c}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn score(since: DateTime, limit: usize, force: bool, out: &mut Out) -> Result<i32> {
    with_fresh_ces(|connection| {
        let ids = connection.reads().find_sessions(Some(since), None, None)?;
        if ids.is_empty() {
            out.line("No turns found.");
            return Ok(0);
        }
        let stats = score_sessions(connection, &ids, since, None, force, Some(limit), out)?;
        out.line(format!(
            "Scored {} turns, {} sessions, {} subagents ({} scores). Wrote {}.",
            stats.turns, stats.sessions, stats.subagents, stats.scored, stats.written
        ));
        if stats.errors > 0 {
            out.line(format!("  Errors: {} (use -v for details)", stats.errors));
        }
        if !stats.tags.is_empty() {
            out.line(format!("  Tags: {}", top_tags(&stats.tags)));
        }
        Ok(i32::from(stats.errors > 0))
    })
}

fn backfill(start: DateTime, end: Option<DateTime>, force: bool, out: &mut Out) -> Result<i32> {
    with_fresh_ces(|connection| {
        let ids = connection.reads().find_sessions(Some(start), end, None)?;
        if ids.is_empty() {
            out.line("No turns found in date range.");
            return Ok(0);
        }
        let stats = score_sessions(connection, &ids, start, end, force, None, out)?;
        let (commands, classified) = (stats.bash_commands, stats.bash_classified);
        let pct = if commands > 0 {
            classified as f64 / commands as f64 * 100.0
        } else {
            0.0
        };
        out.line(format!(
            "Backfilled {} scores across {} turns, {} sessions, {} subagents.",
            stats.written, stats.turns, stats.sessions, stats.subagents
        ));
        if stats.skipped > 0 {
            out.line(format!(
                "  Skipped: {} (existing, use --force to write newer scores)",
                stats.skipped
            ));
        }
        out.line(format!(
            "  Bash coverage: {classified}/{commands} classified ({pct:.0}%)"
        ));
        if stats.errors > 0 {
            out.line(format!("  Errors: {} (use -v for details)", stats.errors));
        }
        Ok(i32::from(stats.errors > 0))
    })
}

const FEED_LIMIT: usize = 1000;

const WITHOUT_DAY: &str = "This Dataset predates weave-agent-adapter's `day` field, so turn \
                           trends can't group turns by day. Rerun `weave-agent-adapter \
                           evaluations setup`, which declares the field on the Dataset.";

/// `DatasetWithoutDay`, a `ConfigurationError`: a terminal command exits 2 with it, and a tool
/// records it as Python printed the exception.
pub fn dataset_without_day(terminal: bool) -> Failure {
    if terminal {
        Failure::Configuration(WITHOUT_DAY.into())
    } else {
        Failure::Exception(format!("DatasetWithoutDay: {WITHOUT_DAY}"))
    }
}
const MONITOR_STATE_FILE: &str = "monitor-state.json";

struct Alert {
    key: String,
    text: String,
}

/// The alert keys still active from the last run; none when the file is missing or isn't a
/// list of strings (`load_active`).
fn load_active(path: &std::path::Path) -> HashSet<String> {
    let Some(Value::Array(items)) = std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
    else {
        return HashSet::new();
    };
    items
        .iter()
        .map(|i| i.as_str().map(str::to_string))
        .collect::<Option<HashSet<_>>>()
        .unwrap_or_default()
}

/// `json.dumps(sorted(active))`.
fn save_active(path: &std::path::Path, active: &HashSet<String>, out: &mut Out) {
    let mut keys: Vec<&String> = active.iter().collect();
    keys.sort();
    let style = Style {
        sort_keys: false,
        ensure_ascii: true,
        indent: None,
        compact: false,
    };
    let saved = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(path, dumps(&json!(keys), &style)));
    if let Err(error) = saved {
        out.warn(format!(
            "Could not persist alert state to {}: {error}",
            path.display()
        ));
    }
}

/// Logs each alert and posts it to the webhook when there is one; returns the delivered ones,
/// so a failed post is retried next run (`alerts.send`).
fn send<'a>(alerts: &[&'a Alert], webhook: Option<&str>, out: &mut Out) -> Vec<&'a Alert> {
    let mut delivered = Vec::new();
    for alert in alerts {
        out.warn(format!("ALERT {}", alert.text));
        if let Some(webhook) = webhook {
            let agent: ureq::Agent = ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(10)))
                .build()
                .into();
            let body = json!({"text": format!("[weave-agent-signals] {}", alert.text)});
            if let Err(error) = agent.post(webhook).send_json(&body) {
                out.warn(format!("Alert webhook failed for {}: {error}", alert.key));
                continue;
            }
        }
        delivered.push(*alert);
    }
    delivered
}

fn monitor(
    limit: usize,
    webhook: Option<&str>,
    state_file: Option<&std::path::Path>,
    out: &mut Out,
) -> Result<i32> {
    let terminal = matches!(out, Out::Terminal);
    let (stats, feedback) = with_ces(|connection| {
        let q = Queries {
            reads: connection.reads(),
            state: std::sync::Mutex::new(QueryState::default()),
        };
        let scorers = q.session_scorers()?;
        let mut stats = q.config_stats(&scorers)?;
        stats.days = Some(q.session_day_stats(&scorers)?);
        let Some(turn_days) = q.turn_day_stats()? else {
            return Err(dataset_without_day(terminal));
        };
        stats.turn_days = Some(turn_days);
        let feedback = q.reads.read_all_scores(Some(limit), false)?;
        Ok((stats, feedback))
    })?;
    if stats.by_config.is_empty() && feedback.is_empty() {
        out.line("No scored feedback found.");
        return Ok(0);
    }
    let trend = trends(&stats);
    let config = config_regressions(&stats, &config_latest(&feedback));
    let mut found: Vec<Alert> = trend
        .iter()
        .filter(|t| t.significant && t.regression)
        .map(|t| Alert {
            key: format!("trend:{}:regression", t.scorer),
            text: format!(
                "trend down: {} {:.2} -> {:.2} (delta {:+.2}, n={})",
                t.scorer, t.older_mean, t.recent_mean, t.delta, t.sample_count
            ),
        })
        .collect();
    found.extend(config.iter().filter(|r| r.significant).map(|r| {
        let (lo, hi) = r.difference_ci.unwrap_or((f64::NAN, f64::NAN));
        Alert {
            key: format!("config:{}:{}", r.config, r.scorer),
            text: format!(
                "config {} worse than {}: {} {:.2} -> {:.2} (delta {:+.2}, 95% CI {lo:+.2} to \
                 {hi:+.2}, n={} vs {})",
                r.config,
                r.prev_config,
                r.scorer,
                r.prev_mean,
                r.new_mean,
                r.delta,
                r.sample_count,
                r.prev_sample_count
            ),
        }
    }));
    let previously = state_file.map(load_active).unwrap_or_default();
    let current: HashSet<String> = found.iter().map(|a| a.key.clone()).collect();
    let new: Vec<&Alert> = found
        .iter()
        .filter(|a| !previously.contains(&a.key))
        .collect();
    let tentative = trend.iter().filter(|t| !t.significant).count()
        + config.iter().filter(|r| !r.significant).count();
    let ongoing: HashSet<String> = previously.intersection(&current).cloned().collect();
    if new.is_empty() {
        if let Some(state_file) = state_file {
            save_active(state_file, &ongoing, out);
        }
        out.line(format!(
            "No new significant regressions ({} already alerted, {tentative} \
             tentative/low-confidence).",
            found.len()
        ));
        return Ok(0);
    }
    let delivered = send(&new, webhook, out);
    let mut active = ongoing;
    active.extend(delivered.iter().map(|a| a.key.clone()));
    if let Some(state_file) = state_file {
        save_active(state_file, &active, out);
    }
    out.line(format!(
        "{} new significant regression(s) alerted.",
        delivered.len()
    ));
    Ok(0)
}

/// Python's `date.fromisoformat` for `YYYY-MM-DD` and `YYYYMMDD`, as midnight UTC.
fn day(value: &str, name: &str) -> Result<DateTime> {
    let ok = (value.len() == 10 && value.as_bytes().get(4) == Some(&b'-'))
        || (value.len() == 8 && value.bytes().all(|b| b.is_ascii_digit()));
    match DateTime::parse(value).filter(|_| ok) {
        Some(found) => Ok(found),
        None => Err(refused(format!(
            "{name} must be a date such as 2026-11-01, not {}.",
            py::repr(value)
        ))),
    }
}

/// `urlparse(url).netloc`.
fn netloc(url: &str) -> String {
    let rest = url.split_once("://").map_or("", |(_, rest)| rest);
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    rest[..end].to_string()
}

/// The confirmation request for a tool (`tools.request`).
fn request(tool: &str, args: &Value, writes: &str, extra: Option<(&str, Value)>) -> Result<String> {
    let (url, scope, dataset) = ces_settings()?;
    let mut text = json!({"action": tool});
    for (key, value) in args.as_object().unwrap() {
        text[key] = value.clone();
    }
    text["ces_url"] = json!(url);
    text["scope"] = json!(scope);
    text["dataset"] = json!(dataset);
    text["writes"] = json!(writes);
    if let Some((key, value)) = extra {
        text[key] = value;
    }
    Ok(confirm::request_text(tool, vec![text]))
}

/// A tool's work, run after the confirmation.
type Command = Box<dyn FnOnce(&mut Out) -> Result<i32>>;

pub enum Tool {
    Score { hours: i64 },
    Backfill { start: String, end: Option<String> },
    Monitor { webhook: String },
}

/// Confirms, then runs and records the tool (`commands.run_tool`). Prints nothing after
/// `--print` but the confirmation, else the tool's record.
pub fn run_tool(tool: Tool, flags: &confirm::Flags) -> Result<Option<Value>> {
    let (name, recorded, writes, extra): (&str, Value, String, Option<(&str, Value)>);
    let command: Command;
    match tool {
        Tool::Score { hours } => {
            name = "score";
            recorded = json!({"hours": hours});
            writes = format!(
                "Deterministic Scores for turns from the last {hours} hours that lack them, at \
                 most 100 turns"
            );
            extra = None;
            command = Box::new(move |out| {
                let since = DateTime::now().plus_micros(-hours * 3_600_000_000);
                score(since, 100, false, out)
            });
        }
        Tool::Backfill { start, end } => {
            let first = day(&start, "--start")?;
            // --end names the last day included, so the range runs to the start of the next.
            let last = match &end {
                Some(end) => Some(day(end, "--end")?.plus_micros(86_400_000_000)),
                None => None,
            };
            if last.is_some_and(|last| last <= first) {
                return Err(refused("--end must be on or after --start."));
            }
            name = "backfill";
            recorded = json!({"start": start, "end": end});
            writes = "Every Scorer a turn, session, or subagent in the range lacks".into();
            extra = None;
            command = Box::new(move |out| backfill(first, last, false, out));
        }
        Tool::Monitor { webhook } => {
            name = "monitor";
            recorded = json!({});
            writes = format!(
                "Nothing in CES; new alerts go to the log{}",
                if webhook.is_empty() {
                    ""
                } else {
                    " and are posted to the webhook"
                }
            );
            extra = Some((
                "webhook_host",
                if webhook.is_empty() {
                    Value::Null
                } else {
                    json!(netloc(&webhook))
                },
            ));
            let state_file = state_dir().join(MONITOR_STATE_FILE);
            command = Box::new(move |out| {
                monitor(
                    FEED_LIMIT,
                    Some(webhook.as_str()).filter(|w| !w.is_empty()),
                    Some(&state_file),
                    out,
                )
            });
        }
    }
    let text = request(name, &recorded, &writes, extra)?;
    if !confirm::confirmed(name, &text, flags, name)? {
        return Ok(None);
    }
    crate::tools::run(name, recorded, false, |buffer| {
        Ok((command(&mut Out::Buffer(buffer))?, None))
    })
    .map(Some)
}

/// A terminal run of `score`, `backfill`, or `monitor`, with the old CLI's options: no
/// confirmation and no tool record; it prints as it goes.
pub enum Terminal {
    Score {
        since: Option<DateTime>,
        limit: usize,
        force: bool,
    },
    Backfill {
        start: DateTime,
        end: Option<DateTime>,
        force: bool,
    },
    Monitor {
        limit: usize,
        webhook: Option<String>,
        state_file: Option<String>,
    },
}

/// Runs a terminal command; returns its exit code.
pub fn run_terminal(command: Terminal) -> Result<i32> {
    let out = &mut Out::Terminal;
    match command {
        Terminal::Score {
            since,
            limit,
            force,
        } => {
            let since = since.unwrap_or_else(|| DateTime::now().plus_micros(-24 * 3_600_000_000));
            score(since, limit, force, out)
        }
        Terminal::Backfill { start, end, force } => backfill(start, end, force, out),
        Terminal::Monitor {
            limit,
            webhook,
            state_file,
        } => monitor(
            limit,
            webhook.as_deref().filter(|w| !w.is_empty()),
            state_file
                .as_deref()
                .filter(|f| !f.is_empty())
                .map(std::path::Path::new),
            out,
        ),
    }
}
