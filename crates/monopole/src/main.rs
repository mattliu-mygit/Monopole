//! Monopole's single binary: Prompting Time's plugin actions, which print JSON, the run daemon,
//! and the terminal commands (`judge`, `inspect`, `analyze`, `reflect`, and `score`, `backfill`,
//! and `monitor` without `--print`/`--expect`).

mod analysis;
mod cards;
mod catalog;
mod ces;
mod challenges;
mod cli;
mod confirm;
mod failure;
mod judge;
mod keys;
#[cfg(test)]
mod page_types;
mod providers;
mod review;
mod run_view;
mod runs;
mod scoring;
mod sessions;
mod settings;
mod shapes;
mod signin;
mod state;
mod status;
mod store;
mod targets;
mod text;
mod tools;

use std::path::Path;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use monopole_ces::canonical_json::{PRINTED, dumps};
use serde_json::{Value, json};

use crate::failure::{Failure, Result, configuration, refused};

#[derive(Parser, Debug)]
#[command(
    name = "monopole",
    about = "Monopole: Prompting Time plugin actions and terminal commands over CES",
    after_help = "Exit codes: 1 for an error, 2 for a configuration error, 3 for a CES or API error."
)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

/// The run and review revision a review decision names.
#[derive(clap::Args, Debug)]
struct ReviewArgs {
    #[arg(long = "item", value_name = "RUN_ID")]
    item: String,
    /// The review revision
    #[arg(long)]
    revision: i64,
}

#[derive(Subcommand, Debug)]
enum Action {
    /// Prompting Time status format 2
    Status,
    /// Every run since --since, and each older run that isn't done, as the plugin's page lists them
    Runs {
        /// A time with its offset, such as 2026-11-29T00:00:00-05:00, or a date, which starts at
        /// midnight here; every run without it
        #[arg(long, value_name = "TIME_OR_DATE")]
        since: Option<String>,
    },
    /// One run's detail
    Run {
        #[arg(long = "item", value_name = "RUN_ID")]
        item: String,
    },
    /// Delete runs after Prompting Time's confirmation
    Delete {
        #[arg(long = "item", required = true, value_name = "RUN_ID")]
        items: Vec<String>,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Start a new run per old run, with its sessions and settings
    Rerun {
        #[arg(long = "item", required = true, value_name = "RUN_ID")]
        items: Vec<String>,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Start the stage each run waits for
    Continue {
        #[arg(long = "item", required = true, value_name = "RUN_ID")]
        items: Vec<String>,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Start a new run from New run's settings
    CreateRun {
        /// {"selection", "config", "auto_run"} as one JSON argument
        setup: String,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Cancel runs; the daemon stops their stages
    Cancel {
        #[arg(long = "item", required = true, value_name = "RUN_ID")]
        items: Vec<String>,
    },
    /// Select the proposal to review
    SelectCandidate {
        #[arg(long, value_name = "CANDIDATE_ID")]
        candidate: String,
        #[arg(long)]
        discard_draft: bool,
        #[command(flatten)]
        review: ReviewArgs,
    },
    /// Save an edited draft of the proposal
    SaveDraft {
        /// Each file's locator and its text, or null, as JSON
        contents: String,
        #[command(flatten)]
        review: ReviewArgs,
        #[arg(long, value_name = "DRAFT_REVISION")]
        draft_revision: Option<String>,
    },
    /// Discard the edited draft
    ResetDraft {
        #[command(flatten)]
        review: ReviewArgs,
        #[arg(long, value_name = "DRAFT_REVISION")]
        draft_revision: Option<String>,
    },
    /// Dismiss the proposal
    Dismiss {
        #[command(flatten)]
        review: ReviewArgs,
    },
    /// Write the proposal to the managed files
    Promote {
        #[command(flatten)]
        review: ReviewArgs,
        #[arg(long, value_name = "DRAFT_REVISION")]
        draft_revision: Option<String>,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Execute run stages until stopped (Prompting Time's start command, through
    /// bin/monopole-run)
    Daemon,
    /// The models and rubrics a new run can choose
    Catalog,
    /// Sessions a new run can choose
    Sessions {
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        until: Option<String>,
        #[arg(long)]
        timezone: Option<String>,
        #[arg(long, default_value_t = 50, allow_negative_numbers = true)]
        limit: i64,
    },
    /// Judging token estimates for the sessions New run selects
    SessionEstimates {
        #[arg(required = true, value_name = "SESSION_ID")]
        session_ids: Vec<String>,
    },
    /// Score summaries, trends, A/B leaderboard, and coaching, as Analysis shows
    Trends,
    /// One of analyze's insight tables
    Insights {
        #[arg(long, value_parser = analysis::INSIGHT_KINDS)]
        kind: String,
    },
    /// The last provider sign-in check and sign-in
    Providers,
    /// Check every provider's sign-in now
    CheckProviders,
    /// Run a provider CLI's login command
    SignIn {
        #[arg(long, value_parser = signin::PROVIDERS)]
        item: String,
        /// Codex only: sign in with a one-time code entered in any browser
        #[arg(long)]
        device_auth: bool,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Type a pasted code into the waiting sign-in
    SignInCode {
        #[arg(long, value_parser = signin::PROVIDERS)]
        item: String,
        #[arg(long)]
        code: String,
    },
    /// Stop the waiting sign-in
    SignInCancel {
        #[arg(long, value_parser = signin::PROVIDERS)]
        item: String,
    },
    /// Check and save the held W&B or OpenAI API key, else one read from stdin
    SetKey {
        #[arg(long, value_parser = keys::KEY_PROVIDERS)]
        item: String,
    },
    /// Hold an API key for the set-key that follows
    StageKey {
        #[arg(long, value_parser = keys::KEY_PROVIDERS)]
        item: String,
        #[arg(long)]
        key: String,
    },
    /// Each tool's last run
    Tools,
    /// Score recent turns that lack Scores. Prompting Time passes --print or --expect; without
    /// them it runs in the terminal with no confirmation
    Score {
        /// Hours back to score (24 or 168)
        #[arg(long, value_parser = clap::builder::TypedValueParser::map(clap::builder::PossibleValuesParser::new(["24", "168"]), |s| s.parse::<i64>().unwrap()))]
        hours: Option<i64>,
        /// Terminal: score turns since this time (default: 24 hours ago)
        #[arg(long, value_parser = judge::parse_since, conflicts_with = "hours")]
        since: Option<monopole_ces::time::DateTime>,
        /// Terminal: most turns to score (default: 100)
        #[arg(long)]
        limit: Option<usize>,
        /// Terminal: write newer Scores even where Scores exist
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        ces: ces::Flags,
        #[command(flatten)]
        confirm: confirm::OptionalFlags,
    },
    /// Score a date range: each Scorer a turn, session, or subagent lacks. Prompting Time passes
    /// --print or --expect; without them it runs in the terminal, where --start and --end are
    /// times (YYYY-MM-DD[THH:MM:SS[Z]], UTC) and --end is when the range ends
    Backfill {
        #[arg(long, value_name = "YYYY-MM-DD")]
        start: String,
        /// The last day included (Prompting Time), or when the range ends (terminal)
        #[arg(long, value_name = "YYYY-MM-DD")]
        end: Option<String>,
        /// Terminal: write newer Scores for all
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        ces: ces::Flags,
        #[command(flatten)]
        confirm: confirm::OptionalFlags,
    },
    /// Alert on significant score regressions. Prompting Time passes --print or --expect;
    /// without them it runs in the terminal
    Monitor {
        /// Terminal: newest turns whose Scores feed config order (default: 1000)
        #[arg(long)]
        limit: Option<usize>,
        /// Terminal: POST alerts to this URL (e.g. a Slack incoming webhook)
        #[arg(long)]
        alert_webhook: Option<String>,
        /// Terminal: JSON file to dedup alerts across scheduled runs
        #[arg(long)]
        state_file: Option<String>,
        #[command(flatten)]
        ces: ces::Flags,
        #[command(flatten)]
        confirm: confirm::OptionalFlags,
    },
    /// Inspect turns or sessions (terminal command)
    Inspect {
        #[arg(long)]
        recent: Option<usize>,
        #[arg(long)]
        session: Option<String>,
        /// Show each session's and turn's Scores
        #[arg(long, alias = "feedback")]
        scores: bool,
        #[command(flatten)]
        ces: ces::Flags,
    },
    /// Analyze scored feedback patterns (terminal command). Summaries and the A/B leaderboard
    /// cover every Score, by config version, from CES queries, session trends every session,
    /// and turn trends every turn with a day field, by the day it started. Coaching examples
    /// and summary tag counts cover the Scores on the newest --limit turns and their sessions.
    /// A trend compares a Scorer's last 7 days with data to the 7 days before; a session or turn
    /// Scorer with no ratings in one of those windows is reported as not having enough history
    /// yet.
    Analyze {
        /// Newest turns whose Scores feed coaching examples and summary tag counts
        #[arg(long, default_value_t = 1000)]
        limit: usize,
        /// Show A/B leaderboard by config_version (all Scores)
        #[arg(long)]
        ab: bool,
        /// Detect score regressions/improvements over every session and every turn with a day
        /// field
        #[arg(long)]
        trends: bool,
        /// Generate coaching digest
        #[arg(long)]
        coaching: bool,
        /// Count each config's sessions and subagent Trajectories, and compare their session
        /// outcome rates (every Trajectory)
        #[arg(long)]
        subagents: bool,
        /// Compare each judge panel with the session outcomes, implicit.completion, and other
        /// panels of its rubric: agreement and mean gap (every session Score)
        #[arg(long)]
        judges: bool,
        /// Compare session Scores across values of a session's dim.FIELD Score within each
        /// config (every session Score); default repo
        #[arg(long, value_name = "FIELD", num_args = 0..=1, default_missing_value = "repo", value_parser = cli::SEGMENT_FIELDS)]
        segments: Option<String>,
        #[command(flatten)]
        ces: ces::Flags,
    },
    /// Propose managed instruction edits from evaluation scores; preview only (terminal
    /// command)
    Reflect {
        /// Max feedback records to analyze
        #[arg(long, default_value_t = 500)]
        limit: usize,
        /// Proposal-writer model ID (default: catalog recommendation)
        #[arg(long)]
        model: Option<String>,
        /// Proposal-evaluator model ID (default: catalog recommendation)
        #[arg(long)]
        proposal_evaluator_model: Option<String>,
        /// Maximum generated reflection candidates
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(i64).range(1..))]
        candidate_budget: i64,
        /// Closed JSON registry of exact files and bounded skill collections
        #[arg(long)]
        target_registry: String,
        /// W&B entity for inference (default: from the adapter's project)
        #[arg(long)]
        entity: Option<String>,
        /// W&B project for inference (default: from the adapter's project)
        #[arg(long)]
        project: Option<String>,
        #[command(flatten)]
        ces: ces::Flags,
    },
    /// Run sliding-window LLM judges on sessions (terminal command)
    Judge {
        #[arg(long, value_parser = judge::parse_since)]
        since: Option<monopole_ces::time::DateTime>,
        /// Most recent sessions to judge
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Comma-separated rubric names (default: all)
        #[arg(long)]
        rubric: Option<String>,
        /// Ordered judge model ID; repeat for each reviewer (default: catalog recommendation)
        #[arg(long = "judge-model")]
        judge_models: Vec<String>,
        #[arg(long)]
        force: bool,
        /// W&B entity for judge inference (default: from the adapter's project)
        #[arg(long)]
        entity: Option<String>,
        /// W&B project for judge inference (default: from the adapter's project)
        #[arg(long)]
        project: Option<String>,
        #[command(flatten)]
        ces: ces::Flags,
    },
    /// The plugin's settings
    GetSettings,
    /// Check and save changed settings
    SaveSettings {
        /// The changed settings as one JSON object
        changes: String,
    },
}

fn print_json(value: &Value) {
    println!("{}", dumps(value, &PRINTED));
}

/// `datetime.now(timezone.utc).isoformat()`: microseconds unless they are zero, and `+00:00`.
pub fn now_iso() -> String {
    let now = jiff::Timestamp::now().to_zoned_datetime(jiff::tz::TimeZone::UTC);
    let format = if now.subsec_nanosecond() / 1000 == 0 {
        "%Y-%m-%dT%H:%M:%S+00:00"
    } else {
        "%Y-%m-%dT%H:%M:%S%.6f+00:00"
    };
    now.strftime(format).to_string()
}

/// Rewrites a file in the state folder, so Prompting Time's watcher tells the page and reads
/// status again.
pub fn notify_runs_changed() -> Result<()> {
    state::write_atomic(
        &state::state_dir().join("runs-changed"),
        &(now_iso() + "\n"),
    )
}

/// The run IDs given as `--item`, each at most once, in the order given.
fn distinct_items(items: &[String]) -> Result<&[String]> {
    for item in items {
        if items.iter().filter(|other| *other == item).count() > 1 {
            return Err(refused(format!(
                "--item {item} is given more than once; nothing ran."
            )));
        }
    }
    Ok(items)
}

/// The request's name in messages: "delete run-1", or "delete 3 runs".
pub fn what(action: &str, run_ids: &[String]) -> String {
    if run_ids.len() == 1 {
        format!("{action} {}", run_ids[0])
    } else {
        format!("{action} {} runs", run_ids.len())
    }
}

/// The delete request the user confirms: only what decides it, so its fingerprint changes when
/// the run does.
fn delete_request(path: &Path, run_id: &str) -> Result<Value> {
    let Some(card) = cards::get_card(path, run_id)? else {
        return Err(refused(format!(
            "There is no run {run_id} in {}.",
            path.display()
        )));
    };
    if card["deletable"] != json!(true) {
        return Err(refused(format!(
            "{run_id} is {}; cancel it in Monopole before deleting it.",
            card["status"].as_str().unwrap_or_default()
        )));
    }
    Ok(json!({
        "action": "delete",
        "run_id": run_id,
        "title": card["title"],
        "status": card["label"],
        "created_at": card["created_at"],
        "run_database": path.display().to_string(),
        "deletes": "The run, its saved judge calls, and its events. Its Scores in CES stay.",
    }))
}

/// Deletes the runs after one confirmation covering all of them; any run that can't be deleted
/// refuses the whole request before anything is saved. A run that became active or disappeared
/// after the confirmation stops the deletes there and says which runs went.
fn delete(path: &Path, run_ids: &[String], flags: &confirm::Flags) -> Result<()> {
    let requests = run_ids
        .iter()
        .map(|run_id| delete_request(path, run_id))
        .collect::<Result<Vec<_>>>()?;
    let text = confirm::request_text("delete", requests);
    if !confirm::confirmed("delete", &text, flags, &what("delete", run_ids))? {
        return Ok(());
    }
    let mut deleted: Vec<&str> = Vec::new();
    let mut outcome = Ok(());
    for run_id in run_ids {
        match store::delete(path, run_id) {
            Ok(Ok(())) => deleted.push(run_id),
            Ok(Err(reason)) => {
                let gone = if deleted.is_empty() {
                    String::new()
                } else {
                    format!("Deleted {}; ", deleted.join(", "))
                };
                outcome = Err(refused(format!(
                    "{gone}{run_id} wasn't deleted ({reason}), nor any run after it."
                )));
                break;
            }
            Err(failure) => {
                outcome = Err(failure);
                break;
            }
        }
    }
    if !deleted.is_empty() {
        notify_runs_changed()?;
    }
    outcome?;
    println!("Deleted {}.", run_ids.join(", "));
    Ok(())
}

/// A terminal command's exit code as the action's outcome.
fn silent(code: Result<i32>) -> Result<()> {
    match code? {
        0 => Ok(()),
        code => Err(Failure::Silent(code)),
    }
}

fn terminal_only(flags: &str) -> Failure {
    configuration(format!(
        "{flags} are for terminal runs, without --print or --expect"
    ))
}

fn run(action: Action) -> Result<()> {
    keys::apply_saved_keys();
    let settings = settings::load()?;
    settings::apply(&settings);
    let run_db = settings::run_db_path(&settings);
    // The target registry reflection and review read: the setting, else TARGET_REGISTRY.
    let registry = match settings["target_registry"].as_str() {
        Some(path) if !path.is_empty() => Some(path.to_string()),
        _ => std::env::var("TARGET_REGISTRY").ok(),
    };
    match action {
        Action::Status => {
            keys::discard_stale_staged_keys();
            print_json(&status::status(&run_db, jiff::Timestamp::now())?);
        }
        Action::Runs { since } => {
            let since = since.as_deref().map(cards::since_time).transpose()?;
            print_json(&cards::listing(&run_db, since)?);
        }
        Action::Run { item } => {
            let Some(detail) = run_view::run_page(&run_db, &item, registry.as_deref())? else {
                return Err(refused(format!("There is no run {item}.")));
            };
            let Some(view) = run_view::fit_run_view(detail) else {
                return Err(refused(format!("{item} is too large to show here.")));
            };
            print_json(&json!({"format": 1, "run": view}));
        }
        Action::Delete { items, confirm } => {
            delete(&run_db, distinct_items(&items)?, &confirm)?;
        }
        Action::Rerun { items, confirm } => {
            if let Some(found) = runs::actions::rerun(&run_db, distinct_items(&items)?, &confirm)? {
                print_json(&found);
            }
        }
        Action::Continue { items, confirm } => {
            let items = distinct_items(&items)?;
            if let Some(found) = runs::actions::continue_runs(&run_db, items, &confirm)? {
                print_json(&found);
            }
        }
        Action::CreateRun { setup, confirm } => {
            if let Some(found) = runs::actions::create_run(&run_db, &setup, &confirm)? {
                print_json(&found);
            }
        }
        Action::Cancel { items } => {
            print_json(&runs::actions::cancel(&run_db, distinct_items(&items)?)?);
        }
        Action::SelectCandidate {
            candidate,
            discard_draft,
            review,
        } => print_json(&review::decide(
            &run_db,
            registry.as_deref(),
            &review.item,
            review::Decide::Select {
                candidate: &candidate,
                discard_draft,
            },
            review.revision,
            None,
        )?),
        Action::SaveDraft {
            contents,
            review,
            draft_revision,
        } => print_json(&review::decide(
            &run_db,
            registry.as_deref(),
            &review.item,
            review::Decide::SaveDraft {
                contents: &contents,
            },
            review.revision,
            draft_revision.as_deref(),
        )?),
        Action::ResetDraft {
            review,
            draft_revision,
        } => print_json(&review::decide(
            &run_db,
            registry.as_deref(),
            &review.item,
            review::Decide::ResetDraft,
            review.revision,
            draft_revision.as_deref(),
        )?),
        Action::Dismiss { review } => print_json(&review::decide(
            &run_db,
            registry.as_deref(),
            &review.item,
            review::Decide::Dismiss,
            review.revision,
            None,
        )?),
        Action::Promote {
            review,
            draft_revision,
            confirm,
        } => {
            if let Some(found) = review::promote(
                &run_db,
                registry.as_deref(),
                &review.item,
                review.revision,
                draft_revision.as_deref(),
                &confirm,
            )? {
                print_json(&found);
            }
        }
        Action::Daemon => {
            let code = runs::daemon::run(&run_db)?;
            if code != 0 {
                return Err(Failure::Silent(code));
            }
        }
        Action::Catalog => {
            print_json(&catalog::catalog(
                &std::env::var("PATH").unwrap_or_default(),
            ));
        }
        Action::Sessions {
            since,
            until,
            timezone,
            limit,
        } => print_json(&sessions::sessions(
            since.as_deref(),
            until.as_deref(),
            timezone.as_deref(),
            limit,
        )?),
        Action::SessionEstimates { session_ids } => {
            print_json(&sessions::session_estimates(&session_ids)?)
        }
        Action::Trends => print_json(&analysis::trends_view()?),
        Action::Insights { kind } => print_json(&analysis::insights(&kind)?),
        Action::Providers => {
            let mut check = providers::last_check();
            if let Some(map) = check.as_object_mut() {
                map.insert("sign_in".into(), providers::current_sign_in());
            }
            print_json(&check);
        }
        Action::CheckProviders => print_json(&providers::check_providers()?),
        Action::SignIn {
            item,
            device_auth,
            confirm,
        } => {
            let text = signin::sign_in_request(&item, device_auth)?;
            let what = format!("sign in to {}", providers::title(&item));
            if confirm::confirmed("sign-in", &text, &confirm, &what)? {
                print_json(&signin::sign_in(&item, device_auth)?);
            }
        }
        Action::SignInCode { item, code } => print_json(&signin::send_code(&item, &code)?),
        Action::SignInCancel { item } => print_json(&signin::cancel(&item)?),
        Action::SetKey { item } => {
            let key = keys::take_key(&item)?;
            print_json(&keys::set_key(&item, &key)?);
        }
        Action::StageKey { item, key } => print_json(&keys::stage_key(&item, &key)?),
        Action::Tools => print_json(&tools::last_runs()),
        Action::Score {
            hours,
            since,
            limit,
            force,
            ces,
            confirm,
        } => match confirm.given() {
            Some(confirm) => {
                if since.is_some() || limit.is_some() || force || ces.given() {
                    return Err(terminal_only("--since, --limit, --force, and --ces-*"));
                }
                let tool = scoring::Tool::Score {
                    hours: hours.unwrap_or(24),
                };
                if let Some(found) = scoring::run_tool(tool, &confirm)? {
                    print_json(&found);
                }
            }
            None => {
                ces.apply();
                let since = since.or_else(|| {
                    hours.map(|h| {
                        monopole_ces::time::DateTime::now().plus_micros(-h * 3_600_000_000)
                    })
                });
                silent(scoring::run_terminal(scoring::Terminal::Score {
                    since,
                    limit: limit.unwrap_or(100),
                    force,
                }))?;
            }
        },
        Action::Backfill {
            start,
            end,
            force,
            ces,
            confirm,
        } => match confirm.given() {
            Some(confirm) => {
                if force || ces.given() {
                    return Err(terminal_only("--force and --ces-*"));
                }
                let tool = scoring::Tool::Backfill { start, end };
                if let Some(found) = scoring::run_tool(tool, &confirm)? {
                    print_json(&found);
                }
            }
            None => {
                ces.apply();
                let time = |text: &str, name: &str| {
                    judge::parse_since(text)
                        .map_err(|e| configuration(format!("argument {name}: {e}")))
                };
                let start = time(&start, "--start")?;
                let end = end.as_deref().map(|e| time(e, "--end")).transpose()?;
                silent(scoring::run_terminal(scoring::Terminal::Backfill {
                    start,
                    end,
                    force,
                }))?;
            }
        },
        Action::Monitor {
            limit,
            alert_webhook,
            state_file,
            ces,
            confirm,
        } => match confirm.given() {
            Some(confirm) => {
                if limit.is_some() || alert_webhook.is_some() || state_file.is_some() || ces.given()
                {
                    return Err(terminal_only(
                        "--limit, --alert-webhook, --state-file, and --ces-*",
                    ));
                }
                let webhook = settings["alert_webhook"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let tool = scoring::Tool::Monitor { webhook };
                if let Some(found) = scoring::run_tool(tool, &confirm)? {
                    print_json(&found);
                }
            }
            None => {
                ces.apply();
                silent(scoring::run_terminal(scoring::Terminal::Monitor {
                    limit: limit.unwrap_or(1000),
                    webhook: alert_webhook,
                    state_file,
                }))?;
            }
        },
        Action::Inspect {
            recent,
            session,
            scores,
            ces,
        } => {
            ces.apply();
            silent(cli::inspect(recent, session.as_deref(), scores))?;
        }
        Action::Analyze {
            limit,
            ab,
            trends,
            coaching,
            subagents,
            judges,
            segments,
            ces,
        } => {
            ces.apply();
            silent(cli::analyze(&cli::Analyze {
                limit,
                ab,
                trends,
                coaching,
                subagents,
                judges,
                segments,
            }))?;
        }
        Action::Reflect {
            limit,
            model,
            proposal_evaluator_model,
            candidate_budget,
            target_registry,
            entity,
            project,
            ces,
        } => {
            ces.apply();
            silent(cli::reflect(&cli::Reflect {
                limit,
                model,
                proposal_evaluator_model,
                candidate_budget,
                target_registry,
                entity,
                project,
            }))?;
        }
        Action::Judge {
            since,
            limit,
            rubric,
            judge_models,
            force,
            entity,
            project,
            ces,
        } => {
            ces.apply();
            let code = judge::judge(&judge::Args {
                since,
                limit,
                rubric,
                judge_models,
                force,
                entity,
                project,
            })?;
            if code != 0 {
                return Err(Failure::Silent(code));
            }
        }
        Action::GetSettings => print_json(&settings),
        Action::SaveSettings { changes } => print_json(&settings::save(&changes)?),
    }
    Ok(())
}

/// The nearest `.env` in the binary's folder or one above it, such as the checkout's root above
/// `libexec/`, sets the variables the environment lacks, as Python's `load_dotenv()` did.
fn load_dotenv() {
    let Ok(binary) = std::env::current_exe() else {
        return;
    };
    if let Some(found) = binary
        .ancestors()
        .skip(1)
        .map(|folder| folder.join(".env"))
        .find(|file| file.is_file())
    {
        // python-dotenv skips what it can't parse; a bad file leaves the environment as it is.
        let _ = dotenvy::from_path(found);
    }
}

fn main() -> ExitCode {
    load_dotenv();
    let cli = Cli::parse();
    match run(cli.action) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            if !matches!(failure, failure::Failure::Silent(_)) {
                eprintln!("{failure}");
            }
            ExitCode::from(failure.exit_code() as u8)
        }
    }
}
