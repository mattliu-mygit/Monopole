//! Monopole's single binary. `bin/monopole` runs the plugin actions ported so far through it and
//! the rest through Python, one action at a time, as the Monopole Rust design's phases port them.
//! Each action prints what its Python version printed, as `json.dumps(..., ensure_ascii=False)`.

mod analysis;
mod cards;
mod catalog;
mod ces;
mod challenges;
mod confirm;
mod failure;
mod judge;
mod keys;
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
#[command(name = "monopole", about = "Monopole's Prompting Time plugin actions")]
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
    /// The newest runs, as the plugin's page lists them
    Runs {
        #[arg(long, default_value_t = 100, allow_negative_numbers = true)]
        limit: i64,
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
    /// Score recent turns, as `score` does
    Score {
        #[arg(long, default_value_t = 24, value_parser = clap::builder::TypedValueParser::map(clap::builder::PossibleValuesParser::new(["24", "168"]), |s| s.parse::<i64>().unwrap()))]
        hours: i64,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Score a date range, as `backfill` does
    Backfill {
        #[arg(long, value_name = "YYYY-MM-DD")]
        start: String,
        /// The last day included
        #[arg(long, value_name = "YYYY-MM-DD")]
        end: Option<String>,
        #[command(flatten)]
        confirm: confirm::Flags,
    },
    /// Check for regressions now, as `monitor` does
    Monitor {
        #[command(flatten)]
        confirm: confirm::Flags,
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
        Action::Runs { limit } => {
            if limit < 1 {
                return Err(configuration("--limit must be at least 1"));
            }
            let (cards, truncated) = cards::list(&run_db, limit as usize, true)?;
            print_json(&json!({"format": 1, "runs": cards, "truncated": truncated}));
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
        Action::Score { hours, confirm } => {
            if let Some(found) = scoring::run_tool(scoring::Tool::Score { hours }, &confirm)? {
                print_json(&found);
            }
        }
        Action::Backfill {
            start,
            end,
            confirm,
        } => {
            let tool = scoring::Tool::Backfill { start, end };
            if let Some(found) = scoring::run_tool(tool, &confirm)? {
                print_json(&found);
            }
        }
        Action::Monitor { confirm } => {
            let webhook = settings["alert_webhook"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            if let Some(found) = scoring::run_tool(scoring::Tool::Monitor { webhook }, &confirm)? {
                print_json(&found);
            }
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

fn main() -> ExitCode {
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
