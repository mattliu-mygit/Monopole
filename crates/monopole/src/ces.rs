//! Where the actions that read CES connect (`ces_commands.ces_settings` / `open_session`), and
//! the catalog they read with.
//!
//! The catalog setup is about 40 creates and selections that replay to the same IDs each time
//! (`ensure_catalog`). A long-lived server did it once; a short-lived action would do it on every
//! call. So the IDs, and every Scorer version name learned, are kept in
//! `<state folder>/ces-catalog.json` under a key naming the CES URL, scope, Dataset, and catalog
//! version (`catalog_version`), and an action whose key is kept skips the setup. A read that CES
//! answers 400 or 404 with a kept catalog, as after the Evaluations were deleted, drops the entry
//! and runs once more after a fresh setup.

use std::path::PathBuf;

use monopole_ces::catalog::{
    Catalog, Names, ScorerSpec, catalog_version, deterministic, ensure_catalog,
};
use monopole_ces::client::{CesClient, CesError, api_key};
use monopole_ces::reads::Reads;
use serde_json::{Map, Value, json};

use crate::failure::{Failure, Result, configuration};
use crate::state::{expand_user, read_json, state_dir, write_atomic};

pub const DEFAULT_CES_URL: &str = "https://evaluations.wandb.ai";
const ADAPTER_STATE: &str = "~/.weave-agent-adapter/evaluations.json";
const CACHE_FILE: &str = "ces-catalog.json";

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn adapter_state() -> Value {
    let path = env("WEAVE_AGENT_ADAPTER_EVALUATIONS_STATE").unwrap_or_else(|| ADAPTER_STATE.into());
    read_json(&expand_user(&path)).unwrap_or(Value::Null)
}

/// A terminal command's `--ces-*` flags (`ces_commands.add_arguments`), which override the
/// environment and the adapter's state.
#[derive(clap::Args, Debug)]
pub struct Flags {
    /// Default: https://evaluations.wandb.ai
    #[arg(long)]
    ces_url: Option<String>,
    /// Default: the adapter's evaluations.json
    #[arg(long)]
    ces_scope_ref: Option<String>,
    /// Default: the adapter's evaluations.json
    #[arg(long)]
    ces_dataset_id: Option<String>,
}

impl Flags {
    /// Whether any flag is given.
    pub fn given(&self) -> bool {
        self.ces_url.is_some() || self.ces_scope_ref.is_some() || self.ces_dataset_id.is_some()
    }

    /// Puts the given flags where `ces_settings` reads them.
    pub fn apply(&self) {
        for (name, value) in [
            ("WEAVE_AGENT_SIGNALS_CES_URL", &self.ces_url),
            ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", &self.ces_scope_ref),
            ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", &self.ces_dataset_id),
        ] {
            if let Some(value) = value.as_deref().filter(|v| !v.is_empty()) {
                // SAFETY: called once at startup, before the command starts any thread.
                unsafe { std::env::set_var(name, value) };
            }
        }
    }
}

/// The adapter's project as entity and project, each empty when missing.
pub fn adapter_project() -> (String, String) {
    let project = match &adapter_state()["project"] {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    let (entity, name) = project.split_once('/').unwrap_or((&project, ""));
    (entity.to_string(), name.to_string())
}

/// The W&B entity and project judge inference runs under (`inference_project`): WANDB_ENTITY
/// and WANDB_PROJECT, then the adapter's project, which the key can always use, then
/// weave-team/agent-sessions.
pub fn inference_project() -> (String, String) {
    let (adapter_entity, adapter_project) = adapter_project();
    let pick = |name: &str, adapter: &str, default: &str| {
        env(name).unwrap_or_else(|| if adapter.is_empty() { default } else { adapter }.to_string())
    };
    (
        pick(
            "WANDB_ENTITY",
            &adapter_entity,
            monopole_eval::judges::inference::DEFAULT_ENTITY,
        ),
        pick(
            "WANDB_PROJECT",
            &adapter_project,
            monopole_eval::judges::inference::DEFAULT_PROJECT,
        ),
    )
}

/// The CES URL, scope, and Dataset: env vars, then the adapter's state.
pub fn ces_settings() -> Result<(String, String, String)> {
    let state = adapter_state();
    let from_state = |key: &str| {
        state[key]
            .as_str()
            .filter(|v| !v.is_empty())
            .map(str::to_string)
    };
    let url = env("WEAVE_AGENT_SIGNALS_CES_URL").unwrap_or_else(|| DEFAULT_CES_URL.into());
    let scope = env("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF").or_else(|| from_state("scope_ref"));
    let dataset = env("WEAVE_AGENT_SIGNALS_CES_DATASET_ID").or_else(|| from_state("dataset_id"));
    match (scope, dataset) {
        (Some(scope), Some(dataset)) => Ok((url, scope, dataset)),
        _ => Err(configuration(
            "CES needs --ces-scope-ref and --ces-dataset-id, or `weave-agent-adapter evaluations setup`",
        )),
    }
}

impl From<CesError> for Failure {
    fn from(error: CesError) -> Self {
        match error.status() {
            Some(status) => Failure::CesStatus(status, error.to_string()),
            None => Failure::Ces(error.to_string()),
        }
    }
}

pub struct Connection {
    pub client: CesClient,
    pub catalog: Catalog,
    pub names: Names,
    cache_key: String,
    from_cache: bool,
}

impl Connection {
    pub fn reads(&self) -> Reads<'_> {
        Reads {
            client: &self.client,
            catalog: &self.catalog,
            names: &self.names,
        }
    }

    /// Keeps the Scorer names learned while reading, for the next action.
    fn save_names(&self) {
        let names: Map<String, Value> = self
            .names
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|((scorer, version), name)| (format!("{scorer} {version}"), json!(name)))
            .collect();
        let mut entry = self.catalog.to_cache();
        entry["names"] = Value::Object(names);
        let _ = update_cache(|cache| {
            cache.insert(self.cache_key.clone(), entry);
        });
    }
}

fn cache_path() -> PathBuf {
    state_dir().join(CACHE_FILE)
}

fn update_cache(change: impl FnOnce(&mut Map<String, Value>)) -> Result<()> {
    let mut cache = match read_json(&cache_path()) {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    change(&mut cache);
    write_atomic(&cache_path(), &(Value::Object(cache).to_string() + "\n"))
}

fn connect(specs: &[ScorerSpec], fresh: bool) -> Result<Connection> {
    let (url, scope, dataset) = ces_settings()?;
    let key = api_key().ok_or_else(|| {
        configuration("No W&B API key found. Set WANDB_API_KEY or add api.wandb.ai to ~/.netrc")
    })?;
    let client = CesClient::new(&url, &scope, &key);
    let cache_key = format!("{url} {scope} {dataset} {}", catalog_version(specs));
    let names = Names::default();
    let kept = if fresh {
        None
    } else {
        read_json(&cache_path()).and_then(|cache| cache.get(&cache_key).cloned())
    };
    if let Some(entry) = kept
        && let Some(catalog) = Catalog::from_cache(&entry, specs)
        && catalog.dataset_id == dataset
    {
        for (pair, name) in entry["names"].as_object().into_iter().flatten() {
            if let (Some((scorer, version)), Some(name)) = (pair.split_once(' '), name.as_str()) {
                names.insert(scorer, version, name);
            }
        }
        names.learn(&catalog);
        return Ok(Connection {
            client,
            catalog,
            names,
            cache_key,
            from_cache: true,
        });
    }
    let catalog = ensure_catalog(&client, &dataset, specs, &names)?;
    names.learn(&catalog);
    let connection = Connection {
        client,
        catalog,
        names,
        cache_key,
        from_cache: false,
    };
    connection.save_names();
    Ok(connection)
}

/// Runs `work` with a CES connection on Monopole's deterministic catalog, as above.
pub fn with_ces<T>(work: impl Fn(&Connection) -> Result<T>) -> Result<T> {
    let specs = deterministic();
    let connection = connect(&specs, false)?;
    match work(&connection) {
        Err(Failure::CesStatus(status, _))
            if connection.from_cache && matches!(status, 400 | 404) =>
        {
            let key = connection.cache_key.clone();
            update_cache(|cache| {
                cache.remove(&key);
            })?;
            let fresh = connect(&specs, true)?;
            let found = work(&fresh);
            fresh.save_names();
            found
        }
        other => {
            connection.save_names();
            other
        }
    }
}

/// Runs `work` with a CES connection whose catalog was just set up, as Python sets it up on
/// every call: for the commands that write Scores, where a kept catalog that went stale would
/// fail each write instead of failing the read that retries.
pub fn with_fresh_ces<T>(work: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
    let connection = connect(&deterministic(), true)?;
    let found = work(&connection);
    connection.save_names();
    found
}
