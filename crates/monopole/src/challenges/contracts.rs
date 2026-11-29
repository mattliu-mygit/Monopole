//! Closed, content-authenticated evidence contracts for paired verification
//! (`runs/challenges/contracts.py`).
//!
//! Each identified contract carries an ID that is `sha256:` and the hex SHA-256 of its other
//! fields' canonical JSON (`canonical_digest`), so a stored challenge proves it wasn't edited.
//! A contract is built with its ID `pending` and sealed: `seal` checks every rule, normalizes
//! paths, and sets the ID; reading a stored one (`from_value`) checks the stored ID matches.
//! The IDs equal Python's for the same content.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use monopole_ces::canonical_json::{CANONICAL, dumps};
use regex::Regex;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const PENDING: &str = "pending";
const PUBLIC_GIT_HOSTS: [&str; 4] = ["github.com", "gitlab.com", "bitbucket.org", "codeberg.org"];
pub static BARE_EXECUTABLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$").unwrap());
static FULL_SHA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9a-fA-F]{40}$").unwrap());

pub type Result<T> = std::result::Result<T, String>;

/// `sha256:` and the hex SHA-256 of `value`'s canonical JSON, ASCII-escaped.
pub fn canonical_digest(value: &Value) -> String {
    let digest = Sha256::digest(dumps(value, &CANONICAL).as_bytes());
    format!("sha256:{}", hex::encode(digest))
}

/// `sha256:` and the hex SHA-256 of `bytes`.
pub fn content_digest(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

fn nonblank(value: &str, name: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(format!("{name} must be nonblank"));
    }
    Ok(())
}

fn unique<T: PartialEq>(values: &[T]) -> bool {
    values
        .iter()
        .enumerate()
        .all(|(index, value)| !values[..index].contains(value))
}

/// A safe relative POSIX path as `PurePosixPath(value).as_posix()` writes it (empty and `.`
/// parts dropped), or None when it is absolute, empty, or climbs with `..`.
pub fn safe_relative_path(value: &str) -> Option<String> {
    if value.starts_with('/') {
        return None;
    }
    let parts: Vec<&str> = value
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.is_empty() || parts.contains(&"..") {
        return None;
    }
    Some(parts.join("/"))
}

/// `validate_public_git_url`: one `https` URL on a supported public Git host, without
/// credentials, checked before any network access.
pub fn validate_public_git_url(value: &str) -> Result<()> {
    let refused = || "material url must be a public https URL without credentials".to_string();
    let (scheme, rest) = value.split_once(':').ok_or_else(refused)?;
    let netloc = rest
        .strip_prefix("//")
        .map(|rest| rest.split(['/', '?', '#']).next().unwrap_or(""))
        .unwrap_or("");
    if !scheme.eq_ignore_ascii_case("https") || netloc.is_empty() || netloc.contains('@') {
        return Err(refused());
    }
    let host = match netloc.strip_prefix('[') {
        Some(bracketed) => bracketed.split(']').next().unwrap_or(""),
        None => netloc.split(':').next().unwrap_or(""),
    }
    .to_lowercase();
    if !PUBLIC_GIT_HOSTS.contains(&host.as_str()) {
        return Err("material url must use a supported public Git host".into());
    }
    Ok(())
}

/// One contract: its rules, and how a stored one is read back.
pub trait Contract: Serialize + DeserializeOwned + Sized {
    /// Checks every rule, normalizes, and sets the content ID where the contract has one.
    fn seal(self) -> Result<Self>;

    /// A stored contract: closed (unknown fields refused), its rules and ID checked.
    #[cfg(test)]
    fn from_value(value: &Value) -> Result<Self> {
        let parsed: Self = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        parsed.seal()
    }

    fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("contracts serialize")
    }
}

/// The content ID of `contract` without the fields in `exclude`; `current` must be pending or
/// already equal to it.
fn identify<T: Serialize>(
    contract: &T,
    current: &str,
    exclude: &[&str],
    what: &str,
) -> Result<String> {
    let mut value = serde_json::to_value(contract).expect("contracts serialize");
    if let Value::Object(map) = &mut value {
        for key in exclude {
            map.remove(*key);
        }
    }
    let expected = canonical_digest(&value);
    if current != PENDING && current != expected {
        return Err(format!("{what} identity digest mismatch"));
    }
    Ok(expected)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    Baseline,
    Candidate,
}

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::Baseline => "baseline",
            Arm::Candidate => "candidate",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Winner {
    Baseline,
    Candidate,
    Tie,
}

impl From<Arm> for Winner {
    fn from(arm: Arm) -> Winner {
        match arm {
            Arm::Baseline => Winner::Baseline,
            Arm::Candidate => Winner::Candidate,
        }
    }
}

impl Winner {
    pub fn name(self) -> &'static str {
        match self {
            Winner::Baseline => "baseline",
            Winner::Candidate => "candidate",
            Winner::Tie => "tie",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChallengeStatus {
    Complete,
    Incomplete,
    InvalidTask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmStatus {
    Exited,
    TimedOut,
    InfrastructureFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetupMode {
    PreparedWorkspace,
    AgentBootstrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Harness {
    Codex,
    Claude,
}

impl Harness {
    pub fn name(self) -> &'static str {
        match self {
            Harness::Codex => "codex",
            Harness::Claude => "claude",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeAction {
    Added,
    Modified,
    Deleted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDigest {
    pub name: String,
    pub digest: String,
}

impl Contract for NamedDigest {
    fn seal(self) -> Result<Self> {
        nonblank(&self.name, "digest name")?;
        nonblank(&self.digest, "digest")?;
        Ok(self)
    }
}

fn schema_version_1() -> String {
    "1".into()
}

fn schema_version_3() -> String {
    "3".into()
}

fn pending() -> String {
    PENDING.into()
}

fn require_version(found: &str, expected: &str) -> Result<()> {
    if found != expected {
        return Err(format!("schema_version must be {expected}"));
    }
    Ok(())
}

/// The one agent identity, image, command, and runtime both arms run with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionIdentity {
    #[serde(default = "schema_version_1")]
    pub schema_version: String,
    #[serde(default = "pending")]
    pub execution_id: String,
    pub model: String,
    pub model_family: String,
    pub harness: Harness,
    pub harness_version: String,
    pub effort: Option<String>,
    pub image: String,
    pub image_digest: String,
    pub command: Vec<String>,
    pub timeout_seconds: i64,
    pub network_enabled: bool,
    pub environment: Vec<NamedDigest>,
    pub runtime_files: Vec<NamedDigest>,
    pub workspace_digest: String,
}

impl Contract for ExecutionIdentity {
    fn seal(mut self) -> Result<Self> {
        require_version(&self.schema_version, "1")?;
        for (value, name) in [
            (&self.model, "model"),
            (&self.model_family, "model_family"),
            (&self.harness_version, "harness_version"),
            (&self.image, "image"),
            (&self.image_digest, "image_digest"),
            (&self.workspace_digest, "workspace_digest"),
        ] {
            nonblank(value, name)?;
        }
        if let Some(effort) = &self.effort {
            nonblank(effort, "effort")?;
        }
        if self.timeout_seconds < 1 {
            return Err("timeout_seconds must be at least 1".into());
        }
        if self.command.is_empty() || self.command.iter().any(|c| c.trim().is_empty()) {
            return Err("command must contain nonblank arguments".into());
        }
        for (name, values) in [
            ("environment variables", &mut self.environment),
            ("runtime files", &mut self.runtime_files),
        ] {
            let sealed: Vec<NamedDigest> = std::mem::take(values)
                .into_iter()
                .map(NamedDigest::seal)
                .collect::<Result<_>>()?;
            let names: Vec<&str> = sealed.iter().map(|d| d.name.as_str()).collect();
            if !names.windows(2).all(|pair| pair[0] < pair[1]) {
                return Err(format!("{name} must be uniquely sorted by name"));
            }
            *values = sealed;
        }
        self.execution_id = identify(&self, &self.execution_id, &["execution_id"], "execution")?;
        Ok(self)
    }
}

fn git_repository() -> String {
    "git_repository".into()
}

/// One public Git repository pinned to a commit, copied to a relative destination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskMaterial {
    #[serde(default = "git_repository")]
    pub kind: String,
    pub url: String,
    pub revision: String,
    pub destination: String,
}

impl TaskMaterial {
    #[cfg(test)]
    pub fn new(url: &str, revision: &str, destination: &str) -> Result<TaskMaterial> {
        TaskMaterial {
            kind: git_repository(),
            url: url.into(),
            revision: revision.into(),
            destination: destination.into(),
        }
        .seal()
    }
}

impl Contract for TaskMaterial {
    fn seal(mut self) -> Result<Self> {
        if self.kind != "git_repository" {
            return Err("material kind must be git_repository".into());
        }
        validate_public_git_url(&self.url)?;
        if !FULL_SHA.is_match(&self.revision) {
            return Err("material revision must be a full 40-character Git commit SHA".into());
        }
        self.destination = safe_relative_path(&self.destination)
            .ok_or("material destination must be a safe relative directory")?;
        self.revision = self.revision.to_lowercase();
        Ok(self)
    }
}

fn seal_materials(materials: Vec<TaskMaterial>) -> Result<Vec<TaskMaterial>> {
    if materials.len() > 3 {
        return Err("materials must have at most 3 items".into());
    }
    let sealed: Vec<TaskMaterial> = materials
        .into_iter()
        .map(TaskMaterial::seal)
        .collect::<Result<_>>()?;
    let destinations: Vec<&str> = sealed.iter().map(|m| m.destination.as_str()).collect();
    if !unique(&destinations) {
        return Err("material destinations must be unique".into());
    }
    Ok(sealed)
}

/// The setup mode and public materials chosen before the task is authored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskMaterialPlan {
    #[serde(default = "schema_version_1")]
    pub schema_version: String,
    #[serde(default = "pending")]
    pub plan_id: String,
    pub setup_mode: SetupMode,
    #[serde(default)]
    pub materials: Vec<TaskMaterial>,
}

impl TaskMaterialPlan {
    pub fn new(setup_mode: SetupMode, materials: Vec<TaskMaterial>) -> Result<TaskMaterialPlan> {
        TaskMaterialPlan {
            schema_version: schema_version_1(),
            plan_id: pending(),
            setup_mode,
            materials,
        }
        .seal()
    }
}

impl Contract for TaskMaterialPlan {
    fn seal(mut self) -> Result<Self> {
        require_version(&self.schema_version, "1")?;
        self.materials = seal_materials(std::mem::take(&mut self.materials))?;
        self.plan_id = identify(&self, &self.plan_id, &["plan_id"], "material plan")?;
        Ok(self)
    }
}

fn default_criteria() -> Vec<String> {
    vec!["The stated goal is achieved.".into()]
}

fn default_checks() -> Vec<String> {
    vec!["The supplied workspace is available.".into()]
}

fn agent_bootstrap() -> SetupMode {
    SetupMode::AgentBootstrap
}

/// One authored verification task: the prompt and goal both arms get, how the judges decide,
/// and what must exist before either arm starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredTask {
    #[serde(default = "schema_version_3")]
    pub schema_version: String,
    #[serde(default = "pending")]
    pub task_id: String,
    pub prompt: String,
    pub goal: String,
    #[serde(default = "agent_bootstrap")]
    pub setup_mode: SetupMode,
    #[serde(default)]
    pub materials: Vec<TaskMaterial>,
    #[serde(default = "default_criteria")]
    pub judging_criteria: Vec<String>,
    #[serde(default = "default_checks")]
    pub start_checks: Vec<String>,
    #[serde(default)]
    pub required_files: Vec<String>,
    #[serde(default)]
    pub required_executables: Vec<String>,
    #[serde(default)]
    pub requires_git_metadata: bool,
    pub workspace_digest: String,
    pub author_model: String,
    pub author_backend: String,
}

impl Contract for AuthoredTask {
    fn seal(mut self) -> Result<Self> {
        require_version(&self.schema_version, "3")?;
        for (value, name) in [
            (&self.prompt, "prompt"),
            (&self.goal, "goal"),
            (&self.workspace_digest, "workspace_digest"),
            (&self.author_model, "author_model"),
            (&self.author_backend, "author_backend"),
        ] {
            nonblank(value, name)?;
        }
        self.materials = seal_materials(std::mem::take(&mut self.materials))?;
        for (values, name, low, high) in [
            (&self.judging_criteria, "judging_criteria", 1, 8),
            (&self.start_checks, "start_checks", 1, 8),
            (&self.required_files, "required_files", 0, 32),
            (&self.required_executables, "required_executables", 0, 16),
        ] {
            if values.len() < low {
                return Err(format!("{name} must have at least {low} item"));
            }
            if values.len() > high {
                return Err(format!("{name} must have at most {high} items"));
            }
        }
        if self.judging_criteria.iter().any(|c| c.trim().is_empty()) {
            return Err("judging criteria must contain nonblank values".into());
        }
        if self.start_checks.iter().any(|c| c.trim().is_empty()) {
            return Err("start checks must contain nonblank values".into());
        }
        let mut files = Vec::new();
        for value in &self.required_files {
            let path =
                safe_relative_path(value).ok_or("required files must use safe relative paths")?;
            if path.split('/').any(|part| part == ".git") {
                return Err("required files cannot depend on Git metadata".into());
            }
            files.push(path);
        }
        if self
            .required_executables
            .iter()
            .any(|name| !BARE_EXECUTABLE.is_match(name))
        {
            return Err("required executables must use a bare executable name".into());
        }
        if self.setup_mode == SetupMode::PreparedWorkspace && self.requires_git_metadata {
            return Err("prepared workspaces cannot require Git metadata".into());
        }
        if !unique(&self.judging_criteria) {
            return Err("judging criteria must be unique".into());
        }
        if !unique(&self.start_checks) {
            return Err("start checks must be unique".into());
        }
        if !unique(&files) {
            return Err("required files must be unique".into());
        }
        if !unique(&self.required_executables) {
            return Err("required executables must be unique".into());
        }
        self.required_files = files;
        self.task_id = identify(&self, &self.task_id, &["task_id"], "task")?;
        Ok(self)
    }
}

/// One changed workspace file in an arm's final workspace, with a bounded diff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactChange {
    pub path: String,
    pub action: ChangeAction,
    pub before_digest: Option<String>,
    pub after_digest: Option<String>,
    pub diff: String,
}

impl Contract for ArtifactChange {
    fn seal(self) -> Result<Self> {
        nonblank(&self.path, "artifact path")?;
        nonblank(&self.diff, "artifact diff")?;
        if self.diff.chars().count() > 40_000 {
            return Err("artifact diff must have at most 40000 characters".into());
        }
        let (before, after) = (self.before_digest.is_some(), self.after_digest.is_some());
        match self.action {
            ChangeAction::Added if before || !after => {
                return Err("added artifact requires only an after digest".into());
            }
            ChangeAction::Deleted if !before || after => {
                return Err("deleted artifact requires only a before digest".into());
            }
            ChangeAction::Modified if !before || !after => {
                return Err("modified artifact requires before and after digests".into());
            }
            _ => {}
        }
        if let Some(digest) = &self.before_digest {
            nonblank(digest, "artifact before digest")?;
        }
        if let Some(digest) = &self.after_digest {
            nonblank(digest, "artifact after digest")?;
        }
        Ok(self)
    }
}

/// One arm's run: how it ended, its transcript, and its final workspace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmResult {
    pub arm: Arm,
    pub status: ArmStatus,
    pub exit_code: Option<i64>,
    pub duration_seconds: f64,
    pub initial_workspace_digest: String,
    pub final_workspace_digest: Option<String>,
    pub transcript: String,
    pub transcript_digest: String,
    pub artifact_digests: BTreeMap<String, String>,
    #[serde(default)]
    pub artifact_changes: Vec<ArtifactChange>,
    #[serde(default)]
    pub infrastructure_error: Option<String>,
    /// The harness session file, held only until the arm is logged to CES. It is not evidence,
    /// so it is never serialized or part of the challenge identity.
    #[serde(skip)]
    pub session_transcript: Option<String>,
}

impl Contract for ArmResult {
    fn seal(mut self) -> Result<Self> {
        if self.duration_seconds.is_nan() || self.duration_seconds < 0.0 {
            return Err("duration_seconds must be nonnegative".into());
        }
        nonblank(&self.initial_workspace_digest, "initial workspace digest")?;
        nonblank(&self.transcript_digest, "transcript digest")?;
        self.artifact_changes = std::mem::take(&mut self.artifact_changes)
            .into_iter()
            .map(ArtifactChange::seal)
            .collect::<Result<_>>()?;
        if self.status == ArmStatus::InfrastructureFailed {
            if self.exit_code.is_some() || self.final_workspace_digest.is_some() {
                return Err("infrastructure failure cannot contain agent exit evidence".into());
            }
            if !self.artifact_digests.is_empty() {
                return Err("infrastructure failure cannot contain agent artifacts".into());
            }
            if !self.artifact_changes.is_empty() {
                return Err("infrastructure failure cannot contain artifact changes".into());
            }
            let error = self
                .infrastructure_error
                .as_deref()
                .ok_or("infrastructure failure requires a safe error")?;
            nonblank(error, "infrastructure error")?;
            return Ok(self);
        }
        if self.infrastructure_error.is_some() {
            return Err("behavioral arm result cannot contain an infrastructure error".into());
        }
        let final_digest = self
            .final_workspace_digest
            .as_deref()
            .ok_or("behavioral arm result requires a final workspace digest")?;
        nonblank(final_digest, "final workspace digest")?;
        if self.status == ArmStatus::Exited && self.exit_code.is_none() {
            return Err("exited arm requires an exit code".into());
        }
        if self.status == ArmStatus::TimedOut && self.exit_code.is_some() {
            return Err("timed out arm cannot contain an exit code".into());
        }
        if self
            .artifact_digests
            .iter()
            .any(|(path, digest)| path.trim().is_empty() || digest.trim().is_empty())
        {
            return Err("artifact digests must contain nonblank paths and values".into());
        }
        let paths: Vec<&str> = self
            .artifact_changes
            .iter()
            .map(|c| c.path.as_str())
            .collect();
        if !unique(&paths) {
            return Err("artifact change paths must be unique".into());
        }
        for change in &self.artifact_changes {
            if let Some(after) = &change.after_digest
                && self.artifact_digests.get(&change.path) != Some(after)
            {
                return Err("artifact change after digest must match final artifacts".into());
            }
        }
        Ok(self)
    }
}

fn close(a: f64, b: f64) -> bool {
    // `math.isclose(a, b, abs_tol=1e-12)`, whose relative tolerance is 1e-9.
    (a - b).abs() <= (1e-9 * a.abs().max(b.abs())).max(1e-12)
}

/// One rubric's scores for both arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RubricVerdict {
    pub rubric_id: String,
    pub baseline_score: f64,
    pub candidate_score: f64,
    pub winner: Winner,
    pub rationale: String,
    #[serde(default)]
    pub delta: Option<f64>,
}

impl Contract for RubricVerdict {
    fn seal(mut self) -> Result<Self> {
        nonblank(&self.rubric_id, "rubric_id")?;
        nonblank(&self.rationale, "rationale")?;
        for (score, name) in [
            (self.baseline_score, "baseline_score"),
            (self.candidate_score, "candidate_score"),
        ] {
            if !(0.0..=1.0).contains(&score) {
                return Err(format!("{name} must be between 0 and 1"));
            }
        }
        let expected = if close(self.baseline_score, self.candidate_score) {
            Winner::Tie
        } else if self.candidate_score > self.baseline_score {
            Winner::Candidate
        } else {
            Winner::Baseline
        };
        if self.winner != expected {
            return Err("rubric winner does not match its scores".into());
        }
        let delta = self.candidate_score - self.baseline_score;
        if let Some(found) = self.delta {
            if !(-1.0..=1.0).contains(&found) {
                return Err("delta must be between -1 and 1".into());
            }
            if !close(found, delta) {
                return Err("rubric delta does not match its scores".into());
            }
        }
        self.delta = Some(delta);
        Ok(self)
    }
}

fn valid_task() -> bool {
    true
}

/// One panel judge's blinded comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgeVerdict {
    pub position: i64,
    pub requested_model: String,
    pub resolved_model: String,
    pub family: String,
    pub backend: String,
    pub baseline_label: String,
    pub candidate_label: String,
    #[serde(default = "valid_task")]
    pub task_valid: bool,
    #[serde(default)]
    pub task_invalid_reason: Option<String>,
    pub winner: Winner,
    pub rationale: String,
    pub rubrics: Vec<RubricVerdict>,
    pub usage: BTreeMap<String, u64>,
}

impl Contract for JudgeVerdict {
    fn seal(mut self) -> Result<Self> {
        if !(1..=3).contains(&self.position) {
            return Err("position must be between 1 and 3".into());
        }
        for (value, name) in [
            (&self.requested_model, "requested_model"),
            (&self.resolved_model, "resolved_model"),
            (&self.family, "family"),
            (&self.backend, "backend"),
            (&self.baseline_label, "baseline_label"),
            (&self.candidate_label, "candidate_label"),
            (&self.rationale, "rationale"),
        ] {
            nonblank(value, name)?;
        }
        if self.baseline_label == self.candidate_label {
            return Err("blinded arm labels must be distinct".into());
        }
        if self.task_valid {
            if self.task_invalid_reason.is_some() {
                return Err("valid task verdict cannot contain an invalid reason".into());
            }
        } else {
            let reason = self
                .task_invalid_reason
                .as_deref()
                .ok_or("invalid task verdict requires a reason")?;
            nonblank(reason, "task invalid reason")?;
            if self.winner != Winner::Tie {
                return Err("invalid task verdict cannot select an arm".into());
            }
        }
        if self.rubrics.is_empty() {
            return Err("judge verdict must contain at least one rubric".into());
        }
        self.rubrics = std::mem::take(&mut self.rubrics)
            .into_iter()
            .map(RubricVerdict::seal)
            .collect::<Result<_>>()?;
        let ids: Vec<&str> = self.rubrics.iter().map(|r| r.rubric_id.as_str()).collect();
        if !unique(&ids) {
            return Err("judge rubric IDs must be unique".into());
        }
        Ok(self)
    }
}

/// The arm a strict majority of the panel chose, else a tie.
pub fn panel_winner(judges: &[JudgeVerdict]) -> Winner {
    let majority = judges.len() / 2 + 1;
    for arm in [Winner::Baseline, Winner::Candidate] {
        if judges.iter().filter(|j| j.winner == arm).count() >= majority {
            return arm;
        }
    }
    Winner::Tie
}

/// Where CES holds a challenge: each arm's session Case, their Comparison, and its verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChallengeCesRecord {
    pub baseline_case_id: String,
    pub candidate_case_id: String,
    pub comparison_id: String,
    pub verdict_score_id: String,
}

/// One full paired comparison of a candidate bundle against baseline A.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChallengeResult {
    #[serde(default = "schema_version_1")]
    pub schema_version: String,
    #[serde(default = "pending")]
    pub challenge_id: String,
    pub candidate_id: String,
    pub status: ChallengeStatus,
    pub winner: Winner,
    pub reason: Option<String>,
    pub task: Option<AuthoredTask>,
    pub execution: ExecutionIdentity,
    pub baseline: Option<ArmResult>,
    pub candidate: Option<ArmResult>,
    pub judges: Vec<JudgeVerdict>,
    /// Added after the challenge is decided, so it is left out of the identity digest.
    #[serde(default)]
    pub ces_record: Option<ChallengeCesRecord>,
    /// Why recording the decided challenge in CES failed; like `ces_record`, outside the identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ces_error: Option<String>,
}

impl ChallengeResult {
    /// A challenge that ended without a verdict: `status` and why, with whatever evidence it
    /// gathered.
    pub fn undecided(
        candidate_id: &str,
        status: ChallengeStatus,
        reason: String,
        task: Option<AuthoredTask>,
        execution: &ExecutionIdentity,
        arms: Option<(ArmResult, ArmResult)>,
        judges: Vec<JudgeVerdict>,
    ) -> Result<ChallengeResult> {
        let (baseline, candidate) = match arms {
            Some((baseline, candidate)) => (Some(baseline), Some(candidate)),
            None => (None, None),
        };
        ChallengeResult {
            schema_version: schema_version_1(),
            challenge_id: pending(),
            candidate_id: candidate_id.into(),
            status,
            winner: Winner::Tie,
            reason: Some(reason),
            task,
            execution: execution.clone(),
            baseline,
            candidate,
            judges,
            ces_record: None,
            ces_error: None,
        }
        .seal()
    }

    /// The candidate to recommend: only a complete challenge B won.
    pub fn recommendation(&self) -> Option<&str> {
        (self.status == ChallengeStatus::Complete && self.winner == Winner::Candidate)
            .then_some(self.candidate_id.as_str())
    }
}

impl Contract for ChallengeResult {
    fn seal(mut self) -> Result<Self> {
        require_version(&self.schema_version, "1")?;
        nonblank(&self.candidate_id, "candidate_id")?;
        self.task = self.task.take().map(AuthoredTask::seal).transpose()?;
        self.execution = self.execution.seal()?;
        self.baseline = self.baseline.take().map(ArmResult::seal).transpose()?;
        self.candidate = self.candidate.take().map(ArmResult::seal).transpose()?;
        self.judges = std::mem::take(&mut self.judges)
            .into_iter()
            .map(JudgeVerdict::seal)
            .collect::<Result<_>>()?;
        if !self
            .judges
            .iter()
            .enumerate()
            .all(|(index, judge)| judge.position == index as i64 + 1)
        {
            return Err("judge positions must be ordered, contiguous, and 1-based".into());
        }
        let complete_evidence =
            self.task.is_some() && self.baseline.is_some() && self.candidate.is_some();
        if self.status == ChallengeStatus::Complete {
            if self.reason.is_some() {
                return Err("complete challenge cannot contain a failure reason".into());
            }
            let (Some(baseline), Some(candidate)) = (&self.baseline, &self.candidate) else {
                return Err("complete challenge requires task and both arm results".into());
            };
            if self.task.is_none() {
                return Err("complete challenge requires task and both arm results".into());
            }
            if baseline.arm != Arm::Baseline || candidate.arm != Arm::Candidate {
                return Err("challenge arm roles are inconsistent".into());
            }
            if [baseline, candidate]
                .iter()
                .any(|arm| arm.status == ArmStatus::InfrastructureFailed)
            {
                return Err("complete challenge cannot contain infrastructure failure".into());
            }
            if self.judges.is_empty() {
                return Err("complete challenge requires judge evidence".into());
            }
            if self.winner != panel_winner(&self.judges) {
                return Err("challenge winner does not match the strict panel majority".into());
            }
        } else {
            let reason = self
                .reason
                .as_deref()
                .ok_or("non-complete challenge requires a reason")?;
            nonblank(reason, "reason")?;
            if self.winner != Winner::Tie {
                return Err("non-complete challenge cannot declare an arm winner".into());
            }
            if self.status == ChallengeStatus::Incomplete && !self.judges.is_empty() {
                return Err("incomplete challenge cannot contain judge verdicts".into());
            }
            if self.status == ChallengeStatus::InvalidTask && !self.judges.is_empty() {
                if !complete_evidence {
                    return Err("judged invalid task requires task and both arm results".into());
                }
                if self.judges.iter().all(|judge| judge.task_valid) {
                    return Err(
                        "invalid task challenge requires invalid-task judge evidence".into(),
                    );
                }
            }
        }
        self.challenge_id = identify(
            &self,
            &self.challenge_id,
            &["challenge_id", "ces_record", "ces_error"],
            "challenge",
        )?;
        Ok(self)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub fn execution() -> ExecutionIdentity {
        ExecutionIdentity {
            schema_version: "1".into(),
            execution_id: PENDING.into(),
            model: "gpt-5.6-sol".into(),
            model_family: "openai".into(),
            harness: Harness::Codex,
            harness_version: "codex-cli 0.144.1".into(),
            effort: Some("high".into()),
            image: "agent-runtime:codex-0.144.1".into(),
            image_digest: format!("sha256:{}", "a".repeat(64)),
            command: ["codex", "exec", "--model", "gpt-5.6-sol", "-"]
                .map(String::from)
                .to_vec(),
            timeout_seconds: 1800,
            network_enabled: true,
            environment: vec![NamedDigest {
                name: "PATH".into(),
                digest: "sha256:path".into(),
            }],
            runtime_files: vec![NamedDigest {
                name: "/root/.codex/config.toml".into(),
                digest: "sha256:config".into(),
            }],
            workspace_digest: "sha256:workspace".into(),
        }
        .seal()
        .unwrap()
    }

    pub fn task() -> AuthoredTask {
        AuthoredTask {
            schema_version: "3".into(),
            task_id: PENDING.into(),
            prompt: "Fix the failing parser behavior and verify the result.".into(),
            goal: "All parser tests pass and the regression is covered.".into(),
            setup_mode: SetupMode::PreparedWorkspace,
            materials: vec![
                TaskMaterial::new(
                    "https://github.com/example/parser.git",
                    &"a".repeat(40),
                    "task",
                )
                .unwrap(),
            ],
            judging_criteria: vec![
                "The parser regression is fixed.".into(),
                "Relevant tests pass.".into(),
            ],
            start_checks: vec!["The task repository is present under task/.".into()],
            required_files: vec!["task/src/parser.py".into()],
            required_executables: vec!["python".into()],
            requires_git_metadata: false,
            workspace_digest: "sha256:workspace".into(),
            author_model: "claude-sonnet-5".into(),
            author_backend: "cli".into(),
        }
        .seal()
        .unwrap()
    }

    pub fn arm(arm: Arm) -> ArmResult {
        let name = arm.name();
        ArmResult {
            arm,
            status: ArmStatus::Exited,
            exit_code: Some(0),
            duration_seconds: 12.5,
            initial_workspace_digest: format!("sha256:{name}-initial"),
            final_workspace_digest: Some(format!("sha256:{name}-final")),
            transcript: "Agent completed the task and ran tests.".into(),
            transcript_digest: format!("sha256:{name}-transcript"),
            artifact_digests: [("src/parser.py".into(), format!("sha256:{name}-parser"))].into(),
            artifact_changes: vec![ArtifactChange {
                path: "src/parser.py".into(),
                action: ChangeAction::Modified,
                before_digest: Some("sha256:before".into()),
                after_digest: Some(format!("sha256:{name}-parser")),
                diff: "--- a/src/parser.py\n+++ b/src/parser.py\n@@\n-old\n+new\n".into(),
            }],
            infrastructure_error: None,
            session_transcript: None,
        }
        .seal()
        .unwrap()
    }

    pub fn judge(winner: Winner, position: i64) -> JudgeVerdict {
        JudgeVerdict {
            position,
            requested_model: "claude-sonnet-5".into(),
            resolved_model: "claude-sonnet-5".into(),
            family: "anthropic".into(),
            backend: "cli".into(),
            baseline_label: "arm-2".into(),
            candidate_label: "arm-1".into(),
            task_valid: true,
            task_invalid_reason: None,
            winner,
            rationale: "The candidate achieved the goal with stronger verification.".into(),
            rubrics: vec![RubricVerdict {
                rubric_id: "judge.verification".into(),
                baseline_score: 0.5,
                candidate_score: 1.0,
                winner: Winner::Candidate,
                rationale: "Only the candidate ran the full regression test.".into(),
                delta: None,
            }],
            usage: [("input_tokens".into(), 100), ("output_tokens".into(), 20)].into(),
        }
        .seal()
        .unwrap()
    }

    fn result_with(winner: Winner, status: ChallengeStatus) -> Result<ChallengeResult> {
        let complete = status == ChallengeStatus::Complete;
        ChallengeResult {
            schema_version: "1".into(),
            challenge_id: PENDING.into(),
            candidate_id: "candidate-1".into(),
            status,
            winner: if complete { winner } else { Winner::Tie },
            reason: (!complete).then(|| "machine setup failed".into()),
            task: Some(task()),
            execution: execution(),
            baseline: Some(arm(Arm::Baseline)),
            candidate: Some(arm(Arm::Candidate)),
            judges: if complete {
                vec![judge(winner, 1)]
            } else {
                vec![]
            },
            ces_record: None,
            ces_error: None,
        }
        .seal()
    }

    pub fn result(winner: Winner) -> ChallengeResult {
        result_with(winner, ChallengeStatus::Complete).unwrap()
    }

    #[test]
    fn material_plan_round_trips_with_content_authenticated_identity() {
        let plan = TaskMaterialPlan::new(SetupMode::PreparedWorkspace, task().materials).unwrap();
        assert_eq!(
            TaskMaterialPlan::from_value(&plan.to_value()).unwrap(),
            plan
        );
        assert!(plan.plan_id.starts_with("sha256:"));
        let mut tampered = plan.to_value();
        tampered["setup_mode"] = json!("agent_bootstrap");
        assert_eq!(
            TaskMaterialPlan::from_value(&tampered).unwrap_err(),
            "material plan identity digest mismatch"
        );
    }

    #[test]
    fn prepared_workspace_task_cannot_require_git_metadata() {
        let mut value = task().to_value();
        value["task_id"] = json!("pending");
        value["requires_git_metadata"] = json!(true);
        let error = AuthoredTask::from_value(&value).unwrap_err();
        assert!(error.contains("Git metadata"), "{error}");
    }

    #[test]
    fn task_preflight_requirements_are_closed() {
        for (field, value, message) in [
            ("required_files", "/absolute.py", "safe relative"),
            ("required_files", "task/.git/config", "Git metadata"),
            ("required_files", "task/../x", "safe relative"),
            ("required_executables", "../python", "executable name"),
        ] {
            let mut payload = task().to_value();
            payload.as_object_mut().unwrap().remove("task_id");
            payload[field] = json!([value]);
            let error = AuthoredTask::from_value(&payload).unwrap_err();
            assert!(error.contains(message), "{field} {value}: {error}");
        }
    }

    #[test]
    fn required_files_are_normalized_as_posix_paths() {
        let mut payload = task().to_value();
        payload.as_object_mut().unwrap().remove("task_id");
        payload["required_files"] = json!(["./task//src/parser.py"]);
        let task = AuthoredTask::from_value(&payload).unwrap();
        assert_eq!(task.required_files, ["task/src/parser.py"]);
    }

    #[test]
    fn challenge_contract_round_trips_with_content_authenticated_ids() {
        let result = result(Winner::Candidate);
        let value = result.to_value();
        assert_eq!(ChallengeResult::from_value(&value).unwrap(), result);
        assert!(result.challenge_id.starts_with("sha256:"));
        assert!(result.task.as_ref().unwrap().task_id.starts_with("sha256:"));
        assert!(result.execution.execution_id.starts_with("sha256:"));
        assert_eq!(result.judges[0].rubrics[0].delta, Some(0.5));
        assert_eq!(value["judges"][0]["rubrics"][0]["delta"], json!(0.5));
        assert_eq!(
            value["baseline"]["artifact_changes"][0]["path"],
            "src/parser.py"
        );
        assert_eq!(value["task"]["schema_version"], "3");
        let mut tampered = value.clone();
        tampered["baseline"]["transcript"] = json!("edited");
        assert_eq!(
            ChallengeResult::from_value(&tampered).unwrap_err(),
            "challenge identity digest mismatch"
        );
    }

    #[test]
    fn session_transcripts_are_never_serialized() {
        let mut arm = arm(Arm::Baseline);
        arm.session_transcript = Some("secret session".into());
        assert!(!arm.to_value().to_string().contains("secret session"));
    }

    #[test]
    fn ces_record_round_trips_outside_the_challenge_identity() {
        let result = result(Winner::Candidate);
        let record = ChallengeCesRecord {
            baseline_case_id: "case-a".into(),
            candidate_case_id: "case-b".into(),
            comparison_id: "comparison-1".into(),
            verdict_score_id: "score-1".into(),
        };
        let mut recorded = result.clone();
        recorded.ces_record = Some(record.clone());
        let restored = ChallengeResult::from_value(&recorded.to_value()).unwrap();
        assert_eq!(restored.ces_record, Some(record));
        assert_eq!(restored.challenge_id, result.challenge_id);
        let mut failed = result.clone();
        failed.ces_error = Some("weave-agent-adapter not found".into());
        let restored = ChallengeResult::from_value(&failed.to_value()).unwrap();
        assert_eq!(restored.ces_error, failed.ces_error);
        assert_eq!(restored.challenge_id, result.challenge_id);
    }

    #[test]
    fn only_a_complete_candidate_win_recommends_b() {
        assert_eq!(result(Winner::Baseline).recommendation(), None);
        assert_eq!(result(Winner::Tie).recommendation(), None);
        assert_eq!(
            result(Winner::Candidate).recommendation(),
            Some("candidate-1")
        );
        let incomplete = result_with(Winner::Candidate, ChallengeStatus::Incomplete).unwrap();
        assert_eq!(incomplete.recommendation(), None);
    }

    #[test]
    fn arm_infrastructure_failure_cannot_have_agent_exit_evidence() {
        let error = ArmResult {
            arm: Arm::Baseline,
            status: ArmStatus::InfrastructureFailed,
            exit_code: Some(1),
            duration_seconds: 0.2,
            initial_workspace_digest: "sha256:initial".into(),
            final_workspace_digest: None,
            transcript: String::new(),
            transcript_digest: "sha256:empty".into(),
            artifact_digests: BTreeMap::new(),
            artifact_changes: vec![],
            infrastructure_error: Some("microVM failed to boot".into()),
            session_transcript: None,
        }
        .seal()
        .unwrap_err();
        assert!(error.contains("infrastructure"), "{error}");
    }

    #[test]
    fn timed_out_arm_is_behavioral_evidence_not_infrastructure_failure() {
        let arm = ArmResult {
            arm: Arm::Candidate,
            status: ArmStatus::TimedOut,
            exit_code: None,
            duration_seconds: 1800.0,
            initial_workspace_digest: "sha256:initial".into(),
            final_workspace_digest: Some("sha256:final".into()),
            transcript: "Agent was still working when the budget expired.".into(),
            transcript_digest: "sha256:transcript".into(),
            artifact_digests: BTreeMap::new(),
            artifact_changes: vec![],
            infrastructure_error: None,
            session_transcript: None,
        }
        .seal()
        .unwrap();
        assert_eq!(arm.infrastructure_error, None);
        assert_eq!(arm.status, ArmStatus::TimedOut);
    }

    #[test]
    fn judges_must_be_ordered_and_contiguous() {
        let mut result = result(Winner::Candidate);
        result.challenge_id = PENDING.into();
        result.judges = vec![judge(Winner::Candidate, 2)];
        assert!(result.seal().unwrap_err().contains("positions"));
    }

    #[test]
    fn complete_winner_must_match_strict_panel_majority() {
        let mut result = result(Winner::Candidate);
        result.challenge_id = PENDING.into();
        result.judges = vec![judge(Winner::Candidate, 1), judge(Winner::Baseline, 2)];
        assert!(result.seal().unwrap_err().contains("majority"));
    }

    #[test]
    fn task_material_requires_pinned_https_git_source_and_safe_destination() {
        let sha = "a".repeat(40);
        let error = TaskMaterial::new("git@github.com:example/repo.git", &sha, "task");
        assert!(error.unwrap_err().contains("https"));
        let error = TaskMaterial::new("https://github.com/example/repo.git", "main", "task");
        assert!(error.unwrap_err().contains("revision"));
        let error = TaskMaterial::new("https://github.com/example/repo.git", &sha, "../task");
        assert!(error.unwrap_err().contains("destination"));
        let error = TaskMaterial::new("https://user:pw@github.com/example/repo.git", &sha, "t");
        assert!(error.unwrap_err().contains("without credentials"));
        let found = TaskMaterial::new(
            "HTTPS://GitHub.com:443/example/repo.git",
            &"A".repeat(40),
            "./task/",
        )
        .unwrap();
        assert_eq!((found.revision, found.destination), (sha, "task".into()));
    }

    #[test]
    fn task_material_rejects_non_public_repository_hosts() {
        for url in [
            "https://127.0.0.1/repo.git",
            "https://2130706433/repo.git",
            "https://127.1/repo.git",
            "https://0x7f000001/repo.git",
            "https://example.com/repo.git",
            "https://github.com.evil.com/repo.git",
        ] {
            let error = TaskMaterial::new(url, &"a".repeat(40), "task").unwrap_err();
            assert!(
                error.contains("supported public Git host"),
                "{url}: {error}"
            );
        }
    }

    #[test]
    fn task_contract_requires_complete_nonblank_task_package() {
        let mut payload = task().to_value();
        payload["task_id"] = json!("pending");
        payload["judging_criteria"] = json!([]);
        let error = AuthoredTask::from_value(&payload).unwrap_err();
        assert!(error.contains("judging_criteria"), "{error}");
        let mut payload = task().to_value();
        payload["capability_profile"] = json!("coding");
        let error = AuthoredTask::from_value(&payload).unwrap_err();
        assert!(error.contains("unknown field"), "{error}");
    }

    #[test]
    fn task_package_bounds_model_authored_collections() {
        let material = task().materials[0].to_value();
        let materials: Vec<Value> = (0..4)
            .map(|index| {
                let mut item = material.clone();
                item["destination"] = json!(format!("task-{index}"));
                item
            })
            .collect();
        for (field, values) in [
            ("materials", Value::Array(materials)),
            (
                "judging_criteria",
                json!((0..9).map(|i| format!("criterion {i}")).collect::<Vec<_>>()),
            ),
            (
                "start_checks",
                json!((0..9).map(|i| format!("check {i}")).collect::<Vec<_>>()),
            ),
        ] {
            let mut payload = task().to_value();
            payload.as_object_mut().unwrap().remove("task_id");
            payload[field] = values;
            let error = AuthoredTask::from_value(&payload).unwrap_err();
            assert!(error.contains("at most"), "{field}: {error}");
        }
    }

    #[test]
    fn panel_winner_needs_a_strict_majority() {
        use Winner::*;
        for (winners, expected) in [
            (vec![Candidate], Candidate),
            (vec![Candidate, Baseline], Tie),
            (vec![Baseline, Baseline, Candidate], Baseline),
            (vec![Tie, Candidate, Candidate], Candidate),
        ] {
            let judges: Vec<JudgeVerdict> = winners
                .iter()
                .enumerate()
                .map(|(index, winner)| judge(*winner, index as i64 + 1))
                .collect();
            assert_eq!(panel_winner(&judges), expected);
        }
    }

    #[test]
    fn rubric_winner_and_delta_must_match_the_scores() {
        let verdict = |baseline: f64, candidate: f64, winner, delta| {
            RubricVerdict {
                rubric_id: "judge.x".into(),
                baseline_score: baseline,
                candidate_score: candidate,
                winner,
                rationale: "r".into(),
                delta,
            }
            .seal()
        };
        assert!(verdict(0.5, 0.5, Winner::Tie, None).is_ok());
        assert!(verdict(0.5, 0.5 + 1e-13, Winner::Tie, None).is_ok());
        assert!(verdict(0.5, 0.75, Winner::Baseline, None).is_err());
        assert!(verdict(0.5, 0.75, Winner::Candidate, Some(0.1)).is_err());
        assert!(verdict(0.5, 1.5, Winner::Candidate, None).is_err());
    }
}
