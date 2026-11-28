//! Proposal review and promotion as plugin actions (`runs/review.py` `ReviewService`,
//! `runs/promotion.py` `TargetPromoter`, `plugin/review.py`).
//!
//! Every decision names the review revision it read (`--revision`, and `--draft-revision` while
//! an edited draft is saved); the run store's compare-and-swap refuses it when the review moved
//! on, which exits 10 so the page reads the run again. Promotion confirms first: the request
//! lists each file with a diff from the evaluated baseline, after a drift check over the whole
//! managed scope. Files are written whole, one at a time, each atomically (temporary file, then
//! rename or link); a file that fails stops the rest and leaves earlier ones applied, and the
//! receipt records each file's outcome. There is no journal or rollback.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::confirm;
use crate::failure::{Failure, Result, refused};
use crate::runs::store::{Run, Store, StoreError};
use crate::targets::{self, Registry};

/// Why a review decision was refused (`ReviewServiceError` and its subclasses).
#[derive(Debug)]
pub enum ReviewError {
    /// `ReviewRequestError` / `ReviewNotFoundError`: the decision itself is invalid.
    Request(String),
    /// `ReviewConflictError`: the review, run, or managed files moved on.
    Conflict(String),
    /// `ReviewOperationError`: a write failed; `manual` names files to check by hand.
    Operation {
        message: String,
        manual: Vec<String>,
    },
}

impl From<ReviewError> for Failure {
    fn from(error: ReviewError) -> Failure {
        match error {
            ReviewError::Conflict(text) => {
                Failure::ReviewConflict(format!("{text}. Read the run again and retry."))
            }
            ReviewError::Request(text) => refused(text),
            ReviewError::Operation { message, manual } => {
                let note = if manual.is_empty() {
                    String::new()
                } else {
                    format!(" Check these files by hand: {}.", manual.join(", "))
                };
                refused(format!("{message}.{note}"))
            }
        }
    }
}

type Outcome<T> = std::result::Result<T, ReviewError>;

fn conflict<T>(text: impl Into<String>) -> Outcome<T> {
    Err(ReviewError::Conflict(text.into()))
}

fn request<T>(text: impl Into<String>) -> Outcome<T> {
    Err(ReviewError::Request(text.into()))
}

// ---- bundles -------------------------------------------------------------------------------

/// One file promotion writes: `create` or `update`, with its before and after snapshots.
#[derive(Debug, Clone)]
pub struct Action {
    pub action: &'static str,
    pub locator: String,
    pub before: Value,
    pub after: Value,
}

fn targets_of(bundle: &Value) -> Vec<Value> {
    bundle["targets"].as_array().cloned().unwrap_or_default()
}

fn locators(bundle: &Value) -> Vec<String> {
    targets_of(bundle)
        .iter()
        .filter_map(|t| t["locator"].as_str().map(str::to_string))
        .collect()
}

fn target<'a>(bundle: &'a Value, locator: &str) -> Option<&'a Value> {
    bundle["targets"]
        .as_array()?
        .iter()
        .find(|t| t["locator"] == locator)
}

fn missing_like(target: &Value) -> Value {
    let mut missing = targets::target_snapshot(target["locator"].as_str().unwrap_or(""), None);
    missing["kind"] = target["kind"].clone();
    missing["display_name"] = target["display_name"].clone();
    missing["path"] = target["path"].clone();
    missing
}

/// `compare_bundles`: the create and update actions from `past` to `proposed`, by locator.
pub fn compare(past: &Value, proposed: &Value) -> std::result::Result<Vec<Action>, String> {
    if past["scope"] != proposed["scope"] {
        return Err("bundle scopes do not match".into());
    }
    let all: BTreeSet<String> = locators(past)
        .into_iter()
        .chain(locators(proposed))
        .collect();
    let mut actions = Vec::new();
    for locator in all {
        let before = target(past, &locator).cloned();
        let after = target(proposed, &locator).cloned();
        let before = before.unwrap_or_else(|| missing_like(after.as_ref().unwrap()));
        let after = after.unwrap_or_else(|| missing_like(&before));
        if before["kind"] != after["kind"] {
            return Err("one locator has multiple target kinds".into());
        }
        let action = match (before["exists"] == true, after["exists"] == true) {
            (false, true) => Some("create"),
            (true, false) => return Err("delete actions are not supported".into()),
            (true, true) if before["revision"] != after["revision"] => Some("update"),
            _ => None,
        };
        if let Some(action) = action {
            actions.push(Action {
                action,
                locator,
                before,
                after,
            });
        }
    }
    Ok(actions)
}

/// `validate_edited_bundle`: edited draft C keeps B's targets and A-to-B actions, changing only
/// content.
pub fn validate_edited(
    baseline: &Value,
    evaluated: &Value,
    edited: &Value,
) -> std::result::Result<(), String> {
    if baseline["scope"] != evaluated["scope"] || evaluated["scope"] != edited["scope"] {
        return Err("edited bundle scope must match evaluated evidence".into());
    }
    if locators(evaluated) != locators(edited) {
        return Err("edited bundle must preserve evaluated target membership".into());
    }
    for locator in locators(evaluated) {
        let (a, b) = (
            target(evaluated, &locator).unwrap(),
            target(edited, &locator).unwrap(),
        );
        if ["kind", "locator", "display_name", "path", "exists"]
            .iter()
            .any(|k| a[*k] != b[*k])
        {
            return Err("edited bundle may change only evaluated target content".into());
        }
    }
    let actions = |bundle: &Value| -> std::result::Result<BTreeSet<(String, String)>, String> {
        Ok(compare(baseline, bundle)?
            .into_iter()
            .map(|a| (a.action.to_string(), a.locator))
            .collect())
    };
    if actions(evaluated)? != actions(edited)? {
        return Err("edited bundle must preserve evaluated create/update actions".into());
    }
    Ok(())
}

// ---- the drift check -----------------------------------------------------------------------

fn load_registry(path: Option<&str>) -> std::result::Result<Registry, targets::PromotionError> {
    let Some(path) = path.filter(|p| !p.is_empty()) else {
        return Err(targets::PromotionError {
            message: "No target registry is set in Monopole's settings".into(),
            changed: Vec::new(),
        });
    };
    let path = crate::state::expand_user(path).display().to_string();
    Registry::load(&path).map_err(|error| targets::PromotionError {
        message: format!("The target registry {path} can't be read: {error}"),
        changed: Vec::new(),
    })
}

/// The live drift check (`_drift`): the current capture, the changed locators, and why it no
/// longer matches `baseline` (None when it does).
pub fn drift(
    baseline: &Value,
    registry: Option<&str>,
) -> Outcome<(Option<Value>, Vec<String>, Option<String>)> {
    let baseline_locators = locators(baseline);
    let captured = match load_registry(registry) {
        Ok(registry) => registry
            .capture_including(&baseline_locators)
            .map_err(|message| ReviewError::Operation {
                message,
                manual: Vec::new(),
            })?,
        Err(error) => Err(error),
    };
    Ok(match captured {
        Err(error) => {
            let changed = if error.changed.is_empty() {
                baseline_locators
            } else {
                error.changed
            };
            (None, changed, Some(error.message))
        }
        Ok(current) if current == *baseline => (Some(current), Vec::new(), None),
        Ok(current) if current["scope"] != baseline["scope"] => {
            let all: BTreeSet<String> = baseline_locators
                .into_iter()
                .chain(locators(&current))
                .collect();
            (
                Some(current),
                all.into_iter().collect(),
                Some("target_changed".into()),
            )
        }
        Ok(current) => {
            let changed = targets::changed_locators(baseline, &current);
            (Some(current), changed, Some("baseline_changed".into()))
        }
    })
}

const STALE: &str = "The complete managed scope changed after baseline evaluation";

// ---- the service ---------------------------------------------------------------------------

/// The pending review's decision (`PromotionPlan`).
pub struct Plan {
    pub candidate_id: String,
    pub past: Value,
    pub candidate: Value,
    pub promoted: Value,
    pub edited: bool,
    pub sandbox_verified: bool,
}

pub struct Service<'a> {
    pub store: &'a Store,
    pub registry: Option<&'a str>,
}

fn store_error(error: StoreError) -> ReviewError {
    match error {
        StoreError::Conflict(text) => ReviewError::Conflict(text),
        _ => ReviewError::Operation {
            message: "Reflection review could not be persisted".into(),
            manual: Vec::new(),
        },
    }
}

impl Service<'_> {
    fn load(&self, run_id: &str) -> Outcome<Run> {
        match self.store.get(run_id) {
            Ok(Some(run)) => Ok(run),
            Ok(None) => request(format!("Run {run_id} was not found")),
            Err(error) => Err(store_error(error)),
        }
    }

    fn pending(&self, run: Run, expected: i64) -> Outcome<(Run, Map<String, Value>)> {
        if expected < 0 {
            return request("expected_revision must be a non-negative integer");
        }
        if expected != run.reflection_review_revision {
            return conflict("Reflection review revision is stale");
        }
        if run.status != "complete" {
            return conflict(format!(
                "Reflection review actions require a completed run; current status is {}",
                run.status
            ));
        }
        let Some(Value::Object(review)) = run.reflection_review.clone() else {
            return conflict("Run has no persisted reflection review");
        };
        if review.get("status") != Some(&json!("pending")) {
            return conflict("Reflection review is no longer pending");
        }
        Ok((run, review))
    }

    fn evidence(run: &Run) -> Outcome<(Value, Vec<(String, Value)>)> {
        let Some(result) = &run.result[2] else {
            return conflict("Finalized reflection evidence is unavailable");
        };
        let baseline = result["baseline"].clone();
        let mut candidates = Vec::new();
        for attempt in result["attempts"].as_array().into_iter().flatten() {
            if attempt["status"] != "succeeded" {
                continue;
            }
            let (Some(id), Some(bundle)) = (
                attempt["candidate_id"].as_str(),
                attempt.get("bundle").filter(|b| b.is_object()),
            ) else {
                return conflict("A reflection candidate is invalid");
            };
            if bundle["scope"] != baseline["scope"] {
                return conflict("Reflection candidate scope does not match baseline");
            }
            candidates.push((id.to_string(), bundle.clone()));
        }
        Ok((baseline, candidates))
    }

    fn decision(run: &Run, review: &Map<String, Value>) -> Outcome<(Value, String, Value)> {
        let (baseline, candidates) = Self::evidence(run)?;
        let selected = review.get("selected_candidate_id").and_then(Value::as_str);
        match candidates
            .into_iter()
            .find(|(id, _)| Some(id.as_str()) == selected)
        {
            Some((id, bundle)) => Ok((baseline, id, bundle)),
            None => conflict("Selected candidate is not in reflection evidence"),
        }
    }

    fn assert_fresh(&self, baseline: &Value) -> Outcome<()> {
        match drift(baseline, self.registry)? {
            (_, _, None) => Ok(()),
            _ => conflict(STALE),
        }
    }

    fn draft_revision(review: &Map<String, Value>) -> Option<String> {
        review
            .get("draft")?
            .get("revision")?
            .as_str()
            .map(str::to_string)
    }

    fn check_draft(review: &Map<String, Value>, expected: Option<&str>) -> Outcome<()> {
        if Self::draft_revision(review).as_deref() != expected {
            return conflict("Reflection draft revision is stale");
        }
        Ok(())
    }

    fn draft_bundle(review: &Map<String, Value>, candidate_id: &str) -> Outcome<Option<Value>> {
        let Some(value) = review.get("draft").filter(|d| !d.is_null()) else {
            return Ok(None);
        };
        let valid = value.as_object().is_some_and(|d| {
            d.len() == 3
                && d.contains_key("candidate_id")
                && d.contains_key("bundle")
                && d.contains_key("revision")
        });
        if !valid {
            return conflict("Stored reflection draft is invalid");
        }
        let bundle = value["bundle"].clone();
        if !bundle.is_object() {
            return conflict("Edited draft snapshot is unavailable");
        }
        if value["candidate_id"] != candidate_id || value["revision"] != bundle["revision"] {
            return conflict("Stored reflection draft identity is invalid");
        }
        Ok(Some(bundle))
    }

    fn write(&self, run: &Run, review: Map<String, Value>) -> Outcome<Run> {
        self.store
            .write_reflection_review(
                &run.run_id,
                &Value::Object(review),
                run.reflection_review_revision,
                false,
            )
            .map_err(store_error)
    }

    pub fn select_candidate(
        &self,
        run_id: &str,
        candidate_id: &str,
        expected: i64,
        discard_draft: bool,
    ) -> Outcome<Run> {
        let (run, mut review) = self.pending(self.load(run_id)?, expected)?;
        let (baseline, candidates) = Self::evidence(&run)?;
        if !candidates.iter().any(|(id, _)| id == candidate_id) {
            return request(format!(
                "Reflection candidate {} does not exist",
                crate::runs::reflection::proposals::py_repr(candidate_id)
            ));
        }
        self.assert_fresh(&baseline)?;
        let has_draft = review.get("draft").is_some_and(|d| !d.is_null());
        if review.get("selected_candidate_id") == Some(&json!(candidate_id)) {
            if !has_draft || !discard_draft {
                return Ok(run);
            }
            review.insert("draft".into(), Value::Null);
            return self.write(&run, review);
        }
        if has_draft && !discard_draft {
            return conflict("Discard the edited draft before selecting another candidate");
        }
        review.insert("selected_candidate_id".into(), json!(candidate_id));
        review.insert("draft".into(), Value::Null);
        self.write(&run, review)
    }

    pub fn save_draft(
        &self,
        run_id: &str,
        contents: &Map<String, Value>,
        expected: i64,
        expected_draft: Option<&str>,
    ) -> Outcome<Run> {
        let (run, mut review) = self.pending(self.load(run_id)?, expected)?;
        Self::check_draft(&review, expected_draft)?;
        let (baseline, candidate_id, candidate) = Self::decision(&run, &review)?;
        self.assert_fresh(&baseline)?;
        let submitted: BTreeSet<&String> = contents.keys().collect();
        let expected_locators = locators(&candidate);
        if submitted != expected_locators.iter().collect() {
            return request("Draft contents must include exactly the evaluated targets");
        }
        let mut drafted = Vec::new();
        for target in targets_of(&candidate) {
            let locator = target["locator"].as_str().unwrap_or("").to_string();
            let content = contents[&locator].clone();
            let exists = target["exists"] == true;
            if exists && !content.is_string() {
                return request("existing target requires content");
            }
            if !exists && !content.is_null() {
                return request("missing target has content");
            }
            let mut snapshot =
                targets::target_snapshot(&locator, content.as_str().map(str::to_string));
            snapshot["kind"] = target["kind"].clone();
            snapshot["display_name"] = target["display_name"].clone();
            snapshot["path"] = target["path"].clone();
            snapshot["revision"] = json!(targets::revision_hash(&json!({
                "kind": target["kind"], "locator": locator,
                "exists": exists, "content": content,
            })));
            drafted.push(snapshot);
        }
        let draft = targets::bundle_snapshot(drafted, candidate["scope"].clone());
        validate_edited(&baseline, &candidate, &draft).map_err(ReviewError::Request)?;
        let stored = if draft == candidate {
            Value::Null
        } else {
            json!({"candidate_id": candidate_id, "bundle": draft, "revision": draft["revision"]})
        };
        if review.get("draft").unwrap_or(&Value::Null) == &stored {
            return Ok(run);
        }
        review.insert("draft".into(), stored);
        self.write(&run, review)
    }

    pub fn reset_draft(
        &self,
        run_id: &str,
        expected: i64,
        expected_draft: Option<&str>,
    ) -> Outcome<Run> {
        let (run, mut review) = self.pending(self.load(run_id)?, expected)?;
        Self::check_draft(&review, expected_draft)?;
        let (baseline, _) = Self::evidence(&run)?;
        self.assert_fresh(&baseline)?;
        if review.get("draft").is_none_or(Value::is_null) {
            return Ok(run);
        }
        review.insert("draft".into(), Value::Null);
        self.write(&run, review)
    }

    pub fn dismiss(&self, run_id: &str, expected: i64) -> Outcome<Run> {
        let (run, mut review) = self.pending(self.load(run_id)?, expected)?;
        review.insert("status".into(), json!("dismissed"));
        review.insert("dismissed_at".into(), json!(crate::runs::store::now()));
        self.write(&run, review)
    }

    fn plan_of(run: &Run, review: &Map<String, Value>, draft: Option<&str>) -> Outcome<Plan> {
        Self::check_draft(review, draft)?;
        let (past, candidate_id, candidate) = Self::decision(run, review)?;
        let promoted = Self::draft_bundle(review, &candidate_id)?.unwrap_or(candidate.clone());
        let recommended = run.result[2]
            .as_ref()
            .map(|r| r["recommended_candidate_id"].clone());
        Ok(Plan {
            edited: promoted != candidate,
            sandbox_verified: recommended == Some(json!(candidate_id)),
            candidate_id,
            past,
            candidate,
            promoted,
        })
    }

    /// What `promote` would write, after the revision checks and a drift check.
    pub fn plan_promotion(
        &self,
        run_id: &str,
        expected: i64,
        draft: Option<&str>,
    ) -> Outcome<Plan> {
        let (run, review) = self.pending(self.load(run_id)?, expected)?;
        let plan = Self::plan_of(&run, &review, draft)?;
        self.assert_fresh(&plan.past)?;
        Ok(plan)
    }

    /// Promotes the pending review's decision; a retry of a committed promotion with the same
    /// ID and decision returns the run unchanged.
    pub fn promote(
        &self,
        run_id: &str,
        promotion_id: &str,
        expected: i64,
        draft: Option<&str>,
        acknowledge_unevaluated: bool,
        acknowledge_unverified: bool,
    ) -> Outcome<Run> {
        let run = self.load(run_id)?;
        if idempotent(
            &run,
            promotion_id,
            expected,
            draft,
            acknowledge_unevaluated,
            acknowledge_unverified,
        )? {
            return Ok(run);
        }
        let (run, mut review) = self.pending(run, expected)?;
        let plan = Self::plan_of(&run, &review, draft)?;
        match (plan.edited, acknowledge_unevaluated) {
            (true, false) => {
                return request(
                    "Acknowledge that edited draft C was not evaluated before promotion",
                );
            }
            (false, true) => {
                return request(
                    "Evaluated proposal B does not require an unevaluated-C acknowledgement",
                );
            }
            _ => {}
        }
        match (plan.sandbox_verified, acknowledge_unverified) {
            (false, false) => {
                return request(
                    "Acknowledge that proposal B did not pass paired sandbox verification",
                );
            }
            (true, true) => {
                return request(
                    "Verified proposal B does not require an unverified-B acknowledgement",
                );
            }
            _ => {}
        }
        let challenge = run.result[2]
            .as_ref()
            .map(|r| r["challenge"].clone())
            .unwrap_or(Value::Null);
        let mut registry = match load_registry(self.registry) {
            Ok(registry) => registry,
            Err(_) => return conflict(STALE),
        };
        let receipt = promote_files(
            &mut registry,
            &Decision {
                promotion_id,
                run_id,
                plan: &plan,
                review_revision: run.reflection_review_revision,
                challenge: &challenge,
                acknowledge_unverified,
            },
        )?;
        let applied: Vec<String> = receipt["outcomes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|o| o["status"] == "applied")
            .filter_map(|o| o["locator"].as_str().map(str::to_string))
            .collect();
        if applied.is_empty() {
            let outcomes = receipt["outcomes"].as_array().cloned().unwrap_or_default();
            return Err(ReviewError::Operation {
                message: outcomes
                    .first()
                    .and_then(|o| o["message"].as_str())
                    .unwrap_or("Promotion was not applied")
                    .to_string(),
                manual: Vec::new(),
            });
        }
        let partial = applied.len() != receipt["outcomes"].as_array().map_or(0, Vec::len);
        review.insert(
            "status".into(),
            json!(if partial { "partial" } else { "promoted" }),
        );
        review.insert("receipt".into(), receipt);
        self.write(&run, review)
            .map_err(|_| ReviewError::Operation {
                message:
                    "Promotion changed one or more files but its receipt could not be persisted"
                        .into(),
                manual: applied,
            })
    }
}

/// `_is_idempotent_promotion`.
fn idempotent(
    run: &Run,
    promotion_id: &str,
    expected: i64,
    draft: Option<&str>,
    unevaluated: bool,
    unverified: bool,
) -> Outcome<bool> {
    let Some(review) = &run.reflection_review else {
        return Ok(false);
    };
    if !matches!(review["status"].as_str(), Some("promoted" | "partial")) {
        return Ok(false);
    }
    let receipt = &review["receipt"];
    if !receipt.is_object() {
        return Err(ReviewError::Operation {
            message: "missing persisted promotion receipt".into(),
            manual: Vec::new(),
        });
    }
    if receipt["promotion_id"] != promotion_id {
        return conflict("Reflection review is already promoted");
    }
    let committed_draft = if receipt["promoted_was_evaluated"] == true {
        None
    } else {
        receipt["promoted"]["revision"].as_str()
    };
    if receipt["review_revision"] != expected
        || committed_draft != draft
        || receipt["unevaluated_d_acknowledged"] != unevaluated
        || receipt["unverified_b_acknowledged"] != unverified
    {
        return conflict("Promotion retry does not match the committed review decision");
    }
    Ok(true)
}

struct Decision<'a> {
    promotion_id: &'a str,
    run_id: &'a str,
    plan: &'a Plan,
    review_revision: i64,
    challenge: &'a Value,
    acknowledge_unverified: bool,
}

fn not_admitted(action: &Action) -> ReviewError {
    ReviewError::Request(format!(
        "target is not admitted for {}: {}",
        action.action, action.locator
    ))
}

/// `TargetPromoter.promote` under the registry's promotion lock: a drift check, every file
/// staged beside its destination, Markdown creates registered, then each file published in
/// order while its source still matches the baseline.
fn promote_files(registry: &mut Registry, decision: &Decision) -> Outcome<Value> {
    let plan = decision.plan;
    let _guard = registry
        .promotion_guard()
        .map_err(|e| ReviewError::Operation {
            message: e.to_string(),
            manual: Vec::new(),
        })?;
    let actions = compare(&plan.past, &plan.promoted).map_err(ReviewError::Request)?;
    if plan.edited {
        validate_edited(&plan.past, &plan.candidate, &plan.promoted)
            .map_err(ReviewError::Request)?;
    }
    if actions.is_empty() {
        return request("promotion must contain at least one action");
    }
    match registry.capture_including(&locators(&plan.past)) {
        Ok(Ok(current)) if current == plan.past => {}
        _ => return conflict(STALE),
    }
    let mut staged: Vec<(Action, PathBuf, tempfile::TempPath)> = Vec::new();
    for action in &actions {
        let destination = registry
            .resolve_locator(&action.locator, action.action == "create")
            .map_err(|_| not_admitted(action))?;
        let content = action.after["content"].as_str().unwrap_or("");
        let temporary =
            stage(&destination, content, action.action).map_err(|e| ReviewError::Operation {
                message: format!("could not stage {}: {e}", action.locator),
                manual: Vec::new(),
            })?;
        staged.push((action.clone(), destination, temporary));
    }
    let creates: Vec<String> = staged
        .iter()
        .filter(|(a, ..)| a.action == "create")
        .map(|(a, ..)| a.locator.clone())
        .collect();
    let registered = registry
        .register_creates(&creates)
        .map_err(|e| ReviewError::Operation {
            message: format!("could not register create targets: {e}"),
            manual: Vec::new(),
        })?;
    let mut outcomes = Vec::new();
    let mut failed = false;
    for (action, destination, temporary) in &staged {
        let outcome = |status: &str, reason: Option<&str>, message: Option<String>| {
            json!({"locator": action.locator, "action": action.action, "status": status,
                   "reason": reason, "message": message})
        };
        if failed {
            outcomes.push(outcome(
                "not_applied",
                Some("write_failed"),
                Some("not attempted after an earlier target failed".into()),
            ));
            continue;
        }
        if !matches_past(registry, action, &plan.past) {
            failed = true;
            outcomes.push(outcome(
                "not_applied",
                Some("source_drift"),
                Some("source changed after promotion preflight".into()),
            ));
            continue;
        }
        match publish(action.action, temporary, destination) {
            Ok(()) => outcomes.push(outcome("applied", None, None)),
            Err(error) => {
                failed = true;
                let text: String = error.to_string().chars().take(500).collect();
                outcomes.push(outcome("not_applied", Some("write_failed"), Some(text)));
            }
        }
    }
    let applied: Vec<&str> = outcomes
        .iter()
        .filter(|o| o["status"] == "applied")
        .filter_map(|o| o["locator"].as_str())
        .collect();
    let unwritten: Vec<String> = registered
        .iter()
        .filter(|l| !applied.contains(&l.as_str()))
        .cloned()
        .collect();
    if !unwritten.is_empty() {
        registry
            .unregister_absent_creates(&unwritten)
            .map_err(|e| ReviewError::Operation {
                message: format!("could not restore create registrations: {e}"),
                manual: Vec::new(),
            })?;
    }
    let challenge = |key: &str| decision.challenge.get(key).cloned().unwrap_or(Value::Null);
    Ok(json!({
        "promotion_id": decision.promotion_id,
        "run_id": decision.run_id,
        "candidate_id": plan.candidate_id,
        "past": plan.past,
        "evaluated_candidate": plan.candidate,
        "promoted": plan.promoted,
        "review_revision": decision.review_revision,
        "outcomes": outcomes,
        "decided_at": crate::runs::store::now(),
        "promoted_was_evaluated": !plan.edited,
        "unevaluated_d_acknowledged": plan.edited,
        "sandbox_verified": plan.sandbox_verified,
        "challenge_id": challenge("challenge_id"),
        "challenge_status": challenge("status"),
        "challenge_reason": challenge("reason"),
        "unverified_b_acknowledged": decision.acknowledge_unverified,
    }))
}

/// Writes `content` to a temporary file beside `destination` (for a create, in its nearest
/// existing folder), synced, with an update keeping the destination's mode.
fn stage(destination: &Path, content: &str, action: &str) -> std::io::Result<tempfile::TempPath> {
    use std::io::Write;
    let mut folder = destination.parent().unwrap_or(Path::new("/")).to_path_buf();
    if action == "create" {
        while !folder.exists() {
            match folder.parent() {
                Some(parent) => folder = parent.to_path_buf(),
                None => {
                    return Err(std::io::Error::other(
                        "create target has no existing ancestor",
                    ));
                }
            }
        }
    }
    let mut file = tempfile::Builder::new()
        .prefix(".monopole-")
        .tempfile_in(&folder)?;
    file.write_all(content.as_bytes())?;
    file.as_file().sync_all()?;
    if action == "update" {
        let mode = std::fs::metadata(destination)?.permissions();
        std::fs::set_permissions(file.path(), mode)?;
    }
    Ok(file.into_temp_path())
}

fn matches_past(registry: &Registry, action: &Action, past: &Value) -> bool {
    let Ok(current) = registry.capture_locator(&action.locator) else {
        return false;
    };
    match target(past, &action.locator) {
        None if action.action == "create" => current["exists"] != true,
        expected => expected == Some(&current),
    }
}

fn publish(action: &str, temporary: &Path, destination: &Path) -> std::io::Result<()> {
    if action == "create" {
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::hard_link(temporary, destination)
    } else {
        std::fs::rename(temporary, destination)
    }
}

/// A unified diff from `before` to `after` with three lines of context, as `difflib` prints it
/// (the hunks may split differently from difflib's; only this binary compares them).
pub fn unified_diff(before: &str, after: &str, from: &str, to: &str) -> String {
    let a: Vec<&str> = before.split_inclusive('\n').collect();
    let b: Vec<&str> = after.split_inclusive('\n').collect();
    // Longest common subsequence table, then the edit script.
    let mut lcs = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i][j] = if a[i] == b[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let mut ops: Vec<(char, usize, usize)> = Vec::new(); // (kind, index in a, index in b)
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            ops.push((' ', i, j));
            i += 1;
            j += 1;
        } else if i < a.len() && (j == b.len() || lcs[i + 1][j] >= lcs[i][j + 1]) {
            ops.push(('-', i, j));
            i += 1;
        } else {
            ops.push(('+', i, j));
            j += 1;
        }
    }
    let changed: Vec<usize> = (0..ops.len()).filter(|&k| ops[k].0 != ' ').collect();
    if changed.is_empty() {
        return String::new();
    }
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for &k in &changed {
        let start = k.saturating_sub(3);
        let end = (k + 4).min(ops.len());
        match hunks.last_mut() {
            Some(last) if start <= last.1 => last.1 = end,
            _ => hunks.push((start, end)),
        }
    }
    let range = |start: usize, length: usize| match length {
        1 => format!("{}", start + 1),
        0 => format!("{start},0"),
        _ => format!("{},{length}", start + 1),
    };
    let mut out = format!("--- {from}\n+++ {to}\n");
    for (start, end) in hunks {
        let slice = &ops[start..end];
        let a_len = slice.iter().filter(|o| o.0 != '+').count();
        let b_len = slice.iter().filter(|o| o.0 != '-').count();
        out.push_str(&format!(
            "@@ -{} +{} @@\n",
            range(slice[0].1, a_len),
            range(slice[0].2, b_len)
        ));
        for (kind, i, j) in slice {
            let line = if *kind == '+' { b[*j] } else { a[*i] };
            out.push(*kind);
            out.push_str(line);
        }
    }
    out
}

// ---- plugin actions ------------------------------------------------------------------------

fn result(run: &Run) -> Value {
    json!({
        "format": 1,
        "run_id": run.run_id,
        "revision": run.reflection_review_revision,
        "review": run.reflection_review,
    })
}

/// One review decision, as the plugin actions name it.
pub enum Decide<'a> {
    Select {
        candidate: &'a str,
        discard_draft: bool,
    },
    SaveDraft {
        contents: &'a str,
    },
    ResetDraft,
    Dismiss,
}

fn open(run_db: &Path) -> Result<Store> {
    Store::open(run_db).map_err(|e| crate::failure::configuration(e.to_string()))
}

/// select-candidate, save-draft, reset-draft, or dismiss.
pub fn decide(
    run_db: &Path,
    registry: Option<&str>,
    run_id: &str,
    decision: Decide,
    revision: i64,
    draft_revision: Option<&str>,
) -> Result<Value> {
    let store = open(run_db)?;
    let service = Service {
        store: &store,
        registry,
    };
    let run = match decision {
        Decide::Select {
            candidate,
            discard_draft,
        } => service.select_candidate(run_id, candidate, revision, discard_draft)?,
        Decide::SaveDraft { contents } => {
            let parsed = serde_json::from_str::<Value>(contents).map_err(|e| {
                crate::failure::configuration(format!("the draft is not JSON: {e}"))
            })?;
            let valid = parsed
                .as_object()
                .filter(|m| m.values().all(|v| v.is_string() || v.is_null()));
            let Some(map) = valid else {
                return Err(crate::failure::configuration(
                    "the draft must map each file's locator to its text or null",
                ));
            };
            service.save_draft(run_id, map, revision, draft_revision)?
        }
        Decide::ResetDraft => service.reset_draft(run_id, revision, draft_revision)?,
        Decide::Dismiss => service.dismiss(run_id, revision)?,
    };
    let _ = crate::notify_runs_changed();
    Ok(result(&run))
}

/// promote, after the user confirms the files it writes.
pub fn promote(
    run_db: &Path,
    registry: Option<&str>,
    run_id: &str,
    revision: i64,
    draft_revision: Option<&str>,
    flags: &confirm::Flags,
) -> Result<Option<Value>> {
    let store = open(run_db)?;
    let service = Service {
        store: &store,
        registry,
    };
    let plan = service.plan_promotion(run_id, revision, draft_revision)?;
    let mut warnings = Vec::new();
    if plan.edited {
        warnings.push("The edited draft was not scored by the evaluator.");
    }
    if !plan.sandbox_verified {
        warnings.push("The proposal did not pass the A/B check in the sandbox.");
    }
    let actions = compare(&plan.past, &plan.promoted).map_err(refused)?;
    let files: Vec<Value> = actions
        .iter()
        .map(|action| {
            let exists = action.before["exists"] == true;
            let before = if exists {
                action.before["content"].as_str().unwrap_or("")
            } else {
                ""
            };
            let diff = unified_diff(
                before,
                action.after["content"].as_str().unwrap_or(""),
                if exists { &action.locator } else { "/dev/null" },
                &action.locator,
            );
            json!({"locator": action.locator, "action": action.action, "diff": diff})
        })
        .collect();
    let request = json!({
        "action": "promote",
        "run_id": run_id,
        "review_revision": revision,
        "promotes": if plan.edited { "edited draft".to_string() }
                    else { format!("proposal {}", plan.candidate_id) },
        "draft_revision": draft_revision,
        "warnings": warnings,
        "files": files,
        "writes": "Each file is written whole and on its own; a file that fails leaves the \
                   files already written in place.",
    });
    let text = confirm::request_text("promote", vec![request]);
    if !confirm::confirmed("promote", &text, flags, &format!("promote {run_id}"))? {
        return Ok(None);
    }
    let draft = draft_revision.unwrap_or("evaluated");
    let run = service.promote(
        run_id,
        &format!("plugin:{run_id}:{revision}:{draft}"),
        revision,
        draft_revision,
        plan.edited,
        !plan.sandbox_verified,
    )?;
    let _ = crate::notify_runs_changed();
    Ok(Some(result(&run)))
}
