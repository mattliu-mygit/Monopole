//! One authored task, paired execution, and the configured judge panel
//! (`runs/challenges/service.py`). Every outcome other than a clear B win keeps A.

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::contracts::{
    Arm, ArmResult, ArmStatus, AuthoredTask, ChallengeResult, ChallengeStatus, Contract,
    JudgeVerdict, TaskMaterialPlan, panel_winner,
};
use super::environment::{CapturedEnvironment, RuntimeFile};
use super::inference::{self, Authoring, Judging, Planning, ResolveRevision, Rubric};
use super::preparation::validate_task_workspace;
use super::workspace::{ArmSnapshots, WorkspaceSnapshot};
use super::{Failure, safe_error};
use monopole_eval::judges::review::ChatClient;

/// The workspaces and environment a material plan prepares: the authoring context, the arms,
/// and the identity over the prepared workspace.
#[derive(Debug, Clone)]
pub struct PreparedPair {
    pub authoring: WorkspaceSnapshot,
    pub arms: ArmSnapshots,
    pub environment: CapturedEnvironment,
}

/// What runs the two arms: a sandbox check before either runs, then both arms.
pub trait PairRunner: Sync {
    /// The image and the task's declared executables, before either arm runs. A missing
    /// executable is `Failure::Preflight`.
    fn preflight(
        &self,
        workspace: &WorkspaceSnapshot,
        task: &AuthoredTask,
        environment: &CapturedEnvironment,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Failure>;

    /// Both arms; an arm's own failure is in its result, only a cancel is an error.
    fn run_pair(
        &self,
        pair: &Pair,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<(ArmResult, ArmResult), Failure>;
}

/// What both arms run.
pub struct Pair<'a> {
    pub baseline: &'a WorkspaceSnapshot,
    pub candidate: &'a WorkspaceSnapshot,
    pub task: &'a AuthoredTask,
    pub environment: &'a CapturedEnvironment,
    pub baseline_runtime_files: &'a [RuntimeFile],
    pub candidate_runtime_files: &'a [RuntimeFile],
}

/// Prepares a plan's materials into a pair, or says why it can't.
pub type PreparePair<'a> = &'a (dyn Fn(&TaskMaterialPlan) -> Result<PreparedPair, String> + Sync);

pub struct Challenge<'a> {
    pub candidate_id: &'a str,
    pub coaching_digest: &'a str,
    pub authoring: &'a WorkspaceSnapshot,
    pub arms: &'a ArmSnapshots,
    pub environment: &'a CapturedEnvironment,
    pub author: &'a Value,
    /// The positioned challenge judges, one through three.
    pub judges: &'a [Value],
    pub rubrics: &'a [Rubric],
    pub author_client: &'a dyn ChatClient,
    /// One client per judge, in panel order.
    pub judge_clients: &'a [&'a dyn ChatClient],
    pub runner: &'a dyn PairRunner,
    pub prepare_pair: Option<PreparePair<'a>>,
    pub resolve_revision: ResolveRevision<'a>,
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    pub sandbox_executables: &'a [String],
}

/// Which arm the first judge sees as `arm-1`, from the candidate ID.
pub fn presentation_order(candidate_id: &str) -> (Arm, Arm) {
    if Sha256::digest(candidate_id.as_bytes())[0] % 2 == 0 {
        (Arm::Candidate, Arm::Baseline)
    } else {
        (Arm::Baseline, Arm::Candidate)
    }
}

/// The paths whose content differs between the arms (workspace and runtime files), and the
/// arms' texts of them, which the judges never see.
fn instruction_evidence(
    arms: (&WorkspaceSnapshot, &WorkspaceSnapshot),
    runtime: (&[RuntimeFile], &[RuntimeFile]),
) -> (Vec<String>, Vec<String>) {
    use std::collections::{BTreeMap, BTreeSet};
    let files = |snapshot: &WorkspaceSnapshot, extra: &[RuntimeFile]| {
        let mut found: BTreeMap<String, Vec<u8>> = snapshot
            .files
            .iter()
            .map(|f| (f.path.clone(), f.content.clone()))
            .collect();
        found.extend(extra.iter().map(|f| (f.path.clone(), f.content.clone())));
        found
    };
    let (a, b) = (files(arms.0, runtime.0), files(arms.1, runtime.1));
    let paths: Vec<String> = a
        .keys()
        .chain(b.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|path| a.get(*path) != b.get(*path))
        .cloned()
        .collect();
    let mut contents = Vec::new();
    for path in &paths {
        for side in [&a, &b] {
            if let Some(text) = side
                .get(path)
                .and_then(|c| String::from_utf8(c.clone()).ok())
            {
                contents.push(text);
            }
        }
    }
    (paths, contents)
}

fn active(cancelled: &(dyn Fn() -> bool + Sync)) -> Result<(), Failure> {
    if cancelled() {
        return Err(Failure::Cancelled);
    }
    Ok(())
}

/// `run_challenge`: one full comparison. Only a cancel is an error; every other failure is a
/// non-complete result that keeps A.
pub fn run_challenge(inputs: &Challenge) -> Result<ChallengeResult, Failure> {
    let judges = inputs.judges;
    let ordered = judges
        .iter()
        .enumerate()
        .all(|(index, judge)| judge["position"].as_i64() == Some(index as i64 + 1));
    if !ordered || !(1..=3).contains(&judges.len()) || inputs.judge_clients.len() != judges.len() {
        return Err(Failure::Error(
            "paired challenge judges must be ordered one through three".into(),
        ));
    }
    let id = inputs.candidate_id;
    let mut environment = inputs.environment.clone();
    let undecided = |status,
                     reason: String,
                     task: Option<&AuthoredTask>,
                     environment: &CapturedEnvironment,
                     arms,
                     verdicts| {
        ChallengeResult::undecided(
            id,
            status,
            reason,
            task.cloned(),
            &environment.identity,
            arms,
            verdicts,
        )
        .map_err(Failure::Error)
    };
    // Preparing each plan inside planning sends a repository that can't be prepared, such as
    // one over the workspace file limit, back to the planner; the accepted plan's pair is kept.
    let prepared = std::sync::Mutex::new(None::<(String, PreparedPair)>);
    let check = |plan: &TaskMaterialPlan| -> Result<(), String> {
        let pair = (inputs.prepare_pair.expect("checked only with a preparer"))(plan)?;
        *prepared.lock().unwrap() = Some((plan.plan_id.clone(), pair));
        Ok(())
    };
    active(inputs.cancelled)?;
    let planned = inference::plan_task_materials(
        inputs.author_client,
        &Planning {
            author: inputs.author,
            coaching_digest: inputs.coaching_digest,
            workspace_digest: &environment.identity.workspace_digest,
            workspace: inputs.authoring,
            resolve_revision: inputs.resolve_revision,
            sandbox_executables: inputs.sandbox_executables,
            check_plan: inputs.prepare_pair.is_some().then_some(&check as _),
        },
    );
    let plan = match planned {
        Ok(plan) => plan,
        Err(Failure::Cancelled) => return Err(Failure::Cancelled),
        Err(failure) => {
            return undecided(
                ChallengeStatus::InvalidTask,
                format!(
                    "Task material planning failed: {}",
                    safe_error(&failure.to_string())
                ),
                None,
                &environment,
                None,
                vec![],
            );
        }
    };
    let mut authoring_context = inputs.authoring.clone();
    let mut initial = inputs.authoring.clone();
    let mut arms = inputs.arms.clone();
    if inputs.prepare_pair.is_some() {
        let (plan_id, pair) = prepared
            .lock()
            .unwrap()
            .take()
            .expect("the accepted plan was prepared");
        debug_assert_eq!(plan_id, plan.plan_id);
        authoring_context = pair.authoring;
        initial = pair.arms.authoring.clone();
        arms = pair.arms;
        environment = pair.environment;
        active(inputs.cancelled)?;
    } else if !plan.materials.is_empty() {
        return undecided(
            ChallengeStatus::InvalidTask,
            "Task preparation failed: public materials require a preparation boundary.".into(),
            None,
            &environment,
            None,
            vec![],
        );
    }

    let authored = inference::author_task(
        inputs.author_client,
        &Authoring {
            author: inputs.author,
            coaching_digest: inputs.coaching_digest,
            material_plan: &plan,
            workspace_digest: &environment.identity.workspace_digest,
            workspace: &authoring_context,
            initial_workspace: &initial,
            sandbox_executables: inputs.sandbox_executables,
        },
    );
    let task = match authored {
        Ok(task) => task,
        Err(Failure::Cancelled) => return Err(Failure::Cancelled),
        Err(failure) => {
            return undecided(
                ChallengeStatus::InvalidTask,
                format!(
                    "Task authoring failed: {}",
                    safe_error(&failure.to_string())
                ),
                None,
                &environment,
                None,
                vec![],
            );
        }
    };
    if let Err(problem) = validate_task_workspace(&initial, &task, inputs.sandbox_executables) {
        return undecided(
            ChallengeStatus::InvalidTask,
            format!(
                "Task authoring or workspace preflight failed: {}",
                safe_error(&problem)
            ),
            Some(&task),
            &environment,
            None,
            vec![],
        );
    }
    active(inputs.cancelled)?;
    match inputs
        .runner
        .preflight(&initial, &task, &environment, inputs.cancelled)
    {
        Ok(()) => {}
        Err(Failure::Cancelled) => return Err(Failure::Cancelled),
        Err(Failure::Preflight(problem)) => {
            return undecided(
                ChallengeStatus::InvalidTask,
                format!("Task capability preflight failed: {}", safe_error(&problem)),
                Some(&task),
                &environment,
                None,
                vec![],
            );
        }
        Err(Failure::Error(problem)) => {
            return undecided(
                ChallengeStatus::Incomplete,
                format!(
                    "Sandbox preflight infrastructure failed: {}",
                    safe_error(&problem)
                ),
                Some(&task),
                &environment,
                None,
                vec![],
            );
        }
    }

    let (baseline, candidate) = inputs.runner.run_pair(
        &Pair {
            baseline: &arms.baseline,
            candidate: &arms.candidate,
            task: &task,
            environment: &environment,
            baseline_runtime_files: &arms.baseline_runtime_files,
            candidate_runtime_files: &arms.candidate_runtime_files,
        },
        inputs.cancelled,
    )?;
    active(inputs.cancelled)?;
    let both = Some((baseline.clone(), candidate.clone()));
    if [&baseline, &candidate]
        .iter()
        .any(|arm| arm.status == ArmStatus::InfrastructureFailed)
    {
        return undecided(
            ChallengeStatus::Incomplete,
            "Paired sandbox infrastructure did not complete both arms.".into(),
            Some(&task),
            &environment,
            both,
            vec![],
        );
    }

    let order = presentation_order(id);
    let (paths, contents) = instruction_evidence(
        (&arms.baseline, &arms.candidate),
        (&arms.baseline_runtime_files, &arms.candidate_runtime_files),
    );
    let mut verdicts: Vec<JudgeVerdict> = Vec::new();
    for (index, (judge, client)) in judges.iter().zip(inputs.judge_clients).enumerate() {
        active(inputs.cancelled)?;
        let judged = inference::judge_pair(
            *client,
            &Judging {
                judge,
                task: &task,
                baseline: &baseline,
                candidate: &candidate,
                rubrics: inputs.rubrics,
                // Alternate the arm order across the panel so position bias averages out.
                order: if index % 2 == 0 {
                    order
                } else {
                    (order.1, order.0)
                },
                instruction_paths: &paths,
                instruction_contents: &contents,
            },
        );
        match judged {
            Ok(verdict) => verdicts.push(verdict),
            Err(Failure::Cancelled) => return Err(Failure::Cancelled),
            Err(failure) => {
                return undecided(
                    ChallengeStatus::Incomplete,
                    format!(
                        "Paired judging did not complete: {}",
                        safe_error(&failure.to_string())
                    ),
                    Some(&task),
                    &environment,
                    both,
                    vec![],
                );
            }
        }
    }
    let invalid = verdicts.iter().filter(|v| !v.task_valid).count();
    if invalid > verdicts.len() / 2 {
        let reasons: std::collections::BTreeSet<&str> = verdicts
            .iter()
            .filter_map(|v| v.task_invalid_reason.as_deref())
            .collect();
        let reasons: Vec<&str> = reasons.into_iter().collect();
        return undecided(
            ChallengeStatus::InvalidTask,
            format!("Task was not comparable: {}", reasons.join(" ")),
            Some(&task),
            &environment,
            both,
            verdicts,
        );
    }
    ChallengeResult {
        schema_version: "1".into(),
        challenge_id: super::contracts::PENDING.into(),
        candidate_id: id.into(),
        status: ChallengeStatus::Complete,
        winner: panel_winner(&verdicts),
        reason: None,
        task: Some(task),
        execution: environment.identity.clone(),
        baseline: Some(baseline),
        candidate: Some(candidate),
        judges: verdicts,
        ces_record: None,
        ces_error: None,
    }
    .seal()
    .map_err(Failure::Error)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::challenges::contracts::{ChangeAction, Winner};
    use crate::challenges::environment::tests::capture_with;
    use crate::challenges::inference::tests::{
        Scripted, author, plan_answer, rubrics, task_answer, verdict_answer,
    };
    use crate::challenges::workspace::{WorkspaceFile, describe_workspace_changes};
    use serde_json::json;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A pair runner that records its calls and answers as scripted.
    pub struct FakeRunner {
        pub preflight: Result<(), Failure>,
        pub infrastructure_failure: bool,
        pub calls: Mutex<Vec<&'static str>>,
        pub cancel_during_pair: Option<&'static AtomicBool>,
    }

    impl FakeRunner {
        pub fn ok() -> FakeRunner {
            FakeRunner {
                preflight: Ok(()),
                infrastructure_failure: false,
                calls: Mutex::new(vec![]),
                cancel_during_pair: None,
            }
        }
    }

    fn arm_result(arm: Arm, snapshot: &WorkspaceSnapshot, failed: bool) -> ArmResult {
        let mut after = snapshot.files.clone();
        after.push(WorkspaceFile::new("out.txt", arm.name().as_bytes().to_vec(), 0o644).unwrap());
        let after = WorkspaceSnapshot::new(after).unwrap();
        let changes = describe_workspace_changes(snapshot, &after).unwrap();
        assert_eq!(changes[0].action, ChangeAction::Added);
        ArmResult {
            arm,
            status: if failed {
                ArmStatus::InfrastructureFailed
            } else {
                ArmStatus::Exited
            },
            exit_code: (!failed).then_some(0),
            duration_seconds: 1.0,
            initial_workspace_digest: snapshot.digest.clone(),
            final_workspace_digest: (!failed).then(|| after.digest.clone()),
            transcript: "done".into(),
            transcript_digest: "sha256:t".into(),
            artifact_digests: if failed {
                Default::default()
            } else {
                after
                    .files
                    .iter()
                    .map(|f| (f.path.clone(), f.digest.clone()))
                    .collect()
            },
            artifact_changes: if failed { vec![] } else { changes },
            infrastructure_error: failed.then(|| "boot failed".into()),
            session_transcript: None,
        }
        .seal()
        .unwrap()
    }

    impl PairRunner for FakeRunner {
        fn preflight(
            &self,
            _: &WorkspaceSnapshot,
            _: &AuthoredTask,
            _: &CapturedEnvironment,
            _: &(dyn Fn() -> bool + Sync),
        ) -> Result<(), Failure> {
            self.calls.lock().unwrap().push("preflight");
            self.preflight.clone()
        }

        fn run_pair(
            &self,
            pair: &Pair,
            _: &(dyn Fn() -> bool + Sync),
        ) -> Result<(ArmResult, ArmResult), Failure> {
            self.calls.lock().unwrap().push("run_pair");
            if let Some(flag) = self.cancel_during_pair {
                flag.store(true, Ordering::SeqCst);
            }
            Ok((
                arm_result(Arm::Baseline, pair.baseline, self.infrastructure_failure),
                arm_result(Arm::Candidate, pair.candidate, false),
            ))
        }
    }

    pub fn snapshots() -> ArmSnapshots {
        let file = |path: &str, text: &str| {
            WorkspaceFile::new(path, text.as_bytes().to_vec(), 0o644).unwrap()
        };
        let common = file("task/src/f0001.py", "code\n");
        ArmSnapshots {
            baseline: WorkspaceSnapshot::new(vec![common.clone(), file("AGENTS.md", "A rules\n")])
                .unwrap(),
            candidate: WorkspaceSnapshot::new(vec![common.clone(), file("AGENTS.md", "B rules\n")])
                .unwrap(),
            authoring: WorkspaceSnapshot::new(vec![common]).unwrap(),
            baseline_runtime_files: vec![],
            candidate_runtime_files: vec![],
        }
    }

    pub fn environment() -> CapturedEnvironment {
        capture_with(
            vec![json!({"model": "gpt-5.6-sol", "model_family": "openai", "effort_level": "high"})],
            &[("PATH", "/usr/bin")],
            &[],
            true,
            "codex-cli 0.144.1",
        )
        .unwrap()
    }

    pub fn panel(size: usize) -> Vec<Value> {
        (1..=size)
            .map(|position| {
                let mut judge = author();
                judge["position"] = json!(position);
                judge["id"] = json!(format!("judge-{position}"));
                judge
            })
            .collect()
    }

    pub struct Setup {
        pub author: Scripted,
        pub judges: Vec<Scripted>,
        pub runner: FakeRunner,
    }

    pub fn setup(author_answers: Vec<Value>, judge_answers: Vec<Value>) -> Setup {
        Setup {
            author: Scripted::new(author_answers),
            judges: judge_answers
                .into_iter()
                .map(|a| Scripted::new(vec![a]))
                .collect(),
            runner: FakeRunner::ok(),
        }
    }

    pub fn run(
        setup: &Setup,
        prepare: Option<PreparePair>,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<ChallengeResult, Failure> {
        let (arms, environment, author, rubrics) =
            (snapshots(), environment(), author(), rubrics());
        let judges = panel(setup.judges.len());
        let clients: Vec<&dyn ChatClient> =
            setup.judges.iter().map(|c| c as &dyn ChatClient).collect();
        run_challenge(&Challenge {
            candidate_id: "candidate-1",
            coaching_digest: "# Coaching Digest",
            authoring: &arms.authoring,
            arms: &arms,
            environment: &environment,
            author: &author,
            judges: &judges,
            rubrics: &rubrics,
            author_client: &setup.author,
            judge_clients: &clients,
            runner: &setup.runner,
            prepare_pair: prepare,
            resolve_revision: &|_| Ok("a".repeat(40)),
            cancelled,
            sandbox_executables: &[],
        })
    }

    fn bootstrap() -> Value {
        json!({"setup_mode": "agent_bootstrap", "materials": []})
    }

    const NEVER: &(dyn Fn() -> bool + Sync) = &|| false;

    #[test]
    fn a_candidate_majority_recommends_b_and_judges_see_alternating_orders() {
        let s = setup(
            vec![bootstrap(), task_answer("task/src/f0001.py", "python")],
            vec![
                verdict_answer("arm-1", 1.0, 0.5),
                verdict_answer("arm-2", 0.5, 1.0),
                verdict_answer("arm-1", 0.5, 1.0),
            ],
        );
        let result = run(&s, None, NEVER).unwrap();
        // presentation_order("candidate-1") decides who is arm-1 for judges 1 and 3.
        let first = presentation_order("candidate-1").0;
        assert_eq!(result.status, ChallengeStatus::Complete);
        let expected = if first == Arm::Candidate {
            Winner::Candidate
        } else {
            Winner::Baseline
        };
        assert_eq!(result.judges[0].winner, expected);
        assert_eq!(result.judges[1].winner, expected);
        assert_eq!(result.winner, expected);
        assert_eq!(
            result.recommendation().is_some(),
            expected == Winner::Candidate
        );
        assert_eq!(*s.runner.calls.lock().unwrap(), ["preflight", "run_pair"]);
        let sent = &s.judges[0].calls.lock().unwrap()[0][1].content;
        assert!(
            !sent.contains("A rules") && !sent.contains("B rules") && !sent.contains("AGENTS.md")
        );
    }

    #[test]
    fn a_missing_required_file_stops_before_the_sandbox() {
        let s = setup(
            vec![
                bootstrap(),
                task_answer("nope.py", "python"),
                task_answer("nope.py", "python"),
            ],
            vec![verdict_answer("tie", 0.5, 0.5)],
        );
        let result = run(&s, None, NEVER).unwrap();
        assert_eq!(result.status, ChallengeStatus::InvalidTask);
        assert_eq!(
            result.reason.as_deref(),
            Some(
                "Task authoring or workspace preflight failed: prepared workspace is missing required files: nope.py"
            )
        );
        assert!(result.task.is_some());
        assert!(s.runner.calls.lock().unwrap().is_empty());
    }

    #[test]
    fn preflight_failures_are_invalid_tasks_or_incomplete_infrastructure() {
        for (failure, status, reason) in [
            (
                Failure::Preflight("required sandbox executable is unavailable: python".into()),
                ChallengeStatus::InvalidTask,
                "Task capability preflight failed: required sandbox executable is unavailable: python",
            ),
            (
                Failure::Error("Smol machine creation failed: x".into()),
                ChallengeStatus::Incomplete,
                "Sandbox preflight infrastructure failed: Smol machine creation failed: x",
            ),
        ] {
            let mut s = setup(
                vec![bootstrap(), task_answer("task/src/f0001.py", "python")],
                vec![verdict_answer("tie", 0.5, 0.5)],
            );
            s.runner.preflight = Err(failure);
            let result = run(&s, None, NEVER).unwrap();
            assert_eq!(
                (result.status, result.reason.as_deref()),
                (status, Some(reason))
            );
            assert_eq!(*s.runner.calls.lock().unwrap(), ["preflight"]);
        }
    }

    #[test]
    fn an_infrastructure_failure_stops_before_judging() {
        let mut s = setup(
            vec![bootstrap(), task_answer("task/src/f0001.py", "python")],
            vec![verdict_answer("tie", 0.5, 0.5)],
        );
        s.runner.infrastructure_failure = true;
        let result = run(&s, None, NEVER).unwrap();
        assert_eq!(result.status, ChallengeStatus::Incomplete);
        assert_eq!(
            result.reason.as_deref(),
            Some("Paired sandbox infrastructure did not complete both arms.")
        );
        assert!(s.judges[0].calls.lock().unwrap().is_empty());
    }

    #[test]
    fn a_task_most_judges_find_invalid_is_rejected_after_judging() {
        let invalid = json!({"task_valid": false, "task_invalid_reason": "Not achievable.", "winner": "tie",
            "rationale": "r", "rubrics": [
                {"rubric_id": "judge.verification", "arm_1_score": 0.0, "arm_2_score": 0.0, "winner": "tie", "rationale": "r"},
                {"rubric_id": "judge.scope", "arm_1_score": 0.0, "arm_2_score": 0.0, "winner": "tie", "rationale": "r"}]});
        let s = setup(
            vec![bootstrap(), task_answer("task/src/f0001.py", "python")],
            vec![invalid.clone(), invalid, verdict_answer("arm-1", 1.0, 0.5)],
        );
        let result = run(&s, None, NEVER).unwrap();
        assert_eq!(result.status, ChallengeStatus::InvalidTask);
        assert_eq!(
            result.reason.as_deref(),
            Some("Task was not comparable: Not achievable.")
        );
        assert_eq!(result.judges.len(), 3);
    }

    #[test]
    fn cancellation_propagates_from_every_boundary() {
        let s = setup(vec!["cancel".into()], vec![]);
        assert_eq!(
            run(
                &setup(vec![], vec![verdict_answer("tie", 0.5, 0.5)]),
                None,
                &|| true
            )
            .unwrap_err(),
            Failure::Cancelled
        );
        let s2 = setup(vec!["cancel".into()], vec![verdict_answer("tie", 0.5, 0.5)]);
        assert_eq!(run(&s2, None, NEVER).unwrap_err(), Failure::Cancelled);
        drop(s);
        let s = setup(
            vec![bootstrap(), task_answer("task/src/f0001.py", "python")],
            vec!["cancel".into()],
        );
        assert_eq!(run(&s, None, NEVER).unwrap_err(), Failure::Cancelled);
        static CANCEL: AtomicBool = AtomicBool::new(false);
        let mut s = setup(
            vec![bootstrap(), task_answer("task/src/f0001.py", "python")],
            vec![verdict_answer("tie", 0.5, 0.5)],
        );
        s.runner.cancel_during_pair = Some(&CANCEL);
        assert_eq!(
            run(&s, None, &|| CANCEL.load(Ordering::SeqCst)).unwrap_err(),
            Failure::Cancelled
        );
        assert!(s.judges[0].calls.lock().unwrap().is_empty());
    }

    #[test]
    fn materials_are_prepared_once_and_an_unpreparable_plan_is_replanned() {
        let s = setup(
            vec![
                plan_answer("https://github.com/huge/x.git"),
                plan_answer("https://github.com/good/y.git"),
                task_answer("task/src/f0001.py", "python"),
            ],
            vec![verdict_answer("tie", 0.5, 0.5)],
        );
        let prepared = Mutex::new(Vec::new());
        let prepare = |plan: &TaskMaterialPlan| -> Result<PreparedPair, String> {
            prepared.lock().unwrap().push(plan.materials[0].url.clone());
            if plan.materials[0].url.contains("huge") {
                return Err("workspace snapshot exceeds the maximum file count".into());
            }
            let mut environment = environment();
            environment.identity.workspace_digest = "sha256:prepared".into();
            environment.identity.execution_id = crate::challenges::contracts::PENDING.into();
            environment.identity = environment.identity.seal().unwrap();
            Ok(PreparedPair {
                authoring: snapshots().authoring,
                arms: snapshots(),
                environment,
            })
        };
        let result = run(&s, Some(&prepare), NEVER).unwrap();
        assert_eq!(result.status, ChallengeStatus::Complete);
        assert_eq!(result.execution.workspace_digest, "sha256:prepared");
        assert_eq!(result.task.unwrap().workspace_digest, "sha256:prepared");
        assert_eq!(prepared.lock().unwrap().len(), 2);
    }

    #[test]
    fn materials_without_a_preparer_are_an_invalid_task() {
        let s = setup(
            vec![plan_answer("https://github.com/a/b.git")],
            vec![verdict_answer("tie", 0.5, 0.5)],
        );
        let result = run(&s, None, NEVER).unwrap();
        assert_eq!(
            result.reason.as_deref(),
            Some("Task preparation failed: public materials require a preparation boundary.")
        );
    }
}
