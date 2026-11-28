"""Write goldens of the `run` action for the Rust binary's tests: a run database of synthetic runs
(a judging plan, judged ratings, events, reflections with pending reviews, an empty reflection,
and, for each scenario, the managed files and what the Python
action prints. `tests/plugin/test_run_data.py` fails when they are stale; rerun this then.
Temporary: it goes with the Python package at the cutover.

    .venv/bin/python scripts/generate_run_goldens.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weave_agent_signals.catalogs import build_model_catalog, build_rubric_catalog  # noqa: E402
from weave_agent_signals.judges.plan import build_canonical_judging_plan  # noqa: E402
from weave_agent_signals.models import SessionView, TurnSpan  # noqa: E402
from weave_agent_signals.run_config import (  # noqa: E402
    DEFAULT_JUDGING_CONTEXT_POLICY,
    PositionedJudge,
)
from weave_agent_signals.runs.bundles import BundleSnapshot, TargetSnapshot  # noqa: E402
from weave_agent_signals.runs.events import RunEventDraft  # noqa: E402
from weave_agent_signals.runs.promotion import TargetPromoter  # noqa: E402
from weave_agent_signals.runs.reflection_records import (  # noqa: E402
    EvaluatorRecord,
    GenerationAttemptRecord,
    ReflectionResultRecord,
)
from weave_agent_signals.runs.store import RunStore  # noqa: E402
from weave_agent_signals.runs.targets import load_target_registry  # noqa: E402

FIXTURES = ROOT / "crates" / "monopole" / "tests" / "fixtures" / "run-view"
CREATED = "2026-11-05T22:00:00+00:00"
# Managed files every scenario starts from, relative to its folder.
FILES = {
    "CLAUDE.md": "past\r\nline\n",
    "skills/audit/SKILL.md": "audit past\n",
    "targets.json": json.dumps(
        {
            "schema_version": "1",
            "targets": [
                {"kind": "file", "id": "claude", "path": "CLAUDE.md", "description": " Main "},
                {"kind": "skill_collection", "id": "skills", "root": "skills"},
                {
                    "kind": "markdown_root",
                    "id": "docs",
                    "root": "docs",
                    "files": ["b.md", "a.md"],
                    "allow_create": True,
                },
            ],
        }
    ),
}
REVIEW = "run-review"
# Scenario name: (run, changes to FILES, registry path relative to the folder or None).
SCENARIOS = {
    "plan": ("run-plan", {}, "targets.json"),
    "empty-reflection": ("run-empty", {}, "targets.json"),
    "review-unchanged": (REVIEW, {}, "targets.json"),
    "review-edited": (REVIEW, {"CLAUDE.md": "edited\n"}, "targets.json"),
    "review-deleted": (REVIEW, {"CLAUDE.md": None}, "targets.json"),
    "review-new-skill": (REVIEW, {"skills/new/SKILL.md": "new\n"}, "targets.json"),
    "review-registry-changed": (
        REVIEW,
        {"targets.json": FILES["targets.json"].replace(" Main ", "Changed")},
        "targets.json",
    ),
    "review-registry-missing": (REVIEW, {}, "missing.json"),
    "review-no-registry": (REVIEW, {}, None),
    "missing": ("run-none", {}, "targets.json"),
}


def _turn(trace_id: str, minute: int) -> TurnSpan:
    started = datetime(2026, 7, 15, 12, minute, tzinfo=UTC)
    return TurnSpan(
        trace_id=trace_id,
        conversation_id="session-1",
        started_at=started,
        ended_at=started + timedelta(seconds=1),
        model="agent-model",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        status_code="OK",
        config_version="cfg",
        git_branch="main",
        effort_level=None,
        session_id="session-1",
        steering_count=0,
        denial_count=0,
        tool_error_count=0,
        events=[],
        tool_calls=[],
        chat_spans=[],
        subagents=[],
        user_input=f"request {trace_id} — ünïcode",
        assistant_output=f"response {trace_id}",
    )


def _judge(model_id: str, position: int) -> PositionedJudge:
    return PositionedJudge(
        id=model_id,
        label=model_id,
        provider="openai",
        provider_model=model_id,
        family=f"family-{position}",
        supported_roles=("judge",),
        max_input_tokens=128_000,
        question_budget_tokens=4_000,
        window_budget_tokens=32_000,
        whole_budget_tokens=32_000,
        merge_budget_tokens=32_000,
        position=position,
    )


def _plan():
    session = SessionView("session-1", [_turn(f"turn-{i}", i) for i in range(1, 5)], "cfg", "main")
    return build_canonical_judging_plan(
        (session,),
        cohort_id="cohort-1",
        rubrics=build_rubric_catalog().rubrics,
        judge_models=(_judge("judge-1", 1), _judge("judge-2", 2)),
        context_policy=DEFAULT_JUDGING_CONTEXT_POLICY,
    )


def _reflection(registry: Path) -> ReflectionResultRecord:
    baseline = TargetPromoter(load_target_registry(registry)).capture()
    writer = next(
        model
        for model in build_model_catalog().available_models
        if "proposal_writer" in model.supported_roles
    )

    def candidate(content: str) -> BundleSnapshot:
        return BundleSnapshot(
            tuple(
                TargetSnapshot(
                    kind=target.kind,
                    locator=target.locator,
                    exists=True if target.locator == "file:claude" else target.exists,
                    content=content if target.locator == "file:claude" else target.content,
                )
                for target in baseline.targets
            ),
            baseline.scope,
        )

    attempts = (
        GenerationAttemptRecord(
            attempt_id="attempt-1",
            number=1,
            status="succeeded",
            requested_writer=writer,
            resolved_model=writer.provider_model,
            resolved_family=writer.family,
            resolved_backend=writer.provider,
            usage={"input_tokens": 10},
            candidate_id="candidate-1",
            bundle=candidate("one\n"),
            changed_paths=("file:claude",),
        ),
        GenerationAttemptRecord(
            attempt_id="attempt-2",
            number=2,
            status="failed",
            requested_writer=writer,
            error_type="ValueError",
            error="duplicate proposal",
        ),
    )
    evaluations = tuple(
        EvaluatorRecord(
            evaluation_id=f"evaluation-{index}",
            target_id=target_id,
            requested_model="evaluator",
            requested_family="family",
            requested_backend="test",
            resolved_model="evaluator",
            resolved_family="family",
            resolved_backend="test",
            score=score,
            rationale="test",
        )
        for index, (target_id, score) in enumerate((("baseline", 0.1), ("candidate-1", 0.8)), 1)
    )
    return ReflectionResultRecord(
        baseline=baseline,
        attempts=attempts,
        evaluations=evaluations,
        recommended_candidate_id="candidate-1",
        baseline_won=False,
    )


def _write_files(folder: Path, changes: dict) -> None:
    for name, text in {**FILES, **changes}.items():
        path = folder / name
        if text is None:
            path.unlink(missing_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())


def _database(db: Path, folder: Path) -> None:
    store = RunStore(db)
    store.close()
    connection = sqlite3.connect(db)
    plan = _plan()
    selection = json.dumps({"session_ids": ["session-1"], "since": None, "until": None})
    counts = (
        "planned_rubrics rubrics_completed rated_rubrics not_evaluable_rubrics "
        "minimum_reviewer_attempts maximum_reviewer_attempts reviewer_attempts_completed "
        "digest_steps_completed maximum_digest_steps window_steps_completed "
        "maximum_window_steps merge_steps_completed maximum_merge_steps scores_written "
        "failure_count write_failure_count failure_detail_count"
    ).split()
    summaries = [
        {
            "scope": "session",
            "rubric": rubric,
            "review_status": "complete",
            "rating": rating,
            "attempt_count": 0,
            "successful_reviewer_count": 0,
            "attempts": [],
            "conversation_id": "session-1",
        }
        for rubric, rating in (("judge.verification", 2 / 3), ("judge.session_outcome", 1))
    ]
    judging = {
        "plan_id": plan.plan_id,
        **dict.fromkeys(counts, 0),
        "coverage_complete": True,
        "phase": "judging_complete",
        "status_message": "Judging complete",
        "started_at": "2026-07-14T12:00:00+00:00",
        "attempt_summary_count": 2,
        "attempt_summaries_truncated": False,
        "attempt_summaries": summaries,
        "failure_details_truncated": False,
        "failure_details": [],
    }
    reflecting = {
        "phase": "reflecting",
        "status_message": "Reflecting",
        "started_at": "2026-07-14T12:00:00+00:00",
        "proposal_writer": "writer",
        "proposal_evaluator": "evaluator",
        "no_improvement_patience": 2,
        "attempted": 2,
        "valid": 1,
        "rejected": 1,
        "scored": 1,
        "total_attempts": 3,
    }
    rows = {
        "run-plan": {
            "status": "complete",
            "data_selection": selection,
            "judging_plan": plan.model_dump_json(),
            "judging_progress": json.dumps({**judging, "status_message": "Judging"}),
            "judging_result": json.dumps(judging),
            "judging_succeeded": 1,
            "turn_cohort": json.dumps(
                {"cohort_id": "cohort-1", "turn_count": 4, "turns": [{"trace_id": "turn-1"}]}
            ),
        },
        "run-empty": {
            "status": "complete",
            "reflecting_result": ReflectionResultRecord(
                baseline=_reflection(folder / "targets.json").baseline,
                attempts=(),
                evaluations=(),
                recommended_candidate_id=None,
                baseline_won=False,
                reason="No valid proposal generated",
            ).model_dump_json(),
            "reflecting_succeeded": 1,
        },
        REVIEW: {
            "status": "complete",
            "reflecting_result": _reflection(folder / "targets.json").model_dump_json(),
            "reflecting_progress": json.dumps(reflecting),
            "reflecting_succeeded": 1,
            "reflection_review": json.dumps(
                {"status": "pending", "selected_candidate_id": "candidate-1", "draft": None}
            ),
            "reflection_review_revision": 1,
        },
    }
    for run_id, columns in rows.items():
        connection.execute(
            "INSERT INTO runs (run_id, status, created_at) VALUES (?, ?, ?)",
            (run_id, columns.pop("status"), CREATED),
        )
        for column, value in columns.items():
            connection.execute(f"UPDATE runs SET {column} = ? WHERE run_id = ?", (value, run_id))
    connection.commit()
    connection.close()
    store = RunStore(db)
    for index, (run_id, stage) in enumerate(
        [("run-plan", "judging")] * 2 + [(REVIEW, "reflecting")]
    ):
        store.append_run_event(
            run_id,
            RunEventDraft(
                stage=stage,
                at=datetime(2026, 7, 14, 12, index, tzinfo=UTC),
                phase="transport_retry",
                message=f"Event {index}",
                details=(
                    {"model": "codex:gpt-5.6-sol", "request_attempt": 2, "id": 99}
                    if stage == "judging"
                    else {"model": "codex:gpt-5.6-sol", "candidate": 1, "score": 1}
                ),
            ),
        )
    store.close()


def _rows(db: Path) -> str:
    connection = sqlite3.connect(db)
    lines = [line for line in connection.iterdump() if line.startswith("INSERT INTO")]
    # Runs first: events refer to them.
    lines.sort(key=lambda line: not line.startswith('INSERT INTO "runs"'))
    connection.close()
    return "\n".join(lines) + "\n"


def files() -> dict[Path, str]:
    with tempfile.TemporaryDirectory() as parent:
        folder = Path(parent) / "files"
        _write_files(folder, {})
        db = Path(parent) / "runs.db"
        _database(db, folder)
        goldens = {}
        for name, (run_id, changes, registry) in SCENARIOS.items():
            _write_files(folder, changes)
            env = {
                **os.environ,
                "XDG_STATE_HOME": str(Path(parent) / "state"),
                "WEAVE_AGENT_SIGNALS_RUN_DB": str(db),
            }
            env.pop("TARGET_REGISTRY", None)
            if registry is not None:
                env["TARGET_REGISTRY"] = str(folder / registry)
            done = subprocess.run(
                [sys.executable, "-m", "weave_agent_signals", "plugin", "run", "--item", run_id],
                env=env,
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            goldens[name] = {
                "run_id": run_id,
                "changes": changes,
                "registry": registry,
                "exit": done.returncode,
                "stdout": done.stdout.replace(str(folder.resolve()), "$REAL_FILES").replace(
                    str(folder), "$FILES"
                ),
                "stderr": done.stderr,
            }
            _write_files(folder, {})
            for path in sorted(folder.rglob("*"), reverse=True):
                relative = path.relative_to(folder).as_posix()
                if path.is_file() and relative not in FILES:
                    path.unlink()
        return {
            FIXTURES / "rows.sql": _rows(db),
            FIXTURES / "files.json": json.dumps(FILES, indent=1) + "\n",
            FIXTURES / "goldens.json": json.dumps(goldens, indent=1, ensure_ascii=False) + "\n",
        }


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for path, text in files().items():
        path.write_text(text, encoding="utf-8")
        print(path.relative_to(ROOT))
