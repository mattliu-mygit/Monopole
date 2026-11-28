from __future__ import annotations

import json
import re
import sqlite3

import pytest

from tests.plugin.fixtures import add_run
from weave_agent_signals.catalogs import build_model_catalog
from weave_agent_signals.cli import main
from weave_agent_signals.plugin.settings import state_dir
from weave_agent_signals.runs.bundles import BundleSnapshot, TargetSnapshot
from weave_agent_signals.runs.promotion import TargetPromoter
from weave_agent_signals.runs.reflection_records import (
    EvaluatorRecord,
    GenerationAttemptRecord,
    ReflectionResultRecord,
)
from weave_agent_signals.runs.targets import load_target_registry

CREATED_AT = "2026-11-05T22:00:00+00:00"


def _candidate(baseline: BundleSnapshot, content: str) -> BundleSnapshot:
    targets = tuple(
        TargetSnapshot(
            kind=target.kind,
            locator=target.locator,
            exists=target.exists,
            content=content if target.locator == "file:claude" else target.content,
            display_name=target.display_name,
            path=target.path,
        )
        for target in baseline.targets
    )
    return BundleSnapshot(targets, baseline.scope)


@pytest.fixture
def review(state, monkeypatch):
    """A complete run whose pending review has two proposals for CLAUDE.md under a registry of
    CLAUDE.md and one skill; proposal 1 is the A/B check's recommendation."""

    files = state / "files"
    (files / "skills" / "audit").mkdir(parents=True)
    (files / "CLAUDE.md").write_text("past\n")
    (files / "skills" / "audit" / "SKILL.md").write_text("audit past\n")
    registry = files / "targets.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "targets": [
                    {"kind": "file", "id": "claude", "path": "CLAUDE.md"},
                    {"kind": "skill_collection", "id": "skills", "root": "skills"},
                ],
            }
        )
    )
    monkeypatch.setenv("TARGET_REGISTRY", str(registry))
    baseline = TargetPromoter(load_target_registry(registry)).capture()
    writer = next(
        model
        for model in build_model_catalog().available_models
        if "proposal_writer" in model.supported_roles
    )
    bundles = (_candidate(baseline, "one\n"), _candidate(baseline, "two\n"))
    result = ReflectionResultRecord(
        baseline=baseline,
        attempts=tuple(
            GenerationAttemptRecord(
                attempt_id=f"attempt-{index}",
                number=index,
                status="succeeded",
                requested_writer=writer,
                resolved_model=writer.provider_model,
                resolved_family=writer.family,
                resolved_backend=writer.provider,
                candidate_id=f"candidate-{index}",
                bundle=bundle,
                changed_paths=("file:claude",),
            )
            for index, bundle in enumerate(bundles, start=1)
        ),
        evaluations=tuple(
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
            for index, (target_id, score) in enumerate(
                (("baseline", 0.1), ("candidate-1", 0.8), ("candidate-2", 0.7)), start=1
            )
        ),
        recommended_candidate_id="candidate-1",
        baseline_won=False,
    )
    add_run(
        state / "runs.db",
        "run-1",
        "complete",
        CREATED_AT,
        reflecting_result=result.model_dump_json(),
        reflecting_succeeded=1,
        reflection_review=json.dumps(
            {"status": "pending", "selected_candidate_id": "candidate-1", "draft": None}
        ),
        reflection_review_revision=1,
    )
    return files


def _review(state) -> tuple[dict, int]:
    connection = sqlite3.connect(state / "runs.db")
    try:
        row = connection.execute(
            "SELECT reflection_review, reflection_review_revision FROM runs"
        ).fetchone()
    finally:
        connection.close()
    return json.loads(row[0]), row[1]


def _promote_print(capsys, *extra: str, revision: int = 1) -> tuple[dict, str]:
    args = ["plugin", "promote", "--item", "run-1", "--revision", str(revision), *extra, "--print"]
    assert main(args) == 0
    out = capsys.readouterr().out
    found = re.fullmatch(r"fingerprint: ([0-9a-f]{64})", out.strip().splitlines()[-1])
    assert found
    return json.loads((state_dir() / "promote-request.json").read_text()), found.group(1)


def test_run_view_carries_the_live_drift_check_of_a_pending_review(state, review, capsys):
    assert main(["plugin", "run", "--item", "run-1"]) == 0
    assert json.loads(capsys.readouterr().out)["run"]["reflection_review"]["stale"] is False

    (review / "skills" / "audit" / "SKILL.md").write_text("changed by hand\n")
    assert main(["plugin", "run", "--item", "run-1"]) == 0
    seen = json.loads(capsys.readouterr().out)["run"]["reflection_review"]
    assert seen["stale"] is True
    assert seen["changed_targets"] == ["skills:skills/audit/SKILL.md"]
