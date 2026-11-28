from __future__ import annotations

import json
import re
import sqlite3

import httpx
import pytest

from tests.plugin.fixtures import add_run
from weave_agent_signals.catalogs import build_model_catalog
from weave_agent_signals.cli import main
from weave_agent_signals.plugin import server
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


def test_select_save_and_reset_draft_each_move_the_review_revision(state, review, capsys):
    assert main(["plugin", "select-candidate", "--item", "run-1", "--revision", "1",
                 "--candidate", "candidate-2"]) == 0  # fmt: skip
    assert json.loads(capsys.readouterr().out)["revision"] == 2
    assert (state_dir() / "runs-changed").exists()

    contents = {"file:claude": "edited\n", "skills:skills/audit/SKILL.md": "audit past\n"}
    assert main(["plugin", "save-draft", "--item", "run-1", "--revision", "2",
                 json.dumps(contents)]) == 0  # fmt: skip
    saved = json.loads(capsys.readouterr().out)
    draft = saved["review"]["draft"]
    assert (saved["revision"], draft["candidate_id"]) == (3, "candidate-2")

    assert main(["plugin", "reset-draft", "--item", "run-1", "--revision", "3",
                 "--draft-revision", draft["revision"]]) == 0  # fmt: skip
    assert _review(state) == (
        {"status": "pending", "selected_candidate_id": "candidate-2", "draft": None},
        4,
    )


def test_a_stale_revision_exits_10_so_the_page_reads_the_run_again(state, review, capsys):
    code = main(["plugin", "dismiss", "--item", "run-1", "--revision", "0"])

    assert code == 10
    assert "Read the run again" in capsys.readouterr().err
    assert _review(state) == (
        {"status": "pending", "selected_candidate_id": "candidate-1", "draft": None},
        1,
    )


def test_promote_previews_each_file_with_a_diff_and_writes_it_once_confirmed(state, review, capsys):
    request, fingerprint = _promote_print(capsys)

    assert request["promotes"] == "proposal candidate-1"
    assert request["warnings"] == []
    assert [(item["locator"], item["action"]) for item in request["files"]] == [
        ("file:claude", "update")
    ]
    assert "-past\n+one\n" in request["files"][0]["diff"]
    assert (review / "CLAUDE.md").read_text() == "past\n"

    assert main(["plugin", "promote", "--item", "run-1", "--revision", "1",
                 "--expect", fingerprint]) == 0  # fmt: skip

    assert (review / "CLAUDE.md").read_text() == "one\n"
    saved, revision = _review(state)
    assert (saved["status"], revision) == ("promoted", 2)
    assert saved["receipt"]["outcomes"][0]["status"] == "applied"


def test_promoting_an_edited_draft_warns_that_no_evaluator_scored_it(state, review, capsys):
    contents = {"file:claude": "edited\n", "skills:skills/audit/SKILL.md": "audit past\n"}
    assert main(["plugin", "save-draft", "--item", "run-1", "--revision", "1",
                 json.dumps(contents)]) == 0  # fmt: skip
    draft = json.loads(capsys.readouterr().out)["review"]["draft"]["revision"]

    request, fingerprint = _promote_print(capsys, "--draft-revision", draft, revision=2)
    assert request["warnings"] == ["The edited draft was not scored by the evaluator."]

    assert main(["plugin", "promote", "--item", "run-1", "--revision", "2",
                 "--draft-revision", draft, "--expect", fingerprint]) == 0  # fmt: skip

    assert (review / "CLAUDE.md").read_text() == "edited\n"
    assert _review(state)[0]["receipt"]["promoted_was_evaluated"] is False


def test_promote_refuses_when_a_managed_file_changed_after_evaluation(state, review, capsys):
    _, fingerprint = _promote_print(capsys)
    (review / "skills" / "audit" / "SKILL.md").write_text("changed by hand\n")

    code = main(["plugin", "promote", "--item", "run-1", "--revision", "1",
                 "--expect", fingerprint])  # fmt: skip

    assert code == 10
    assert "managed scope changed" in capsys.readouterr().err
    assert (review / "CLAUDE.md").read_text() == "past\n"
    assert _review(state)[0]["status"] == "pending"


@pytest.fixture
def no_server(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        server,
        "open_server",
        lambda port: server.Server(port, httpx.Client(transport=httpx.MockTransport(refuse))),
    )


def test_cancel_without_a_server_cancels_the_run_in_the_database(state, no_server, capsys):
    add_run(state / "runs.db", "run-1", "judging", CREATED_AT)

    assert main(["plugin", "cancel", "--item", "run-1"]) == 0

    assert json.loads(capsys.readouterr().out)["status"] == "cancelled"
    connection = sqlite3.connect(state / "runs.db")
    assert connection.execute("SELECT status FROM runs").fetchone()[0] == "cancelled"
    connection.close()


def test_cancel_goes_through_the_server_that_runs_the_stage(state, monkeypatch, capsys):
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"run_id": "run-1", "status": "cancelled"})

    monkeypatch.setattr(
        server,
        "open_server",
        lambda port: server.Server(port, httpx.Client(transport=httpx.MockTransport(answer))),
    )

    assert main(["plugin", "cancel", "--item", "run-1"]) == 0

    assert seen == [("POST", "/api/runs/run-1/cancel")]
