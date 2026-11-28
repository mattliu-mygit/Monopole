"""Delete, Rerun, and Continue given several --item: one confirmation covers every run."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3

from tests.plugin.fixtures import add_run, started
from weave_agent_signals.cli import main
from weave_agent_signals.plugin import confirm
from weave_agent_signals.plugin.commands import RUNS_CHANGED_FILE
from weave_agent_signals.plugin.settings import state_dir
from weave_agent_signals.runs.store import RunStore

CREATED_AT = "2026-11-05T22:00:00+00:00"


def _items(*run_ids: str) -> list[str]:
    return [arg for run_id in run_ids for arg in ("--item", run_id)]


def _print(capsys, action: str, *run_ids: str) -> tuple[dict, str]:
    assert main(["plugin", action, *_items(*run_ids), "--print"]) == 0
    out = capsys.readouterr().out
    found = re.fullmatch(r"fingerprint: ([0-9a-f]{64})", out.strip().splitlines()[-1])
    assert found
    request_file = state_dir() / f"{action}-request.json"
    assert hashlib.sha256(request_file.read_bytes()).hexdigest() == found.group(1)
    return json.loads(request_file.read_text()), found.group(1)


def _runs(db) -> list[str]:
    with sqlite3.connect(db) as connection:
        return [row[0] for row in connection.execute("SELECT run_id FROM runs ORDER BY run_id")]


def test_delete_confirms_several_runs_once_and_deletes_them_all(state, capsys):
    db = state / "runs.db"
    for run_id in ("run-1", "run-2", "run-3"):
        add_run(db, run_id, "failed", CREATED_AT, **started())

    request, fingerprint = _print(capsys, "delete", "run-1", "run-2")

    assert request["action"] == "delete"
    assert [run["run_id"] for run in request["runs"]] == ["run-1", "run-2"]
    assert _runs(db) == ["run-1", "run-2", "run-3"]

    assert main(["plugin", "delete", *_items("run-1", "run-2"), "--expect", fingerprint]) == 0

    assert capsys.readouterr().out.strip() == "Deleted run-1, run-2."
    assert _runs(db) == ["run-3"]


def test_one_fingerprint_covers_every_run_so_a_change_to_any_refuses_all(state, capsys):
    db = state / "runs.db"
    add_run(db, "run-1", "failed", CREATED_AT, **started())
    add_run(db, "run-2", "complete", CREATED_AT, **started())
    _, fingerprint = _print(capsys, "delete", "run-1", "run-2")
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE runs SET reflection_review = '{\"status\": \"pending\"}' WHERE run_id = 'run-2'"
        )

    assert main(["plugin", "delete", *_items("run-1", "run-2"), "--expect", fingerprint]) == 13

    assert "delete 2 runs changed after you confirmed; nothing ran" in capsys.readouterr().err
    assert _runs(db) == ["run-1", "run-2"]


def test_a_run_that_cant_be_deleted_refuses_the_whole_request(state, capsys):
    db = state / "runs.db"
    add_run(db, "run-1", "failed", CREATED_AT, **started())
    add_run(db, "run-2", "judging", CREATED_AT, **started())

    assert main(["plugin", "delete", *_items("run-1", "run-2"), "--print"]) == 1

    assert "run-2 is judging; cancel it" in capsys.readouterr().err
    assert not (state_dir() / "delete-request.json").exists()


def test_a_run_given_twice_is_refused(state, capsys):
    add_run(state / "runs.db", "run-1", "failed", CREATED_AT, **started())

    assert main(["plugin", "delete", *_items("run-1", "run-1"), "--print"]) == 1

    assert "--item run-1 is given more than once" in capsys.readouterr().err


def test_a_run_that_became_active_after_the_confirmation_stops_the_deletes_and_says_so(
    state, monkeypatch, capsys
):
    db = state / "runs.db"
    for run_id in ("run-1", "run-2", "run-3"):
        add_run(db, run_id, "failed", CREATED_AT, **started())
    _, fingerprint = _print(capsys, "delete", "run-1", "run-2", "run-3")
    real_delete = RunStore.delete

    def delete_then_start_run_2(store, run_id):
        real_delete(store, run_id)
        # run-2 starts in the moment after the fingerprint check.
        with sqlite3.connect(db) as connection:
            connection.execute("UPDATE runs SET status = 'judging' WHERE run_id = 'run-2'")

    monkeypatch.setattr(RunStore, "delete", delete_then_start_run_2)
    changed = state_dir() / RUNS_CHANGED_FILE
    changed.unlink(missing_ok=True)

    items = _items("run-1", "run-2", "run-3")
    assert main(["plugin", "delete", *items, "--expect", fingerprint]) == 1

    err = capsys.readouterr().err
    assert "Deleted run-1; run-2 wasn't deleted" in err and "nor any run after it" in err
    assert _runs(db) == ["run-2", "run-3"]
    # The page hears that run-1 went.
    assert changed.exists()


def test_a_request_too_large_for_prompting_time_to_show_is_refused(state, monkeypatch, capsys):
    db = state / "runs.db"
    for run_id in ("run-1", "run-2"):
        add_run(db, run_id, "failed", CREATED_AT, **started())
    _, fingerprint = _print(capsys, "delete", "run-1", "run-2")
    request_file = state_dir() / "delete-request.json"
    monkeypatch.setattr(confirm, "REQUEST_LIMIT_BYTES", len(request_file.read_bytes()) - 1)
    request_file.unlink()

    assert main(["plugin", "delete", *_items("run-1", "run-2"), "--print"]) == 1
    assert main(["plugin", "delete", *_items("run-1", "run-2"), "--expect", fingerprint]) == 1

    err = capsys.readouterr().err
    assert "more than the 1 MiB Prompting Time shows in a confirmation" in err
    assert "check fewer runs" in err
    assert not request_file.exists()
    assert _runs(db) == ["run-1", "run-2"]
