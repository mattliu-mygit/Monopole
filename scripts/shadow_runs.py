"""Temporary, for the Rust port (deleted with Python in phase 9): one evaluation run, set up the
same way, through Python's RunService (scoring and judging stages on a synchronous executor that
stops before reflection) and through the Rust binary (`create-run`, then `daemon` until the run
reaches reflecting), each against its own CES stand-in (`crates/ces-fake`) and one inference
stand-in (scripts/shadow_judge.py's, answering every sliding-judging request validly).

Compares the run row's pinned inputs and stage progress and results, the judge calls, the run
events, and the Score writes, with times, run IDs, and the Idempotency-Key (which carries the run
ID) masked. Judging's events and calls are compared as multisets, since reviewers run
concurrently.

    .venv/bin/python scripts/shadow_runs.py [--binary target/debug/monopole]

Exits 1 when anything differs.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shadow_ces import FAKE, Fake  # noqa: E402
from shadow_judge import Inference, environment, normalized  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "crates/ces-fake/fixtures/dataset.json"
SESSIONS = ["01a3-traj-00", "01a3-traj-01"]
PYTHON = r"""
import json, sys
from weave_agent_signals.judges import inference
inference.INFERENCE_BASE = sys.argv[1]
from weave_agent_signals import ces_commands
from weave_agent_signals.judges.inference import chat_client as _chat_client
from weave_agent_signals.catalogs import build_model_catalog, build_rubric_catalog
from weave_agent_signals.ces_client import CesClient, CesSession, ces_http
from weave_agent_signals.run_config import RunConfig
from weave_agent_signals.runs.cohort import discover_turn_cohort, hydrate_turn_cohort
from weave_agent_signals.runs.service import RunService
from weave_agent_signals.runs.stages.judging import JudgingDependencies, run_judging_stage
from weave_agent_signals.runs.stages.scoring import ScoringDependencies, run_scoring_stage
from weave_agent_signals.runs.store import DataSelection, RunStatus, RunStore

setup = json.loads(sys.argv[3])
store = RunStore(sys.argv[2])
catalogs = {}
def ces_factory():
    settings = ces_commands.ces_settings()
    client = CesClient(settings[0], settings[1], http=ces_http(settings[0]))
    if settings not in catalogs:
        catalogs[settings] = client.ensure_catalog(settings[2])
    return CesSession(client, catalogs[settings])
hydrate = lambda c: hydrate_turn_cohort(c, ces_factory=ces_factory)
light = lambda c: hydrate_turn_cohort(c, ces_factory=ces_factory, subagent_calls=False)
class Executor:
    def submit(self, fn, run_id, stage):
        if stage is not RunStatus.REFLECTING:
            fn(run_id, stage)
service = RunService(
    store=store,
    build_model_catalog=build_model_catalog,
    build_rubric_catalog=build_rubric_catalog,
    discover_cohort=lambda s: discover_turn_cohort(s, ces_factory=ces_factory),
    scoring_stage=lambda r, c, x: run_scoring_stage(
        r, c, x, dependencies=ScoringDependencies(
            store=store, ces_factory=ces_factory, hydrate_cohort=hydrate
        )
    ),
    judging_stage=lambda r, c, x: run_judging_stage(
        r, c, x, dependencies=JudgingDependencies(
            store=store,
            ces_factory=ces_factory,
            chat_client_factory=lambda j: _chat_client(j.provider, entity="e", project="p"),
            hydrate_cohort=light,
        )
    ),
    reflection_stage=None,
    executor=Executor(),
)
run = service.create()
service.save_selection(run.run_id, DataSelection(**setup["selection"]))
service.save_config(run.run_id, RunConfig(**setup["config"]))
service.set_auto_run(run.run_id, setup["auto_run"])
print(service.advance(run.run_id).status.value)
"""


def setup(binary: Path, env: dict) -> dict:
    found = json.loads(
        subprocess.run([str(binary), "catalog"], env=env, capture_output=True, text=True).stdout
    )
    models, rubrics = found["models"], found["rubrics"]
    judges = ["wandb:GLM-5.3", "wandb:gpt-oss-120b"]
    writer = next(
        m["id"] for m in models["available_models"] if "proposal_writer" in m["supported_roles"]
    )
    evaluator = next(
        m["id"] for m in models["available_models"] if "proposal_evaluator" in m["supported_roles"]
    )
    return {
        "selection": {"since": None, "until": None, "timezone": None, "session_ids": SESSIONS},
        "config": {
            "model_catalog_version": models["catalog_version"],
            "rubric_catalog_version": rubrics["catalog_version"],
            "judge_models": judges,
            "challenge_judge_models": judges,
            "proposal_model": writer,
            "proposal_evaluator_model": evaluator,
            "rubrics": [],
            "candidate_budget": 3,
            "force": False,
        },
        "auto_run": True,
    }


def snapshot(db: Path) -> dict:
    connection = sqlite3.connect(db)
    connection.row_factory = sqlite3.Row
    row = dict(connection.execute("SELECT * FROM runs").fetchone())
    run_id = row["run_id"]

    def parsed(text):
        return json.loads(text) if text else None

    cohort = parsed(row["turn_cohort"])
    cohort and cohort.update(pinned_at="<time>")
    judging = [parsed(row["judging_progress"]), parsed(row["judging_result"])]
    for value in judging:
        if value:
            value["started_at"] = "<time>"
            for summary in value.get("attempt_summaries", []):
                for attempt in summary.get("attempts", []):
                    attempt.pop("usage", None)
                    attempt.pop("transport_request_count", None)
                    for step in attempt.get("steps", []):
                        if step.get("phase") == "digest":
                            step.pop("reused", None)
    events = []
    for event in connection.execute(
        "SELECT stage, phase, message, details_json FROM run_events ORDER BY sequence"
    ):
        details = json.loads(event["details_json"])
        details.pop("elapsed_seconds", None)
        message = re.sub(r"in \d+\.\ds", "in <elapsed>", event["message"])
        events.append(
            json.dumps([event["stage"], event["phase"], message, details], sort_keys=True)
        )
    calls = []
    for call in connection.execute("SELECT * FROM judge_calls"):
        call = dict(call)
        call.pop("run_id")
        call["created_at"] = "<time>"
        call["audit_json"] = json.loads(call["audit_json"])
        call["result_json"] = parsed(call["result_json"])
        calls.append(json.dumps(call, sort_keys=True))
    connection.close()
    return {
        "status": row["status"],
        "error": row["error"],
        "auto_run": row["auto_run"],
        "data_selection": parsed(row["data_selection"]),
        "run_config": parsed(row["run_config"]),
        "effective_config": parsed(row["effective_config"]),
        "turn_cohort": cohort,
        "judging_plan": parsed(row["judging_plan"]),
        "scoring_progress": parsed(row["scoring_progress"]),
        "scoring_result": parsed(row["scoring_result"]),
        "succeeded": [row["scoring_succeeded"], row["judging_succeeded"]],
        "judging_progress": judging[0],
        "judging_result": judging[1],
        "scoring_events": [e for e in events if e.startswith('["scoring"')],
        "judging_events": Counter(e for e in events if e.startswith('["judging"')),
        "judge_calls": Counter(calls),
        "run_id": run_id,
    }


def score_writes(fake: Fake) -> Counter:
    return Counter(
        normalized(r)
        for r in fake.requests()
        if r["method"] == "POST" and r["path"].endswith("/scores")
    )


def run_side(side: str, binary: Path, base: str) -> tuple[dict, Counter, str]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        home = tmp / "home"
        home.mkdir()
        fake = Fake(DATASET, tmp / "ces.log")
        db = tmp / "runs.db"
        try:
            env = {**environment(fake.url, base, home), "WEAVE_AGENT_SIGNALS_RUN_DB": str(db)}
            spec = setup(binary, env)
            if side == "python":
                command = [
                    str(ROOT / ".venv/bin/python"),
                    "-W",
                    "ignore",
                    "-c",
                    PYTHON,
                    base,
                    str(db),
                    json.dumps(spec),
                ]
                done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
                log = done.stdout + done.stderr
            else:
                text = json.dumps(spec)
                printed = subprocess.run(
                    [str(binary), "create-run", text, "--print"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                fingerprint = printed.stdout.strip().splitlines()[-1].split(": ")[1]
                created = subprocess.run(
                    [str(binary), "create-run", text, "--expect", fingerprint],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                log = created.stdout + created.stderr
                # A stand-in reflection that runs until stopped. It is given the run ID, so a
                # bare `sleep 600` would exit at once and fail the run, racing the poll below.
                reflection = tmp / "reflection"
                reflection.write_text("#!/bin/sh\nexec sleep 600\n")
                reflection.chmod(0o755)
                env["MONOPOLE_REFLECTION_COMMAND"] = str(reflection)
                daemon = subprocess.Popen(
                    [str(binary), "daemon"], env=env, stderr=subprocess.PIPE, text=True
                )
                deadline = time.time() + 600
                while time.time() < deadline:
                    status = sqlite3.connect(db).execute("SELECT status FROM runs").fetchone()[0]
                    if status in ("reflecting", "failed", "cancelled", "complete"):
                        break
                    time.sleep(0.2)
                daemon.send_signal(signal.SIGTERM)
                log += daemon.communicate(timeout=30)[1]
            return snapshot(db), score_writes(fake), log
        finally:
            fake.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "target/debug/monopole")
    options = parser.parse_args()
    if not FAKE.exists():
        print(f"build the CES stand-in first: {FAKE}", file=sys.stderr)
        return 2
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Inference)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    python, python_writes, python_log = run_side("python", options.binary, base)
    rust, rust_writes, rust_log = run_side("rust", options.binary, base)
    server.shutdown()
    problems = []
    for key in python:
        if key == "run_id":
            continue
        if python[key] != rust[key]:
            if isinstance(python[key], Counter):
                only_python = list((python[key] - rust[key]).elements())[:2]
                only_rust = list((rust[key] - python[key]).elements())[:2]
                detail = f"python only {only_python} rust only {only_rust}"
            else:
                found = [json.dumps(side[key])[:1500] for side in (python, rust)]
                detail = f"python {found[0]}\n    rust {found[1]}"
            problems.append(f"{key}: {detail}")
    if python_writes != rust_writes:
        problems.append(
            f"Score writes: python only {list((python_writes - rust_writes).elements())[:2]} "
            f"rust only {list((rust_writes - python_writes).elements())[:2]}"
        )
    print(
        ("DIFF" if problems else "same") + f": python {python['status']}, rust {rust['status']}, "
        f"{sum(python_writes.values())} Score writes, "
        f"{sum(python['judge_calls'].values())} judge calls"
    )
    for problem in problems:
        print("  " + problem)
    if problems or os.environ.get("SHADOW_VERBOSE"):
        print("python log:", python_log[-3000:])
        print("rust log:", rust_log[-3000:])
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
