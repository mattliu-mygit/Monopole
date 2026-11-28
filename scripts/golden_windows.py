"""Write crates/eval/tests/fixtures/windows-golden.json: sliding judging's raw-window plans
(`judges/windowing.build_window_plan`) for synthetic sessions under several capacities, token
counters, and window budgets, each planned window's rendering (`render_raw_window`, as a digest
of its text, and its evidence IDs), and the errors tampered windows get, as the Python code
computes them, which the Rust port must reproduce exactly. Sessions come from
scripts/golden_scorers.py's generator. Every value is synthetic. Temporary: it goes with the
Python package at the cutover.

    .venv/bin/python scripts/golden_windows.py
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import random
from pathlib import Path

from weave_agent_signals.ces_sessions import session_tree
from weave_agent_signals.judges.windowing import (
    WindowPlanInapplicable,
    build_window_plan,
    render_raw_window,
)
from weave_agent_signals.run_config import JudgingContextPolicy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "windows-golden.json"
SETTINGS = [
    (1_000_000, "o200k_base", 300),
    (1_000_000, "utf8_bytes_div_3", 1_500),
    (1_000_000, "o200k_harmony", 50_000),
    (300_000, "o200k_base", 120),
    (60_000, "utf8_bytes_div_3", 2_000),
    (1_000_000, "o200k_base", None),
    (20_000, "o200k_base", 500),
]
POLICIES = [{}, {"max_chunks": 3, "digest_max_tokens": 50, "finding_max_tokens": 100}]


def generator():
    spec = importlib.util.spec_from_file_location(
        "golden_scorers", ROOT / "scripts" / "golden_scorers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tampered(window: dict) -> list[tuple[str, dict]]:
    found = []
    for name, change in [
        ("extra field", lambda w: w.update(extra=1)),
        ("bad id", lambda w: w.update(window_id="sha256:xyz")),
        ("index zero", lambda w: w.update(index=0)),
        ("index bool", lambda w: w.update(index=True)),
        ("empty core", lambda w: w.update(core_trace_ids=[])),
        ("missing raw", lambda w: w.update(raw_trace_ids=["nope"] + w["raw_trace_ids"][1:])),
        ("digest changed", lambda w: w.update(raw_turn_digests=["sha256:" + "0" * 64])),
        ("tokens changed", lambda w: w.update(raw_tokens=w["raw_tokens"] + 1)),
        ("negative tokens", lambda w: w.update(raw_tokens=-1)),
        ("reordered raw", lambda w: w.update(raw_trace_ids=w["raw_trace_ids"][::-1])),
        ("id changed", lambda w: w.update(window_id="sha256:" + "a" * 64)),
    ]:
        copied = copy.deepcopy(window)
        change(copied)
        found.append((name, copied))
    return found


def text() -> str:
    scorers = generator()
    rng = random.Random(20261129)
    sessions = []
    for index in range(14):
        sc = scorers.scenario(rng, index)
        session, _ = session_tree(sc["trajectory_id"], sc["cases"], sc["children"])
        cases = []
        for limit, counter, budget in SETTINGS:
            for policy_fields in POLICIES:
                policy = JudgingContextPolicy(**policy_fields)
                case = {
                    "model_limit": limit,
                    "counter": counter,
                    "budget": budget,
                    "policy": policy_fields,
                }
                try:
                    plan = build_window_plan(session, policy, limit, counter, budget)
                except WindowPlanInapplicable as error:
                    case["inapplicable"] = str(error)
                    cases.append(case)
                    continue
                except ValueError as error:
                    case["error"] = str(error)
                    cases.append(case)
                    continue
                case["plan"] = plan
                renders = []
                for window in plan["windows"]:
                    digest = render_raw_window(session, window, counter)
                    renders.append(
                        {
                            "text_sha256": hashlib.sha256(digest.text.encode()).hexdigest(),
                            "evidence_ids": list(digest.evidence_ids),
                        }
                    )
                case["renders"] = renders
                if plan["windows"] and not policy_fields:
                    errors = []
                    for name, window in tampered(plan["windows"][0]):
                        try:
                            render_raw_window(session, window, counter)
                            errors.append([name, window, None])
                        except ValueError as error:
                            errors.append([name, window, str(error)])
                    case["tampered"] = errors
                cases.append(case)
        sessions.append(
            {
                "trajectory_id": sc["trajectory_id"],
                "cases_in": sc["cases"],
                "children": sc["children"],
                "plans": cases,
            }
        )
    return json.dumps({"sessions": sessions}, ensure_ascii=False, separators=(",", ":")) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
