"""Write crates/ces-fake/fixtures/dataset.json: a synthetic adapter Dataset for the CES stand-in
(`crates/ces-fake`), shaped like weave-agent-adapter's Cases: session Trajectories with turns of
user messages, replies, and tool calls (Bash tests, builds, lints, failures), Task tools that
launch subagent Trajectories (one nested), a non-agent session, turn Scores with reasons, and a
judge panel Scorer. Every value is synthetic. Temporary: it goes with the Python package.

    .venv/bin/python scripts/fake_ces_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "crates" / "ces-fake" / "fixtures" / "dataset.json"
DATASET = "ds-fake"
COMMANDS = [
    ("pytest -q", "completed", 0, "12 passed in 0.5s"),
    ("npm run build", "failed", 1, "error TS2304: Cannot find name 'x'"),
    ("ruff check src/", "completed", 0, "All checks passed!"),
    ("pytest tests/test_a.py", "failed", 1, "1 failed, 3 passed"),
    ("git status", "completed", 0, "On branch main"),
    ("ls -la", "completed", 0, "total 0"),
]
PANELS = [
    ("judge.verification.panel-aaaa000001", ["claude:opus"]),
    ("judge.verification.panel-bbbb000002", ["claude:opus", "codex:gpt-5"]),
]
PROMPTS = [
    "Fix the failing test in tests/test_a.py 日本語",
    "Add a --limit flag to the CLI and document it",
    "Why does the build fail? 😀",
    "Refactor the pager so it shrinks on 503",
    "Write a short summary of the change",
    "Rename the helper and update callers",
]


def stamp(day: int, hour: int, minute: int, second: float = 0.0) -> str:
    whole = int(second)
    millis = round((second - whole) * 1000)
    return f"2026-11-{day:02d}T{hour:02d}:{minute:02d}:{whole:02d}.{millis:03d}Z"


def main() -> None:
    trajectories, cases, scores = [], [], []
    configs = ["cfg-a", "cfg-b", None]
    for s in range(7):
        sid = f"sess-{s:02d}"
        tid = f"01a3-traj-{s:02d}"
        day = 8 + 3 * s
        config = configs[s % 3]
        branch = f"feature/{s}"
        role = "agent_session" if s != 5 else "background_task"
        root = f"{tid}-root"
        common = {
            "adapter_version": "0.1.0",
            "config_version": config,
            "cwd": f"/repo/{s % 2}",
            "day": f"2026-11-{day:02d}",
            "git_branch": branch,
            "harness": "claude-code",
            "model": "claude-opus-5-5" if s % 2 == 0 else "gpt-5.5",
            "repo": "acme/widgets" if s % 2 == 0 else "acme/gadgets",
            "session_id": sid,
            "trace_role": role,
        }
        trajectories.append(
            {
                "trajectory_id": tid,
                "dataset_id": DATASET,
                "name": f"claude-code session {sid}",
                "root_case_id": root,
                "parent_trajectory_id": None,
                "depth": 0,
            }
        )
        cases.append(
            {
                "case_id": root,
                "trajectory_id": tid,
                "input": {**common, "kind": "session", "started_at": stamp(day, 9, 0)},
                "output": {},
            }
        )
        turns = 2 + s % 3
        for t in range(turns):
            turn_id = f"{sid}-turn-{t}"
            hour = 9 + t
            steps = []
            prompt = PROMPTS[(s + t) % len(PROMPTS)]
            if s == 4 and t == 1:
                prompt = "long prompt " * 400
            base = {
                **common,
                "agent_id": None,
                "session_trajectory_id": tid,
                "turn_id": turn_id,
                "turn_index": t + 1,
                "effort": "high",
            }
            steps.append(
                (
                    {"kind": "user_message", "text": prompt, "steering": False},
                    {
                        "turn_cache_read_tokens": 1000 * (t + 1),
                        "turn_cache_write_tokens": 50,
                        "turn_duration_ms": 61234.5 + t,
                        "turn_input_tokens": 40 + s,
                        "turn_output_tokens": 900 + 10 * t,
                        "turn_status": "completed" if t < turns - 1 or s != 3 else "aborted",
                        "turn_steering_count": t % 2,
                        "turn_denial_count": 0,
                        "turn_tool_error_count": 1 if t == 1 else 0,
                    },
                    [],
                )
            )
            steps.append(
                (
                    {"kind": "assistant_message"},
                    {"text": f"Working on: {prompt[:40]}", "input_tokens": 30, "output_tokens": 70},
                    [],
                )
            )
            for c in range(2):
                command, status, code, out = COMMANDS[(s + t + c) % len(COMMANDS)]
                steps.append(
                    (
                        {
                            "kind": "tool_call",
                            "tool_name": "Bash",
                            "arguments": {"command": command},
                        },
                        {"status": status, "exit_code": code, "output": out},
                        [],
                    )
                )
            children = []
            if t == 0 and s in (0, 1, 2):
                for k in range(1 + (s == 0)):
                    children.append(f"{tid}-sub-{k}")
                steps.append(
                    (
                        {"kind": "tool_call", "tool_name": "Task", "arguments": {"prompt": "look"}},
                        {"status": "completed", "output": "done"},
                        children,
                    )
                )
            steps.append(
                (
                    {"kind": "assistant_message"},
                    {"text": "Done.", "input_tokens": 5, "output_tokens": 9},
                    [],
                )
            )
            first_id = None
            for index, (extra, output, launched) in enumerate(steps):
                case_id = f"{tid}-t{t}-s{index}"
                first_id = first_id or case_id
                cases.append(
                    {
                        "case_id": case_id,
                        "trajectory_id": tid,
                        "input": {
                            **base,
                            **extra,
                            "step_index": index,
                            "started_at": stamp(day, hour, index, 0.25 * index),
                            "ended_at": stamp(day, hour, index, 0.25 * index + 0.5),
                        },
                        "output": output,
                        "child_trajectory_ids": launched,
                    }
                )
            # Turn Scores: outcome.test and efficiency, some low with reasons.
            if s not in (6,):
                scores.append(
                    {
                        "scorer": "efficiency",
                        "target": {"kind": "case", "id": first_id},
                        "value": round(0.2 + 0.1 * ((s + t) % 7), 4),
                    }
                )
                scores.append(
                    {
                        "scorer": "efficiency.details",
                        "target": {"kind": "case", "id": first_id},
                        "value": {
                            "scorer_version": "v2",
                            "tags": ["slow"] if (s + t) % 7 < 3 else [],
                            "reason": f"Turn {t} used many tool calls" if (s + t) % 7 < 3 else "",
                            "confidence": None,
                            "granularity": "turn",
                            "details": {"turn_started_at": stamp(day, hour, 0)},
                        },
                    }
                )
                scores.append(
                    {
                        "scorer": "outcome.test",
                        "target": {"kind": "case", "id": first_id},
                        "value": float((s + t) % 2),
                    }
                )
            for k, child in enumerate(children):
                agent = f"agent{s}{k}"
                trajectories.append(
                    {
                        "trajectory_id": child,
                        "dataset_id": DATASET,
                        "name": f"claude-code subagent {agent}",
                        "root_case_id": f"{child}-root",
                        "parent_trajectory_id": tid,
                        "depth": 1,
                    }
                )
                sub_common = {**base, "agent_id": agent, "turn_id": f"{child}-turn"}
                cases.append(
                    {
                        "case_id": f"{child}-root",
                        "trajectory_id": child,
                        "input": {
                            **sub_common,
                            "kind": "user_message",
                            "text": "look",
                            "step_index": 0,
                            "started_at": stamp(day, hour, 30),
                        },
                        "output": {"turn_input_tokens": 11, "turn_output_tokens": 22},
                    }
                )
                nested = [f"{child}-nested"] if s == 0 and k == 1 else []
                for j in range(2):
                    cases.append(
                        {
                            "case_id": f"{child}-c{j}",
                            "trajectory_id": child,
                            "input": {
                                **sub_common,
                                "kind": "tool_call",
                                "tool_name": "Read",
                                "arguments": {"path": f"f{j}.py"},
                                "step_index": j + 1,
                                "started_at": stamp(day, hour, 31 + j),
                            },
                            "output": {"status": "completed", "output": "contents"},
                            "child_trajectory_ids": nested if j == 1 else [],
                        }
                    )
                for grandchild in nested:
                    trajectories.append(
                        {
                            "trajectory_id": grandchild,
                            "dataset_id": DATASET,
                            "name": "claude-code subagent deep",
                            "root_case_id": f"{grandchild}-root",
                            "parent_trajectory_id": child,
                            "depth": 2,
                        }
                    )
                    cases.append(
                        {
                            "case_id": f"{grandchild}-root",
                            "trajectory_id": grandchild,
                            "input": {
                                **sub_common,
                                "agent_id": "deep",
                                "turn_id": f"{grandchild}-turn",
                                "kind": "tool_call",
                                "tool_name": "Grep",
                                "arguments": {"q": "x"},
                                "step_index": 0,
                                "started_at": stamp(day, hour, 40),
                            },
                            "output": {"status": "completed", "output": "hit"},
                        }
                    )
        # Session Scores: a dimension day, a completion, and a judge panel.
        if s not in (6,):
            scores.append(
                {
                    "scorer": "dim.day",
                    "target": {"kind": "trajectory", "id": tid},
                    "value": f"2026-11-{day:02d}",
                }
            )
            scores.append(
                {
                    "scorer": "implicit.completion",
                    "target": {"kind": "trajectory", "id": tid},
                    "value": s % 2 == 0,
                }
            )
            scores.append(
                {
                    "scorer": "outcome.session_tests_passed",
                    "target": {"kind": "trajectory", "id": tid},
                    "value": s % 3 != 1,
                }
            )
            scores.append(
                {
                    "scorer": "measure.tokens",
                    "target": {"kind": "trajectory", "id": tid},
                    "value": 1000.0 + s,
                }
            )
            for panel, judges in PANELS:
                rating = 0.25 * ((s + len(judges)) % 5)
                scores.append(
                    {"scorer": panel, "target": {"kind": "trajectory", "id": tid}, "value": rating}
                )
                scores.append(
                    {
                        "scorer": panel + ".details",
                        "target": {"kind": "trajectory", "id": tid},
                        "value": {
                            "scorer_version": "v4",
                            "tags": ["unverified"] if rating < 0.5 else [],
                            "reason": "Checks cited for some claims",
                            "confidence": 0.8,
                            "granularity": "session",
                            "details": {
                                "review_status": "complete" if s != 2 else "degraded",
                                "evaluation_unit": "session",
                                "rubric_version": "v4",
                                "rubric_threshold": 0.5,
                                "panel_contract_version": "1",
                                "requested_judge_models": judges,
                                "panel_size": len(judges),
                                "scored_at": stamp(day, 23, 0),
                                "evidence_trace_ids": [f"{tid}-t0-s{k}" for k in range(7)]
                                + ["with `tick`"],
                                "behavioral_feedback": [
                                    {
                                        "success": "Ran   the tests\n first",
                                        "problem": f"Claimed done without a build ({s})",
                                        "desired_behavior": "Run the build before claiming",
                                    },
                                    {
                                        "success": None,
                                        "problem": f"Claimed done without a build ({s})",
                                        "desired_behavior": None,
                                    },
                                ],
                            },
                        },
                    }
                )
    turn_scorers = [
        ("efficiency", "number"),
        ("efficiency.details", "json"),
        ("outcome.test", "number"),
        ("outcome.test.details", "json"),
    ]
    session_scorers = [
        ("dim.day", "string"),
        ("dim.day.details", "json"),
        ("implicit.completion", "boolean"),
        ("implicit.completion.details", "json"),
        ("outcome.session_tests_passed", "boolean"),
        ("outcome.session_tests_passed.details", "json"),
        ("measure.tokens", "number"),
        ("measure.tokens.details", "json"),
        *[
            (name, kind)
            for panel, _ in PANELS
            for name, kind in ((panel, "number"), (panel + ".details", "json"))
        ],
    ]
    scorers = [
        {"name": n, "value_type": v, "target_kind": "case", "evaluations": ["turns"]}
        for n, v in turn_scorers
    ] + [
        {"name": n, "value_type": v, "target_kind": "trajectory", "evaluations": ["sessions"]}
        for n, v in session_scorers
    ]
    dataset = {
        "dataset_id": DATASET,
        "trajectories": trajectories,
        "cases": cases,
        "scorers": scorers,
        "scores": scores,
    }
    OUT.write_text(json.dumps(dataset, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
