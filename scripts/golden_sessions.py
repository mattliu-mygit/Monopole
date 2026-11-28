"""Write crates/eval/tests/fixtures/sessions-golden.json: sessions and turns rebuilt from
synthetic CES Cases and turn rows (`ces_sessions`), each turn as the judge renders it
(`render_raw_turn`), and its token count under every counter (`count_tokens`), as the Python code
computes them, which the Rust port must reproduce exactly. Every value is synthetic. Temporary: it
goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_sessions.py
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import get_args

from weave_agent_signals.ces_sessions import session_view, turns_from_rows
from weave_agent_signals.judges.tokens import TokenCounterName, count_tokens
from weave_agent_signals.judges.windowing import compact_tool_text, render_raw_turn
from weave_agent_signals.models import SubagentSpan

OUT = (
    Path(__file__).resolve().parents[1]
    / "crates"
    / "eval"
    / "tests"
    / "fixtures"
    / "sessions-golden.json"
)
S = "01a2-session"
LONG = (
    "start ünïcode 日本語\n"
    + "ok line\n" * 900
    + "  Traceback (most recent call last): 😀\n"
    + "x" * 700
    + " ERROR deep in a long line "
    + "y" * 700
    + "\nexit code 3\nWarning: ſomething\nexited status 1\n"
    + "ok line\n" * 900
    + "end"
)
TEXTS = [
    "",
    "hello",
    "<|start|>assistant<|channel|>final<|message|>hi<|end|> <|endoftext|>",
    "😀 日本語 ünïcode \u200b\t\r\n  spaces   ",
    "def f(x):\n    return x ** 2  # comment\n" * 20,
    LONG,
    "a" * 5000,
    "1234567890 " * 300,
]


def case(case_id, kind, turn_id, turn_index, step_index, *, output=None, children=(), **fields):
    return {
        "case_id": case_id,
        "input": {
            "kind": kind,
            "turn_id": turn_id,
            "turn_index": turn_index,
            "step_index": step_index,
            **fields,
        },
        "output": output,
        "child_trajectory_ids": list(children),
    }


def scenarios() -> list[dict]:
    session_case = {"case_id": "c-session", "input": {"kind": "session", "turn_id": "t0"}}
    turn1 = [
        case(
            "c1-1",
            "assistant_message",
            "t1",
            1,
            1,
            output={
                "text": "First answer",
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_tokens": True,
                "cache_write_tokens": 7,
                "finish_reason": "stop",
            },
            started_at="2026-07-15T12:00:01.5Z",
            ended_at="2026-07-15T12:00:02+00:00",
        ),
        case(
            "c1-0",
            "user_message",
            "t1",
            1,
            0,
            output={
                "turn_input_tokens": 100,
                "turn_output_tokens": 20,
                "turn_cache_read_tokens": 3,
                "turn_status": "completed",
                "turn_steering_count": 1,
                "turn_denial_count": False,
                "turn_tool_error_count": 2,
                "turn_duration_ms": 1500.25,
            },
            text="Fix the flaky test — please 😀",
            model="claude-x",
            config_version="cfg-1",
            git_branch="main",
            effort="high",
            session_id="sess-1",
            started_at="2026-07-15T12:00:00",
            ended_at="2026-07-15T13:00:00.123456+01:00",
        ),
        case(
            "c1-2",
            "tool_call",
            "t1",
            1,
            2,
            output={
                "output": LONG,
                "status": "completed",
                "exit_code": 0,
                "permission_decision": "approved",
            },
            children=("sub-a",),
            tool_name="Bash",
            arguments={"command": "pytest -q", "z": [1, 2.5, None, True], "ü": "日本"},
            started_at="2026-07-15T12:00:03Z",
            ended_at="not a time",
        ),
        case(
            "c1-3",
            "tool_call",
            "t1",
            1,
            3,
            output={"error": "boom", "exit_code": True},
            tool_name="Read",
            arguments=None,
            started_at="2026-07-15 12:00:04.1234567+05:30",
        ),
        case("c1-4", "compaction", "t1", 1, 4, started_at="2026-07-15T12:00:05Z"),
        case(
            "c1-5",
            "assistant_message",
            "t1",
            1,
            5,
            output={"text": "", "finish_reason": None},
            started_at="2026-07-15T12:00:06Z",
        ),
    ]
    # A turn with no user prompt: its first step is a reply whose span ID gets a suffix.
    turn2 = [
        case(
            "c2-0",
            "assistant_message",
            "t2",
            2,
            0,
            output={"text": "Unprompted", "turn_status": "aborted"},
            model=None,
            started_at="2026-07-16T00:00:00-07:00",
            trace_role="nonsense",
        ),
        case(
            "c2-1",
            "tool_call",
            "t2",
            2,
            1,
            output={"status": "failed"},
            children=("sub-b", "sub-c"),
            tool_name="Task",
            arguments={"prompt": "x"},
            started_at="2026-07-16T07:00:01Z",
        ),
    ]
    turn3 = [
        case(
            "c3-0",
            "user_message",
            "t3",
            3,
            0,
            output={"turn_status": "weird"},
            text="## Scoring criteria\nrate this",
            started_at="20260717T010203Z",
        )
    ]
    ignored = {"case_id": "c-noturn", "input": {"kind": "tool_call"}, "output": None}
    children = {
        "sub-a": [
            case(
                "a-0",
                "user_message",
                "sa1",
                0,
                0,
                agent_id="explorer",
                output={"turn_input_tokens": 4, "turn_output_tokens": 6},
                started_at="2026-07-15T12:00:03Z",
                children=("sub-a-1",),
            ),
            case(
                "a-1",
                "tool_call",
                "sa1",
                0,
                1,
                agent_id="explorer",
                tool_name="Grep",
                arguments={"q": "x"},
                output={"output": "found"},
                started_at="2026-07-15T12:00:03Z",
            ),
        ],
        "sub-a-1": [
            case(
                "a1-0",
                "tool_call",
                "sa2",
                0,
                0,
                agent_id="nested",
                tool_name="Glob",
                arguments={},
                output=None,
                started_at="2026-07-15T12:00:03Z",
            ),
        ],
        "sub-b": [],
        "sub-c": [
            case(
                "b-0",
                "assistant_message",
                "sc1",
                0,
                0,
                agent_id=None,
                output={"turn_input_tokens": "7"},
                started_at="2026-07-16T07:00:02Z",
            ),
        ],
    }
    spans = {
        "sub-c": SubagentSpan(
            span_id="sub-c",
            agent_type="counted",
            tool_calls=None,
            tokens=None,
            counted_tool_calls=4,
        )
    }
    cases = [session_case, *turn2, ignored, *turn1, *turn3]
    rows = [
        turn1[1],
        {**turn2[0]},
        turn3[0],
        case("r-sub", "user_message", "tx", 0, 0, agent_id="explorer"),
        {
            **case(
                "r4", "user_message", "t4", 4, 0, started_at="2026-07-18T00:00:00Z", text="row text"
            ),
            "output": {"turn_duration_ms": True},
        },
        {
            **case(
                "r5",
                "tool_call",
                "t5",
                0,
                0,
                started_at="2026-07-18T00:00:00+02:00",
                text="not a prompt",
            ),
            "output": {"turn_duration_ms": 2},
        },
    ]
    return [
        {"name": "full", "trajectory_id": S, "cases": cases, "children": children, "spans": None},
        {
            "name": "counted",
            "trajectory_id": S,
            "cases": cases,
            "children": children,
            "spans": spans,
        },
        {"name": "rows", "trajectory_id": S, "rows": rows},
    ]


def _plain(value):
    if dataclasses.is_dataclass(value):
        return {
            field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)
        }
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


def _turns(turns) -> list[dict]:
    out = []
    for position, turn in enumerate(turns, start=1):
        rendered = render_raw_turn(turn, position)
        out.append(
            {
                "turn": _plain(turn),
                "rendered": rendered,
                "tokens": {c: count_tokens(rendered, c) for c in get_args(TokenCounterName)},
            }
        )
    return out


def golden() -> dict:
    sessions = []
    for scenario in scenarios():
        if "rows" in scenario:
            turns = turns_from_rows(scenario["trajectory_id"], scenario["rows"])
            sessions.append({**scenario, "turns": _turns(turns)})
            continue
        spans = scenario["spans"]
        view = session_view(
            scenario["trajectory_id"], scenario["cases"], scenario["children"], spans
        )
        sessions.append(
            {
                **scenario,
                "spans": {k: _plain(v) for k, v in spans.items()} if spans else None,
                "config_version": view.config_version,
                "git_branch": view.git_branch,
                "turns": _turns(view.turns),
            }
        )
    return {
        "sessions": sessions,
        "texts": [
            {
                "text": text,
                "compact": compact_tool_text(text),
                "tokens": {c: count_tokens(text, c) for c in get_args(TokenCounterName)},
            }
            for text in TEXTS
        ],
    }


def text() -> str:
    return json.dumps(golden(), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text(), encoding="utf-8")
    print(OUT.relative_to(Path(__file__).resolve().parents[1]))
