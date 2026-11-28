"""Write crates/monopole/tests/fixtures/reflection-golden.json: reflection (`runs/reflection.
run_reflection` over the real `gepa` 0.1.1 loop) against scripted fake writer and evaluator
clients, for scenarios covering improvement, ties, regressions and the patience stop, rejected
and duplicate proposals with their corrections, fenced proposals, creates, terminal writer and
evaluator failures, cancellation, unadmitted locators, and budgets 1 and 10. For each scenario it
saves every model call (role, model, messages, temperature, max tokens, schema), every progress
event, and the persisted record (`ReflectionResultRecord.from_result`) or the error. The Rust
port replays the same answers and must match exactly. Also saves Python's `json.loads` outcome
for a corpus of writer outputs. Every value is synthetic. Temporary: it goes with the Python
package at the cutover.

    .venv/bin/python scripts/golden_reflection.py
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from weave_agent_signals.judges.inference import (
    InferenceCancelled,
    InferenceContextExceeded,
    JudgeResponse,
)
from weave_agent_signals.run_config import ModelDescriptor
from weave_agent_signals.runs.bundles import BundleSnapshot, ScopeDescriptor, TargetSnapshot
from weave_agent_signals.runs.reflection import run_reflection
from weave_agent_signals.runs.reflection_records import ReflectionResultRecord

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "monopole" / "tests" / "fixtures" / "reflection-golden.json"


def descriptor(model_id: str, provider: str, roles: list[str]) -> dict:
    return {
        "id": model_id,
        "label": model_id,
        "provider": provider,
        "provider_model": f"{model_id}-provider",
        "family": "fake",
        "supported_roles": roles,
        "max_input_tokens": 128000,
        "token_counter": "utf8_bytes_div_3",
        "question_budget_tokens": 1000,
        "window_budget_tokens": None,
        "whole_budget_tokens": None,
        "merge_budget_tokens": 2000,
    }


WRITER = descriptor("writer-model", "wandb", ["proposal_writer"])
EVALUATOR = descriptor("evaluator-model", "claude", ["proposal_evaluator", "judge"])
FEEDBACK = [
    {
        "id": "fb-1",
        "target_id": "turn-1",
        "feedback_type": "weave_agent_signals.efficiency",
        "payload": {"rating": 0.4},
    }
]
SCOPE = {"schema_version": "1", "targets": [{"id": "project-agents"}], "digest": "sha256:x"}
ADMITTED = {"file:project-agents", "file:extra", "skills:core/review/SKILL.md"}


def baseline(contents: dict) -> dict:
    targets = [
        TargetSnapshot(kind="file", locator=locator, exists=content is not None, content=content)
        for locator, content in contents.items()
    ]
    return BundleSnapshot(
        tuple(targets), ScopeDescriptor(kind="registry", target_id="sha256:x")
    ).to_dict()


def resolve(locator: str, *, require_absent_for_create: bool = False):
    if locator.startswith("skills:") and not locator.endswith("/SKILL.md"):
        raise ValueError("skill locators must be <skill>/SKILL.md")
    if locator not in ADMITTED:
        raise KeyError(locator)
    return Path("/unused")


def proposal(*changes) -> str:
    return json.dumps(
        {
            "schema_version": 3,
            "changes": [
                {"action": action, "locator": locator, "content": content}
                for action, locator, content in changes
            ],
        }
    )


def write(content: str, model: str = "writer-resolved", usage: dict | None = None) -> dict:
    return {"content": content, "model": model, "usage": usage or {"prompt_tokens": 10}}


def score(value, rationale: str = "fine", model: str = "evaluator-resolved", **extra) -> dict:
    return {"parsed": {"score": value, "rationale": rationale}, "model": model, **extra}


class HTTPStatusError(Exception):
    def __init__(self, status: int, provider_message: str | None) -> None:
        super().__init__(f"HTTP {status}")
        self.response = type("Response", (), {"status_code": status})()
        self._provider_error_message = provider_message


class Fake:
    def __init__(self, role, answers, calls, cancel, backend=None):
        self.role = role
        self.answers = list(answers)
        self.calls = calls
        self.cancel = cancel
        if backend is not None:
            self.backend = backend

    def chat_json(
        self,
        *,
        model,
        messages,
        temperature=0.0,
        max_tokens=1024,
        response_schema=None,
        reasoning="default",
    ):
        self.calls.append(
            {
                "role": self.role,
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "schema": response_schema.name if response_schema else None,
                "reasoning": reasoning,
            }
        )
        answer = self.answers.pop(0)
        if answer.get("then_cancel"):
            self.cancel["set"] = True
        kind = answer.get("raise")
        if kind == "status":
            raise HTTPStatusError(answer["status"], answer.get("provider_message"))
        if kind == "cancelled":
            raise InferenceCancelled("cancelled")
        if kind == "runtime":
            raise RuntimeError(answer["message"])
        if kind == "context":
            raise InferenceContextExceeded()
        if "content" in answer:
            content = answer["content"]
            try:
                parsed = json.loads(content)
            except ValueError:
                parsed = {}
        else:
            parsed = answer["parsed"]
            content = json.dumps(parsed)
        return parsed, JudgeResponse(
            content=content, model=answer["model"], usage=answer.get("usage", {})
        )


AGENTS = "# Project\n\nRun the tests."
BASE = {"file:project-agents": AGENTS}
U1 = proposal(("update", "file:project-agents", AGENTS + "\nVerify every change."))
U2 = proposal(("update", "file:project-agents", AGENTS + "\nRead errors fully."))
U3 = proposal(("update", "file:project-agents", AGENTS + "\nPrefer small diffs."))
U4 = proposal(("update", "file:project-agents", AGENTS + "\nAsk before deleting."))
FENCED = proposal(("update", "file:project-agents", AGENTS + "\n```sh\npytest -q\n```"))
CREATE = proposal(
    ("create", "file:extra", "Extra rules"),
    ("update", "file:project-agents", AGENTS + "\nSee extra."),
)


def scenario(
    name,
    writer,
    evaluator,
    *,
    budget=3,
    base=None,
    feedback=None,
    coaching=None,
    cancel_at=None,
    writer_backend=None,
):
    return {
        "name": name,
        "budget": budget,
        "baseline": baseline(base or BASE),
        "feedback": FEEDBACK if feedback is None else feedback,
        "coaching_text": coaching or "# Coaching Digest\n\n- **efficiency**: mean=0.40",
        "writer_answers": writer,
        "evaluator_answers": evaluator,
        "cancel_at": cancel_at,
        "writer_backend": writer_backend,
    }


SCENARIOS = [
    scenario(
        "improves",
        [write(U1), write(U2), write(U3)],
        [score(0.5), score(0.7), score(0.8), score(0.75)],
    ),
    scenario("tie_keeps_baseline", [write(U1), write(U2)], [score(0.5), score(0.5), score(0.4)]),
    scenario(
        "patience_stop",
        [write(U1), write(U2), write(U3)],
        [score(0.6), score(0.3), score(0.2)],
        budget=5,
    ),
    scenario(
        "rejections_and_corrections",
        [
            write("not json"),
            write("```json\n" + U1 + "\n```"),
            write(json.dumps({"schema_version": 2, "changes": []})),
            write(U1),
        ],
        [score(0.5), score(0.9)],
        budget=4,
    ),
    scenario(
        "rejection_kinds",
        [
            write(proposal(("update", "file:project-agents", AGENTS))),
            write(proposal(("create", "file:project-agents", "x"))),
            write(proposal(("update", "file:missing", "x"))),
            write(proposal(("update", "skills:core/bad", "x"))),
            write(
                json.dumps(
                    {
                        "schema_version": 3,
                        "changes": [
                            {"action": "update", "locator": "file:project-agents", "content": "a"},
                            {"action": "update", "locator": "file:project-agents", "content": "b"},
                        ],
                    }
                )
            ),
            write(
                json.dumps(
                    {
                        "schema_version": 3,
                        "changes": [
                            {
                                "action": "delete",
                                "locator": "file:project-agents",
                                "content": "a",
                                "api_key": "sk-secret",
                            }
                        ],
                    }
                )
            ),
            write('{"schema_version": 3, "changes": [{"action": "update",}]}'),
            write(json.dumps({"schema_version": 3, "changes": []})),
        ],
        [score(0.5)],
        budget=8,
    ),
    scenario("duplicate", [write(U1), write(U1), write(U2)], [score(0.5), score(0.6), score(0.7)]),
    scenario(
        "fenced_parent", [write(FENCED), write(U2)], [score(0.5), score(0.6), score(0.65)], budget=2
    ),
    scenario(
        "creates",
        [write(CREATE)],
        [score(0.5), score(0.55)],
        budget=1,
        base={"file:project-agents": AGENTS, "file:extra": None},
    ),
    scenario(
        "writer_http_failure",
        [write(U1), {"raise": "status", "status": 500}],
        [score(0.5), score(0.6)],
    ),
    scenario(
        "writer_quota",
        [
            {
                "raise": "status",
                "status": 429,
                "provider_message": "Provider credits or quota are exhausted; "
                "add credits or raise the limit, then run again.",
            }
        ],
        [score(0.5)],
    ),
    scenario(
        "writer_process_failure",
        [{"raise": "runtime", "message": "claude judge exited 1: error_category=auth"}],
        [score(0.5)],
    ),
    scenario("writer_context", [{"raise": "context"}], [score(0.5)]),
    scenario(
        "evaluator_process_failure",
        [write(U1)],
        [score(0.5), {"raise": "runtime", "message": "codex judge exited 2: boom"}],
    ),
    scenario("evaluator_bad_score", [write(U1)], [score(0.5), score(1.5)]),
    scenario("evaluator_bad_rationale", [write(U1)], [score(0.5), score(0.6, rationale=3)]),
    scenario("evaluator_baseline_failure", [], [{"raise": "status", "status": 503}]),
    scenario("writer_cancelled", [write(U1), {"raise": "cancelled"}], [score(0.5), score(0.6)]),
    scenario(
        "cancel_flag",
        [
            write(
                U1,
            ),
            write(U2),
        ],
        [score(0.5), {**score(0.6), "then_cancel": True}],
    ),
    scenario(
        "unadmitted_locator", [write(proposal(("create", "file:nowhere", "x")))], [score(0.5)]
    ),
    scenario("blank_writer_model", [write(U1, model=" ")], [score(0.5)]),
    scenario(
        "usage_filtering",
        [
            write(
                U1,
                usage={"prompt_tokens": 3, "completion_tokens": 4, "cost": 0.1, "total_tokens": 7},
            )
        ],
        [{**score(0.5), "usage": {"input_tokens": 9, "other": "x"}}, score(0.6)],
        budget=1,
        writer_backend="wandb",
    ),
    scenario("bad_usage", [write(U1, usage={"prompt_tokens": True})], [score(0.5)]),
    scenario("all_rejected", [write("nope"), write("[]")], [score(0.5)], budget=2),
    scenario(
        "budget_ten",
        [
            write(proposal(("update", "file:project-agents", AGENTS + f"\nRule {i}.")))
            for i in range(10)
        ],
        [score(0.1)]
        + [score(value) for value in (0.2, 0.3, 0.25, 0.4, 0.5, 0.45, 0.6, 0.7, 0.65, 0.8)],
        budget=10,
    ),
    scenario(
        "no_signal",
        [],
        [],
        feedback=[{"id": "x", "target_id": "t", "feedback_type": "other", "payload": {}}],
    ),
    scenario(
        "braces_and_placeholders",
        [write(U1)],
        [score(0.5), score(0.4)],
        budget=1,
        coaching="Coaching {coaching_text} <curr_param> and <side_info> {x}",
    ),
    scenario(
        "unicode",
        [write(proposal(("update", "file:project-agents", "# Projekt — größe ✓ \U0001f680")))],
        [score(0.25), score(1)],
        budget=1,
        base={"file:project-agents": "# Projekt — größe"},
    ),
]

JSON_CORPUS = [
    "",
    " ",
    "x",
    "```json\n{}\n```",
    "{",
    '{"a"',
    '{"a":',
    '{"a":1',
    '{"a":1,',
    '{"a":1,}',
    "[1,]",
    "[1 2]",
    '{"a" 1}',
    "{a:1}",
    '"abc',
    '"a\\x"',
    '"a\\u12"',
    '"a\\u12G4"',
    '"a\nb"',
    "{} x",
    "[",
    "[1",
    "-",
    "-x",
    "1.",
    "1e",
    "01",
    "\ufefffoo",
    "nul",
    "tru",
    '{"a":1 "b":2}',
    "[1,,2]",
    '{"a":[}',
    '\n\n {"a":\n x}',
    '"\\',
    "[-]",
    '{"a":1}}',
    '  {"a": [1, 2.5, -3e2, true, false, null, "\\u00e9\\ud83d\\ude80"]}  ',
    '"\\/\\b\\f\\n"',
    '{"a":1,"a":2}',
    "[1, 2, ]",
    "{\n}",
    "\t[]\r\n",
]


def json_outcome(text: str) -> dict:
    try:
        return {"ok": json.loads(text)}
    except json.JSONDecodeError as error:
        return {"error": str(error)}


def run(spec: dict) -> dict:
    calls: list = []
    events: list = []
    cancel = {"set": False}
    writer = Fake("writer", spec["writer_answers"], calls, cancel, spec["writer_backend"])
    evaluator = Fake("evaluator", spec["evaluator_answers"], calls, cancel)
    outcome: dict
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_reflection(
                baseline=BundleSnapshot.from_dict(spec["baseline"]),
                feedback=spec["feedback"],
                coaching_text=spec["coaching_text"],
                scope_policy=SCOPE,
                requested_writer=ModelDescriptor.model_validate(WRITER),
                requested_evaluator=ModelDescriptor.model_validate(EVALUATOR),
                writer_client=writer,
                evaluator_client=evaluator,
                resolve_locator=resolve,
                candidate_budget=spec["budget"],
                progress_callback=lambda event: events.append(json.loads(json.dumps(event))),
                cancel_requested=lambda: cancel["set"],
            )
        outcome = {"record": ReflectionResultRecord.from_result(result).model_dump(mode="json")}
    except Exception as error:  # noqa: BLE001 - the golden records any outcome
        outcome = {"error": {"type": type(error).__name__, "message": str(error)}}
    return {**spec, "calls": calls, "events": events, **outcome}


def text() -> str:
    golden = {
        "writer": WRITER,
        "evaluator": EVALUATOR,
        "scope": SCOPE,
        "admitted": sorted(ADMITTED),
        "scenarios": [run(spec) for spec in SCENARIOS],
        "json_corpus": [{"text": item, **json_outcome(item)} for item in JSON_CORPUS],
    }
    return json.dumps(golden, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUT.write_text(text(), encoding="utf-8")
    print(OUT)
