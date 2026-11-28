"""Write crates/eval/tests/fixtures/review-golden.json: one session's fixed-panel review
(`judges/runner.judge_session` over `SlidingReviewer` and `execute_panel`) as the Python code
runs it against a scripted fake model client, for scenarios covering success, correction
retries, abstention, degraded and not-evaluable panels, provider, context, and output-limit
failures, plan skips, record-callback failures, cancellation, plan mismatch, and resumption from
stored call records. For each scenario it saves every answer the fake gave, keyed by a digest of
the exact request, and what the review produced: Scores (or the execution error), call records,
and activity events. The Rust port replays the answers; a request Python never made fails it.
Sessions come from scripts/golden_scorers.py's generator. Every value is synthetic. Temporary: it
goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_review.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import threading
from pathlib import Path

from weave_agent_signals.catalogs import build_rubric_catalog
from weave_agent_signals.ces_sessions import session_tree
from weave_agent_signals.judges.inference import (
    InferenceCancelled,
    InferenceContextExceeded,
    InferenceOutputExceeded,
    InferenceResponseDiagnostic,
    JudgeResponse,
)
from weave_agent_signals.judges.plan import build_canonical_judging_plan
from weave_agent_signals.judges.records import JudgeCallRecord
from weave_agent_signals.judges.rubrics import SESSION_RUBRICS
from weave_agent_signals.judges.runner import JudgeExecutionError, judge_session
from weave_agent_signals.run_config import JudgingContextPolicy, PositionedJudge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "review-golden.json"
TIME = "<time>"


def generator():
    spec = importlib.util.spec_from_file_location(
        "golden_scorers", ROOT / "scripts" / "golden_scorers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_key(model, messages, temperature, max_tokens, schema, reasoning) -> str:
    return hashlib.sha256(
        canonical(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "schema_name": schema.name,
                "schema": schema.schema,
                "reasoning": reasoning,
            }
        ).encode()
    ).hexdigest()


JUDGES = {
    # id: (family, max_input_tokens, token_counter, window_budget_tokens)
    "wandb:model-a": ("family-a", 1_000_000, "o200k_base", 600),
    "codex:gpt-5-codex": ("openai", 60_000, "utf8_bytes_div_3", 2_500),
    "claude:claude-x": ("anthropic", 200_000, "o200k_harmony", None),
    "wandb:tiny": ("family-t", 6_000, "o200k_base", None),
}


def judge(model_id: str, position: int) -> PositionedJudge:
    family, limit, counter, budget = JUDGES[model_id]
    return PositionedJudge(
        id=model_id,
        label=f"Judge {model_id.split(':')[1]}",
        provider=model_id.split(":")[0],
        provider_model=model_id.split(":")[1],
        family=family,
        supported_roles=("judge",),
        max_input_tokens=limit,
        token_counter=counter,
        question_budget_tokens=100,
        window_budget_tokens=budget,
        whole_budget_tokens=None,
        merge_budget_tokens=150,
        position=position,
    )


def response(model, *, count=1, diagnostics=None, usage=None):
    return {
        "content": "{}",
        "model": f"resolved/{model}",
        "usage": usage if usage is not None else {"prompt_tokens": 120, "completion_tokens": 30},
        "output_mode": "json_schema",
        "schema_name": None,
        "schema_fallback_reason": None,
        "transport_request_count": count,
        "raw_output_digest": hashlib.sha256(model.encode()).hexdigest(),
        "response_diagnostics": diagnostics or [],
    }


def allowed(messages, name):
    match = re.search(rf"^{name}: (\[.*\])$", messages[1]["content"], re.M)
    return json.loads(match.group(1)) if match else []


def valid(model, phase, messages, *, abstain=False, score=0.75):
    if phase == "chunk_digest":
        payload = {"text": f"The agent worked on {len(messages[1]['content'])} characters."}
    elif phase == "window_findings":
        labels = allowed(messages, "ALLOWED_FINDING_EVIDENCE_IDS")
        payload = {
            "findings": [
                {
                    "finding_id": "a",
                    "polarity": "negative",
                    "observation": "Skipped the check.",
                    "evidence_ids": labels[:2],
                    "quote": None,
                },
                {
                    "finding_id": "b",
                    "polarity": "positive",
                    "observation": f"Verified by {model}.",
                    "evidence_ids": labels[:1],
                    "quote": None,
                },
            ]
        }
    else:
        ids = allowed(messages, "ALLOWED_FINDING_IDS")
        if abstain or not ids:
            payload = {
                "status": "insufficient_evidence",
                "score": None,
                "rationale": "Nothing to go on.",
                "finding_ids": [],
                "feedback": None,
            }
        else:
            payload = {
                "status": "scored",
                "score": score,
                "rationale": f" Reviewed\n by {model} ",
                "finding_ids": ids[:2],
                "feedback": {
                    "success": "Ran the tests.",
                    "problem": None if score == 1 else "Skipped  a check.",
                    "desired_behavior": "Rerun the\nsuite.",
                },
            }
    return {"ok": payload, "response": response(model)}


def behavior(name):
    """The fake's answer for one request: (model, phase, rubric, attempt, messages) -> spec."""

    def answer(model, phase, rubric, attempt, messages):
        spec = valid(model, phase, messages)
        if name == "happy" and model == "model-a" and phase == "window_findings":
            spec["transport_event"] = True
        if name == "retry":
            if phase == "chunk_digest" and attempt == 1:
                spec["ok"] = {**spec["ok"], "chunk_id": "other"}
            if phase == "window_findings" and attempt == 1:
                spec["ok"] = {"findings": "none"}
            if phase == "merged_verdict" and attempt < 3:
                spec["ok"] = {**spec["ok"], "score": "0.5"}
        if name == "exhausted" and phase == "merged_verdict":
            spec["ok"] = {**spec["ok"], "finding_ids": ["nope"]}
        if name == "panel":
            if model == "claude-x" and phase == "merged_verdict":
                spec = valid(model, phase, messages, abstain=True)
            if rubric == "judge.session_outcome" and phase == "merged_verdict":
                spec = valid(model, phase, messages, abstain=True)
            if model == "gpt-5-codex" and phase == "merged_verdict" and spec["ok"]["score"]:
                spec = valid(model, phase, messages, score=1)
        if name == "provider" and phase == "merged_verdict":
            spec = {
                "error": {
                    "kind": "status",
                    "count": 3,
                    "code": "insufficient_quota",
                    "message": "Provider credits or quota are exhausted.",
                    "response": None,
                }
            }
        if name == "runtime" and phase == "window_findings":
            spec = {
                "error": {
                    "kind": "runtime",
                    "count": 2,
                    "code": None,
                    "message": None,
                    "response": response(model, count=2),
                }
            }
        if name == "context" and phase == "window_findings":
            spec = {"error": {"kind": "context", "count": 1, "code": None, "message": None}}
        if name == "output" and phase == "chunk_digest":
            diagnostic = {
                "finish_reason": "length",
                "usage": {"completion_tokens": 900},
                "completion_details": {"reasoning_tokens": 850},
                "content_characters": 0,
            }
            spec = {
                "error": {
                    "kind": "output",
                    "response": response(model, count=2, diagnostics=[diagnostic]),
                }
            }
        return spec

    return answer


class FakeError(Exception):
    pass


class HTTPStatusError(Exception):
    pass


def realize_response(found):
    return JudgeResponse(
        content=found["content"],
        model=found["model"],
        usage=found["usage"],
        output_mode=found["output_mode"],
        schema_name=found["schema_name"],
        schema_fallback_reason=found["schema_fallback_reason"],
        transport_request_count=found["transport_request_count"],
        raw_output_digest=found["raw_output_digest"],
        response_diagnostics=tuple(
            InferenceResponseDiagnostic(**item) for item in found["response_diagnostics"]
        ),
    )


class FakeClient:
    def __init__(self, answer, answers, lock):
        self.backend = "fake"
        self._answer = answer
        self._answers = answers
        self._lock = lock
        self._activity = threading.local()
        self.aborted = False

    def set_activity(self, callback):
        self._activity.callback = callback

    def abort(self):
        self.aborted = True

    def chat_json(self, *, model, messages, temperature, max_tokens, response_schema, reasoning):
        if self.aborted:
            raise InferenceCancelled("cancelled")
        key = request_key(model, messages, temperature, max_tokens, response_schema, reasoning)
        system = messages[0]["content"]
        rubric = next(
            (rid for rid, r in SESSION_RUBRICS.items() if r.system_prompt in system), None
        )
        correction = re.match(r"Correction attempt (\d+)", messages[-1]["content"])
        attempt = int(correction.group(1)) if correction else 1
        spec = self._answer(model, response_schema.name, rubric, attempt, messages)
        with self._lock:
            if self._answers.setdefault(key, spec) != spec:
                raise AssertionError("one request got two answers")
        if spec.get("transport_event"):
            self._activity.callback(
                {
                    "phase": "transport_retry",
                    "message": "fake retry",
                    "model": model,
                    "request_attempt": 2,
                }
            )
        if "ok" in spec:
            return dict(spec["ok"]), realize_response(spec["response"])
        error = spec["error"]
        kind = error["kind"]
        if kind == "output":
            raise InferenceOutputExceeded(realize_response(error["response"]))
        if kind == "context":
            found = InferenceContextExceeded()
        elif kind == "status":
            found = HTTPStatusError("HTTP 402")
        else:
            found = RuntimeError("judge exited 1")
        found._transport_request_count = error["count"]
        if error.get("code") is not None:
            found._provider_error_code = error["code"]
        if error.get("message") is not None:
            found._provider_error_message = error["message"]
        if error.get("response") is not None:
            found._inference_response = realize_response(error["response"])
        raise found


def score_dump(score):
    metadata = dict(score.metadata)
    metadata["scored_at"] = TIME
    return {
        "scorer": score.scorer,
        "value": score.value,
        "tags": score.tags,
        "granularity": score.granularity,
        "reason": score.reason,
        "metadata": metadata,
        "confidence": score.confidence,
        "version": score.version,
    }


def race_free(result, rubric_count):
    """With two rubrics, which one digests the windows first and which reuses the digests is a
    thread race, in Python and Rust alike: drop what it decides (digest steps' `reused`, and each
    attempt's usage and fresh request count, which exclude reused steps)."""

    if rubric_count < 2:
        return result

    def attempts(found):
        for attempt in found:
            attempt.pop("usage")
            attempt.pop("transport_request_count")
            for step in attempt["steps"]:
                if step["phase"] == "digest":
                    step.pop("reused")

    body = result.get("execution", result)
    for score in body.get("scores", []):
        attempts(score["metadata"]["attempts"])
    for failure in body.get("failures", []):
        attempts(failure[3])
    for rubric in body.get("not_evaluable", []):
        attempts(rubric[1])
    return result


def record_dump(record: JudgeCallRecord):
    dumped = record.model_dump(mode="json")
    dumped["created_at"] = TIME
    return dumped


SCENARIOS = [
    # name, session index, judges, rubrics, behavior, options
    ("happy", 0, ["wandb:model-a", "codex:gpt-5-codex"], 2, "happy", {}),
    ("happy_second_session", 1, ["wandb:model-a", "codex:gpt-5-codex"], 2, "happy", {}),
    ("resume", 0, ["wandb:model-a", "codex:gpt-5-codex"], 2, "happy", {"preload": "happy"}),
    ("retry", 0, ["wandb:model-a"], 1, "retry", {}),
    ("exhausted", 1, ["codex:gpt-5-codex"], 1, "exhausted", {}),
    ("resume_failed", 1, ["codex:gpt-5-codex"], 1, "happy", {"preload": "exhausted"}),
    ("panel", 0, ["wandb:model-a", "codex:gpt-5-codex", "claude:claude-x"], 2, "panel", {}),
    ("provider", 0, ["wandb:model-a"], 1, "provider", {}),
    ("runtime", 1, ["codex:gpt-5-codex"], 1, "runtime", {}),
    ("context", 0, ["codex:gpt-5-codex"], 2, "context", {}),
    ("output", 0, ["wandb:model-a"], 1, "output", {}),
    ("plan_skip", 0, ["wandb:tiny", "wandb:model-a"], 1, "happy", {}),
    ("recorder", 0, ["wandb:model-a"], 1, "happy", {"recorder_fails": "merge"}),
    ("cancelled", 0, ["wandb:model-a"], 1, "happy", {"cancelled": True}),
    ("policy_mismatch", 0, ["wandb:model-a"], 1, "happy", {"policy": {"max_chunks": 2}}),
]


def text() -> str:
    scorers = generator()
    rng = random.Random(20261202)
    catalog = build_rubric_catalog()
    all_rubrics = [catalog.rubric("judge.verification"), catalog.rubric("judge.session_outcome")]
    sessions = []
    while len(sessions) < 2:
        sc = scorers.scenario(rng, len(sessions) + 10)
        session, _ = session_tree(sc["trajectory_id"], sc["cases"], sc["children"])
        if len(session.turns) >= 3:
            sessions.append((sc, session))
    policy = JudgingContextPolicy()
    out = {"sessions": [[sc["trajectory_id"], sc["cases"], sc["children"]] for sc, _ in sessions]}
    out["scenarios"] = []
    stored: dict[str, dict[str, JudgeCallRecord]] = {}
    for name, index, judge_ids, rubric_count, behaving, options in SCENARIOS:
        session = sessions[index][1]
        judges = [judge(model_id, n) for n, model_id in enumerate(judge_ids, start=1)]
        rubrics = all_rubrics[:rubric_count]
        plan = build_canonical_judging_plan(
            [s for _, s in sessions],
            cohort_id="cohort-review",
            rubrics=rubrics,
            judge_models=judges,
            context_policy=policy,
        )
        answers: dict[str, dict] = {}
        lock = threading.Lock()
        answer = behavior(behaving)
        clients = {j.id: FakeClient(answer, answers, lock) for j in judges}
        calls = dict(stored.get(options.get("preload"), {}))
        preloaded = sorted((record_dump(r) for r in calls.values()), key=canonical)
        records = []
        events = []

        def record_call(call: JudgeCallRecord, calls=calls, records=records, options=options):
            if options.get("recorder_fails") == call.phase:
                raise FakeError("store unavailable")
            with lock:
                records.append(call)
                existing = calls.setdefault(call.request_id, call)
            if existing != call:
                raise ValueError(f"judge call conflict: {call.request_id}")

        def activity(event, events=events):
            with lock:
                events.append(event)

        run_policy = JudgingContextPolicy(**options.get("policy", {}))
        try:
            scores = judge_session(
                session,
                clients,
                rubrics=rubrics,
                judges=judges,
                judging_plan=plan,
                context_policy=run_policy,
                call_loader=calls.get,
                call_recorder=record_call,
                cancel_requested=lambda options=options: bool(options.get("cancelled")),
                activity=activity,
            )
            result = {"scores": [score_dump(s) for s in scores]}
        except JudgeExecutionError as error:
            result = {
                "execution": {
                    "message": str(error),
                    "scores": [score_dump(s) for s in error.scores],
                    "failures": [
                        [f.rubric, f.message, f.error_type, list(f.attempts)]
                        for f in error.failures
                    ],
                    "not_evaluable": [[n.rubric, list(n.attempts)] for n in error.not_evaluable],
                }
            }
        except InferenceCancelled:
            result = {"cancelled": True}
        except ValueError as error:
            result = {"invalid": str(error)}
        stored[name] = calls
        out["scenarios"].append(
            {
                "name": name,
                "session": index,
                "judges": [j.model_dump(mode="json") for j in judges],
                "rubrics": [r.model_dump(mode="json") for r in rubrics],
                "plan": plan.model_dump(mode="json"),
                "policy": run_policy.model_dump(mode="json"),
                "options": options,
                "preloaded": preloaded,
                "answers": dict(sorted(answers.items())),
                "result": race_free(result, rubric_count),
                "records": sorted((record_dump(r) for r in records), key=canonical),
                "events": sorted(events, key=canonical),
            }
        )
    return json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
