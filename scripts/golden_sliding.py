"""Write crates/eval/tests/fixtures/sliding-golden.json: sliding judging's prompts and response
schemas (`judges/sliding.py`, `judges/sliding_contracts.py`) as the Python code builds them for
synthetic sessions: every digest, window, and merge message, each bound schema, each request ID
(`judges/records.judge_request_id`), the input-token estimate or capacity refusal, and what the
response parsers make of a corpus of model answers (the normalized result, or the bounded error
text a correction prompt would carry). The Rust port must reproduce every byte. Sessions come
from scripts/golden_scorers.py's generator. Every value is synthetic. Temporary: it goes with the
Python package at the cutover.

    .venv/bin/python scripts/golden_sliding.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from pathlib import Path

from weave_agent_signals.catalogs import build_rubric_catalog
from weave_agent_signals.ces_sessions import session_tree
from weave_agent_signals.judges import sliding
from weave_agent_signals.judges.inference import InferenceContextExceeded
from weave_agent_signals.judges.records import judge_request_id
from weave_agent_signals.judges.rubrics import SESSION_RUBRICS
from weave_agent_signals.judges.sliding_contracts import (
    CHUNK_DIGEST_SCHEMA,
    ChunkDigest,
    bind_merged_verdict_schema,
    bind_window_findings_schema,
    parse_chunk_digest,
    parse_merged_verdict,
    parse_window_findings,
)
from weave_agent_signals.judges.windowing import WindowPlanInapplicable, build_window_plan
from weave_agent_signals.run_config import JudgingContextPolicy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "sliding-golden.json"
RUBRICS = ["judge.verification", "judge.session_outcome"]
JUDGES = [
    # provider, max_input_tokens, token_counter, window_budget_tokens
    ("wandb", 1_000_000, "o200k_base", 600),
    ("codex", 60_000, "utf8_bytes_div_3", 2_500),
    ("claude", 20_000, "o200k_harmony", None),
    ("devin", 7_000, "utf8_bytes_div_3", None),
]


def generator():
    spec = importlib.util.spec_from_file_location(
        "golden_scorers", ROOT / "scripts" / "golden_scorers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Judge:
    """The PositionedJudge fields the reviewer reads."""

    def __init__(self, provider, limit, counter, budget):
        self.provider = provider
        self.id = f"{provider}:model-x"
        self.provider_model = "model-x"
        self.label = "Model X"
        self.max_input_tokens = limit
        self.token_counter = counter
        self.window_budget_tokens = budget
        self.position = 1


def reviewer(session, judge, plan, plan_id, policy):
    found = object.__new__(sliding.SlidingReviewer)
    found.session = session
    found.judge = judge
    found.plan_id = plan_id
    found.window_plan = plan
    found.context_policy = policy
    found._positions = {turn.trace_id: n for n, turn in enumerate(session.turns, start=1)}
    found._turns = {turn.trace_id: turn for turn in session.turns}
    found._all_evidence_ids = tuple(
        evidence_id for turn in session.turns for evidence_id in sliding._turn_evidence_ids(turn)
    )
    return found


def request(found, judge, phase, messages, schema, policy, validation_attempt=1):
    max_tokens = policy.generation_budget(judge.max_input_tokens)
    try:
        tokens = found._messages_fit(messages, max_tokens, schema)
    except InferenceContextExceeded:
        tokens = None
    if validation_attempt > 1 and judge.provider == "wandb":
        reasoning = "disabled"
    else:
        reasoning = (
            "disabled" if phase in {"digest", "merge"} and judge.provider == "wandb" else "default"
        )
    return {
        "max_tokens": max_tokens,
        "input_tokens": tokens,
        "reasoning": reasoning,
        "request_id": judge_request_id(
            requested_model_id=judge.id,
            provider_model=judge.provider_model,
            messages=messages,
            response_schema=schema,
            temperature=0.2,
            max_tokens=max_tokens,
            reasoning=reasoning,
            protocol_version=sliding.SLIDING_PROTOCOL_VERSION,
        ),
    }


def messages_out(messages, full: bool):
    if full:
        return messages
    return [[m["role"], sha(m["content"])] for m in messages]


def outcome(parse):
    try:
        value = parse()
    except Exception as error:  # noqa: BLE001 - the golden records every parser error
        return {"error": [type(error).__name__, sliding._bounded_error(error)]}
    return {"ok": value.model_dump(mode="json")}


def parser_cases(aliases, raw_text):
    labels = list(aliases)
    first = labels[0]
    digests = [
        {"text": "  The agent  edited\nthe file. "},
        {"text": "   "},
        {"text": 3},
        {},
        {"text": "x", "extra": 1},
        {"text": "x", "chunk_id": "other"},
        [],
    ]
    finding = {
        "finding_id": "a",
        "polarity": "positive",
        "observation": " Verified\n the change ",
        "evidence_ids": [first],
        "quote": None,
    }
    windows = [
        {"findings": []},
        {"findings": [finding]},
        {"findings": [finding, {**finding, "finding_id": "b"}]},
        {"findings": [{**finding, "evidence_ids": [first, first]}, {**finding, "finding_id": "c"}]},
        {"findings": [{**finding, "polarity": "neutral"}]},
        {"findings": [{**finding, "evidence_ids": []}]},
        {"findings": [{**finding, "evidence_ids": ["zz", "t999", "y" * 80, "q", "r"]}]},
        {"findings": [{**finding, "observation": "  "}]},
        {"findings": [{**finding, "quote": raw_text[:40]}]},
        {"findings": [{**finding, "quote": "not in the window at all"}]},
        {"findings": [{**finding, "quote": "  "}]},
        {"findings": [{k: v for k, v in finding.items() if k != "quote"}]},
        {"findings": [{**finding, "surprise": True}]},
        {"findings": [{**finding, "finding_id": 7}]},
        {"findings": "none"},
        {},
        {"findings": [], "window_id": "w"},
        {"findings": [{**finding, "evidence_ids": labels[:3]}]},
    ]
    findings = {"w:finding-1": ["e1", "e2"], "w:finding-2": ["e3"]}
    feedback = {"success": " ok ", "problem": None, "desired_behavior": "Rerun\nthe check."}
    merges = [
        {
            "status": "insufficient_evidence",
            "score": None,
            "rationale": " none ",
            "finding_ids": [],
            "feedback": None,
        },
        {
            "status": "insufficient_evidence",
            "score": 0.5,
            "rationale": "x",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 0.75,
            "rationale": " Good\n work ",
            "finding_ids": ["w:finding-2", "w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 1,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 0.6,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": None,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": True,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": [],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": ["nope"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": None,
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": {"success": None, "problem": None, "desired_behavior": None},
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": {"success": " ", "problem": None, "desired_behavior": None},
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "  ",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {"status": "done", "score": 0.5, "rationale": "r", "finding_ids": [], "feedback": None},
        {
            "status": "scored",
            "score": "0.5",
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
        },
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": "w:finding-1",
            "feedback": {"success": "s"},
        },
        {"rationale": 1},
        {
            "status": "scored",
            "score": 0.5,
            "rationale": "r",
            "finding_ids": ["w:finding-1"],
            "feedback": feedback,
            "evidence_ids": [],
        },
    ]
    return {
        "digest": [
            [p, outcome(lambda p=p: parse_chunk_digest(p, expected_chunk_id="c1"))] for p in digests
        ],
        "window": [
            [
                p,
                outcome(
                    lambda p=p: parse_window_findings(
                        p,
                        evidence_aliases=aliases,
                        raw_text=raw_text,
                        max_tokens=10_000,
                        expected_window_id="w1",
                    )
                ),
            ]
            for p in windows
        ],
        "window_small": outcome(
            lambda: parse_window_findings(
                {"findings": [finding]},
                evidence_aliases=aliases,
                raw_text=raw_text,
                max_tokens=20,
                expected_window_id="w1",
            )
        ),
        "merge": [
            [p, outcome(lambda p=p: parse_merged_verdict(p, finding_evidence=findings))]
            for p in merges
        ],
    }


def text() -> str:
    scorers = generator()
    rng = random.Random(20261130)
    catalog = build_rubric_catalog()
    out = {
        "protocol_digest": sliding.sliding_protocol_contract_digest(),
        "digest_schema": {
            "name": CHUNK_DIGEST_SCHEMA.name,
            "schema": CHUNK_DIGEST_SCHEMA.schema,
            "examples": list(CHUNK_DIGEST_SCHEMA.examples),
        },
        "bound_merge_empty": vars(bind_merged_verdict_schema(())),
        "sessions": [],
    }
    policy = JudgingContextPolicy()
    parsers_done = False
    for index in range(8):
        sc = scorers.scenario(rng, index)
        session, _ = session_tree(sc["trajectory_id"], sc["cases"], sc["children"])
        if not session.turns:
            continue
        entry = {
            "trajectory_id": sc["trajectory_id"],
            "cases_in": sc["cases"],
            "children": sc["children"],
            "judges": [],
        }
        for provider, limit, counter, budget in JUDGES:
            judge = Judge(provider, limit, counter, budget)
            try:
                plan = build_window_plan(session, policy, limit, counter, budget)
            except (WindowPlanInapplicable, ValueError):
                continue
            plan_id = sliding._sha256({"session": sc["trajectory_id"], "provider": provider})
            found = reviewer(session, judge, plan, plan_id, policy)
            full = index == 0
            windows = plan["windows"]
            case = {
                "provider": provider,
                "limit": limit,
                "counter": counter,
                "budget": budget,
                "plan_id": plan_id,
                "digests": [],
                "rubrics": [],
            }
            digests = []
            for window in windows:
                chunk_id = found._chunk_id(window)
                messages = found._digest_messages(raw_text=found._core_text(window))
                tight = Judge(provider, 4_000, counter, budget)
                try:
                    tight_tokens = reviewer(session, tight, plan, plan_id, policy)._messages_fit(
                        messages, 1_000, CHUNK_DIGEST_SCHEMA
                    )
                except InferenceContextExceeded:
                    tight_tokens = None
                case["digests"].append(
                    {
                        "chunk_id": chunk_id,
                        "tight_input_tokens": tight_tokens,
                        "messages": messages_out(messages, full),
                        **request(found, judge, "digest", messages, CHUNK_DIGEST_SCHEMA, policy),
                    }
                )
                cited = list(found._all_evidence_ids[window["index"] % 3 :: 3][:4])
                digests.append(
                    ChunkDigest(
                        schema_version=1,
                        chunk_id=chunk_id,
                        text=f"Digest {window['index']} of the work cites " + " and ".join(cited),
                    )
                )
            case["digest_texts"] = [digest.text for digest in digests]
            for rubric_id in RUBRICS:
                rubric = SESSION_RUBRICS[rubric_id]
                descriptor = catalog.rubric(rubric_id)
                per_rubric = {"rubric": rubric_id, "label": descriptor.label, "windows": []}
                window_findings = []
                for window_index, window in enumerate(windows):
                    messages, aliases, raw_text = found._window_messages(
                        rubric=rubric, window_index=window_index, window=window, digests=digests
                    )
                    schema = bind_window_findings_schema(tuple(aliases))
                    per_rubric["windows"].append(
                        {
                            "messages": messages_out(messages, full),
                            "aliases": aliases,
                            "raw_text_sha256": sha(raw_text),
                            "schema_sha256": sha(sliding._canonical_json(schema.schema)),
                            "examples": list(schema.examples),
                            **request(found, judge, "window", messages, schema, policy),
                        }
                    )
                    labels = list(aliases)
                    payload = {
                        "findings": [
                            {
                                "finding_id": "x",
                                "polarity": "negative",
                                "observation": f"Window {window_index} skipped a check.",
                                "evidence_ids": labels[:2],
                                "quote": None,
                            },
                            {
                                "finding_id": "y",
                                "polarity": "positive",
                                "observation": "Verified the shared change.",
                                "evidence_ids": [labels[0]],
                                "quote": raw_text[5:30],
                            },
                        ]
                    }
                    window_findings.append(
                        parse_window_findings(
                            payload,
                            evidence_aliases=aliases,
                            raw_text=raw_text,
                            max_tokens=10_000,
                            expected_window_id=str(window["window_id"]),
                        )
                    )
                    if not parsers_done:
                        out["parsers"] = parser_cases(aliases, raw_text)
                        out["parser_aliases"] = list(aliases.items())
                        out["parser_raw_text"] = raw_text
                        parsers_done = True
                    # A correction prompt after a failed answer.
                    if window_index == 0 and rubric_id == RUBRICS[0]:
                        corrected = [
                            *messages,
                            {"role": "assistant", "content": sliding._canonical_json(payload)},
                            {"role": "user", "content": "Correction attempt 2 of 3. x"},
                        ]
                        per_rubric["correction"] = request(
                            found, judge, "window", corrected, schema, policy, 2
                        )
                findings = found._deduplicated_findings(window_findings)
                merge = found._merge_messages(rubric=rubric, digests=digests, findings=findings)
                merge_schema = bind_merged_verdict_schema(tuple(f.finding_id for f in findings))
                per_rubric["window_findings"] = [w.model_dump(mode="json") for w in window_findings]
                per_rubric["merge"] = {
                    "messages": messages_out(merge, full),
                    "schema": vars(merge_schema) if full else None,
                    "schema_sha256": sha(sliding._canonical_json(merge_schema.schema)),
                    **request(found, judge, "merge", merge, merge_schema, policy),
                }
                case["rubrics"].append(per_rubric)
            entry["judges"].append(case)
        out["sessions"].append(entry)
    return (
        json.dumps(
            out,
            ensure_ascii=False,
            indent=None,
            separators=(",", ":"),
            default=lambda v: list(v) if isinstance(v, tuple) else str(v),
        )
        + "\n"
    )


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
