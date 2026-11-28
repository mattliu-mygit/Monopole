"""Write crates/eval/tests/fixtures/plan-golden.json: canonical judging plans
(`judges/plan.build_judging_plan`) and their derived totals for synthetic sessions under several
reviewer panels and context policies, the errors invalid requests get, and which tampered plans
fail authentication, as the Python code computes them; the Rust port must reproduce every plan
ID. Sessions come from scripts/golden_scorers.py's generator. Every value is synthetic.
Temporary: it goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_plan.py
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
from pathlib import Path

from pydantic import ValidationError

from weave_agent_signals.catalogs import build_rubric_catalog
from weave_agent_signals.ces_sessions import session_tree
from weave_agent_signals.judges.plan import JudgingPlan, build_judging_plan, judging_plan_totals
from weave_agent_signals.run_config import JudgingContextPolicy, PositionedJudge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "plan-golden.json"


def generator():
    spec = importlib.util.spec_from_file_location(
        "golden_scorers", ROOT / "scripts" / "golden_scorers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judge(position, limit, counter, budget, model_id=None):
    model_id = model_id or f"wandb:model-{position}"
    return PositionedJudge(
        id=model_id,
        label=f"Model {position}",
        provider=model_id.split(":")[0],
        provider_model=model_id.split(":")[1],
        family=f"family-{position}",
        supported_roles=("judge",),
        max_input_tokens=limit,
        token_counter=counter,
        question_budget_tokens=100,
        window_budget_tokens=budget,
        whole_budget_tokens=None,
        merge_budget_tokens=150,
        position=position,
    )


PANELS = [
    [(1_000_000, "o200k_base", 400)],
    [(1_000_000, "utf8_bytes_div_3", 2_000), (8_000, "o200k_base", 500)],
    [
        (300_000, "o200k_harmony", 300),
        (60_000, "utf8_bytes_div_3", 1_500),
        (1_000_000, "o200k_base", None),
    ],
]
POLICIES = [{}, {"max_chunks": 2, "digest_max_tokens": 50, "finding_max_tokens": 100}]


def outcome(build):
    try:
        plan = build()
    except (ValueError, TypeError) as error:
        return {"error": str(error)}
    return {"plan": plan.model_dump(mode="json"), "totals": judging_plan_totals(plan)}


def text() -> str:
    scorers = generator()
    rng = random.Random(20261201)
    catalog = build_rubric_catalog()
    rubrics = [catalog.rubric("judge.verification"), catalog.rubric("judge.session_outcome")]
    sessions = []
    for index in range(6):
        sc = scorers.scenario(rng, index)
        session, _ = session_tree(sc["trajectory_id"], sc["cases"], sc["children"])
        sessions.append((sc, session))
    out = {"rubrics": [r.model_dump(mode="json") for r in rubrics], "cases": []}
    for panel_index, panel in enumerate(PANELS):
        judges = [judge(n, *settings) for n, settings in enumerate(panel, start=1)]
        for policy_fields in POLICIES:
            policy = JudgingContextPolicy(**policy_fields)
            chosen = sessions[panel_index : panel_index + 3]
            found = outcome(
                lambda: build_judging_plan(
                    [s for _, s in reversed(chosen)],
                    cohort_id=f"cohort-{panel_index}",
                    rubrics=rubrics,
                    judge_models=judges,
                    context_policy=policy,
                )
            )
            out["cases"].append(
                {
                    "sessions": [
                        [sc["trajectory_id"], sc["cases"], sc["children"]]
                        for sc, _ in reversed(chosen)
                    ],
                    "cohort_id": f"cohort-{panel_index}",
                    "rubrics": [0, 1],
                    "judges": [j.model_dump(mode="json") for j in judges],
                    "policy": policy.model_dump(mode="json"),
                    **found,
                }
            )
    base = out["cases"][0]
    one = [judge(1, 1_000_000, "o200k_base", 400)]
    bad = [
        ("no cohort", dict(cohort_id="")),
        ("no judges", dict(judge_models=[])),
        (
            "four judges",
            dict(
                judge_models=[
                    judge(n, 1_000_000, "o200k_base", 400, f"wandb:m{n}") for n in range(1, 5)
                ]
            ),
        ),
        ("positions", dict(judge_models=[judge(2, 1_000_000, "o200k_base", 400)])),
        (
            "duplicate ids",
            dict(
                judge_models=[
                    judge(1, 1_000_000, "o200k_base", 400, "wandb:m"),
                    judge(2, 1_000_000, "o200k_base", 400, "wandb:m"),
                ]
            ),
        ),
        ("no rubrics", dict(rubrics=[])),
        ("duplicate rubrics", dict(rubrics=[rubrics[0], rubrics[0]])),
        ("changed rubric", dict(rubrics=[rubrics[0].model_copy(update={"pass_threshold": 0.9})])),
        ("unknown rubric", dict(rubrics=[rubrics[0].model_copy(update={"id": "judge.nope"})])),
    ]
    errors = []
    for name, change in bad:
        arguments = dict(
            cohort_id="c", rubrics=rubrics, judge_models=one, context_policy=JudgingContextPolicy()
        )
        arguments.update(change)
        found = outcome(lambda a=arguments: build_judging_plan([sessions[0][1]], **a))
        errors.append(
            {
                "name": name,
                "cohort_id": arguments["cohort_id"],
                "rubrics": [r.model_dump(mode="json") for r in arguments["rubrics"]],
                "judges": [j.model_dump(mode="json") for j in arguments["judge_models"]],
                "error": found.get("error"),
            }
        )
    out["errors"] = errors
    tampered = []
    plan = base["plan"]
    for name, change in [
        ("untouched", lambda p: None),
        ("cohort", lambda p: p.update(cohort_id="other")),
        (
            "turn digest",
            lambda p: p["sessions"][0]["turns"][0].update(raw_digest="sha256:" + "0" * 64),
        ),
        ("policy", lambda p: p["context_policy"].update(max_chunks=7)),
        ("plan id", lambda p: p.update(plan_id="sha256:" + "1" * 64)),
    ]:
        copied = copy.deepcopy(plan)
        change(copied)
        try:
            JudgingPlan.model_validate(copied)
            valid = True
        except ValidationError:
            valid = False
        tampered.append([name, copied, valid])
    out["tampered"] = tampered
    return json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
