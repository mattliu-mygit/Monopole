"""Write crates/monopole/tests/fixtures/config-golden.json: run configuration validation and
resolution (`RunConfig`, `resolve_run_config`) over valid and invalid requests, with every local
CLI installed, which the Rust port (runs/config.rs) must reproduce: the same requests accepted,
and the same effective configuration for each. Temporary: it goes with the Python package.

    .venv/bin/python scripts/golden_config.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from weave_agent_signals import catalogs
from weave_agent_signals.run_config import EvaluatedModelIdentity, RunConfig, resolve_run_config

OUT = Path(__file__).resolve().parents[1] / "crates/monopole/tests/fixtures/config-golden.json"


def main() -> None:
    models = catalogs.build_model_catalog(lambda executable: f"/bin/{executable}")
    rubrics = catalogs.build_rubric_catalog()
    ids = [m.id for m in models.available_models]
    judges = [m.id for m in models.available_models if "judge" in m.supported_roles]
    base = {
        "model_catalog_version": models.catalog_version,
        "rubric_catalog_version": rubrics.catalog_version,
        "judge_models": list(models.recommended_judges),
        "challenge_judge_models": list(models.recommended_challenge_judges),
        "proposal_model": models.recommended_proposal_model,
        "proposal_evaluator_model": models.proposal_evaluator_preferences[0],
        "rubrics": [],
        "candidate_budget": 3,
        "force": False,
    }

    def variant(**changes):
        found = copy.deepcopy(base)
        for key, value in changes.items():
            if value is KeyError:
                found.pop(key)
            else:
                found[key] = value
        return found

    requests = [
        base,
        variant(extra=1),
        variant(force=KeyError),
        variant(judge_models=[]),
        variant(judge_models=judges[:4]),
        variant(judge_models=[judges[0], judges[0]]),
        variant(judge_models=[" "]),
        variant(judge_models=judges[:1]),
        variant(judge_models=list(reversed(judges[:3]))),
        variant(challenge_judge_models=[]),
        variant(challenge_judge_models=judges[1:3]),
        variant(model_catalog_version="stale"),
        variant(rubric_catalog_version="stale"),
        variant(judge_models=["no-such-model"]),
        variant(proposal_model="no-such-model"),
        variant(proposal_evaluator_model="no-such-model"),
        variant(rubrics=["no-such-rubric"]),
        variant(rubrics=[r.id for r in rubrics.rubrics][:1]),
        variant(rubrics=[r.id for r in rubrics.rubrics][::-1]),
        variant(candidate_budget=0),
        variant(candidate_budget=11),
        variant(candidate_budget=10),
        variant(candidate_budget="3"),
        variant(candidate_budget=True),
        variant(candidate_budget=3.0),
        variant(force="yes"),
        variant(force=True),
        variant(judge_models="a"),
        variant(proposal_model=""),
        [],
    ]
    for model in ids:
        requests.append(variant(proposal_model=model))
        requests.append(variant(proposal_evaluator_model=model))
        requests.append(variant(judge_models=[model]))
        requests.append(variant(challenge_judge_models=[model]))
    families = sorted({m.family for m in models.available_models}) + ["unknown"]
    cohorts = [[], [{"id": None, "family": "unknown"}]] + [
        [{"id": m.id, "family": m.family}] for m in models.available_models
    ] + [[{"id": "outside-model", "family": f}] for f in families]

    cases = []
    for request in requests:
        for evaluated in cohorts if request is base else cohorts[:2]:
            try:
                config = RunConfig.model_validate(request)
            except ValueError:
                cases.append({"request": request, "evaluated": evaluated, "valid": False})
                continue
            try:
                effective = resolve_run_config(
                    config,
                    model_catalog=models,
                    rubric_catalog=rubrics,
                    evaluated_models=[EvaluatedModelIdentity(**e) for e in evaluated],
                ).model_dump(mode="json")
            except ValueError:
                effective = None
            cases.append(
                {"request": request, "evaluated": evaluated, "valid": True, "effective": effective}
            )
    OUT.write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
