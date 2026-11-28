"""Write crates/monopole/tests/fixtures/cohort-golden.json: pinned turn cohort validation
(`runs/cohort.py` `_validated_cohort`, which hydration runs before any CES read) over a valid
cohort and tampered copies of it, with the cohort ID left stale or recomputed so the deeper
checks run too. The Rust port must accept and refuse the same cohorts with the same messages.
Temporary: it goes with the Python package.

    .venv/bin/python scripts/golden_cohort.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.runs.test_cohort import STARTED, _turn  # noqa: E402
from weave_agent_signals.runs.cohort import _build_cohort, _validated_cohort  # noqa: E402

OUT = ROOT / "crates/monopole/tests/fixtures/cohort-golden.json"


def rehash(cohort: dict) -> dict:
    identity = {k: cohort[k] for k in ("schema_version", "turn_count", "session_count", "turns", "sessions")}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    cohort["cohort_id"] = f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"
    return cohort


def main() -> None:
    turns = [
        _turn("t1", "s1", STARTED),
        _turn("t2", "s1", STARTED + timedelta(minutes=5), model="claude-opus-4-5"),
        _turn("t3", "s2", STARTED + timedelta(minutes=2), model=None),
        _turn("t4", "s3", STARTED + timedelta(minutes=9)),
    ]
    valid = _build_cohort(turns)
    edits = {
        "valid": lambda c: None,
        "extra key": lambda c: c.update(extra=1),
        "missing pinned_at": lambda c: c.pop("pinned_at"),
        "naive pinned_at": lambda c: c.update(pinned_at="2026-07-14T00:00:00"),
        "schema version": lambda c: c.update(schema_version=c["schema_version"] + 1),
        "schema version as text": lambda c: c.update(schema_version=str(c["schema_version"])),
        "no turns": lambda c: c.update(turns=[]),
        "turns not a list": lambda c: c.update(turns={}),
        "no sessions": lambda c: c.update(sessions=[]),
        "turn count": lambda c: c.update(turn_count=c["turn_count"] + 1),
        "turn count as float": lambda c: c.update(turn_count=float(c["turn_count"])),
        "session count": lambda c: c.update(session_count=0),
        "turn extra key": lambda c: c["turns"][0].update(extra=1),
        "turn missing model": lambda c: c["turns"][0].pop("model"),
        "turn empty trace": lambda c: c["turns"][0].update(trace_id=""),
        "turn trace not text": lambda c: c["turns"][0].update(trace_id=7),
        "case IDs empty": lambda c: c["turns"][0].update(case_ids=[]),
        "case IDs first differs": lambda c: c["turns"][0].update(case_ids=["other"]),
        "case ID not text": lambda c: c["turns"][0]["case_ids"].append(3),
        "case ID blank": lambda c: c["turns"][0]["case_ids"].append(""),
        "duplicate case ID": lambda c: c["turns"][0]["case_ids"].append(c["turns"][0]["trace_id"]),
        "case shared across turns": lambda c: c["turns"][1]["case_ids"].append(c["turns"][0]["trace_id"]),
        "model blank": lambda c: c["turns"][0].update(model=""),
        "model not text": lambda c: c["turns"][0].update(model=5),
        "effort blank": lambda c: c["turns"][0].update(effort_level=""),
        "family mismatch": lambda c: c["turns"][0].update(model_family="other"),
        "duplicate trace": lambda c: c["turns"][1].update(trace_id=c["turns"][0]["trace_id"], case_ids=[c["turns"][0]["trace_id"]]),
        "naive started_at": lambda c: c["turns"][0].update(started_at="2026-07-14T00:00:00"),
        "bad started_at": lambda c: c["turns"][0].update(started_at="soon"),
        "turn order": lambda c: c["turns"].reverse(),
        "session extra key": lambda c: c["sessions"][0].update(extra=1),
        "session count wrong": lambda c: c["sessions"][0].update(turn_count=9),
        "session count bool": lambda c: c["sessions"][0].update(turn_count=True),
        "session count float": lambda c: c["sessions"][0].update(turn_count=2.0),
        "session duplicate": lambda c: c["sessions"].append(copy.deepcopy(c["sessions"][0])),
        "session missing": lambda c: c["sessions"].pop(),
        "session order": lambda c: c["sessions"].reverse(),
        "cohort ID": lambda c: c.update(cohort_id="sha256:00"),
    }
    cases = []
    for name, edit in edits.items():
        for recompute in (False, True):
            cohort = copy.deepcopy(valid)
            edit(cohort)
            if recompute:
                try:
                    rehash(cohort)
                except (KeyError, TypeError):
                    continue
            try:
                _validated_cohort(cohort)
                outcome = "ok"
            except RuntimeError as error:
                outcome = str(error)
            cases.append({"name": name, "recomputed": recompute, "cohort": cohort, "outcome": outcome})
    OUT.write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cases)} cases, {sum(c['outcome'] == 'ok' for c in cases)} ok)")


if __name__ == "__main__":
    main()
