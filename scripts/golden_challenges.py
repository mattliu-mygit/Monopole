"""Write crates/monopole/tests/fixtures/challenges-golden.json: Python's challenge contract IDs,
workspace digests and archives, and every author, planner, and judge message of scripted
challenges, which the Rust port must reproduce byte for byte.

    .venv/bin/python scripts/golden_challenges.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from weave_agent_signals.judges.inference import JudgeResponse
from weave_agent_signals.judges.rubrics import SESSION_RUBRICS
from weave_agent_signals.run_config import ModelDescriptor, PositionedJudge
from weave_agent_signals.runs.challenges.contracts import ArmResult
from weave_agent_signals.runs.challenges.environment import (
    RuntimeFile,
    capture_execution_environment,
)
from weave_agent_signals.runs.challenges.service import run_challenge
from weave_agent_signals.runs.challenges.smol import _runtime_archive, _task_text
from weave_agent_signals.runs.challenges.workspace import (
    ArmSnapshots,
    WorkspaceFile,
    WorkspaceSnapshot,
    describe_workspace_changes,
)

OUT = Path(__file__).resolve().parents[1] / "crates/monopole/tests/fixtures/challenges-golden.json"


def model(model_id, roles, max_input, counter, position=None):
    fields = dict(
        id=model_id, label=model_id, provider="claude", provider_model=model_id + "-p",
        family="anthropic", supported_roles=roles, max_input_tokens=max_input,
        token_counter=counter, question_budget_tokens=1000, window_budget_tokens=None,
        whole_budget_tokens=None, merge_budget_tokens=1000,
    )
    if position is None:
        return ModelDescriptor(**fields)
    return PositionedJudge(position=position, **fields)


class Client:
    backend = "claude"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def chat_json(self, *, model, messages, temperature, max_tokens, response_schema, **_):
        self.calls.append(
            {"model": model, "max_tokens": max_tokens, "schema": response_schema.name,
             "messages": [dict(m) for m in messages]}
        )
        answer = self.answers.pop(0)
        return answer, JudgeResponse(
            content="", model="claude-sonnet-5", usage={"input_tokens": 7, "output_tokens": 3}
        )


class Runner:
    def __init__(self, arms):
        self.arms = arms

    def preflight(self, **_):
        return None

    def run_pair(self, **_):
        return self.arms


def files(spec):
    return tuple(WorkspaceFile(path, text.encode(), mode) for path, text, mode in spec)


def arm(name, before, transcript, extra):
    after = WorkspaceSnapshot(before.files + files(extra))
    return ArmResult(
        arm=name, status="exited", exit_code=0, duration_seconds=3.25,
        initial_workspace_digest=before.digest, final_workspace_digest=after.digest,
        transcript=transcript, transcript_digest="sha256:" + hashlib.sha256(transcript.encode()).hexdigest(),
        artifact_digests={f.path: f.digest for f in after.files},
        artifact_changes=describe_workspace_changes(before, after),
    )


def verdict(winner, first, second, valid=True):
    rubric_winner = "tie" if first == second else ("arm-1" if first > second else "arm-2")
    return {
        "task_valid": valid, "task_invalid_reason": None if valid else "Not fair.",
        "winner": winner, "rationale": "Because.",
        "rubrics": [
            {"rubric_id": r, "arm_1_score": first, "arm_2_score": second,
             "winner": rubric_winner, "rationale": "R."}
            for r in ("judge.tool_choice", "judge.verification")
        ],
    }


def scenario(name, counter, max_input, judge_answers, transcript, plan):
    common = [("task/src/app.py", "print('héllo')\n", 0o644), ("README.md", "readme\n", 0o644)]
    common += [(f"task/src/m{i:03}.py", f"x = {i}\n", 0o644) for i in range(90)]
    baseline = WorkspaceSnapshot(files(common + [("AGENTS.md", "Always run the focused tests first.\nKeep diffs small.\n", 0o644)]))
    candidate = WorkspaceSnapshot(files(common + [("AGENTS.md", "Always run the focused tests first.\nVerify with pytest -q before finishing.\n", 0o644)]))
    authoring = WorkspaceSnapshot(files(common))
    runtime = (RuntimeFile("/root/.codex/AGENTS.md", b"global rules for the agent\n", 0o644),)
    environment = capture_execution_environment(
        cohort={"turns": [{"model": "gpt-5.6-sol", "model_family": "openai", "effort_level": "high"}]},
        workspace_digest=authoring.digest, image="img@sha256:" + "a" * 64,
        image_digest="sha256:" + "a" * 64, timeout_seconds=900,
        runtime_env={"PATH": "/usr/bin", "HOME": "/root"},
        runtime_files=(RuntimeFile("/root/.codex/config.toml", b"model='x'\n"),),
        version_reader=lambda _argv: "codex-cli 0.144.1",
    )
    arms = (
        arm("baseline", baseline, transcript + "\nKeep diffs small.", [("out/a.txt", "A\n", 0o644)]),
        arm("candidate", candidate, transcript + "\nRead /root/.codex/AGENTS.md: global rules for the agent", [("out/b.txt", "B\n" * 50, 0o644)]),
    )
    author = Client([plan, {
        "prompt": "Fix the app.", "goal": "It prints.", "judging_criteria": ["Prints."],
        "start_checks": ["App present."], "required_files": ["missing.py"],
        "required_executables": ["python"], "requires_git_metadata": False,
    }, {
        "prompt": "Fix the app.", "goal": "It prints.", "judging_criteria": ["Prints."],
        "start_checks": ["App present."], "required_files": ["task/src/app.py"],
        "required_executables": ["python"], "requires_git_metadata": False,
    }])
    judges = [Client([a]) for a in judge_answers]
    result = run_challenge(
        candidate_id=f"candidate-{name}", coaching_digest="# Coaching Digest\n\n- **judge.verification**: mean=0.40",
        authoring_snapshot=authoring, baseline_snapshot=baseline, candidate_snapshot=candidate,
        environment=environment,
        author=model("author", ("proposal_evaluator",), max_input, counter),
        judges=tuple(model(f"judge-{i}", ("judge",), max_input, counter, i) for i in range(1, len(judges) + 1)),
        rubrics=(SESSION_RUBRICS["judge.verification"], SESSION_RUBRICS["judge.tool_choice"]),
        author_client=author, judge_clients={f"judge-{i}": c for i, c in enumerate(judges, 1)},
        runner=Runner(arms),
        baseline_runtime_files=runtime[:0], candidate_runtime_files=runtime,
        sandbox_executables=("python", "git"),
    )
    return {
        "name": name, "counter": counter, "max_input": max_input,
        "judge_answers": judge_answers, "plan": plan, "transcript": transcript,
        "author_calls": author.calls, "judge_calls": [c.calls for c in judges],
        "arms": [a.to_dict() for a in arms],
        "baseline_digest": baseline.digest, "candidate_digest": candidate.digest,
        "authoring_digest": authoring.digest, "execution": environment.identity.to_dict(),
        "result": result.to_dict(),
    }


def main():
    snapshot = WorkspaceSnapshot(files([
        ("a.txt", "one\n", 0o644), ("bin/run.sh", "#!/bin/sh\n", 0o755),
        ("d" * 120 + "/long.txt", "long\n", 0o600), ("caf\u00e9/\u00fc.md", "\u00fc\n", 0o644),
    ]))
    runtime = _runtime_archive((RuntimeFile("/root/.codex/config.toml", b"x"), RuntimeFile("/etc/a", b"", 0o644)))
    bootstrap = {"setup_mode": "agent_bootstrap", "materials": []}
    cases = [
        scenario("one", "utf8_bytes_div_3", 128_000, [verdict("arm-1", 1.0, 0.5), verdict("arm-2", 0.25, 0.75), verdict("tie", 0.5, 0.5)], "ran tests", bootstrap),
        scenario("two", "o200k_base", 9_000, [verdict("tie", 0.0, 0.0, valid=False)], "x" * 60_000, bootstrap),
    ]
    from weave_agent_signals.runs.challenges.contracts import AuthoredTask
    task = AuthoredTask.model_validate(cases[0]["result"]["task"])
    golden = {
        "snapshot_digest": snapshot.digest,
        "archive_sha256": hashlib.sha256(snapshot.archive).hexdigest(),
        "runtime_archive_sha256": hashlib.sha256(runtime).hexdigest(),
        "task_text": _task_text(task),
        "scenarios": cases,
    }
    OUT.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
