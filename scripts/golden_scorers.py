"""Write crates/eval/tests/fixtures/scorers-golden.json: every regex in scorers/outcome.py run
on a shared corpus of commands and outputs (its first match and match count), each command's
classification, and the Scores `score`/`backfill` compute for synthetic sessions (turn Scores,
session Scores, and whole-Trajectory Scores, stamped as `_score_sessions` stamps them), as the
Python code computes them, which the Rust port must reproduce exactly. Every value is synthetic.
Temporary: it goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_scorers.py
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

from weave_agent_signals.ces_sessions import session_tree
from weave_agent_signals.scorers import outcome, score_session, score_trajectory, score_turn
from weave_agent_signals.scorers.session import remote_path, scored_turns, session_dimensions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "scorers-golden.json"

COMMANDS = [
    "pytest -q",
    "python -m pytest tests/ -x",
    "python3 -u -m pytest -k slow",
    "python -m unittest discover",
    "npm test",
    "npx jest --watch=false",
    "npx vitest run",
    "cargo test --all",
    "go test ./...",
    "make test",
    "make check",
    "make",
    "make clean",
    "make build && make test",
    "make  test",
    "make\ttest",
    "makefile",
    "bundle exec rspec spec/",
    "rspec",
    "cargo build --release",
    "npm run build",
    "tsc --noEmit",
    "go build ./cmd/x",
    "gcc -o a a.c",
    "g++ main.cpp",
    "python3 -m py_compile x.py",
    "ruff check src/",
    "ruff format --check .",
    "eslint .",
    "flake8",
    "pylint pkg",
    "black --check .",
    "prettier --check src",
    "cargo clippy -- -D warnings",
    "golangci-lint run",
    "pyright",
    "mypy src",
    "npm install",
    "npm ci",
    "yarn add left-pad",
    "pnpm install",
    "pip install -r requirements.txt",
    "uv pip install x",
    "uv sync --frozen",
    "uv add httpx",
    "poetry install",
    "cargo add serde",
    "go get example.com/x",
    "go mod download",
    "bundle install",
    "git commit -m 'x'",
    "git add -A && git commit -m wip",
    "git push origin main",
    "git status",
    "git log --oneline | head",
    "git diff && git stash",
    "git cherry-pick abc",
    "ls -la",
    "cat file.txt | grep x",
    "cd /repo && pytest",
    "cd /repo && ls",
    "FOO=1 BAR=2 pytest -q",
    "TZ=UTC timeout 30 cargo test",
    "timeout 5 ./run.sh",
    "./scripts/deploy.sh --dry-run",
    "docker compose up -d",
    "node script.js",
    "",
    "   ",
    "|",
    "echo hi | pytest",
    "rm -rf build",
    "curl -s https://example.com",
    "sed -n 1,5p x",
    "python3 manage.py migrate",
    "x=1 pytest",
    "PYTEST_ADDOPTS=-q\u00a0pytest",
    "\u001fpytest",
    "pytest\u001f-q",
    "café-pytest",
    "pytéstpytest",
    "日本語 pytest",
    "npm\u2003test",
    "git\u00a0commit -m x",
    "e\u0301pytest",
    "²pytest",
    "pytest²",
    "MAKE build",
    "PIP install x",
    "Pytest -q",
    "\u212aubectl apply",
    "maKe",
    "git commit\n-m multi",
    "python -X -m pytest",
    "python -Xa -m pytest",
]

OUTPUTS = [
    "",
    "12 passed in 0.5s",
    "1 failed, 3 passed, 2 skipped, 1 error in 1.25s",
    "===== 3 passed, 1 warning in 12.0s =====",
    "5 errors",
    "in 1.2.3s 4 passed",
    "in .s 4 passed",
    "Tests:       2 failed, 10 passed, 12 total",
    "test result: ok. 14 passed; 0 failed; 0 ignored",
    "test result: FAILED. 3 passed; 2 failed;",
    "ok  \tpkg/a\t0.01s\nFAIL\tpkg/b\t0.02s\nok   pkg/c\nFAIL",
    "Found 3 errors in 2 files.",
    "Found 0 errors",
    "2 warnings generated",
    "error TS2304: Cannot find name 'x'",
    "Successfully installed requests-2.0",
    "added 120 packages in 3s",
    "changed 1 package",
    "Installed 4 packages in 10ms",
    "Resolved 12 packages",
    "AUDITED 3 PACKAGES",
    "Up To Date",
    "Requirement already satisfied: x",
    "packages in 4",
    "npm ERR! code ERESOLVE\nnpm ERR! ERESOLVE unable to resolve",
    "ERROR: Could not find a version that satisfies\nERROR: No matching distribution found for x",
    "error: failed to compile\nwarning: unused",
    "WARN deprecated foo@1",
    "warning:   spaced message",
    "ResolutionImpossible",
    "Could not resolve dependency tree",
    "[main abc1234] commit message\n 2 files changed, 10 insertions(+), 3 deletions(-)",
    "1 file changed, 1 insertion(+)",
    "1 file changed, 1 deletion(-)",
    "Already up to date.",
    "Fast-forward",
    "Everything up-to-date",
    "branch 'main' set up to track 'origin/main'.",
    "Switched to branch 'x'",
    "To github.com:org/repo.git\n ! [rejected]        main -> main (fetch first)\n"
    "error: failed to push",
    "To github.com:org/repo.git\n   abc..def  main -> main",
    "CONFLICT (content): Merge conflict in a.txt\nAutomatic merge failed",
    "fatal: not a git repository",
    " [remote rejected] main",
    " create mode 100644 x\n delete mode 100644 y",
    "Running...\n٣ passed in ١.٥s",
    "١٢ passed",
    "Found ٢ errors",
    "4 passed\u001fin 1s",
    "9\u00a0passed",
    "Ⅻ passed",
    "² passed",
    "ſuccessfully installed",
    "eRrOr: weird case",
    "ERROR",
    "error:\n\nnext line",
    "\u212aB up to date",
    "[feature/x-1.2 0123abc] y",
    "[main ABC1234] upper hex",
    "To a\u00e9b",
    "x" * 300 + " ERROR: long " + "y" * 300,
]


def regex_calls() -> list[tuple[str, int]]:
    """Every regex literal in outcome.py, with its flags, in source order and unique."""
    tree = ast.parse(Path(outcome.__file__).read_text())
    names = {"compile", "search", "match", "sub", "findall", "finditer"}
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "re"
            and node.func.attr in names
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            continue
        flag_nodes = [k.value for k in node.keywords if k.arg == "flags"]
        if node.func.attr in {"compile"} and len(node.args) > 1:
            flag_nodes.append(node.args[1])
        if node.func.attr in {"search", "match", "findall", "finditer"} and len(node.args) > 2:
            flag_nodes.append(node.args[2])
        flags = 0
        for flag in flag_nodes:
            flags |= {"MULTILINE": 1, "IGNORECASE": 2}[flag.attr]
        entry = (node.args[0].value, flags)
        if entry not in found:
            found.append(entry)
    return found


def python_flags(flags: int) -> int:
    return (re.MULTILINE if flags & 1 else 0) | (re.IGNORECASE if flags & 2 else 0)


def regex_results(patterns: list[tuple[str, int]], texts: list[str]) -> list[dict]:
    results = []
    for source, flags in patterns:
        compiled = re.compile(source, python_flags(flags))
        per_text = {}
        for index, text in enumerate(texts):
            m = compiled.search(text)
            if m is None:
                continue
            per_text[str(index)] = {
                "first": None
                if m is None
                else {"start": m.start(), "end": m.end(), "groups": list(m.groups())},
                "count": len(list(compiled.finditer(text))),
                "match": compiled.match(text) is not None,
            }
        # Only the texts it matches; it matches no other.
        results.append({"pattern": source, "flags": flags, "matches": per_text})
    return results


def score_dict(score) -> dict:
    return {
        "scorer": score.scorer,
        "value": score.value,
        "tags": score.tags,
        "metadata": score.metadata,
        "granularity": score.granularity,
        "confidence": score.confidence,
        "reason": score.reason,
        "version": score.version,
    }


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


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


RESULT_SHAPES = ["plain", "json_std", "json_output", "json_exit", "json_exit_null", "json_odd"]


def tool_output(rng: random.Random, text: str) -> dict:
    shape = rng.choice(RESULT_SHAPES)
    status = rng.choice(["completed", "failed", "other", None])
    out: dict = {"status": status}
    if shape == "plain":
        out["output"] = text
    elif shape == "json_std":
        out["output"] = json.dumps(
            {"stdout": text, "stderr": rng.choice(["", "warn", None, 3, ["a", "b"]])}
        )
    elif shape == "json_output":
        out["output"] = json.dumps({"output": rng.choice([text, None, 0, {"k": "v"}])})
    elif shape == "json_exit":
        out["output"] = json.dumps(
            {"stdout": text, "exit_code": rng.choice([0, 1, 2, "3", " 4 ", "x", 1.9, True, [1]])}
        )
    elif shape == "json_exit_null":
        out["output"] = json.dumps({"output": text, "exit_code": None})
    else:
        out["output"] = rng.choice(['"just a string"', "[1, 2]", "{bad json", "null"])
    if rng.random() < 0.3:
        out["exit_code"] = rng.choice([0, 1, 127])
    return out


def stamp(i: int, offset: int = 0) -> str:
    minutes, seconds = divmod(i * 7 + offset, 60)
    hours, minutes = divmod(minutes, 60)
    return f"2026-11-10T{hours % 24:02d}:{minutes:02d}:{seconds:02d}.{(i * 37) % 1000:03d}Z"


def scenario(rng: random.Random, index: int) -> dict:
    sid = f"traj-{index:03d}"
    cases, children = [], {}
    clock = 0
    for t in range(rng.randint(0, 5)):
        tid = f"{sid}-t{t}"
        start = clock
        steps = [
            case(
                f"{tid}-0",
                "user_message",
                tid,
                t,
                0,
                output={
                    "turn_input_tokens": rng.randint(0, 5000),
                    "turn_output_tokens": rng.randint(0, 900),
                    "turn_status": rng.choice(["completed", "aborted", None]),
                    "turn_steering_count": rng.choice([0, 0, 1, 2]),
                    "turn_denial_count": rng.choice([0, 0, 1]),
                },
                text=f"Prompt {t}",
                config_version=rng.choice(["cfg-a", None]),
                git_branch=rng.choice(["main", " feature/x ", None, ""]),
                started_at=stamp(clock, index),
                ended_at=stamp(clock + rng.randint(1, 400), index) if rng.random() < 0.8 else None,
            )
        ]
        repeated = rng.choice(["a.py", "b.py"])
        for s in range(1, rng.randint(1, 9)):
            clock += rng.randint(0, 9)
            roll = rng.random()
            if roll < 0.5:
                command = rng.choice(COMMANDS)
                arguments = (
                    {"command": command}
                    if rng.random() < 0.95
                    else rng.choice([{"command": None}, {"cmd": "x"}, ["pytest"], "pytest"])
                )
                steps.append(
                    case(
                        f"{tid}-{s}",
                        "tool_call",
                        tid,
                        t,
                        s,
                        tool_name="Bash",
                        arguments=arguments,
                        output=tool_output(rng, rng.choice(OUTPUTS)),
                        started_at=stamp(clock, index),
                    )
                )
            elif roll < 0.8:
                tool = rng.choice(["Read", "Read", "Edit", "Write", "Grep"])
                arguments = rng.choice(
                    [
                        {"file_path": repeated},
                        {"path": repeated},
                        {"file_path": "", "path": "c.py"},
                        {"file_path": repeated, "extra": "x" * rng.randint(0, 260)},
                    ]
                )
                steps.append(
                    case(
                        f"{tid}-{s}",
                        "tool_call",
                        tid,
                        t,
                        s,
                        tool_name=tool,
                        arguments=arguments,
                        output={"error": "boom"} if rng.random() < 0.7 else {"output": "ok"},
                        started_at=stamp(clock, index),
                    )
                )
            elif roll < 0.88:
                steps.append(
                    case(f"{tid}-{s}", "compaction", tid, t, s, started_at=stamp(clock, index))
                )
            else:
                child = f"{tid}-sub{s}"
                steps.append(
                    case(
                        f"{tid}-{s}",
                        "tool_call",
                        tid,
                        t,
                        s,
                        tool_name="Task",
                        arguments={"prompt": "go"},
                        output={"status": "completed"},
                        children=(child,),
                        started_at=stamp(clock, index),
                    )
                )
                children[child] = [
                    case(
                        f"{child}-{k}",
                        "tool_call",
                        f"{child}-turn",
                        0,
                        k,
                        agent_id="explorer",
                        tool_name="Bash",
                        arguments={"command": rng.choice(COMMANDS)},
                        output=tool_output(rng, rng.choice(OUTPUTS)),
                        started_at=stamp(clock + rng.randint(-5, 5), index),
                        ended_at=stamp(clock + 20, index),
                    )
                    for k in range(rng.randint(0, 4))
                ]
        rng.shuffle(steps)
        cases += steps
        clock = start + rng.randint(-100, 500) if rng.random() < 0.2 else clock + 50
    root = rng.choice(
        [
            {},
            {"repo": "acme/widgets", "git_branch": "main", "day": "2026-11-10"},
            {"cwd": "/nonexistent/path/Widgets", "started_at": "2026-11-09T23:30:00-02:00"},
            {"cwd": "C:\\Users\\me\\Proj\\", "repo": "  "},
            {"cwd": 5, "day": " 2026-11-11 "},
        ]
    )
    return {"trajectory_id": sid, "cases": cases, "children": children, "root": root}


def expected_scores(sc: dict) -> dict:
    session, subagents = session_tree(sc["trajectory_id"], sc["cases"], sc["children"])
    turns = []
    for turn in session.turns:
        try:
            scores = score_turn(turn)
            for s in scores:
                s.stamp(
                    config_version=turn.config_version,
                    git_branch=turn.git_branch,
                    run_time=turn.started_at,
                )
            turns.append({"id": turn.trace_id, "scores": [score_dict(s) for s in scores]})
        except Exception as error:  # noqa: BLE001 - recorded as the port must report it
            turns.append({"id": turn.trace_id, "error": str(error)})
    try:
        dimensions = session_dimensions(session, sc["root"])
    except Exception as error:  # noqa: BLE001
        return {"turns": turns, "dimensions_error": str(error), "trajectories": []}
    trajectories = []
    for view in [session, *subagents]:
        try:
            whole, scored = score_trajectory(view, dimensions), scored_turns(view)
            for s in whole:
                s.metadata["scored_turns"] = scored
            scores = score_session(view) + whole if view is session else whole
            run_time = view.turns[0].started_at if view.turns else None
            for s in scores:
                s.stamp(
                    config_version=session.config_version,
                    git_branch=session.git_branch,
                    run_time=run_time,
                )
            trajectories.append(
                {
                    "id": view.conversation_id,
                    "scored_turns": scored,
                    "scores": [score_dict(s) for s in scores],
                }
            )
        except Exception as error:  # noqa: BLE001
            trajectories.append({"id": view.conversation_id, "error": str(error)})
    return {
        "turns": turns,
        "dimensions": [[f, v, src] for f, (v, src) in dimensions.items()],
        "trajectories": trajectories,
    }


REMOTES = [
    "git@github.com:wandb/core.git",
    "https://token@github.com/wandb/core.git/",
    "file:///srv/git/core.git",
    "/srv/git/core.git",
    "../core",
    "ssh://git@host:22/org/repo",
    "https://[::1]/a/b.git",
    "https://[::1/a",
    "github.com:org/repo\n",
    "HTTPS://Host/Org/Repo.GIT",
    "1http://host/x",
    "http://host",
    "https://host/a?x=1#f",
]


def text() -> str:
    rng = random.Random(20261128)
    patterns = regex_calls()
    texts = COMMANDS + OUTPUTS
    scenarios = [scenario(rng, i) for i in range(70)]
    for sc in scenarios:
        sc["expected"] = json.loads(canonical(expected_scores(sc)))
    remotes = []
    for url in REMOTES:
        try:
            remotes.append({"url": url, "path": remote_path(url)})
        except ValueError as error:
            remotes.append({"url": url, "error": str(error)})
    golden = {
        "regexes": regex_results(patterns, texts),
        "texts": texts,
        "classify": [
            [c, outcome.classify_command(c)] for c in COMMANDS + [o for o in OUTPUTS if len(o) < 80]
        ],
        "scenarios": scenarios,
        "remotes": remotes,
    }
    return json.dumps(golden, ensure_ascii=False, separators=(",", ":")) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
