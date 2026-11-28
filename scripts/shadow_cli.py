"""Temporary, for the Rust port (deleted with Python): runs sequences of terminal commands
(`inspect`, `analyze`, `reflect`, and terminal `score`/`backfill`/`monitor`) through Python
(`weave-agent-signals`) and the Rust binary, each side against its own fresh CES stand-in
(`crates/ces-fake`) and one local inference stand-in that answers reflection's writer and
evaluator. Each Rust command starts without a kept catalog, so it sends Python's requests.

Compares, per command, exit codes, stdout, stderr, the CES requests and the inference requests
(as multisets). Both sides write under one fixed pass ID.

    .venv/bin/python scripts/shadow_cli.py [--binary B]

Exits 1 when anything differs.
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shadow_ces import FAKE, Fake, canon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "crates/ces-fake/fixtures/dataset.json"
PYTHON = (
    "import sys\n"
    "from weave_agent_signals.judges import inference\n"
    "inference.INFERENCE_BASE = sys.argv[1]\n"
    "from weave_agent_signals import cli\n"
    "sys.exit(cli.main(sys.argv[2:]))\n"
)
AGENTS = "# Project\n\nRun the tests.\n"
REFLECT = ["reflect", "--target-registry", "{registry}", "--limit", "200"]
CASES = [
    [["inspect"]],
    [["inspect", "--recent", "3"]],
    [["inspect", "--recent", "5", "--scores"]],
    [["inspect", "--session", "{first_session}", "--feedback"]],
    [["inspect", "--session", "no-such-session"]],
    [["analyze"]],
    [["analyze", "--ab"]],
    [["analyze", "--trends"]],
    [["analyze", "--ab", "--trends", "--coaching", "--limit", "20"]],
    [["analyze", "--subagents", "--judges", "--segments"]],
    [["analyze", "--segments", "git_branch"]],
    [["analyze", "--segments", "day", "--ab"]],
    [["score", "--since", "2000-01-01", "--limit", "7"], ["analyze", "--ab"]],
    [["backfill", "--start", "2000-01-01"], ["backfill", "--start", "2000-01-01"]],
    [["backfill", "--start", "2000-01-01", "--end", "2026-11-20T00:00:00", "--force"]],
    [["monitor", "--state-file", "{tmp}/alerts.json"], ["monitor", "--state-file", "{tmp}/alerts.json"]],
    [["monitor", "--limit", "10"]],
    [REFLECT],
    [[*REFLECT, "--candidate-budget", "1"]],
    [[*REFLECT, "--candidate-budget", "4", "--model", "wandb:gpt-oss-120b"]],
    [["reflect", "--target-registry", "{tmp}/missing.json"]],
    [[*REFLECT, "--model", "no-such-model"]],
    [["reflect", "--target-registry", "{empty_registry}"]],
]


class Inference(http.server.BaseHTTPRequestHandler):
    seen: list[str] = []
    lock = threading.Lock()

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with Inference.lock:
            Inference.seen.append(json.dumps({"path": self.path, "body": body}, sort_keys=True))
        phase = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
        user = "\n".join(m["content"] for m in body["messages"] if m["role"] == "user")
        rules = len(re.findall(r"Rule \d+", user))
        if phase == "reflection_bundle_evaluation":
            flat = "/flat/" in self.path
            answer = {"score": 0.5 if flat else min(0.9, 0.3 + 0.05 * rules), "rationale": "ok"}
            content = json.dumps(answer)
        else:
            content = json.dumps(
                {
                    "schema_version": 3,
                    "changes": [
                        {
                            "action": "update",
                            "locator": "file:project-agents",
                            "content": AGENTS + f"Rule {rules % 3 + 1}.\n",
                        }
                    ],
                }
            )
        reply = {
            "id": "chat-1",
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def environment(ces_url: str, base: str, home: Path) -> dict:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "XDG_STATE_HOME": str(home / "state"),
        "TZ": "UTC",
        "WEAVE_AGENT_SIGNALS_CES_URL": ces_url,
        "WEAVE_AGENT_SIGNALS_CES_SCOPE_REF": "wandb/fake",
        "WEAVE_AGENT_SIGNALS_CES_DATASET_ID": "ds-fake",
        "WEAVE_AGENT_ADAPTER_EVALUATIONS_STATE": str(home / "none.json"),
        "WANDB_API_KEY": "fake-key",
        "WEAVE_AGENT_SIGNALS_PASS_ID": "00000000-0000-4000-8000-00000000beef",
        "MONOPOLE_TEST_INFERENCE_BASE": base,
    }


RESULT = re.compile(r"^(Generated |Kept the current|--- A/|Standalone |Error)")


def without_gepa_log(text: str) -> str:
    """Python's stdout less the log lines the gepa library prints during reflection (its
    iterations and the tracebacks of rejected proposals), which the Rust loop doesn't print."""
    lines = text.split("\n")
    for start, line in enumerate(lines):
        if line.startswith("Running reflection ("):
            end = next(
                (i for i in range(start + 2, len(lines)) if RESULT.match(lines[i])), len(lines)
            )
            return "\n".join(lines[: start + 2] + lines[end:])
    return text


def without_logged_error(text: str, tmp: Path) -> str:
    """Python's stderr with its `log.error` line, which repeats the printed error, dropped, and
    the side's temporary folder masked."""
    lines = text.split("\n")
    kept = [line for i, line in enumerate(lines) if i + 1 >= len(lines) or lines[i + 1] != line]
    return "\n".join(kept).replace(str(tmp.resolve()), "<tmp>").replace(str(tmp), "<tmp>")


def run_side(side: str, case: list[list[str]], binary: Path, base: str, values: dict) -> list:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        home = tmp / "home"
        home.mkdir()
        fake = Fake(DATASET, tmp / "ces.log")
        try:
            env = environment(fake.url, base, home)
            for command in case:
                args = [a.format(**{**values, "tmp": str(tmp)}) for a in command]
                Inference.seen.clear()
                seen = len(fake.requests())
                shutil.rmtree(home / "state", ignore_errors=True)
                if side == "python":
                    run = [str(ROOT / ".venv/bin/python"), "-W", "ignore", "-c", PYTHON, base, *args]
                else:
                    run = [str(binary), *args]
                done = subprocess.run(run, env=env, capture_output=True, text=True, timeout=600)
                stdout = without_gepa_log(done.stdout) if side == "python" else done.stdout
                results.append(
                    (
                        done.returncode,
                        stdout,
                        without_logged_error(done.stderr, tmp),
                        Counter(Inference.seen),
                        Counter(canon(r) for r in fake.requests()[seen:]),
                    )
                )
        finally:
            fake.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/monopole")
    parser.add_argument(
        "--write-golden",
        action="store_true",
        help="save Python's answers to the cases without inference for crates/monopole/tests/cli.rs",
    )
    parser.add_argument("--only", default="", help="run only cases whose first command has this")
    options = parser.parse_args()
    if not FAKE.exists():
        print(f"build the CES stand-in first: {FAKE}", file=sys.stderr)
        return 2
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Inference)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    dataset = json.loads(DATASET.read_text())
    first_session = next(
        t["trajectory_id"] for t in dataset["trajectories"] if not t.get("parent_trajectory_id")
    )
    failed = False
    golden = []
    with tempfile.TemporaryDirectory() as shared:
        shared = Path(shared)
        (shared / "AGENTS.md").write_text(AGENTS)
        registry = shared / "targets.json"
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "1",
                    "targets": [{"kind": "file", "id": "project-agents", "path": "AGENTS.md"}],
                }
            )
        )
        empty = shared / "empty.json"
        empty.write_text(
            json.dumps(
                {
                    "schema_version": "1",
                    "targets": [{"kind": "file", "id": "gone", "path": "GONE.md"}],
                }
            )
        )
        values = {
            "tmp": str(shared),
            "registry": str(registry),
            "empty_registry": str(empty),
            "first_session": first_session,
        }
        for index, case in enumerate(CASES):
            if options.only not in " ".join(case[0]):
                continue
            # Every other reflect case gets an evaluator that scores every bundle the same.
            flat = case[0][0] == "reflect" and index % 2 == 0
            base = f"http://127.0.0.1:{port}/{'flat/' if flat else ''}v1"
            python = run_side("python", case, options.binary, base, values)
            rust = run_side("rust", case, options.binary, base, values)
            problems = []
            for step, (p, r) in enumerate(zip(python, rust)):
                names = ("exit code", "stdout", "stderr", "inference requests", "CES requests")
                for name, a, b in zip(names, p, r):
                    if a == b:
                        continue
                    if isinstance(a, Counter):
                        a, b = list((a - b).elements())[:3], list((b - a).elements())[:3]
                        problems.append(f"step {step} {name}: python only {a}\n rust only {b}")
                    else:
                        problems.append(f"step {step} {name}:\n--- python\n{a}\n--- rust\n{b}")
            label = " ; ".join(" ".join(c) for c in case) + (" (flat)" if flat else "")
            print(("DIFF " if problems else "same ") + label)
            print(
                "  python: "
                + ", ".join(f"exit {p[0]}, {sum(p[3].values())} inference" for p in python)
            )
            for problem in problems:
                print("  " + problem.replace("\n", "\n  ")[:20000])
            failed |= bool(problems)
            if not any(sum(p[3].values()) for p in python):
                golden.append(
                    {
                        "commands": case,
                        "steps": [{"exit": p[0], "stdout": p[1], "stderr": p[2]} for p in python],
                    }
                )
    server.shutdown()
    if options.write_golden:
        path = ROOT / "crates/monopole/tests/fixtures/cli-golden.json"
        path.write_text(json.dumps({"cases": golden}, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
