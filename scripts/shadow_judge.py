"""Temporary, for the Rust port (deleted with Python in phase 9): runs the terminal `judge`
command through Python (`weave-agent-signals judge`) and the Rust binary (`monopole judge`), each
against its own fresh CES stand-in (`crates/ces-fake`) and one local inference stand-in that
answers every sliding-judging request with a valid answer built from the prompt. A request
whose messages hold `--fail-text` gets an HTTP 400 at its window findings, so that session's panel
fails and the sessions after it must still be judged.

Compares exit codes, stdout, stderr, the inference requests (as multisets), and the CES
requests (as multisets). With `--fail-text`, which in-flight requests the failed panel aborts,
and so how many of its rubrics fail, is a race in both: inference requests aren't compared and
stderr's failed-rubric counts are masked. Judge Score writes are compared with each Score's
`scored_at` masked, and the fields a two-rubric digest race decides (as
scripts/golden_review.py drops them), and without their Idempotency-Key, whose body digest
covers `scored_at`.

    .venv/bin/python scripts/shadow_judge.py [--binary B] [--fail-text T] [-- judge args]

Exits 1 when anything differs.
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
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
DEFAULT_ARGS = [
    "--since",
    "2000-01-01",
    "--limit",
    "4",
    "--judge-model",
    "wandb:GLM-5.3",
    "--judge-model",
    "wandb:gpt-oss-120b",
]


def allowed(text: str, name: str) -> list:
    for line in text.splitlines():
        if line.startswith(f"{name}: "):
            return json.loads(line.split(": ", 1)[1])
    return []


def answer(phase: str, user: str) -> dict:
    if phase == "chunk_digest":
        return {"text": f"The agent worked on {len(user)} characters."}
    if phase == "window_findings":
        labels = allowed(user, "ALLOWED_FINDING_EVIDENCE_IDS")
        return {
            "findings": [
                {
                    "finding_id": "a",
                    "polarity": "negative",
                    "observation": "Skipped the check.",
                    "evidence_ids": labels[:2],
                    "quote": None,
                }
            ]
            if labels
            else []
        }
    ids = allowed(user, "ALLOWED_FINDING_IDS")
    if not ids:
        return {
            "status": "insufficient_evidence",
            "score": None,
            "rationale": "Nothing to go on.",
            "finding_ids": [],
            "feedback": None,
        }
    return {
        "status": "scored",
        "score": 0.5 + 0.25 * (len(user) % 2),
        "rationale": "Reviewed.",
        "finding_ids": ids[:1],
        "feedback": {
            "success": "Ran the tests.",
            "problem": "Skipped a check.",
            "desired_behavior": "Rerun the suite.",
        },
    }


class Inference(http.server.BaseHTTPRequestHandler):
    seen: list[str] = []
    fail_text = ""
    lock = threading.Lock()

    def do_POST(self):  # noqa: N802
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (ValueError, OSError):
            return  # a client that aborted mid-request
        with Inference.lock:
            Inference.seen.append(
                json.dumps(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "project": self.headers.get("OpenAI-Project"),
                        "body": body,
                    },
                    sort_keys=True,
                )
            )
        phase = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
        user = "\n".join(m["content"] for m in body["messages"] if m["role"] == "user")
        if phase == "window_findings" and Inference.fail_text and Inference.fail_text in user:
            status, reply = 400, {"error": {"message": "bad request", "code": "invalid_request"}}
        else:
            status = 200
            reply = {
                "id": "chat-1",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(answer(phase, user)),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        data = json.dumps(reply).encode()
        self.send_response(status)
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


def race_free(details: dict) -> None:
    details["scored_at"] = "<time>"
    for attempt in details.get("attempts", []):
        attempt.pop("usage", None)
        attempt.pop("transport_request_count", None)
        for step in attempt.get("steps", []):
            if step.get("phase") == "digest":
                step.pop("reused", None)


def normalized(request: dict) -> str:
    request = json.loads(json.dumps(request))
    if request["method"] == "POST" and request["path"].endswith("/scores"):
        request.pop("key", None)
        request.pop("idempotency_key", None)
        for score in request.get("body", {}).get("scores", []):
            value = score.get("value")
            if isinstance(value, dict) and isinstance(value.get("details"), dict):
                race_free(value["details"])
    return canon(request)


def run_side(side: str, args: list[str], binary: Path, base: str, fail_text: str) -> tuple:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        home = tmp / "home"
        home.mkdir()
        fake = Fake(DATASET, tmp / "ces.log")
        Inference.seen.clear()
        Inference.fail_text = fail_text
        try:
            env = environment(fake.url, base, home)
            if side == "python":
                command = [str(ROOT / ".venv/bin/python"), "-W", "ignore", "-c", PYTHON, base]
                command += ["judge", *args]
            else:
                command = [str(binary), "judge", *args]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
            return (
                done.returncode,
                done.stdout,
                done.stderr,
                Counter(Inference.seen),
                Counter(normalized(r) for r in fake.requests()),
            )
        finally:
            fake.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/monopole")
    parser.add_argument("--fail-text", default="")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    args = [a for a in options.args if a != "--"] or DEFAULT_ARGS
    if not FAKE.exists():
        print(f"build the CES stand-in first: {FAKE}", file=sys.stderr)
        return 2
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Inference)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    python = run_side("python", args, options.binary, base, options.fail_text)
    rust = run_side("rust", args, options.binary, base, options.fail_text)
    server.shutdown()
    problems = []
    raced = re.compile(r"\d+ rubric\(s\) failed")
    for name, index in (("exit code", 0), ("stdout", 1), ("stderr", 2)):
        found = [python[index], rust[index]]
        if options.fail_text and name == "stderr":
            found = [raced.sub("N rubric(s) failed", text) for text in found]
        if found[0] != found[1]:
            problems.append(f"{name}: python {found[0]!r} rust {found[1]!r}")
    # A failed panel aborts its session's requests in flight, so which ones were sent is a race.
    compared = (
        (("CES requests", 4),)
        if options.fail_text
        else (
            ("inference requests", 3),
            ("CES requests", 4),
        )
    )
    for name, index in compared:
        if python[index] != rust[index]:
            only_python = list((python[index] - rust[index]).elements())
            only_rust = list((rust[index] - python[index]).elements())
            problems.append(
                f"{name} differ\n  python only: {[r[:1500] for r in only_python[:3]]}"
                f"\n  rust only: {[r[:1500] for r in only_rust[:3]]}"
            )
    print(("DIFF " if problems else "same ") + " ".join(args) + f" (fail: {options.fail_text!r})")
    print(f"  python: exit {python[0]}, {sum(python[3].values())} inference requests")
    print("  " + python[1].strip().replace("\n", "\n  "))
    for problem in problems:
        print("  " + problem.replace("\n", "\n  "))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
