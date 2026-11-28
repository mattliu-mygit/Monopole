"""Temporary, for the Rust port (deleted with Python in phase 9): runs check-providers, set-key,
sign-in, sign-in-code, and sign-in-cancel through Python and through the Rust binary on fresh
temporary homes and state folders with fake claude/codex/devin scripts and a local HTTP stand-in
for W&B Inference and OpenAI, and prints any difference in stdout, stderr, exit code, saved
files, and HTTP requests. Times, PIDs, and temporary paths are masked. Nothing real runs.

    cargo build && .venv/bin/python scripts/shadow_providers.py
"""

from __future__ import annotations

import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "target" / "debug" / "monopole"
PYTHON = """
import sys
from weave_agent_signals.plugin import keys, providers, signin
base = sys.argv[1]
for module in (keys, providers):
    module.INFERENCE_BASE = base + "/wandb/v1"
    module.OPENAI_BASE = base + "/openai/v1"
signin.POLL_SECONDS = 0.25
real = signin.sign_in
signin.sign_in = lambda provider, device_auth=False: real(
    provider, device_auth=device_auth, timeout=float(sys.argv[2]))
from weave_agent_signals.cli import main
sys.exit(main(["plugin", *sys.argv[3:]]))
"""

CLIS = {
    "signed-in": {
        "claude": '#!/bin/sh\n[ "$1" = auth ] && [ "$2" = status ] && '
        "echo '{\"loggedIn\": true}' && exit 1\necho 'Visit https://claude.example/x?y=1'\n"
        "printf 'Paste code > '\nread code\necho \"got $code\"\n",
        "codex": "#!/bin/sh\n[ \"$2\" = status ] && echo 'Logged in using ChatGPT' && exit 0\n"
        "echo 'Starting local login server'\necho 'Error: login was not completed' >&2\nexit 1\n",
        "devin": "#!/bin/sh\n[ \"$1\" = models ] && echo 'Error: Not logged in.' >&2 && exit 1\n"
        "echo 'Waiting for the browser...'\nsleep 30\n",
    },
    "odd": {
        "claude": "#!/bin/sh\necho '{}'\n",
        "codex": "#!/bin/sh\nprintf '\\n  \\n' >&2\nexit 3\n",
    },
}
NETRCS = [
    None,
    "machine github.com login a password b",
    "machine api.wandb.ai login matt password old\n",
    'machine api.wandb.ai login u password "old key"\n',
    "machine api.wandb.ai login u bogus x\n",
    "macdef m\nbody\n",
]


class Stub(http.server.BaseHTTPRequestHandler):
    statuses: dict[str, int] = {}
    seen: list[str] = []

    def do_GET(self):  # noqa: N802
        prefix = "/" + self.path.split("/")[1]
        Stub.seen.append(
            f"{self.path} {self.headers.get('Authorization')} {self.headers.get('OpenAI-Project')}"
        )
        self.send_response(Stub.statuses.get(prefix, 404))
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


def mask(text: str, folder: Path) -> str:
    text = text.replace(str(folder), "<tmp>")
    text = re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?\+00:00", "<time>", text)
    text = re.sub(r'"pid": \d+', '"pid": 0', text)
    return text


def snapshot(folder: Path) -> dict[str, str]:
    found = {}
    for path in sorted(folder.rglob("*")):
        relative = str(path.relative_to(folder))
        skipped = ("bin/", "home/.codex-judge", "home/.devin-judge")
        if path.is_file() and not relative.startswith(skipped):
            mode = oct(path.stat().st_mode & 0o777)
            found[relative] = f"{mode} {mask(path.read_text(errors='replace'), folder)}"
    return found


def run_side(side, scenario, base, folder: Path):
    clis, netrc, env_extra, steps = scenario
    bin_dir = folder / "bin"
    bin_dir.mkdir(parents=True)
    for name, text in CLIS[clis].items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    home = folder / "home"
    home.mkdir()
    if netrc is not None:
        (home / ".netrc").write_text(netrc)
    env = {
        "PATH": f"{bin_dir}:/bin",
        "HOME": str(home),
        "XDG_STATE_HOME": str(folder / "state"),
        "WEAVE_AGENT_SIGNALS_RUN_DB": str(folder / "runs.db"),
        "WEAVE_AGENT_ADAPTER_EVALUATIONS_STATE": str(folder / "none.json"),
        "TZ": "UTC",
        "MONOPOLE_TEST_INFERENCE_BASE": base + "/wandb/v1",
        "MONOPOLE_TEST_OPENAI_BASE": base + "/openai/v1",
        "MONOPOLE_TEST_SIGN_IN_TIMEOUT": "1.5",
        **env_extra,
    }
    Stub.seen.clear()
    outputs = []
    background = None
    for step in steps:
        kind, args, *rest = step
        if side == "python":
            command = [str(ROOT / ".venv/bin/python"), "-c", PYTHON, base, "1.5", *args]
        else:
            command = [str(RUST), *args]
        if kind == "background":
            background = subprocess.Popen(
                command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            deadline = time.monotonic() + 10
            state = folder / "state" / "monopole" / "sign-in.json"
            while time.monotonic() < deadline:
                try:
                    if json.loads(state.read_text()).get(rest[0], None) not in (None, False):
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.05)
            continue
        if kind == "wait":
            out, err = background.communicate(timeout=60)
            outputs.append((background.returncode, mask(out, folder), mask(err, folder)))
            continue
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, input=rest[0] if rest else ""
        )
        out = mask(done.stdout, folder)
        outputs.append((done.returncode, out, mask(done.stderr, folder)))
    return outputs, snapshot(folder), sorted(Stub.seen)


def expect(args):
    return ["expect", args]


SCENARIOS = {
    "check signed-in": ("signed-in", None, {}, [("run", ["check-providers"])]),
    "check odd answers": (
        "odd",
        None,
        {"WANDB_API_KEY": "w", "OPENAI_API_KEY": "o"},
        [("run", ["check-providers"]), ("run", ["providers"])],
    ),
}
for index, netrc in enumerate(NETRCS):
    SCENARIOS[f"set-key wandb netrc {index}"] = (
        "odd",
        netrc,
        {"WANDB_ENTITY": "team"},
        [
            ("run", ["stage-key", "--item", "wandb", "--key", "new-key"]),
            ("run", ["set-key", "--item", "wandb"]),
        ],
    )
SCENARIOS["set-key wandb refused"] = (
    "odd",
    NETRCS[2],
    {"STATUS_WANDB": "401"},
    [("run", ["set-key", "--item", "wandb"], "k1\n")],
)
SCENARIOS["set-key openai stdin"] = (
    "odd",
    None,
    {},
    [("run", ["set-key", "--item", "openai"], "sk-1\n"), ("run", ["check-providers"])],
)
SCENARIOS["set-key empty"] = ("odd", None, {}, [("run", ["set-key", "--item", "openai"], "")])
SCENARIOS["set-key server down"] = (
    "odd",
    None,
    {"STATUS_OPENAI": "500"},
    [("run", ["set-key", "--item", "openai"], "sk-1")],
)


def main() -> int:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    sign_ins = {
        "sign-in codex fails": ("signed-in", ["--item", "codex"], None),
        "sign-in devin times out": ("signed-in", ["--item", "devin"], None),
        "sign-in claude code": ("signed-in", ["--item", "claude"], "code"),
        "sign-in devin cancel": ("signed-in", ["--item", "devin"], "cancel"),
        "sign-in claude device": ("signed-in", ["--item", "claude", "--device-auth"], None),
    }
    differ = 0
    names = list(SCENARIOS) + list(sign_ins)
    for name in names:
        results = {}
        for side in ("python", "rust"):
            Stub.statuses = {"/wandb": 200, "/openai": 200}
            if name in SCENARIOS:
                scenario = SCENARIOS[name]
                extra = scenario[2]
                for key, prefix in (("STATUS_WANDB", "/wandb"), ("STATUS_OPENAI", "/openai")):
                    if key in extra:
                        Stub.statuses[prefix] = int(extra[key])
            else:
                clis, args, then = sign_ins[name]
                steps = [("print", ["sign-in", *args, "--print"])]
                scenario = (clis, None, {}, steps)
            with tempfile.TemporaryDirectory() as parent:
                folder = Path(parent) / "shadow"
                folder.mkdir()
                if name in sign_ins:
                    results[side] = run_sign_in(side, scenario, args, then, base, folder)
                else:
                    results[side] = run_side(side, scenario, base, folder)
        same = results["python"] == results["rust"]
        if os.environ.get("SHADOW_SHOW"):
            print(json.dumps(results["rust"], indent=1)[:3000])
        print(f"{'same' if same else 'DIFF'}: {name}")
        if not same:
            differ = 1
            for part, (p, r) in enumerate(zip(results["python"], results["rust"])):
                if p != r:
                    print(f"  part {part}\n  python: {p}\n  rust:   {r}")
    server.shutdown()
    return differ


def run_sign_in(side, scenario, args, then, base, folder):
    clis, netrc, extra, steps = scenario
    # Print, then run with the fingerprint; code/cancel arrive while it waits.
    outputs, _, _ = run_side(side, (clis, netrc, extra, steps), base, folder)
    if outputs[0][0] != 0:
        return outputs
    fingerprint = outputs[0][1].strip().splitlines()[-1].split()[-1]
    run_args = ["sign-in", *args, "--expect", fingerprint]
    second = folder / "again"
    (second / "state").mkdir(parents=True)
    steps = []
    provider = args[1]
    if then is None:
        steps = [("run", run_args)]
    else:
        steps = [("background", run_args, "asks_for_code" if then == "code" else "state")]
        if then == "code":
            steps.append(("run", ["sign-in-code", "--item", provider, "--code", "abc"]))
        else:
            steps.append(("run", ["sign-in-cancel", "--item", provider]))
        steps.append(("wait", []))
    import shutil

    shutil.rmtree(folder)
    folder.mkdir()
    return outputs[0][0], run_side(side, (clis, netrc, extra, steps), base, folder)


if __name__ == "__main__":
    sys.exit(main())
