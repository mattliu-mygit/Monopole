"""Write crates/ces/tests/fixtures/netrc-golden.json: how Python's netrc module parses a corpus
of ~/.netrc texts (hosts, macros, or the parse error and its line), and what `set-key`'s edit
(`plugin/keys.netrc_with_key`) and its safety check (`_checked_netrc`) make of each, which the
Rust port must reproduce exactly. Every value is synthetic. Temporary: it goes with the Python
package at the cutover.

    .venv/bin/python scripts/golden_netrc.py
"""

from __future__ import annotations

import json
import netrc
from pathlib import Path

from weave_agent_signals.plugin import keys
from weave_agent_signals.plugin.confirm import Refused

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "ces" / "tests" / "fixtures" / "netrc-golden.json"
M = "api.wandb.ai"
TEXTS = [
    "",
    "\n\n",
    "machine api.wandb.ai login u password p\n",
    "machine api.wandb.ai login u password p",
    "machine api.wandb.ai\n  login matt\n  password old\n",
    "machine api.wandb.ai login matt\nmachine b\n",
    "machine api.wandb.ai",
    "machine api.wandb.ai login u\n",
    "machine api.wandb.ai password\n",
    "machine api.wandb.ai password",
    "machine api.wandb.ai account team\n",
    "machine github.com login octocat password gh\n",
    "machine github.com\n  login octocat\n  password gh-token\n\n"
    "machine api.wandb.ai login matt password old-key\n\n"
    "macdef init\nmachine api.wandb.ai inside a macro stays\n\n"
    "default login anonymous password guest\n",
    "# machine api.wandb.ai login old password commented-out\n"
    "machine example.com login machine password api.wandb.ai\n"
    "machine api.wandb.ai\n  # personal key\n  login matt\n  account team\n"
    "  password old-key # rotated monthly\nmachine github.com login a password b\n",
    "machine api.wandb.ai login first password one\n"
    'machine github.com login a password "quoted gh token"\n'
    "machine api.wandb.ai login last password two\n",
    'machine api.wandb.ai login u password "old key"\n',
    "machine api.wandb.ai login u password ol\\ d\n",
    "machine api.wandb.ai login u password old\n"
    'machine other login a password "x machine api.wandb.ai password y"\n',
    "#foo machine api.wandb.ai login a password old\n",
    "# foo machine api.wandb.ai login a password old\nmachine x login y password z\n",
    "machine api.wandb.ai login u bogus x\n",
    "bogus\n",
    "machine\n",
    'machine ""\n',
    "default\n",
    "default login anonymous password guest\n",
    "macdef m\nline one\nline two\n",
    "macdef m\nline one\n\nmachine api.wandb.ai login u password p\n",
    "macdef\n\n",
    "machine a login b password c macdef x\nbody\n\n",
    "machine api.wandb.ai login 'q' password \"un\\\"term\n",
    "machine api.wandb.ai login u password p\\",
    "machine\tapi.wandb.ai\rlogin u\r\npassword p\r\n",
    "machine api.wandb.ai login u password p\nmachine api.wandb.ai login v\n",
    "machine api.wandb.ai user u password p\n",
    "machine api.wandb.ai login u password p #c\n# whole line\n  #x y\nmachine b login c\n",
    "machine a login b\n#\nmachine api.wandb.ai\n",
    "machine a login b password c\n\n\n#t\n bad\n",
    "machine api.wandb.ai login ü password ñ\n",
    "machine api.wandb.ai login u password p\x1cq\n",
    "machine 'x' login it's password \"\"\n",
    "machine api.wandb.ai login\n",
    "login u\n",
]


def parsed(text: str):
    try:
        found = keys._parsed_netrc(text)
    except netrc.NetrcParseError as error:
        return {"error": [error.msg, error.lineno]}
    return {
        "hosts": {host: list(entry) for host, entry in found.hosts.items()},
        "macros": found.macros,
    }


def text() -> str:
    cases = []
    for netrc_text in TEXTS:
        try:
            checked = {"ok": keys._checked_netrc(netrc_text, M, "new-key")}
        except Refused as refusal:
            checked = {"refused": str(refusal)}
        cases.append(
            {
                "text": netrc_text,
                "parsed": parsed(netrc_text),
                "with_key": keys.netrc_with_key(netrc_text, M, "new-key"),
                "checked": checked,
            }
        )
    return json.dumps({"cases": cases}, ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
