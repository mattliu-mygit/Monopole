"""`weave-agent-signals plugin <action>`: the commands `prompting-time-plugin.json` declares.

Each prints JSON, except where an action marked `confirm: true` previews its request: those follow
Prompting Time's confirmation convention (`confirm.py`), so `--print` changes nothing and
`--expect <sha256>` runs only the request the user confirmed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from weave_agent_signals.models import ConfigurationError
from weave_agent_signals.plugin import keys, providers, review, signin, tools
from weave_agent_signals.plugin.confirm import (
    Refused,
    RequestChanged,
    add_confirm_flags,
    confirmed,
    request_text,
)
from weave_agent_signals.plugin.runs import (
    DETAIL_LIMIT,
    WAITING_REASONS,
    fit_run_view,
    get_card,
    list_cards,
    one_line,
    run_page,
)
from weave_agent_signals.plugin.settings import (
    apply_settings,
    load_settings,
    run_db_path,
    save_settings,
    state_dir,
    write_atomic,
)
from weave_agent_signals.runs.store import RunStore

STATUS_ITEM_LIMIT = 50
RUNS_CHANGED_FILE = "runs-changed"


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False))


def notify_runs_changed() -> None:
    """Rewrite a file in the state folder, so Prompting Time's watcher tells the page and reads
    status again."""

    stamp = datetime.now(timezone.utc).isoformat()
    write_atomic(state_dir() / RUNS_CHANGED_FILE, stamp + "\n")


def _item_detail(card: dict[str, Any]) -> str | None:
    if card["failure"]:
        return one_line(card["failure"]["cause"], DETAIL_LIMIT)
    if card["group"] == "waiting":
        return WAITING_REASONS[card["next_stage"]]
    if card["group"] == "running":
        return card["progress"] or card["label"]
    parts = []
    proposal = card["proposal"]
    if card["group"] == "review":
        parts.append("A proposal waits for your review")
        if proposal and proposal["proposed"] is not None and proposal["current"] is not None:
            parts.append(f"predicted {proposal['proposed']:.2f} vs {proposal['current']:.2f} now")
    else:
        parts.append(card["label"])
    if card["mean_score"] is not None:
        parts.append(f"{card['rated']} ratings · mean {card['mean_score']:.2f}")
    return " · ".join(parts)


def _local_time(value: str) -> str:
    return datetime.fromisoformat(value).astimezone().strftime("%b %-d, %-I:%M %p")


def status(path: Path, now: datetime | None = None) -> dict[str, Any]:
    """Prompting Time's status format 2: the agent row, blockers, and the newest 50 runs that
    are not drafts. Drafts are runs create-run hasn't finished setting up."""

    cards, truncated = list_cards(path, STATUS_ITEM_LIMIT, drafts=False)
    found = providers.blockers(now)
    running = sum(card["group"] == "running" for card in cards)
    if running:
        words, dot = f"Running {running} run{'s' if running > 1 else ''}", "running"
    elif cards:
        words, dot = f"Idle · last run {_local_time(cards[0]['created_at'])}", "idle"
    else:
        words, dot = "Idle · no runs yet", "idle"
    if found:
        words = f"{words} · {found[0]['title'] if len(found) == 1 else f'{len(found)} blockers'}"
        dot = "error"
    items = [
        {
            "id": card["run_id"],
            "group": card["group"],
            "title": card["title"],
            "detail": _item_detail(card),
            "dot": card["dot"],
            "project": None,
            "updated_at": card["updated_at"],
            "route": f"/runs/{card['run_id']}",
            "actions": [
                *(["continue"] if card["next_stage"] else []),
                *(["cancel"] if card["group"] in ("running", "waiting") else []),
                "rerun",
                *(["delete"] if card["deletable"] else []),
            ],
        }
        for card in cards
    ]
    return {
        "format": 2,
        "agent": {"words": words, "dot": dot},
        "blockers": found,
        "items": items,
        "truncated": truncated,
    }


def _what(action: str, run_ids: list[str]) -> str:
    """The request's name in messages: "delete run-1", or "delete 3 runs"."""

    return f"{action} {run_ids[0]}" if len(run_ids) == 1 else f"{action} {len(run_ids)} runs"


def distinct_items(items: list[str]) -> list[str]:
    """The run IDs given as `--item`, each at most once, in the order given."""

    for item in items:
        if items.count(item) > 1:
            raise Refused(f"--item {item} is given more than once; nothing ran.")
    return items


def each_run(run_ids: list[str], act: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """Runs `act(run_id)` for each run the user confirmed together, going on past a run the
    server refuses, and prints what happened to each: `{"item", "result"}` or `{"item",
    "error"}`. Refuses, with every reason, when every run was refused."""

    results: list[dict[str, Any]] = []
    for run_id in run_ids:
        try:
            results.append({"item": run_id, "result": act(run_id)})
        except Refused as refusal:
            results.append({"item": run_id, "error": str(refusal)})
    if all("error" in result for result in results):
        raise Refused("; ".join(f"{result['item']}: {result['error']}" for result in results))
    return {"format": 1, "results": results}


def delete_request(path: Path, run_id: str) -> dict[str, Any]:
    """The delete request the user confirms. It holds only what decides the request, so its
    fingerprint changes when the run does."""

    card = get_card(path, run_id)
    if card is None:
        raise Refused(f"There is no run {run_id} in {path}.")
    if not card["deletable"]:
        raise Refused(f"{run_id} is {card['status']}; cancel it in Monopole before deleting it.")
    request = {
        "action": "delete",
        "run_id": run_id,
        "title": card["title"],
        "status": card["label"],
        "created_at": card["created_at"],
        "run_database": str(path),
        "deletes": "The run, its saved judge calls, and its events. Its Scores in CES stay.",
    }
    return request


def delete(path: Path, run_ids: list[str], *, print_only: bool, expect: str | None) -> None:
    """Deletes the runs after one confirmation covering all of them; any run that can't be
    deleted refuses the whole request before anything is saved. A run that became active or
    disappeared after the confirmation stops the deletes there and says which runs went."""

    text = request_text("delete", [delete_request(path, run_id) for run_id in run_ids])
    what = _what("delete", run_ids)
    if not confirmed("delete", text, print_only=print_only, expect=expect, what=what):
        return
    store = RunStore(path)
    deleted: list[str] = []
    try:
        for run_id in run_ids:
            try:
                store.delete(run_id)
            except ValueError as exc:
                gone = f"Deleted {', '.join(deleted)}; " if deleted else ""
                raise Refused(
                    f"{gone}{run_id} wasn't deleted ({exc}), nor any run after it."
                ) from exc
            deleted.append(run_id)
    finally:
        store.close()
        if deleted:
            notify_runs_changed()
    print(f"Deleted {', '.join(run_ids)}.")


def run_tool(args: argparse.Namespace, settings: dict[str, Any]) -> None:
    """score, backfill, and monitor confirm first, since they write Scores or post alerts;
    insights only reads."""

    action = args.plugin_action
    if action == "insights":
        command, tables = tools.insights_command(args.kind)
        _print_json(tools.run(action, {"kind": args.kind}, command, tables))
        return
    if action == "score":
        command = tools.score_command(args.hours)
        recorded = {"hours": args.hours}
        writes = (
            f"Deterministic Scores for turns from the last {args.hours} hours that lack them, "
            "at most 100 turns"
        )
        extra: dict[str, Any] = {}
    elif action == "backfill":
        command = tools.backfill_command(args.start, args.end)
        recorded = {"start": args.start, "end": args.end}
        writes = "Every Scorer a turn, session, or subagent in the range lacks"
        extra = {}
    else:
        webhook = settings["alert_webhook"]
        command = tools.monitor_command(webhook)
        recorded = {}
        writes = "Nothing in CES; new alerts go to the log" + (
            " and are posted to the webhook" if webhook else ""
        )
        extra = {"webhook_host": urlparse(webhook).netloc if webhook else None}
    text = tools.request(action, recorded, writes, **extra)
    if confirmed(action, text, print_only=args.print_only, expect=args.expect, what=action):
        _print_json(tools.run(action, recorded, command))


def run_reflection(run_id: str) -> int:
    """TEMPORARY until reflection is ported to Rust: runs the reflection stage of a run the Rust
    daemon claimed, in this process, which the daemon starts in its own process group. The stage
    writes the run's progress, result, review, and status itself, as the Python server's executor
    did. SIGTERM, the daemon's cancel, sets the stage's cancel event."""

    import signal
    from pathlib import Path as _Path

    from weave_agent_signals import ces_commands
    from weave_agent_signals.api import _chat_client
    from weave_agent_signals.catalogs import build_model_catalog, build_rubric_catalog
    from weave_agent_signals.ces_client import CesClient, CesSession, ces_http
    from weave_agent_signals.patterns import coaching_digest
    from weave_agent_signals.runs.challenges.runtime import (
        create_challenge_runner,
        load_sandbox_runtime,
    )
    from weave_agent_signals.runs.promotion import TargetPromoter
    from weave_agent_signals.runs.service import RunService
    from weave_agent_signals.runs.stages.reflection import (
        ReflectionDependencies,
        run_reflection_stage,
    )
    from weave_agent_signals.runs.store import RunStatus
    from weave_agent_signals.runs.targets import load_target_registry

    registry = os.environ.get("TARGET_REGISTRY")
    runtime = os.environ.get("SMOLMACHINES_RUNTIME")
    if not registry or not runtime:
        raise ConfigurationError(
            "Reflection needs a target registry and a sandbox runtime; set them in Monopole's "
            "settings in Prompting Time"
        )
    entity, project = ces_commands.inference_project(
        os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_PROJECT")
    )
    catalogs: dict = {}

    def ces_factory() -> CesSession:
        settings = ces_commands.ces_settings()
        client = CesClient(settings[0], settings[1], http=ces_http(settings[0]))
        if settings not in catalogs:
            catalogs[settings] = client.ensure_catalog(settings[2])
        return CesSession(client, catalogs[settings])

    def model_client(descriptor):
        return _chat_client(descriptor.provider, entity=entity, project=project)

    registry_path = _Path(registry).expanduser()
    dependencies = ReflectionDependencies(
        store=RunStore(run_db_path()),
        ces_factory=ces_factory,
        adapter_factory=lambda: TargetPromoter(load_target_registry(registry_path)),
        writer_client_factory=model_client,
        evaluator_client_factory=model_client,
        coaching_digest=coaching_digest,
        challenge_runner=create_challenge_runner(
            load_sandbox_runtime(_Path(runtime).expanduser()), ces_factory=ces_factory
        ),
    )

    class _Inline:
        def submit(self, fn, *args):
            fn(*args)

    def unused_stage(*_args):
        raise RuntimeError("the Rust daemon runs scoring and judging")

    service = RunService(
        store=dependencies.store,
        build_model_catalog=build_model_catalog,
        build_rubric_catalog=build_rubric_catalog,
        discover_cohort=unused_stage,
        scoring_stage=unused_stage,
        judging_stage=unused_stage,
        reflection_stage=lambda run, config, cancel: run_reflection_stage(
            run, config, cancel, dependencies=dependencies
        ),
        executor=_Inline(),
    )

    def cancel(_signum, _frame):
        # RunService keeps each running stage's cancel event here.
        event = service._cancel_events.get(run_id)
        if event is not None:
            event.set()

    signal.signal(signal.SIGTERM, cancel)
    service.execute_stage(run_id, RunStatus.REFLECTING)
    return 0


def add_parser(subs: argparse._SubParsersAction) -> None:
    # Prompting Time blocks only the full --print and --expect spellings, so no plugin parser
    # may accept an abbreviation such as --exp or --pri.
    parser = subs.add_parser(
        "plugin",
        help="Actions Prompting Time runs for the Monopole plugin (JSON output)",
        allow_abbrev=False,
    )
    actions = parser.add_subparsers(dest="plugin_action", required=True)
    actions.add_parser("status", help="Prompting Time status format 2")
    runs = actions.add_parser("runs", help="The newest runs, as the plugin's page lists them")
    runs.add_argument("--limit", type=int, default=100)
    run = actions.add_parser("run", help="One run's detail")
    run.add_argument("--item", required=True, metavar="RUN_ID")
    # Delete takes one or more --item; several confirm once, together.
    remove = actions.add_parser("delete", help="Delete runs after Prompting Time's confirmation")
    remove.add_argument("--item", required=True, action="append", metavar="RUN_ID")
    add_confirm_flags(remove)
    reflect = actions.add_parser(
        "run-reflection", help="Run a claimed run's reflection stage (the Rust daemon runs this)"
    )
    reflect.add_argument("--item", required=True, metavar="RUN_ID")
    select = actions.add_parser("select-candidate", help="Select the proposal to review")
    select.add_argument("--candidate", required=True, metavar="CANDIDATE_ID")
    select.add_argument("--discard-draft", action="store_true")
    draft = actions.add_parser("save-draft", help="Save an edited draft of the proposal")
    draft.add_argument("contents", help="Each file's locator and its text, or null, as JSON")
    reset = actions.add_parser("reset-draft", help="Discard the edited draft")
    dismiss = actions.add_parser("dismiss", help="Dismiss the proposal")
    promote = actions.add_parser("promote", help="Write the proposal to the managed files")
    add_confirm_flags(promote)
    for decision in (select, draft, reset, dismiss, promote):
        decision.add_argument("--item", required=True, metavar="RUN_ID")
        decision.add_argument("--revision", required=True, type=int, help="The review revision")
    for decision in (draft, reset, promote):
        decision.add_argument("--draft-revision", help="The saved draft's revision, if any")
    actions.add_parser("providers", help="The last provider sign-in check and sign-in")
    actions.add_parser("check-providers", help="Check every provider's sign-in now")
    login = actions.add_parser("sign-in", help="Run a provider CLI's login command")
    login.add_argument("--item", required=True, choices=sorted(signin.COMMANDS))
    login.add_argument(
        "--device-auth",
        action="store_true",
        help="Codex only: sign in with a one-time code entered in any browser",
    )
    add_confirm_flags(login)
    code = actions.add_parser("sign-in-code", help="Type a pasted code into the waiting sign-in")
    code.add_argument("--item", required=True, choices=sorted(signin.COMMANDS))
    code.add_argument("--code", required=True)
    stop = actions.add_parser("sign-in-cancel", help="Stop the waiting sign-in")
    stop.add_argument("--item", required=True, choices=sorted(signin.COMMANDS))
    stage = actions.add_parser("stage-key", help="Hold an API key for the set-key that follows")
    stage.add_argument("--item", required=True, choices=keys.KEY_PROVIDERS)
    stage.add_argument("--key", required=True)
    key = actions.add_parser(
        "set-key", help="Check and save the held W&B or OpenAI API key, else one read from stdin"
    )
    key.add_argument("--item", required=True, choices=keys.KEY_PROVIDERS)
    score = actions.add_parser("score", help="Score recent turns, as `score` does")
    score.add_argument("--hours", type=int, choices=(24, 168), default=24)
    add_confirm_flags(score)
    backfill = actions.add_parser("backfill", help="Score a date range, as `backfill` does")
    backfill.add_argument("--start", required=True, metavar="YYYY-MM-DD")
    backfill.add_argument("--end", metavar="YYYY-MM-DD", help="The last day included")
    add_confirm_flags(backfill)
    monitor = actions.add_parser("monitor", help="Check for regressions now, as `monitor` does")
    add_confirm_flags(monitor)
    insights = actions.add_parser("insights", help="One of analyze's insight tables")
    insights.add_argument("--kind", required=True, choices=tools.INSIGHT_KINDS)
    actions.add_parser("tools", help="Each tool's last run")
    actions.add_parser("get-settings", help="The plugin's settings")
    save = actions.add_parser("save-settings", help="Check and save changed settings")
    save.add_argument("changes", help="The changed settings as one JSON object")
    for action_parser in actions.choices.values():
        action_parser.allow_abbrev = False


# Prompting Time's exit code for a confirmed request that changed: it previews again and asks.
REQUEST_CHANGED_EXIT = 13


def run_plugin_action(args: argparse.Namespace) -> int:
    """Runs one plugin action. A refusal prints its reason on stderr, which Prompting Time
    shows, and exits 1, or 13 when the request changed after the user confirmed it."""

    try:
        return _run(args)
    except Refused as refusal:
        print(refusal, file=sys.stderr)
        if isinstance(refusal, review.ReviewConflict):
            return review.REVIEW_CONFLICT_EXIT
        return REQUEST_CHANGED_EXIT if isinstance(refusal, RequestChanged) else 1


def _run(args: argparse.Namespace) -> int:
    settings = load_settings()
    apply_settings(settings)
    keys.apply_saved_keys()
    action = args.plugin_action
    if action == "status":
        keys.discard_stale_staged_keys()
        _print_json(status(run_db_path()))
    elif action == "runs":
        if args.limit < 1:
            raise ConfigurationError("--limit must be at least 1")
        cards, truncated = list_cards(run_db_path(), args.limit)
        _print_json({"format": 1, "runs": cards, "truncated": truncated})
    elif action == "run":
        detail = run_page(run_db_path(), args.item)
        if detail is None:
            raise Refused(f"There is no run {args.item}.")
        view = fit_run_view(detail)
        if view is None:
            raise Refused(f"{args.item} is too large to show here.")
        _print_json({"format": 1, "run": view})
    elif action == "delete":
        run_ids = distinct_items(args.item)
        delete(run_db_path(), run_ids, print_only=args.print_only, expect=args.expect)
    elif action == "run-reflection":
        return run_reflection(args.item)
    elif action in ("select-candidate", "save-draft", "reset-draft", "dismiss"):
        _print_json(review.decide(action, args.item, args))
        notify_runs_changed()
    elif action == "promote":
        try:
            review.promote(args.item, args)
        finally:
            if not args.print_only:
                notify_runs_changed()
    elif action == "providers":
        _print_json({**providers.last_check(), "sign_in": signin.current()})
    elif action == "check-providers":
        _print_json(providers.check_providers())
    elif action == "sign-in":
        text = signin.sign_in_request(args.item, args.device_auth)
        what = f"sign in to {providers.PROVIDER_TITLES[args.item]}"
        if confirmed("sign-in", text, print_only=args.print_only, expect=args.expect, what=what):
            _print_json(signin.sign_in(args.item, device_auth=args.device_auth))
    elif action == "sign-in-code":
        _print_json(signin.send_code(args.item, args.code))
    elif action == "sign-in-cancel":
        _print_json(signin.cancel(args.item))
    elif action == "stage-key":
        _print_json(keys.stage_key(args.item, args.key))
    elif action == "set-key":
        _print_json(keys.set_key(args.item, keys.take_key(args.item)))
    elif action in ("score", "backfill", "monitor", "insights"):
        run_tool(args, settings)
    elif action == "tools":
        _print_json(tools.last_runs())
    elif action == "get-settings":
        _print_json(settings)
    elif action == "save-settings":
        _print_json(save_settings(args.changes))
    return 0
