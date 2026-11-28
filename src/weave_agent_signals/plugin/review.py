"""Proposal review and promotion as plugin actions.

Review decisions run in the action's own process over `ReviewService` and `TargetPromoter`, the
same services the run stages use: every change names the review revision it read
(`--revision`, and `--draft-revision` while an edited draft is saved), and the run store's
compare-and-swap refuses it when the review moved on. Such a conflict exits REVIEW_CONFLICT_EXIT,
so the page reads the run again and asks once more. Promotion confirms first: its request lists
each file it writes with a diff from the evaluated baseline, after a drift check over the whole
managed scope.
"""

from __future__ import annotations

import difflib
import json
import os
from collections.abc import Callable
from typing import Any, TypeVar

from weave_agent_signals.models import ConfigurationError
from weave_agent_signals.plugin.confirm import Refused, confirmed, request_text
from weave_agent_signals.plugin.settings import run_db_path
from weave_agent_signals.runs import bundles
from weave_agent_signals.runs.promotion import PromotionError, TargetPromoter
from weave_agent_signals.runs.review import (
    ReviewConflictError,
    ReviewOperationError,
    ReviewService,
    ReviewServiceError,
)
from weave_agent_signals.runs.store import Run, RunStore
from weave_agent_signals.runs.targets import load_target_registry

T = TypeVar("T")

# The review changed after the page read it: the page reads the run again and asks again.
REVIEW_CONFLICT_EXIT = 10


class ReviewConflict(Refused):
    """A review decision lost the compare-and-swap on the review's revision."""


def promoter() -> TargetPromoter:
    """The managed files from the target registry in Monopole's settings. A missing or invalid
    registry raises PromotionError, which the drift check reports as a stale review."""

    path = os.environ.get("TARGET_REGISTRY")
    if not path:
        raise PromotionError("No target registry is set in Monopole's settings")
    try:
        return TargetPromoter(load_target_registry(path))
    except (OSError, ValueError) as exc:
        raise PromotionError(f"The target registry {path} can't be read: {exc}") from exc


def review_service(store: RunStore) -> ReviewService:
    return ReviewService(store=store, adapter_factory=promoter)


def with_drift(store: RunStore, run: Run) -> Run:
    """`run` with a pending review's live drift check: `stale`, `changed_targets`, and, when the
    managed files no longer match the evaluated baseline, `current` and `stale_reason`."""

    return review_service(store).overlay(run)


def _call(operation: Callable[[], T]) -> T:
    try:
        return operation()
    except ReviewConflictError as error:
        raise ReviewConflict(f"{error}. Read the run again and retry.") from error
    except ReviewOperationError as error:
        manual = error.context.get("manual_inspection_required")
        changed = error.context.get("changed_targets") or []
        note = f" Check these files by hand: {', '.join(changed)}." if manual and changed else ""
        raise Refused(f"{error}.{note}") from error
    except ReviewServiceError as error:
        raise Refused(str(error)) from error


def _result(run: Run) -> dict[str, Any]:
    return {
        "format": 1,
        "run_id": run.run_id,
        "revision": run.reflection_review_revision,
        "review": run.reflection_review,
    }


def decide(action: str, run_id: str, args: Any) -> dict[str, Any]:
    """select-candidate, save-draft, reset-draft, or dismiss, each one compare-and-swap on the
    review's revision."""

    store = RunStore(run_db_path())
    try:
        service = review_service(store)
        if action == "select-candidate":
            run = _call(
                lambda: service.select_candidate(
                    run_id,
                    candidate_id=args.candidate,
                    expected_revision=args.revision,
                    discard_draft=args.discard_draft,
                )
            )
        elif action == "save-draft":
            contents = _contents(args.contents)
            run = _call(
                lambda: service.save_draft(
                    run_id,
                    contents=contents,
                    expected_revision=args.revision,
                    expected_draft_revision=args.draft_revision,
                )
            )
        elif action == "reset-draft":
            run = _call(
                lambda: service.reset_draft(
                    run_id,
                    expected_revision=args.revision,
                    expected_draft_revision=args.draft_revision,
                )
            )
        else:
            run = _call(lambda: service.dismiss(run_id, expected_revision=args.revision))
    finally:
        store.close()
    return _result(run)


def _contents(text: str) -> dict[str, str | None]:
    try:
        contents = json.loads(text)
    except ValueError as exc:
        raise ConfigurationError(f"the draft is not JSON: {exc}") from exc
    if not isinstance(contents, dict) or not all(
        isinstance(value, str) or value is None for value in contents.values()
    ):
        raise ConfigurationError("the draft must map each file's locator to its text or null")
    return contents


def _diff(action: bundles.PromotionAction) -> str:
    before = action.before.content if action.before.exists else ""
    lines = difflib.unified_diff(
        (before or "").splitlines(keepends=True),
        (action.after.content or "").splitlines(keepends=True),
        fromfile=action.locator if action.before.exists else "/dev/null",
        tofile=action.locator,
    )
    return "".join(lines)


def promote(run_id: str, args: Any) -> None:
    """Promote the pending review's selected proposal, or its saved edited draft, after the
    user confirms the files it writes. Confirming also acknowledges what the request's `warnings`
    list: an edited draft that no evaluator scored, or a proposal the A/B check didn't verify.
    The promotion ID is derived from the confirmed decision, so a retry of a promotion that
    already committed replays it instead of writing again."""

    store = RunStore(run_db_path())
    try:
        service = review_service(store)
        plan = _call(
            lambda: service.plan_promotion(
                run_id,
                expected_revision=args.revision,
                expected_draft_revision=args.draft_revision,
            )
        )
        warnings = []
        if plan.edited:
            warnings.append("The edited draft was not scored by the evaluator.")
        if not plan.sandbox_verified:
            warnings.append("The proposal did not pass the A/B check in the sandbox.")
        actions = bundles.compare_bundles(plan.past, plan.promoted).actions
        request = {
            "action": "promote",
            "run_id": run_id,
            "review_revision": args.revision,
            "promotes": "edited draft" if plan.edited else f"proposal {plan.candidate_id}",
            "draft_revision": args.draft_revision,
            "warnings": warnings,
            "files": [
                {"locator": item.locator, "action": item.action, "diff": _diff(item)}
                for item in actions
            ],
            "writes": "Each file is written whole and on its own; a file that fails leaves the "
            "files already written in place.",
        }
        text = request_text("promote", [request])
        if not confirmed(
            "promote",
            text,
            print_only=args.print_only,
            expect=args.expect,
            what=f"promote {run_id}",
        ):
            return
        draft = args.draft_revision or "evaluated"
        run = _call(
            lambda: service.promote(
                run_id,
                promotion_id=f"plugin:{run_id}:{args.revision}:{draft}",
                expected_revision=args.revision,
                expected_draft_revision=args.draft_revision,
                acknowledge_unevaluated=plan.edited,
                acknowledge_unverified=not plan.sandbox_verified,
            )
        )
    finally:
        store.close()
    print(json.dumps(_result(run), ensure_ascii=False))
