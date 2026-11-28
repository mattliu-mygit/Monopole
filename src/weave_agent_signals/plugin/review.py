"""The live drift check the Python run view shows for a pending review. Review decisions and
promotion are Rust plugin actions (crates/monopole/src/review.rs).
"""

from __future__ import annotations

import os

from weave_agent_signals.runs.promotion import PromotionError, TargetPromoter
from weave_agent_signals.runs.review import ReviewService
from weave_agent_signals.runs.store import Run, RunStore
from weave_agent_signals.runs.targets import load_target_registry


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
