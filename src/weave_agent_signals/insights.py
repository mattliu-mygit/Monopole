"""`analyze`'s opt-in insights as tables of formatted cells, which the CLI prints and the
plugin's Tools page shows: one formatter for both."""

from __future__ import annotations

from typing import Any

from weave_agent_signals.ces_commands import Insights
from weave_agent_signals.patterns import (
    MIN_SEGMENT_SESSIONS,
    agreement,
    segment_gaps,
    subagent_gaps,
)
from weave_agent_signals.stats import excludes_zero


def _interval(ci: tuple[float, float] | None) -> str:
    return "—" if ci is None else f"{ci[0]:+.2f} to {ci[1]:+.2f}"


def _rate(mean: float, binary: bool) -> str:
    return f"{mean:.0%}" if binary else f"{mean:.2f}"


def insight_report(
    found: Insights, segments_field: str | None
) -> tuple[list[dict[str, Any]], list[str]]:
    """The insights `found` holds as tables of formatted cells, and a note for each asked-for
    insight with nothing to show. `analyze` prints both with `render`, and the plugin's Tools
    page shows the tables, or the text when there are none."""

    tables: list[dict[str, Any]] = []
    notes: list[str] = []
    if found.subagents is not None and not found.subagents:
        notes.append("No Trajectories found.")
    if found.judge_tables is not None and not found.judge_tables:
        notes.append("No judge panel Scorers found.")
    if found.segments is not None:
        if not found.segments:
            notes.append("No scored sessions found.")
        elif all(value is None for _, value in found.segments):
            notes.append(
                f"No scored session has a dim.{segments_field} Score yet; `backfill` writes it."
            )
        elif not segment_gaps(found.segments):
            notes.append(
                f"No segment has enough sessions on both sides (at least {MIN_SEGMENT_SESSIONS} "
                "rated sessions each)."
            )
    if found.subagents:
        counts, gaps = [], []
        for config, depths in sorted(found.subagents.items()):
            sessions = depths[0].targets if 0 in depths else 0
            subagents = sum(group.targets for depth, group in depths.items() if depth > 0)
            per_session = f"{subagents / sessions:.2f}" if sessions else "—"
            counts.append([config, str(sessions), str(subagents), per_session])
            for g in subagent_gaps({depth: group.stats for depth, group in depths.items()}):
                gaps.append(
                    [
                        config,
                        g["scorer"],
                        f"{_rate(g['session_mean'], g['binary'])} (n={g['session_count']})",
                        f"{_rate(g['subagent_mean'], g['binary'])} (n={g['subagent_count']})",
                        f"{g['delta']:+.2f}",
                        _interval(g["difference_ci"]),
                        "yes" if g["significant"] else "",
                    ]
                )
        tables.append(
            {
                "title": "Sessions and subagents by config",
                "columns": ["Config", "Sessions", "Subagents", "Per session"],
                "rows": counts,
            }
        )
        if gaps:
            tables.append(
                {
                    "title": "Outcomes in sessions vs subagents",
                    "columns": [
                        "Config",
                        "Scorer",
                        "Sessions",
                        "Subagents",
                        "Difference",
                        "95% interval",
                        "Significant",
                    ],
                    "rows": gaps,
                }
            )
    if found.judge_tables:
        rows = []
        for item in (agreement(*table) for table in found.judge_tables):
            agree = when_passes = when_fails = gap = "—"
            significant = ""
            if item.count:
                lo, hi = item.ci
                agree = f"{item.agree / item.count:.0%} ({lo:.0%}–{hi:.0%})"
            if item.passing is not None and item.failing is not None:
                when_passes, when_fails = f"{item.passing.mean:.2f}", f"{item.failing.mean:.2f}"
                gap = f"{item.passing.mean - item.failing.mean:+.2f} ({_interval(item.gap_ci)})"
                significant = "yes" if excludes_zero(item.gap_ci) else ""
            rows.append(
                [
                    item.judge,
                    item.reference,
                    str(item.count),
                    agree,
                    when_passes,
                    when_fails,
                    gap,
                    significant,
                ]
            )
        tables.append(
            {
                "title": "Judge agreement",
                "columns": [
                    "Judge",
                    "Reference",
                    "Sessions",
                    "Agree (95% interval)",
                    "Judge mean, reference passes",
                    "Judge mean, reference fails",
                    "Gap (95% interval)",
                    "Significant",
                ],
                "rows": rows,
            }
        )
    if found.segments:
        rows = [
            [
                g["config"],
                "unknown" if g["segment"] is None else str(g["segment"]),
                g["scorer"],
                f"{_rate(g['mean'], g['binary'])} (n={g['sample_count']})",
                f"{_rate(g['rest_mean'], g['binary'])} (n={g['rest_sample_count']})",
                f"{g['delta']:+.2f}",
                _interval(g["difference_ci"]),
                "yes" if g["significant"] else "",
            ]
            for g in segment_gaps(found.segments)
        ]
        if rows:
            tables.append(
                {
                    "title": f"Segments by {segments_field}, each against the rest of its config",
                    "columns": [
                        "Config",
                        str(segments_field).capitalize(),
                        "Scorer",
                        "Segment",
                        "Rest",
                        "Difference",
                        "95% interval",
                        "Significant",
                    ],
                    "rows": rows,
                }
            )
    return tables, notes


def render(tables: list[dict[str, Any]], notes: list[str]) -> str:
    """The tables as aligned text, after the notes."""

    lines = list(notes)
    for table in tables:
        rows = [table["columns"], *table["rows"]]
        widths = [max(len(row[index]) for row in rows) for index in range(len(table["columns"]))]
        lines += ["", table["title"]]
        for row in rows:
            lines.append("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    return "\n".join(lines).strip("\n")
