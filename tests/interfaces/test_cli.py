from __future__ import annotations

import argparse
import re
from contextlib import nullcontext
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from weave_agent_signals import cli
from weave_agent_signals.catalogs import build_model_catalog
from weave_agent_signals.ces_commands import Insights
from weave_agent_signals.ces_queries import DatasetWithoutDay, Group
from weave_agent_signals.patterns import ConfigStats, SessionSuccess
from weave_agent_signals.runs.bundles import bundle_from_content_map
from weave_agent_signals.stats import Stat


def test_judge_parser_accepts_ordered_explicit_panel():
    args = cli.build_parser().parse_args(
        [
            "judge",
            "--judge-model",
            "claude:claude-sonnet-5",
            "--judge-model",
            "devin:claude-opus-5-5-medium",
        ]
    )

    assert args.judge_models == [
        "claude:claude-sonnet-5",
        "devin:claude-opus-5-5-medium",
    ]


def test_reflect_parser_exposes_explicit_evaluator_and_rejects_zero_budget():
    args = cli.build_parser().parse_args(
        [
            "reflect",
            "--target-registry",
            "targets.json",
            "--proposal-evaluator-model",
            "gpt-4o",
        ]
    )
    assert args.proposal_evaluator_model == "gpt-4o"

    with pytest.raises(SystemExit, match="2"):
        cli.build_parser().parse_args(
            [
                "reflect",
                "--target-registry",
                "targets.json",
                "--candidate-budget",
                "0",
            ]
        )


def test_serve_defaults_to_the_local_trust_boundary():
    args = cli.build_parser().parse_args(
        [
            "serve",
            "--target-registry",
            "targets.json",
            "--sandbox-runtime",
            "runtime.json",
        ]
    )

    assert args.host == "127.0.0.1"


def test_reflection_model_defaults_come_from_the_unified_catalog(monkeypatch):
    catalog = build_model_catalog(which=lambda _executable: "/bin/fake")
    monkeypatch.setattr(cli, "build_model_catalog", lambda: catalog)
    args = argparse.Namespace(
        model=None,
        proposal_evaluator_model=None,
    )

    writer, evaluator = cli._resolve_reflection_models(args)

    assert writer.id == catalog.recommended_proposal_model
    assert evaluator.id == catalog.proposal_evaluator_preferences[0]


def test_standalone_reflect_stops_before_local_or_model_setup_for_audit_only_feedback(
    tmp_path,
    monkeypatch,
    capsys,
):
    feedback = [
        {
            "feedback_type": "weave_agent_signals.judge.verification",
            "payload": {
                "rating": 0.2,
                "granularity": "turn",
                "details": {"evaluation_unit": "episode"},
            },
        }
    ]

    monkeypatch.setattr(cli.ces_commands, "read_scores", lambda _args: feedback)
    monkeypatch.setattr(
        cli,
        "load_target_registry",
        lambda _path: pytest.fail("audit-only feedback must stop before target setup"),
    )
    monkeypatch.setattr(
        cli,
        "_make_model_client",
        lambda *_args: pytest.fail("audit-only feedback must not open model clients"),
    )

    rc = cli.cmd_reflect(
        argparse.Namespace(
            entity="entity",
            project="project",
            limit=10,
            target_registry=str(tmp_path / "targets.json"),
            model="codex:gpt-5.6-sol",
            proposal_evaluator_model="claude:claude-sonnet-5",
            candidate_budget=3,
        )
    )

    assert rc == 0
    assert "No eligible scored feedback found" in capsys.readouterr().out


def test_standalone_reflect_always_infers_with_resolved_roles_and_only_prints_diff(
    tmp_path,
    monkeypatch,
    capsys,
):
    catalog = build_model_catalog(which=lambda _executable: "/bin/fake")
    baseline = bundle_from_content_map({"CLAUDE.md": "before\n"})
    proposed = bundle_from_content_map({"CLAUDE.md": "after\n"})
    candidate = SimpleNamespace(
        candidate_id="candidate-1",
        bundle=proposed,
        score=0.8,
        score_delta=0.2,
        resolved_writer_model="gpt-5.6-sol",
    )
    result = SimpleNamespace(
        baseline=baseline,
        baseline_score=0.6,
        candidates=(candidate,),
        recommended_candidate_id=candidate.candidate_id,
        baseline_won=False,
    )
    feedback = [
        {
            "feedback_type": "weave_agent_signals.outcome.test",
            "payload": {"rating": 0.5},
        },
        {
            "feedback_type": "weave_agent_signals.judge.verification",
            "payload": {
                "rating": 0.2,
                "granularity": "turn",
                "details": {"evaluation_unit": "episode"},
            },
        },
    ]
    adapter = MagicMock()
    adapter.capture.return_value = baseline
    reflect = MagicMock(return_value=result)

    monkeypatch.setattr(cli.ces_commands, "read_scores", lambda _args: feedback)
    monkeypatch.setattr(cli, "load_target_registry", lambda _path: object())
    monkeypatch.setattr(cli, "TargetPromoter", lambda _registry: adapter)
    monkeypatch.setattr(cli, "build_model_catalog", lambda: catalog)
    monkeypatch.setattr(cli, "coaching_digest", lambda _feedback: "coaching")
    monkeypatch.setattr(cli, "_make_model_client", lambda _args, _model: nullcontext(object()))
    monkeypatch.setattr(cli, "run_reflection", reflect)

    rc = cli.cmd_reflect(
        argparse.Namespace(
            entity="entity",
            project="project",
            limit=10,
            target_registry=str(tmp_path / "targets.json"),
            model="codex:gpt-5.6-sol",
            proposal_evaluator_model="claude:claude-sonnet-5",
            candidate_budget=3,
        )
    )

    assert rc == 0
    call = reflect.call_args.kwargs
    assert call["feedback"] == [
        {
            "feedback_type": "weave_agent_signals.outcome.test",
            "payload": {"rating": 0.5},
        }
    ]
    assert call["baseline"] is baseline
    assert call["requested_writer"].id == "codex:gpt-5.6-sol"
    assert call["requested_evaluator"].id == "claude:claude-sonnet-5"
    assert call["resolve_locator"] == adapter.resolve_locator
    assert call["scope_policy"] == adapter.contract_manifest.return_value
    output = capsys.readouterr().out
    assert "proposal_writer=codex:gpt-5.6-sol" in output
    assert "proposal_evaluator=claude:claude-sonnet-5" in output
    assert "--- A/CLAUDE.md" in output
    assert "+++ B/CLAUDE.md" in output
    assert "preview-only" in output


def test_bundle_diff_separates_multiple_files_without_trailing_newlines():
    past = bundle_from_content_map({"CLAUDE.md": "before", ".claude/skills/review.md": "old"})
    proposed = bundle_from_content_map({"CLAUDE.md": "after", ".claude/skills/review.md": "new"})

    rendered = cli._render_bundle_diff(past, proposed)

    assert "-old\n+new\n--- A/CLAUDE.md" in rendered
    assert "-before\n+after\n" in rendered


def test_cli_help_lists_current_commands():
    parser = cli.build_parser()
    help_text = parser.format_help()

    for command in ("score", "backfill", "judge", "inspect", "monitor", "reflect"):
        assert command in help_text


@pytest.mark.parametrize("command", ["judge", "reflect"])
def test_model_help_describes_catalog_selection(command, capsys):
    with pytest.raises(SystemExit, match="0"):
        cli.build_parser().parse_args([command, "--help"])

    output = capsys.readouterr().out
    assert "model ID" in output
    assert "custom URL" not in output


def _no_stats(**_kwargs):
    pytest.fail("an insight flag alone reads no Score analysis")


def _no_insights(**_kwargs):
    pytest.fail("no insight was asked for")


def _fake_reads(monkeypatch, stats=_no_stats, insights=_no_insights):
    """Stand in for the run's CES reads: `stats` and `insights` answer AnalysisReads' methods."""
    reads = SimpleNamespace(stats=stats, insights=insights)
    monkeypatch.setattr(cli.ces_commands, "analysis_reads", lambda *_args: nullcontext(reads))


def _analysis(monkeypatch, records, insights=_no_insights):
    stats = ConfigStats(
        {"v1": {"outcome.test": Stat(3, 1.0, True)}, "v2": {"outcome.test": Stat(1, 0.0, True)}},
        {"v1": 3, "v2": 1},
    )
    asked = []

    def read_stats(*, feedback: bool, success: bool = False, trends: bool = False):
        asked.append(feedback)
        return stats, records if feedback else []

    _fake_reads(monkeypatch, read_stats, insights)
    return asked


def test_analyze_ab_reads_only_query_stats(monkeypatch, capsys):
    asked = _analysis(monkeypatch, [])

    assert cli.main(["analyze", "--ab"]) == 0

    out = capsys.readouterr().out
    assert asked == [False]
    assert "Config: v1  (3 evaluated targets)" in out
    assert "outcome.test" in out and "100% pass  (n=3" in out


def test_analyze_trends_report_turn_scorers_without_enough_history(monkeypatch, capsys):
    # outcome.build's turns all fall in the 7 days ending on its latest, Jul 9.
    rise = {date(2026, 7, 1): Stat(3, 0.0, True), date(2026, 7, 9): Stat(3, 1.0, True)}
    recent = {date(2026, 7, 3): Stat(3, 0.0, True), date(2026, 7, 9): Stat(3, 1.0, True)}
    asked = []

    def read_stats(*, feedback, success=False, trends=False):
        asked.append((feedback, trends))
        days = {"implicit.completion": rise}
        turn_days = {"outcome.test": rise, "outcome.build": recent}
        return ConfigStats({"v1": {}}, {}, days=days, turn_days=turn_days), []

    _fake_reads(monkeypatch, read_stats)

    assert cli.main(["analyze", "--trends"]) == 0

    out = capsys.readouterr().out
    assert asked == [(False, True)]
    assert "outcome.test" in out and "implicit.completion" in out and "(+1.00, n=6)" in out
    assert "outcome.build                         not enough history for a trend yet" in out


def test_analyze_says_how_to_fix_a_dataset_without_a_day_field(monkeypatch, capsys):
    def read_stats(**_kwargs):
        raise DatasetWithoutDay("This Dataset predates weave-agent-adapter's `day` field.")

    _fake_reads(monkeypatch, read_stats)

    assert cli.main(["analyze", "--trends"]) == 2
    assert "This Dataset predates" in capsys.readouterr().err


def test_analyze_digest_summarizes_query_stats_with_raw_examples(monkeypatch, capsys):
    asked = _analysis(
        monkeypatch, [{"feedback_type": "weave_agent_signals.efficiency", "payload": {"rating": 1}}]
    )

    assert cli.main(["analyze"]) == 0

    out = capsys.readouterr().out
    assert asked == [True]
    assert "**outcome.test**: 75% pass rate (n=4" in out
    assert "efficiency" not in out  # raw Scores feed only examples and trends
    assert "## A/B Comparison" in out


def _insights(monkeypatch, **found):
    asked = []

    def read_insights(*, subagents, judges, segments):
        asked.append((subagents, judges, segments))
        return Insights(found.get("subagents"), found.get("judge_tables"), found.get("segments"))

    _fake_reads(monkeypatch, insights=read_insights)
    return asked


TESTS_PASSED = "outcome.session_tests_passed"


def _depths(targets, rates=None):
    """{depth: Group} with each depth's targets and its tests-passed Stat."""
    return {
        depth: Group(
            (None, depth),
            n,
            {} if rates is None or depth not in rates else {TESTS_PASSED: rates[depth]},
        )
        for depth, n in targets.items()
    }


def _rows(out: str) -> list[list[str]]:
    """Each printed table line as its cells: columns are at least two spaces apart."""

    return [re.split(r"\s{2,}", line.strip()) for line in out.splitlines() if line.strip()]


def test_analyze_subagents_reports_counts_and_compares_outcome_rates(monkeypatch, capsys):
    found = {
        # 35 of 50 sessions passed; subagents at depth 1 and 2 pool to 12 of 30.
        "v1": _depths(
            {0: 60, 1: 30, 2: 5},
            {0: Stat(50, 0.7, True), 1: Stat(25, 0.4, True), 2: Stat(5, 0.4, True)},
        ),
        "v2": _depths({0: 5}),
    }
    asked = _insights(monkeypatch, subagents=found)

    assert cli.main(["analyze", "--subagents"]) == 0

    out = capsys.readouterr().out
    assert asked == [(True, False, None)]
    rows = _rows(out)
    assert ["v1", "60", "35", "0.58"] in rows
    assert ["v2", "5", "0", "0.00"] in rows
    assert [
        "v1",
        TESTS_PASSED,
        "70% (n=50)",
        "40% (n=30)",
        "-0.30",
        "-0.49 to -0.08",
        "yes",
    ] in rows


def test_analyze_summary_shows_success_rate_and_spend_per_success(monkeypatch, capsys):
    found = {
        "v1": SessionSuccess(
            3, 2, 5, {"measure.tokens": 11000.0, "measure.turns": 32.0, "measure.duration_s": 900.0}
        ),
        "v2": SessionSuccess(0, 0, 4, {}),
        "v3": SessionSuccess(0, 2, 0, {"measure.tokens": 10.0}),
    }

    def read_stats(*, feedback, success=False, trends=False):
        stats = ConfigStats({"v1": {"outcome.test": Stat(3, 1.0, True)}}, {"v1": 3})
        return replace(stats, success=found if success else None), []

    _fake_reads(monkeypatch, read_stats)

    assert cli.main(["analyze", "--ab"]) == 0

    out = capsys.readouterr().out
    assert "Config: v1  success 60% (3 of 5, CI 23%–88%)  no test run: 5" in out
    assert "    per success: 3,667 tokens, 10.7 turns, 300 s" in out
    assert "Config: v2  no session ran tests (4 sessions)" in out
    assert "Config: v3  success 0% (0 of 2" in out and "per success: no success yet" in out


def test_analyze_judges_reports_agreement_and_the_gap(monkeypatch, capsys):
    tables = [
        (
            "judge.verification.panel-abc",
            "implicit.completion",
            {(True, 0.75): 6, (True, 0.25): 2, (False, 0.25): 3, (False, 0.75): 1},
        ),
        ("judge.verification.panel-abc", "judge.verification.panel-new", {}),
    ]
    _insights(monkeypatch, judge_tables=tables)

    assert cli.main(["analyze", "--judges"]) == 0

    rows = _rows(capsys.readouterr().out)
    judge = "judge.verification.panel-abc"
    assert [
        judge, "implicit.completion", "12", "75% (47%–91%)", "0.62", "0.38",
        "+0.25 (-0.04 to +0.54)",
    ] in rows  # fmt: skip
    # A pair no session rated both ways has no numbers.
    assert [judge, "judge.verification.panel-new", "0", "—", "—", "—", "—"] in rows


def test_analyze_segments_reports_only_segments_with_enough_sessions(monkeypatch, capsys):
    completion = "implicit.completion"
    segments = {
        ("v1", "main"): {completion: Stat(70, 56 / 70, True)},
        ("v1", "dev"): {completion: Stat(80, 48 / 80, True)},
        ("v1", "tiny"): {completion: Stat(3, 1.0, True)},
    }
    asked = _insights(monkeypatch, segments=segments)

    assert cli.main(["analyze", "--segments", "git_branch"]) == 0

    out = capsys.readouterr().out
    assert asked == [(False, False, "git_branch")]
    assert "Segments by git_branch" in out
    # The 3 "tiny" sessions join the rest of v1 but get no line of their own.
    main_row = next(row for row in _rows(out) if row[:3] == ["v1", "main", "implicit.completion"])
    assert main_row[3:5] == ["80% (n=70)", "61% (n=83)"] and main_row[-1] == "yes"
    assert "tiny" not in out


def test_analyze_segments_says_when_no_session_has_the_field(monkeypatch, capsys):
    segments = {("v1", None): {"implicit.completion": Stat(70, 0.8, True)}}
    asked = _insights(monkeypatch, segments=segments)

    assert cli.main(["analyze", "--segments"]) == 0

    assert asked == [(False, False, "repo")]
    assert "No scored session has a dim.repo Score yet" in capsys.readouterr().out


def test_analyze_with_an_insight_and_ab_reads_both(monkeypatch, capsys):
    asked = _analysis(
        monkeypatch, [], insights=lambda **_: Insights({"v1": _depths({0: 1})}, None, None)
    )

    assert cli.main(["analyze", "--ab", "--subagents"]) == 0

    out = capsys.readouterr().out
    assert asked == [False]
    assert "A/B Leaderboard" in out and ["v1", "1", "0", "0.00"] in _rows(out)
    assert "# Coaching Digest" not in out


def test_missing_ces_settings_are_a_configuration_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("WEAVE_AGENT_ADAPTER_EVALUATIONS_STATE", str(tmp_path / "missing.json"))
    for name in ("SCOPE_REF", "DATASET_ID"):
        monkeypatch.delenv(f"WEAVE_AGENT_SIGNALS_CES_{name}", raising=False)

    assert cli.main(["analyze"]) == 2
    assert "Configuration error: CES needs --ces-scope-ref" in capsys.readouterr().err


def test_an_unrelated_runtime_error_is_not_labeled_a_configuration_error(monkeypatch, capsys):
    def read_stats(**_kwargs):
        raise RuntimeError("Pinned turn cohort sessions are missing: s1")

    _fake_reads(monkeypatch, read_stats)

    assert cli.main(["analyze", "--ab"]) == 1
    err = capsys.readouterr().err
    assert "Error: Pinned turn cohort sessions are missing" in err
    assert "Configuration error" not in err
