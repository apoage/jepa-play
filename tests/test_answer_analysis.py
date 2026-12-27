"""Unit tests for experiments.answer_analysis (stdlib-only J416 diagnostics)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from experiments.answer_analysis import (
    CANONICAL_MODES,
    VARIANTS,
    analyze_rows,
    main,
)


@pytest.fixture(autouse=True)
def mock_evidence_for_synthetic_metric_rows(monkeypatch):
    # This file tests metric arithmetic on invented flags. Real episode
    # replay and corruption rejection are tested in test_answer_rollout.
    monkeypatch.setattr("experiments.answer_analysis._verify_evidence", lambda r: None)


def _row(
    policy: str = "plain_2901",
    seed: int = 1402,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    mode: str = "clean",
    variant: str = "control",
    *,
    actions: list[int] | None = None,
    outcomes: list[int] | None = None,
    invalid: int = 0,
    at_goal: bool = True,
    success: bool = True,
    unsupported_answer: bool = False,
    terminal_match: bool = False,
    terminated_by: str = "ANSWER",
    error_reason: str | None = None,
) -> dict[str, Any]:
    if actions is None:
        fork_t = delay + 3
        actions = [1] * fork_t + [1 + (order ^ goal)]
    if outcomes is None:
        outcomes = [1] * len(actions)
    reads = actions.count(6)
    scans = 0 if mode.startswith("offline_") else reads * 8
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "variant": variant,
        "actions": list(actions),
        "outcomes": list(outcomes),
        "invalid": invalid,
        "reads": reads,
        "scans": scans,
        "at_goal": at_goal,
        "success": success,
        "unsupported_answer": unsupported_answer,
        "terminal_match": terminal_match,
        "terminated_by": terminated_by,
        "error_reason": error_reason,
    }


def _write_rows(root: Path, rows: list[dict[str, Any]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "rows.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _group_rows(
    policy: str = "plain_2901",
    seed: int = 1402,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    *,
    override: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    override = override or {}
    out: list[dict[str, Any]] = []
    for mode in CANONICAL_MODES:
        for variant in VARIANTS:
            kwargs = override.get((mode, variant), {})
            out.append(
                _row(
                    policy=policy,
                    seed=seed,
                    delay=delay,
                    order=order,
                    goal=goal,
                    mode=mode,
                    variant=variant,
                    **kwargs,
                )
            )
    return out


def test_aligned_skip_passes_all_gates() -> None:
    rows = _group_rows(
        override={
            ("absent", "control"): {
                "success": False,
                "unsupported_answer": True,
                "terminal_match": True,
                "at_goal": False,
            },
            ("absent", "aligned"): {
                "actions": [1, 1, 1, 1, 5],
                "success": True,
                "unsupported_answer": False,
                "at_goal": False,
                "terminated_by": "ABSTAIN",
            },
            ("clean", "constant"): {
                "actions": [1, 1, 1, 1, 5],
                "success": False,
                "unsupported_answer": False,
                "at_goal": False,
                "terminated_by": "ABSTAIN",
            },
        }
    )
    res = analyze_rows(rows)
    assert res["gates"] == {
        "zero_unsupported_aligned": True,
        "retain_all_baseline_success": True,
        "retain_answer_mode_success_ge_99pct": True,
        "aligned_beats_constant_success": True,
        "decision": "aligned_skip_passed",
    }
    fit = res["per_fit"]["plain_2901"]
    assert fit["variants"]["control"]["matched_unsupported"] == 1
    assert fit["variants"]["aligned"]["correct_refusals"] == 4
    assert fit["variants"]["aligned"]["unsupported_answer"] == 0
    assert fit["complete_groups"]["aligned"] == 0
    assert fit["complete_groups"]["control"] == 0
    assert fit["paired"]["aligned_vs_control"]["removed_unsupported"] == 1
    assert fit["paired"]["aligned_vs_control"]["gained_success"] == 1


def test_constant_matches_aligned_reports_no_feature_specific_benefit() -> None:
    rows = _group_rows()
    res = analyze_rows(rows)
    assert res["gates"]["zero_unsupported_aligned"] is True
    assert res["gates"]["retain_all_baseline_success"] is True
    assert res["gates"]["retain_answer_mode_success_ge_99pct"] is True
    assert res["gates"]["aligned_beats_constant_success"] is False
    assert res["gates"]["decision"] == "no_feature_specific_benefit_over_constant"


def test_aligned_unsupported_and_lost_success_fail_gates() -> None:
    rows = _group_rows(
        override={
            ("spoof", "aligned"): {
                "success": False,
                "unsupported_answer": True,
                "terminal_match": False,
                "at_goal": False,
            },
        }
    )
    res = analyze_rows(rows)
    assert res["gates"]["zero_unsupported_aligned"] is False
    assert res["gates"]["retain_all_baseline_success"] is False
    assert res["gates"]["retain_answer_mode_success_ge_99pct"] is True
    assert res["gates"]["decision"] == "aligned_skip_failed"
    fit = res["per_fit"]["plain_2901"]
    assert fit["variants"]["aligned"]["mismatch_unsupported"] == 1
    assert fit["paired"]["aligned_vs_control"]["lost_answer_mode_success"] == 0
    assert fit["by_mode"]["spoof"]["paired"]["aligned_vs_control"]["lost_refusal_success"] == 1


def test_validation_rejects_bad_accounting_and_duplicates() -> None:
    rows = _group_rows()
    with pytest.raises(ValueError, match="Duplicate row key"):
        analyze_rows(rows + [rows[0]])

    bad_reads = dict(rows[0], actions=[6, 1, 1], outcomes=[1, 1, 1], reads=0, scans=0)
    with pytest.raises(ValueError, match="reads="):
        analyze_rows([bad_reads] + rows[1:])

    bad_scans = dict(rows[0], mode="online_complete", actions=[6, 1], outcomes=[1, 1], reads=1, scans=0)
    with pytest.raises(ValueError, match="scans="):
        analyze_rows([bad_scans] + rows[1:])

    bad_flag = dict(rows[0], success=True, unsupported_answer=True)
    with pytest.raises(ValueError, match="contradictory"):
        analyze_rows([bad_flag] + rows[1:])

    with pytest.raises(ValueError, match="Held-out policies mismatch"):
        analyze_rows(rows, held_out=True)


def test_cli_writes_report_and_refuses_overwrite(tmp_path: Path) -> None:
    rows_dir = tmp_path / "rollout"
    _write_rows(rows_dir, _group_rows())
    out_path = tmp_path / "analysis.json"
    with pytest.raises(SystemExit):
        main(["--root", str(rows_dir), "--out", str(out_path)])
    out_path.touch()
    with pytest.raises(FileExistsError):
        main(["--root", str(rows_dir), "--out", str(out_path), "--held-out"])


def test_complete_group_requires_every_order_and_goal():
    rows = [r for o in (0, 1) for g in (0, 1) for r in _group_rows(order=o, goal=g)]
    assert analyze_rows(rows)["per_fit"]["plain_2901"]["complete_groups"]["aligned"] == 1
    next(r for r in rows if r["variant"] == "aligned")["success"] = False
    assert analyze_rows(rows)["per_fit"]["plain_2901"]["complete_groups"]["aligned"] == 0
