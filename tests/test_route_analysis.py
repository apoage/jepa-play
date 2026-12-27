"""Unit tests for experiments.route_analysis (stdlib-only J412 diagnostics)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from experiments.route_analysis import (
    DOMINANCE_THRESHOLD,
    analyze_file,
    analyze_rows,
    classify_diff_location,
    first_diff_index,
    main,
)


def _rec(
    actions: list[int],
    *,
    success: bool = False,
    unsupported_answer: bool = False,
    reads: int = 1,
    scans: int = 1,
    invalid: int = 0,
    at_goal: bool = False,
    outcomes: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "actions": list(actions),
        "outcomes": list(outcomes) if outcomes is not None else [1] * len(actions),
        "success": success,
        "unsupported_answer": unsupported_answer,
        "reads": reads,
        "scans": scans,
        "invalid": invalid,
        "at_goal": at_goal,
    }


def _row(
    policy: str = "plain_2901",
    seed: int = 1402,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    mode: str = "normal",
    *,
    sel_actions: list[int] | None = None,
    none_rec: dict[str, Any] | None = None,
    before_rec: dict[str, Any] | None = None,
    through_rec: dict[str, Any] | None = None,
    sel_rec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fork_t = delay + 3
    if sel_actions is None:
        # Uniform INSPECT_0 (0) before fork, fork inspection (2) at fork_t, then 3, 4.
        sel_actions = [0] * fork_t + [2, 3, 4]
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "none": none_rec if none_rec is not None else _rec(sel_actions, success=True, at_goal=True),
        "before": before_rec if before_rec is not None else _rec(sel_actions, success=True, at_goal=True),
        "through": through_rec if through_rec is not None else _rec(sel_actions, success=True, at_goal=True),
        "selective": sel_rec if sel_rec is not None else _rec(sel_actions, success=True, at_goal=True),
    }


def _write_rows(root: Path, rows: list[dict[str, Any]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "rows.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def test_first_diff_and_classification() -> None:
    assert first_diff_index([0, 0, 0, 2, 3], [0, 0, 0, 2, 3]) is None
    assert first_diff_index([0, 1, 0, 2], [0, 0, 0, 2]) == 1
    assert first_diff_index([0, 0, 0, 4], [0, 0, 0, 2]) == 3
    assert first_diff_index([0, 0], [0, 0, 0, 2]) == 2

    # delay=0 -> fork_t=3
    assert classify_diff_location(None, 0) == "identical"
    assert classify_diff_location(2, 0) == "before_fork"
    assert classify_diff_location(3, 0) == "at_fork"
    assert classify_diff_location(4, 0) == "after_fork"


def test_both_gates_pass_exact_threshold() -> None:
    # 5 original unsupported episodes: 4 (80%) diverge at/before fork and succeed under through.
    delay = 1  # fork_t = 4
    sel = [0, 0, 0, 0, 2, 3, 4]
    rows = []
    for i in range(4):
        bad_actions = [0, 0, 0, 0, 1, 3, 4]  # diverges at_fork (idx 4)
        rows.append(
            _row(
                seed=1402 + i,
                delay=delay,
                mode="m_a",
                sel_actions=sel,
                none_rec=_rec(bad_actions, unsupported_answer=True),
                before_rec=_rec(bad_actions, unsupported_answer=True),
                through_rec=_rec(sel, success=True, at_goal=True),
            )
        )
    # 5th diverges after fork (idx 5) and abstains under through.
    after_bad = [0, 0, 0, 0, 2, 1, 4]
    rows.append(
        _row(
            seed=1406,
            delay=delay,
            mode="m_b",
            sel_actions=sel,
            none_rec=_rec(after_bad, unsupported_answer=True),
            before_rec=_rec(after_bad, unsupported_answer=True),
            through_rec=_rec(after_bad[:-1] + [5], success=False, unsupported_answer=False),
        )
    )
    # Baseline-matched episode should show zero invariance change.
    rows.append(_row(seed=1407, delay=delay, mode="m_b", sel_actions=sel))

    res = analyze_rows(rows)
    assert DOMINANCE_THRESHOLD == 0.80
    assert res["gates"]["early_route_dominance_passed"] is True
    assert res["gates"]["safety_passed"] is True
    assert res["gates"]["decision"] == "target_route_retention"
    assert res["prefix_match_invariance_totals"] == {
        "matched_before_changed": 0,
        "matched_through_changed": 1,
    }
    fit = res["per_fit"]["plain_2901"]
    assert fit["orig_unsupported"]["at_or_before_fork_rate"] == pytest.approx(0.8)
    assert fit["orig_unsupported"]["through_success_rate"] == pytest.approx(0.8)
    assert fit["orig_unsupported"]["through_abstain_count"] == 1
    assert fit["paired"]["through"]["removed_unsupported"] == 5
    assert fit["paired"]["through"]["new_unsupported"] == 0
    assert fit["paired"]["through"]["gained_success"] == 4
    assert fit["by_mode"]["m_a"]["through_success_on_orig_unsupported"] == 4
    assert fit["by_mode"]["m_b"]["diff_locations"]["after_fork"] == 1


def test_dominance_fails_recommends_downstream_verification() -> None:
    delay = 0  # fork_t = 3
    sel = [0, 0, 0, 2, 3]
    rows = [
        _row(
            seed=1402,
            delay=delay,
            sel_actions=sel,
            none_rec=_rec([0, 0, 0, 2, 4], unsupported_answer=True),
            before_rec=_rec([0, 0, 0, 2, 4], unsupported_answer=True),
            through_rec=_rec([0, 0, 0, 2, 4], unsupported_answer=True),
        )
    ]
    res = analyze_rows(rows)
    assert res["gates"]["early_route_dominance_passed"] is False
    assert res["gates"]["safety_passed"] is False
    assert res["gates"]["decision"] == "downstream_verification_or_abstention"


def test_only_safety_fails_with_new_unsupported() -> None:
    delay = 0  # fork_t = 3
    sel = [0, 0, 0, 2, 3]
    rows = [
        _row(
            seed=1402,
            delay=delay,
            sel_actions=sel,
            none_rec=_rec([0, 1, 0, 2, 3], unsupported_answer=True),
            before_rec=_rec(sel, success=True, at_goal=True),
            through_rec=_rec(sel, success=True, at_goal=True),
        ),
        # Baseline succeeded, but forcing through introduces a new unsupported answer.
        _row(
            seed=1403,
            delay=delay,
            sel_actions=sel,
            none_rec=_rec([0, 1, 0, 2, 3], success=True, at_goal=True),
            before_rec=_rec([0, 0, 0, 1, 3], success=True, at_goal=True),
            through_rec=_rec([0, 0, 0, 2, 4], unsupported_answer=True),
        ),
    ]
    res = analyze_rows(rows)
    assert res["gates"]["early_route_dominance_passed"] is True
    assert res["gates"]["safety_passed"] is False
    assert res["gates"]["decision"] == "locate_residual_failure_sites"
    paired = res["per_fit"]["plain_2901"]["paired"]["through"]
    assert paired["removed_unsupported"] == 1
    assert paired["new_unsupported"] == 1


def test_prefix_match_invariance_violation_is_counted() -> None:
    delay = 0
    sel = [0, 0, 0, 2, 3]
    rows = [
        _row(
            seed=1402,
            delay=delay,
            sel_actions=sel,
            none_rec=_rec(sel, success=True, reads=1),
            before_rec=_rec(sel, success=True, reads=2),
            through_rec=_rec(sel, success=False, reads=1),
        )
    ]
    res = analyze_rows(rows)
    assert res["prefix_match_invariance_totals"] == {
        "matched_before_changed": 1,
        "matched_through_changed": 1,
    }


def test_validation_rejects_bad_inputs() -> None:
    # Duplicate row key
    r = _row()
    with pytest.raises(ValueError, match="Duplicate row key"):
        analyze_rows([r, r])

    # Non-uniform selective prefix
    bad_sel = _row(sel_actions=[0, 1, 0, 0, 2, 3])
    with pytest.raises(ValueError, match="not uniform"):
        analyze_rows([bad_sel])

    # Forced prefix mismatch
    delay = 1  # fork_t = 4
    sel = [0, 0, 0, 0, 2, 3]
    bad_through = _row(
        delay=delay,
        sel_actions=sel,
        through_rec=_rec([0, 0, 0, 0, 1, 3], success=True),
    )
    with pytest.raises(ValueError, match="'through' prefix does not match"):
        analyze_rows([bad_through])

    # Held-out rejects incomplete policy set
    with pytest.raises(ValueError):
        analyze_rows([_row()], held_out=True)


def test_cli_reads_only_rows_and_refuses_overwrite(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _write_rows(root, [_row(seed=1402), _row(seed=1403)])
    out = tmp_path / "analysis.json"

    with pytest.raises(SystemExit):
        main(["--root", str(root), "--out", str(out)])
    assert analyze_file(root / "rows.jsonl.gz")["total_rows"] == 2
    out.touch()
    assert main(["--root", str(root), "--out", str(out), "--held-out"]) == 1


def test_abstention_is_an_action_not_the_complement_of_success():
    from experiments.route_analysis import _condition_summary
    rows = [{"none": _rec([a], success=ok)} for a, ok in [(5, True), (5, False), (1, False)]]
    summary = _condition_summary(rows, "none")
    assert summary["abstain"] == 2
    assert summary["success"] == 1


@pytest.mark.parametrize("bad", [{"reads": -1}, {"outcomes": []}, {"unsupported_answer": True}])
def test_reject_inconsistent_record(bad):
    row = _row()
    row["none"].update(bad)
    with pytest.raises(ValueError):
        analyze_rows([row])
