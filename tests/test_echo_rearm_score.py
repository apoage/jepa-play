"""Tests for experiments.echo_rearm_score."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments.echo_rearm_score import (
    ARMS,
    SCHEDULES,
    main,
    score,
)


def _target(o: int, g: int) -> int:
    return 1 + (o ^ g)


def _perfect_actions(d1: int, d2: int, o1: int, g1: int, o2: int, g2: int) -> List[int]:
    return [0] * (d1 + 1) + [_target(o1, g1)] + [0] * (d2 + 1) + [_target(o2, g2)]


def _repeat_actions(d1: int, d2: int, o1: int, g1: int, o2: int, g2: int) -> List[int]:
    t1 = _target(o1, g1)
    return [0] * (d1 + 1) + [t1] + [0] * (d2 + 1) + [t1]


def _make_all_rows(seeds: List[int], arm_fn) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        for s in seeds:
            for d1, d2 in SCHEDULES:
                for o1 in (0, 1):
                    for g1 in (0, 1):
                        for o2 in (0, 1):
                            for g2 in (0, 1):
                                rows.append(
                                    {
                                        "arm": arm,
                                        "s": s,
                                        "d1": d1,
                                        "d2": d2,
                                        "o1": o1,
                                        "g1": g1,
                                        "o2": o2,
                                        "g2": g2,
                                        "actions": arm_fn(arm, s, d1, d2, o1, g1, o2, g2),
                                    }
                                )
    return rows


def test_perfect_rearm_controls_and_same_vs_switch() -> None:
    seeds = [1402, 1403]

    def fn(arm, s, d1, d2, o1, g1, o2, g2):
        if arm in ("rearm", "reset", "equality"):
            return _perfect_actions(d1, d2, o1, g1, o2, g2)
        if arm == "repeat":
            return _repeat_actions(d1, d2, o1, g1, o2, g2)
        # baseline fails first request early on step 0
        return [3]

    rows = _make_all_rows(seeds, fn)
    out = score(rows, seeds=seeds, group_threshold=2, gain_threshold=2)

    assert out["n_seeds"] == 2
    assert out["controls"] == {
        "reset_perfect": True,
        "equality_perfect": True,
        "repeat_zero": True,
    }
    assert out["primary"]["pass"] is True
    assert out["primary"]["gain_over_baseline"] == 2

    rep = out["arms"]["repeat"]
    assert rep["all_64_groups"] == 0
    assert rep["first_success_cases"] == 128
    assert rep["joint_cases"] == 64
    assert rep["same_vs_switch"]["same"]["joint_ok"] == 64
    assert rep["same_vs_switch"]["switch"]["joint_ok"] == 0
    assert rep["failures"]["second_wrong_side"] == 64


def test_malformed_schema_types_and_duplicates_rejected() -> None:
    seeds = [1402]
    base = _make_all_rows(
        seeds,
        lambda arm, s, d1, d2, o1, g1, o2, g2: _perfect_actions(d1, d2, o1, g1, o2, g2),
    )

    # Extra key (e.g. label)
    bad_extra = [dict(r) for r in base]
    bad_extra[0]["label"] = 1
    with pytest.raises(ValueError, match="invalid row keys"):
        score(bad_extra, seeds=seeds)

    # Bool instead of strict int
    bad_bool = [dict(r) for r in base]
    bad_bool[0]["o1"] = True
    with pytest.raises(ValueError, match="invalid o1"):
        score(bad_bool, seeds=seeds)

    # Invalid schedule
    bad_sched = [dict(r) for r in base]
    bad_sched[0]["d1"] = 4
    with pytest.raises(ValueError, match="invalid schedule"):
        score(bad_sched, seeds=seeds)

    # Duplicate row
    with pytest.raises(ValueError, match="duplicate"):
        score(base + [base[0]], seeds=seeds)

    # Missing row (incomplete coverage)
    with pytest.raises(ValueError, match="coverage mismatch"):
        score(base[:-1], seeds=seeds)

    # Missing arm
    no_repeat = [r for r in base if r["arm"] != "repeat"]
    with pytest.raises(ValueError, match="arm set"):
        score(no_repeat, seeds=seeds)


def test_illegal_stops_and_shared_first_prefix_rejected() -> None:
    seeds = [1402]
    base = _make_all_rows(
        seeds,
        lambda arm, s, d1, d2, o1, g1, o2, g2: _perfect_actions(d1, d2, o1, g1, o2, g2),
    )

    # Continue after request-1 early error
    bad_early = [dict(r) for r in base]
    bad_early[0]["actions"] = [3, 0]
    with pytest.raises(ValueError, match="illegal continue after request-1 early error"):
        score(bad_early, seeds=seeds)

    # Trailing action after request-2 completion
    bad_trail = [dict(r) for r in base]
    bad_trail[0]["actions"] = list(bad_trail[0]["actions"]) + [0]
    with pytest.raises(ValueError, match="trailing actions"):
        score(bad_trail, seeds=seeds)

    # Truncated sequence ending in advance
    bad_trunc = [dict(r) for r in base]
    bad_trunc[0]["actions"] = bad_trunc[0]["actions"][:-1]
    with pytest.raises(ValueError, match="truncated request-2"):
        score(bad_trunc, seeds=seeds)

    # Shared first-action mismatch across o2/g2 variants within arm
    bad_shared = [dict(r) for r in base]
    # First row has (arm=baseline, s=1402, d1=1, d2=3, o1=0, g1=0, o2=0, g2=0)
    bad_shared[0]["actions"] = [3]
    with pytest.raises(ValueError, match="shared first-action mismatch"):
        score(bad_shared, seeds=seeds)


def test_cli_dev_and_exclusive_write(tmp_path: Path) -> None:
    seeds = [1402]
    rows = _make_all_rows(
        seeds,
        lambda arm, s, d1, d2, o1, g1, o2, g2: (
            _repeat_actions(d1, d2, o1, g1, o2, g2)
            if arm == "repeat"
            else _perfect_actions(d1, d2, o1, g1, o2, g2)
        ),
    )
    traces = tmp_path / "traces.jsonl"
    with traces.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    out_dir = tmp_path / "out"
    assert main(["--traces", str(traces), "--out", str(out_dir)]) == 0
    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["n_seeds"] == 1
    assert data["controls"]["repeat_zero"] is True

    with pytest.raises(FileExistsError):
        main(["--traces", str(traces), "--out", str(out_dir)])
