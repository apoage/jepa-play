"""Unit tests for J388-chain-errors."""

from __future__ import annotations

import gzip
import itertools
import json
from pathlib import Path

import pytest

from experiments import chain_errors as ce


def _make_rec(
    arm: str,
    key: tuple[int, int, int, int, int, int, int],
    t1_actions: list[int] | None = None,
    t2_actions: list[int] | None = None,
    *,
    e2_entered: bool = True,
    joint_correct: bool | None = None,
    t1_correct: bool | None = None,
    t2_correct: bool | None = None,
) -> dict:
    _, d1, d2, s1, m1, s2, m2 = key
    exp1 = ce.expected_actions(d1, s1, m1)
    exp2 = ce.expected_actions(d2, s2, m2)
    a1 = exp1 if t1_actions is None else t1_actions
    a2 = (exp2 if e2_entered else []) if t2_actions is None else t2_actions
    c1 = (a1 == exp1) if t1_correct is None else t1_correct
    c2 = (e2_entered and a2 == exp2) if t2_correct is None else t2_correct
    jc = (c1 and c2 and e2_entered) if joint_correct is None else joint_correct
    return {
        "arm": arm,
        "key": list(key),
        "tree1_actions": a1,
        "tree2_actions": a2,
        "e2_entered": e2_entered,
        "tree1_correct": c1,
        "tree2_correct": c2,
        "joint_correct": jc,
    }


def _write_traces(path: Path, recs: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for rec in recs:
            stream.write(json.dumps(rec) + "\n")


def test_expected_actions_and_phases():
    assert ce.expected_actions(2, 0, 0) == [1, 1, 1, 1, 1, 4]
    assert ce.expected_actions(3, 1, 1) == [1, 1, 1, 1, 1, 2, 5]
    assert [ce.phase_for_step(3, t) for t in range(7)] == [
        "root",
        "second_preview",
        "delay",
        "delay",
        "delay",
        "fork",
        "terminal",
    ]


def test_early_stop_and_skipped_e2():
    key = (0, 3, 3, 1, 1, 0, 0)
    # READ (6) at t=2 (delay) in E1 stops E1 early and skips E2.
    rec = _make_rec(
        "carry_2901",
        key,
        t1_actions=[1, 1, 6],
        t2_actions=[],
        e2_entered=False,
    )
    err = ce.find_first_error(rec)
    assert err == {
        "episode": 1,
        "t": 2,
        "phase": "delay",
        "expected": 1,
        "actual": 6,
    }


def test_e2_error_after_exact_e1():
    key = (0, 3, 3, 0, 0, 1, 0)
    rec = _make_rec(
        "carry_2901",
        key,
        t2_actions=[1, 1, 1, 1, 1, 1, 4],  # fork wrong: expected 2, got 1
    )
    err = ce.find_first_error(rec)
    assert err == {
        "episode": 2,
        "t": 5,
        "phase": "fork",
        "expected": 2,
        "actual": 1,
    }


def test_inconsistent_joint_flag_raises():
    key = (0, 2, 1, 0, 0, 0, 0)
    rec = _make_rec(
        "carry_2901",
        key,
        t1_actions=[1, 1, 1, 1, 2, 4],
        joint_correct=True,
    )
    with pytest.raises(ValueError, match="inconsistent joint_correct"):
        ce.find_first_error(rec)


def test_analyze_traces_writes_rows_and_summary(tmp_path: Path):
    schedules = ((2, 1), (3, 3))
    recs = []
    for d1, d2 in schedules:
        for bits in itertools.product(range(2), repeat=4):
            key = (0, d1, d2, *bits)
            if (d1, d2) == (3, 3) and bits == (1, 1, 0, 0):
                # Terminal error in E2 on unseen first history (1, 1)
                exp2 = ce.expected_actions(d2, bits[2], bits[3])
                bad2 = exp2[:-1] + [5]
                recs.append(_make_rec("carry_2901", key, t2_actions=bad2))
            else:
                recs.append(_make_rec("carry_2901", key))
    # Extra arm that should be ignored
    recs.append(_make_rec("script", (0, 2, 1, 0, 0, 0, 0)))

    traces_path = tmp_path / "traces.jsonl.gz"
    _write_traces(traces_path, recs)
    out_dir = tmp_path / "out"

    summary = ce.analyze_traces(
        traces_path,
        out_dir,
        arms=("carry_2901",),
        schedules=schedules,
        n=1,
    )
    assert summary["row_count"] == 32
    s33 = summary["by_arm"]["carry_2901"]["3,3"]
    assert s33["all"]["failed"] == 1
    assert s33["all"]["dominant_phase"] == "terminal"
    assert s33["unseen_first_history"]["failed"] == 1
    assert s33["unseen_first_history"]["expected_vs_actual"]["2"]["terminal"] == {"4->5": 1}

    with gzip.open(out_dir / "rows.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 32
    assert all(r["variant"] == "original" for r in rows)
    errs = [r for r in rows if r["first_error"] is not None]
    assert len(errs) == 1
    assert errs[0]["first_error"]["phase"] == "terminal"

    # Must refuse to overwrite existing output directory
    with pytest.raises(FileExistsError):
        ce.analyze_traces(traces_path, out_dir, arms=("carry_2901",), schedules=schedules, n=1)
