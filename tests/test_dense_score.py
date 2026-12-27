"""Unit tests for experiments.dense_score using DEV mock traces (seeds 1402/1403)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments.dense_score import ScoreError, STATE_DIM, main, score_rows
from experiments.memory_replay import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, READ, replay_episode


def _correct_actions(delay: int, order: int, goal: int, mode: str) -> List[int]:
    """Scripted correct selective path for mock trace generation only."""
    side = order ^ goal
    pick = INSPECT_0 if side == 0 else INSPECT_1
    prefix = [INSPECT_0] * (delay + 3) + [pick]
    if mode in ("offline_complete", "online_complete"):
        return prefix + [INSPECT_0, INSPECT_0, ANSWER]
    if mode == "offline_gap":
        return prefix + [INSPECT_0, ABSTAIN]
    if mode == "clean":
        return prefix + [INSPECT_0, READ, INSPECT_0, ANSWER]
    if mode == "absent":
        return prefix + [INSPECT_0, READ, ABSTAIN]
    # conflict / spoof
    return prefix + [INSPECT_0, READ, INSPECT_0, ABSTAIN]


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    view: str,
    actions: List[int],
    state_val: float = 0.0,
    margin_val: float = 1.0,
) -> Dict[str, Any]:
    re = replay_episode(delay, order, goal, mode, actions)
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "view": view,
        "actions": actions,
        "outcomes": re["outcomes"],
        "invalid": re["invalid"],
        "reads": re["reads"],
        "scans": re["scans"],
        "at_goal": re["at_goal"],
        "success": re["success"],
        "unsupported_answer": re["unsupported_answer"],
        "states": [[state_val] * STATE_DIM for _ in actions],
        "margins": [margin_val for _ in actions],
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def test_paired_metrics_and_divergence_gates(tmp_path: Path) -> None:
    delay, order, goal, mode = 1, 0, 0, "clean"
    good = _correct_actions(delay, order, goal, mode)
    # Diverge right at fork index = delay + 3 = 4
    wrong = [INSPECT_0] * (delay + 3) + [INSPECT_1, INSPECT_0, ABSTAIN]
    assert ident_idx_check if False else len(good) > delay + 3

    rows = [
        # rotated_2901: identical, both succeed
        _make_row("rotated_2901", 1402, delay, order, goal, mode, "raw", good, state_val=0.0, margin_val=2.0),
        _make_row("rotated_2901", 1402, delay, order, goal, mode, "dense", good, state_val=1.0, margin_val=2.0),
        # identity_2901: diverges on 1402 -> rotated has 0, identity has 1 -> relative gain passes
        _make_row("identity_2901", 1402, delay, order, goal, mode, "raw", good, state_val=0.0, margin_val=3.0),
        _make_row("identity_2901", 1402, delay, order, goal, mode, "dense", wrong, state_val=0.0, margin_val=0.5),
    ]
    p = _write_jsonl(tmp_path / "rows.jsonl", rows)
    report = score_rows(p, held_out=False)

    rot = report["by_policy"]["rotated_2901"]
    ident = report["by_policy"]["identity_2901"]
    assert rot["pairs"] == 1
    assert rot["unchanged"] == 1
    assert rot["divergences"] == 0
    assert rot["raw_successes"] == 1 and rot["dense_successes"] == 1
    # L2 of (1..1) - (0..0) in 32 dims is sqrt(32)
    assert math.isclose(rot["mean_aligned_l2_state_change"], math.sqrt(STATE_DIM))

    assert ident["divergences"] == 1
    assert ident["loss"] == 1
    assert ident["gain"] == 0
    assert ident["first_divergence_vs_fork"]["at"] == 1
    assert math.isclose(ident["raw_mean_margin_at_first_diff"], 3.0)
    assert math.isclose(ident["dense_mean_margin_at_first_diff"], 0.5)

    gate = report["gates"]["rotated_2901"]
    assert gate["criteria"]["retention_ge_99"] is True
    assert gate["criteria"]["halves_divergences_vs_identity"] is True
    assert gate["both_divergences_zero"] is False
    assert gate["all_pass"] is True


def test_both_divergences_zero_fails_relative_gain(tmp_path: Path) -> None:
    good = _correct_actions(2, 1, 0, "offline_complete")
    rows = [
        _make_row("rotated_2901", 1402, 2, 1, 0, "offline_complete", "raw", good),
        _make_row("rotated_2901", 1402, 2, 1, 0, "offline_complete", "dense", good),
        _make_row("identity_2901", 1402, 2, 1, 0, "offline_complete", "raw", good),
        _make_row("identity_2901", 1402, 2, 1, 0, "offline_complete", "dense", good),
    ]
    report = score_rows(_write_jsonl(tmp_path / "zero.jsonl", rows), held_out=False)
    gate = report["gates"]["rotated_2901"]
    assert gate["both_divergences_zero"] is True
    assert gate["criteria"]["halves_divergences_vs_identity"] is False
    assert gate["all_pass"] is False


def test_rejects_corruptions(tmp_path: Path) -> None:
    good = _correct_actions(1, 0, 0, "offline_complete")
    base = _make_row("rotated_2901", 1402, 1, 0, 0, "offline_complete", "raw", good)

    # Unpaired
    with pytest.raises(ScoreError, match="unpaired"):
        score_rows(_write_jsonl(tmp_path / "unpaired.jsonl", [base]))

    # Duplicate key
    with pytest.raises(ScoreError, match="duplicate"):
        score_rows(_write_jsonl(tmp_path / "dup.jsonl", [base, base]))

    # Replay mismatch
    bad_replay = dict(base, success=False)
    with pytest.raises(ScoreError, match="mismatch on success"):
        score_rows(_write_jsonl(tmp_path / "bad_replay.jsonl", [bad_replay]))

    # Bad state dim
    bad_dim = dict(base, states=[[0.0] * 31 for _ in good])
    with pytest.raises(ScoreError, match="length 32"):
        score_rows(_write_jsonl(tmp_path / "bad_dim.jsonl", [bad_dim]))

    # Non-finite state
    bad_nan = dict(base, states=[[float("nan")] * STATE_DIM for _ in good])
    with pytest.raises(ScoreError, match="finite"):
        score_rows(_write_jsonl(tmp_path / "bad_nan.jsonl", [bad_nan]))

    # Non-finite margin
    bad_margin = dict(base, margins=[float("inf")] * len(good))
    with pytest.raises(ScoreError, match="finite"):
        score_rows(_write_jsonl(tmp_path / "bad_margin.jsonl", [bad_margin]))

    # Incomplete held-out grid
    dense = _make_row("rotated_2901", 1402, 1, 0, 0, "offline_complete", "dense", good)
    with pytest.raises(ScoreError, match="unexpected held-out"):
        score_rows(_write_jsonl(tmp_path / "dev_heldout.jsonl", [base, dense]), held_out=True)


def test_cli_writes_and_refuses_overwrite(tmp_path: Path) -> None:
    good = _correct_actions(1, 0, 0, "offline_complete")
    rows = [
        _make_row("rotated_2901", 1402, 1, 0, 0, "offline_complete", "raw", good),
        _make_row("rotated_2901", 1402, 1, 0, 0, "offline_complete", "dense", good),
    ]
    rows_path = _write_jsonl(tmp_path / "rows.jsonl", rows)
    out_path = tmp_path / "report.json"

    assert main(["--rows", str(rows_path), "--out", str(out_path)]) == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["pairs"] == 1
    assert data["rows"] == 2

    # Second run must refuse to overwrite
    assert main(["--rows", str(rows_path), "--out", str(out_path)]) == 1


@pytest.mark.parametrize("field,value", [
    ("invalid", False), ("success", 0), ("outcomes", [0.0]), ("margins", [-1.0]),
])
def test_bad_evidence_types_and_impossible_margin(field, value):
    from experiments.dense_score import validate_row
    row = _make_row("rotated_2901", 1402, 1, 0, 0, "clean", "raw", [ABSTAIN])
    validate_row(row, 1, held_out=False)
    with pytest.raises(ScoreError):
        validate_row(dict(row, **{field: value}), 1, held_out=False)
