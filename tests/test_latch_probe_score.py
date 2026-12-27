"""Unit tests for experiments.latch_probe_score using synthetic mock rows."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from experiments.latch_probe_score import (
    CAL_DELAYS,
    TEST_DELAYS,
    main,
    score,
)


def _target_side(order: int, goal: int) -> int:
    return 1 + (order ^ goal)


def _make_mock_rows(
    policies: tuple[str, ...] = ("connected-2501", "disconnected-2501"),
    cal_seeds: tuple[int, ...] = (10, 11),
    test_seeds: tuple[int, ...] = (20, 21),
    first_sign: float = 1.0,
    echo_sign: float = -1.0,
    margin_val_side1: float = 2.0,
    margin_val_side2: float = -2.0,
    offset: float = 0.5,
) -> list[dict]:
    rows: list[dict] = []
    for policy in policies:
        for split, seeds, delays in (
            ("cal", cal_seeds, CAL_DELAYS),
            ("test", test_seeds, TEST_DELAYS),
        ):
            for seed in seeds:
                for d in delays:
                    for order in (0, 1):
                        for goal in (0, 1):
                            side = _target_side(order, goal)
                            label = 1.0 if side == 1 else -1.0
                            rows.append(
                                {
                                    "policy": policy,
                                    "split": split,
                                    "seed": seed,
                                    "d": d,
                                    "order": order,
                                    "goal": goal,
                                    "first": offset + first_sign * label,
                                    "echo": offset + echo_sign * label,
                                    "margin": (
                                        margin_val_side1
                                        if side == 1
                                        else margin_val_side2
                                    ),
                                    "actions": [0] * (d + 1) + [side],
                                }
                            )
    return rows


def test_perfect_mock_passes_and_handles_orientation() -> None:
    rows = _make_mock_rows()
    summary = score(
        rows, cal_seeds=(10, 11), test_seeds=(20, 21), gate_min_groups=2
    )

    assert summary["connected_policies"] == ["connected-2501"]
    assert summary["disconnected_policies"] == ["disconnected-2501"]
    assert summary["connected_gates"] == {
        "first": True,
        "echo": True,
        "margin": True,
    }

    conn = summary["policies"]["connected-2501"]
    assert conn["quantities"]["first"]["calibration"]["sign"] == 1
    assert conn["quantities"]["echo"]["calibration"]["sign"] == -1
    assert conn["quantities"]["margin"]["calibration"]["sign"] == 1
    assert conn["quantities"]["echo"]["complete_groups"]["joint"] == 2
    assert conn["quantities"]["echo"]["paired_ordering"]["rate"] == 1.0
    assert conn["raw_success"]["complete_groups"]["joint"] == 2
    assert summary["constant_side_baseline"]["always_side_1_or_2"]["joint_groups"] == 0


def test_ties_fail_and_zero_cal_diff_uses_plus_sign() -> None:
    rows = _make_mock_rows(
        first_sign=0.0,
        echo_sign=0.0,
        margin_val_side1=0.0,
        margin_val_side2=0.0,
        offset=3.0,
    )
    summary = score(
        rows, cal_seeds=(10, 11), test_seeds=(20, 21), gate_min_groups=1
    )
    q = summary["policies"]["connected-2501"]["quantities"]
    assert q["first"]["calibration"]["sign"] == 1
    assert q["first"]["cases"]["ties"] == q["first"]["cases"]["total"]
    assert q["first"]["cases"]["correct"] == 0
    assert q["first"]["gate_pass"] is False
    assert q["margin"]["cases"]["ties"] == q["margin"]["cases"]["total"]
    assert q["margin"]["paired_ordering"]["correct"] == 0


def test_margin_is_not_reoriented_when_wrong_orientation() -> None:
    rows = _make_mock_rows(margin_val_side1=-2.0, margin_val_side2=2.0)
    summary = score(
        rows, cal_seeds=(10, 11), test_seeds=(20, 21), gate_min_groups=1
    )
    margin = summary["policies"]["connected-2501"]["quantities"]["margin"]
    assert margin["calibration"]["sign"] == 1
    assert margin["cases"]["correct"] == 0
    assert margin["paired_ordering"]["correct"] == 0
    assert margin["gate_pass"] is False


def test_test_label_independence_of_calibration() -> None:
    rows_a = _make_mock_rows()
    rows_b = copy.deepcopy(rows_a)
    for row in rows_b:
        if row["split"] == "test":
            row["first"] = -99.0
            row["echo"] = 42.0
            row["margin"] = 0.0

    sa = score(rows_a, cal_seeds=(10, 11), test_seeds=(20, 21), gate_min_groups=1)
    sb = score(rows_b, cal_seeds=(10, 11), test_seeds=(20, 21), gate_min_groups=1)
    for q in ("first", "echo", "margin"):
        assert (
            sa["policies"]["connected-2501"]["quantities"][q]["calibration"]
            == sb["policies"]["connected-2501"]["quantities"][q]["calibration"]
        )


def test_rejects_duplicates_coverage_overlap_and_bad_prefixes() -> None:
    rows = _make_mock_rows()

    # Duplicate row
    with pytest.raises(ValueError, match="duplicate"):
        score(rows + [rows[0]], cal_seeds=(10, 11), test_seeds=(20, 21))

    # Missing coverage
    with pytest.raises(ValueError, match="coverage mismatch"):
        score(rows[:-1], cal_seeds=(10, 11), test_seeds=(20, 21))

    # Overlap between cal_seeds and test_seeds
    with pytest.raises(ValueError, match="overlap"):
        score(rows, cal_seeds=(10, 20), test_seeds=(20, 21))

    # Extra truth column
    bad_field = copy.deepcopy(rows)
    bad_field[0]["target"] = 1
    with pytest.raises(ValueError, match="invalid fields"):
        score(bad_field, cal_seeds=(10, 11), test_seeds=(20, 21))

    # Unequal prefix actions across delays for same (policy, split, seed, order, goal)
    bad_prefix = copy.deepcopy(rows)
    for row in bad_prefix:
        if (
            row["policy"] == "connected-2501"
            and row["split"] == "test"
            and row["seed"] == 20
            and row["order"] == 0
            and row["d"] == 2
            and row["goal"] == 1
        ):
            row["actions"][0] = 3
            break
    with pytest.raises(ValueError, match="shared prefix"):
        score(bad_prefix, cal_seeds=(10, 11), test_seeds=(20, 21))


def test_cli_writes_summary_exclusively(tmp_path: Path) -> None:
    cal_seeds = tuple(range(368000, 368064))
    test_seeds = tuple(range(369000, 369128))
    rows = _make_mock_rows(
        policies=tuple(f"{arm}-{i}" for arm in ("connected", "disconnected") for i in range(2501, 2504)),
        cal_seeds=cal_seeds,
        test_seeds=test_seeds,
    )
    traces_path = tmp_path / "traces.jsonl"
    traces_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    assert main([str(tmp_path)]) == 0
    summary_path = tmp_path / "summary.json"
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["connected_gates"] == {"first": True, "echo": True, "margin": True}

    with pytest.raises(FileExistsError):
        main([str(tmp_path)])
