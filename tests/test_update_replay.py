"""Tests for experiments/update_replay.py using DEV 1402 mock traces only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.update_replay import (
    CONDITIONS,
    INSPECT_0,
    INSPECT_1,
    READ,
    expected_actions,
    replay_traces,
    run_controls,
)

MOCK_FITS = (2501,)
MOCK_TRAIN = (1402,)
MOCK_FRESH = (1403,)


def _make_mock_rows(
    fits=MOCK_FITS,
    train_seeds=MOCK_TRAIN,
    fresh_seeds=MOCK_FRESH,
    d1_values=(1, 2),
    goals=(0, 1),
    *,
    override=None,
):
    rows = []
    for split, seeds in (("TRAIN", train_seeds), ("FRESH", fresh_seeds)):
        for fit in fits:
            for seed in seeds:
                for d1 in d1_values:
                    for goal in goals:
                        for condition in CONDITIONS:
                            second_values = (0, 1) if condition == "double" else (0,)
                            for order in (0, 1):
                                for first in (0, 1):
                                    for second in second_values:
                                        actions = expected_actions(d1, goal, order, first, second, condition)
                                        if override is not None:
                                            actions = override(
                                                fit, split, seed, d1, goal, condition, order, first, second, actions
                                            )
                                        exp = expected_actions(d1, goal, order, first, second, condition)
                                        rows.append(
                                            {
                                                "fit": fit,
                                                "seed": seed,
                                                "d1": d1,
                                                "goal": goal,
                                                "condition": condition,
                                                "order": order,
                                                "first": first,
                                                "second": second,
                                                "split": split,
                                                "actions": actions,
                                                "fork_correct": actions[-1] == exp[-1],
                                                "exact": actions == exp,
                                            }
                                        )
    return rows


def test_expected_actions_lengths_and_positions():
    for d1 in (1, 2):
        s = expected_actions(d1, 0, 0, 0, 0, "single")
        l = expected_actions(d1, 0, 0, 0, 0, "length")
        d = expected_actions(d1, 0, 0, 0, 0, "double")
        assert len(s) == d1 + 7
        assert len(l) == d1 + 9
        assert len(d) == d1 + 9
        assert s[d1 + 3] == READ
        assert d[d1 + 3] == READ
        assert d[d1 + 5] == READ
        assert s[-1] == INSPECT_0


def test_controls_script_passes_and_shortcuts_fail_every_double_octet():
    ctrl = run_controls(seed=1402)
    for cond in CONDITIONS:
        assert ctrl["script"][cond]["groups_passed"] == ctrl["script"][cond]["groups_total"]
    assert ctrl["ignore_first"]["double"]["groups_passed"] == 0
    assert ctrl["ignore_second"]["double"]["groups_passed"] == 0


def test_valid_mock_replay_and_summary():
    rows = _make_mock_rows()
    report = replay_traces(rows, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)
    assert report["valid"] is True
    assert report["gates"]["primary_supplied_pass"] is True
    assert report["gates"]["exact_sequence_pass"] is True
    s_fresh = report["summary"]["2501"]["FRESH"]["double"]
    assert s_fresh["complete_groups_fork"] == 4
    assert s_fresh["total_groups"] == 4
    assert s_fresh["first_read_count"] == 32
    assert s_fresh["second_read_count"] == 32
    # Only 4 fresh groups (< 32) -> diagnostic inconclusive
    assert report["diagnostic"]["2501"]["status"] == "inconclusive"


def test_early_mismatch_with_correct_fork_allowed():
    def corrupt_neutral(fit, split, seed, d1, goal, condition, order, first, second, actions):
        out = list(actions)
        out[0] = INSPECT_1  # early mismatch, fork unchanged
        return out

    rows = _make_mock_rows(override=corrupt_neutral)
    report = replay_traces(rows, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)
    assert report["gates"]["primary_supplied_pass"] is True
    assert report["gates"]["exact_sequence_pass"] is False


def test_rejects_duplicate_row():
    rows = _make_mock_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate"):
        replay_traces(rows, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)


def test_rejects_missing_row():
    rows = _make_mock_rows()[:-1]
    with pytest.raises(ValueError, match="Missing"):
        replay_traces(rows, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)


def test_rejects_malformed_types_and_flags():
    rows = _make_mock_rows()
    rows[0]["fork_correct"] = not rows[0]["fork_correct"]
    with pytest.raises(ValueError, match="fork_correct mismatch"):
        replay_traces(rows, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)

    rows2 = _make_mock_rows()
    rows2[0]["fit"] = True  # bool is not valid int
    with pytest.raises(ValueError, match="integer"):
        replay_traces(rows2, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)

    rows3 = _make_mock_rows()
    rows3[0]["actions"] = rows3[0]["actions"][:-1]
    with pytest.raises(ValueError, match="sequence length mismatch"):
        replay_traces(rows3, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)


def test_cli_rejects_malformed_jsonl(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "experiments/update_replay.py", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False


@pytest.mark.parametrize("action", [-1, 7, 99])
def test_invalid_action_id(action):
    rows = _make_mock_rows()
    rows[0]["actions"][0] = action
    rows[0]["exact"] = False
    with pytest.raises(ValueError, match="invalid action ID"):
        replay_traces(rows, fits=MOCK_FITS, train_seeds=MOCK_TRAIN, fresh_seeds=MOCK_FRESH)
