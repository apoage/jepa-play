"""Tests for experiments/input_score.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.input_score import ABSTAIN, READ, score


def _make_logits(n: int, values: list[list[float]]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    assert arr.shape == (n, 7)
    return arr


def test_score_basic_correct_and_json_safe() -> None:
    rows = [
        ((1, 1, 1, 0), 0.375),   # sum/4 = 0.75 > 0.375 -> READ (6)
        ((1, 0, 0, 0), 0.375),  # sum/4 = 0.25 <= 0.375 -> ABSTAIN (5)
    ]
    logits = _make_logits(
        2,
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 1.0],
        ],
    )
    out = score(rows, logits)
    assert out == {
        "n": 2,
        "correct": 2,
        "illegal": 0,
        "min_margin": 1.5,
        "actions": [READ, ABSTAIN],
    }
    # Must be JSON-serializable without custom encoders.
    assert json.loads(json.dumps(out)) == out


def test_score_tie_counts_incorrect_even_if_argmax_is_target() -> None:
    # Target is ABSTAIN (5). Tie between index 5 and index 6 means argmax picks 5,
    # yet margin is 0.0 so it must count as incorrect.
    rows = [((0, 0, 1, 1), 0.5)]  # sum/4 = 0.5 <= 0.5 -> ABSTAIN (5)
    logits = _make_logits(1, [[0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0]])
    out = score(rows, logits)
    assert out["n"] == 1
    assert out["correct"] == 0
    assert out["illegal"] == 0
    assert out["min_margin"] == 0.0
    assert out["actions"] == [ABSTAIN]


def test_score_illegal_action_counts_against_correct_and_margin() -> None:
    rows = [((1, 1, 1, 0), 0.375)]  # target READ (6)
    logits = _make_logits(1, [[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    out = score(rows, logits)
    assert out["n"] == 1
    assert out["correct"] == 0
    assert out["illegal"] == 1
    assert out["min_margin"] == -3.0
    assert out["actions"] == [0]


def test_score_rejects_invalids() -> None:
    good_row = ((1, 0, 1, 0), 0.375)
    good_logits = np.zeros((1, 7), dtype=np.float32)

    with pytest.raises(ValueError):
        score([], np.zeros((0, 7)))
    with pytest.raises(ValueError):
        score([good_row, good_row], np.zeros((2, 7)))
    with pytest.raises(ValueError):
        score([good_row], np.zeros((1, 6)))
    with pytest.raises(ValueError):
        score([good_row], np.zeros((2, 7)))
    with pytest.raises(ValueError):
        score([good_row], np.full((1, 7), np.nan))
    with pytest.raises(ValueError):
        score([((1, 0, 1, -1), 0.375)], good_logits)
    with pytest.raises(ValueError):
        score([((1, -1, 1), 0.375)], good_logits)
    with pytest.raises(ValueError):
        score([((1, -1, 1, -1), float("inf"))], good_logits)
    with pytest.raises(ValueError):
        score([((1, -1, 1, -1), True)], good_logits)
