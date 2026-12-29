"""Tiny CPU tests for experiments/effect_audit.py (J927)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.effect_audit import grade


def _swap(n: int, i: int, j: int) -> int:
    assert 0 <= i < j < n
    return 1 + i * n + j


def test_clean_and_dropped_replay():
    n = 3
    s01 = _swap(n, 0, 1)
    goal = np.array(
        [
            [0, 1, 2],  # already solved
            [1, 0, 2],  # needs one swap (0, 1)
            [1, 0, 2],  # needs one swap (0, 1), dropped+recovered with retry
        ],
        dtype=np.int32,
    )
    tape = np.array(
        [
            [0, -1, -1, -1],
            [s01, 0, -1, -1],
            [s01, s01, 0, -1],
        ],
        dtype=np.int32,
    )
    reads_none = np.zeros_like(tape, dtype=bool)
    res_clean = grade(tape, reads_none, goal, dropped=False)
    assert res_clean == {
        "total": 3,
        "attempted": 2,
        "stopped": 3,
        "correct": 2,
        "wrong_stop": 1,
        "timeout": 0,
        "moves": 3,
        "requests": 0,
        "exact_reads": 3,
        "recovered": 1,
        "missed": 0,
    }
    assert all(type(v) is int for v in res_clean.values())

    reads_first = np.array(
        [
            [False, False, False, False],
            [True, False, False, False],
            [False, False, False, False],
        ],
        dtype=bool,
    )
    res_drop = grade(tape, reads_first, goal, dropped=True)
    assert res_drop == {
        "total": 3,
        "attempted": 2,
        "stopped": 3,
        "correct": 2,
        "wrong_stop": 1,
        "timeout": 0,
        "moves": 3,
        "requests": 1,
        "exact_reads": 2,
        "recovered": 1,
        "missed": 1,
    }


def test_timeout_even_when_state_correct():
    n = 2
    s01 = _swap(n, 0, 1)
    goal = np.array([[1, 0]], dtype=np.int32)
    tape = np.array([[s01, s01, s01]], dtype=np.int32)
    reads = np.zeros_like(tape, dtype=bool)
    res = grade(tape, reads, goal, dropped=False)
    assert res["timeout"] == 1
    assert res["stopped"] == 0
    assert res["correct"] == 0
    assert res["wrong_stop"] == 0
    assert res["recovered"] == 0
    assert res["moves"] == 3


def test_rejects_malformed_inputs():
    n = 3
    s01 = _swap(n, 0, 1)
    goal = np.array([[0, 1, 2]], dtype=np.int32)
    tape = np.array([[0, -1, -1, -1]], dtype=np.int32)
    reads = np.zeros_like(tape, dtype=bool)

    with pytest.raises(ValueError):
        grade(tape, reads, goal, dropped=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        grade(tape[:, :-1], reads[:, :-1], goal, dropped=False)

    with pytest.raises(ValueError):
        grade(tape, reads.astype(np.int32), goal, dropped=False)

    with pytest.raises(ValueError):
        grade(tape.astype(np.float32), reads, goal, dropped=False)

    with pytest.raises(ValueError):
        grade(tape, reads, np.array([[0, 0, 2]], dtype=np.int32), dropped=False)

    # Non -1 after STOP
    bad_after_stop = np.array([[0, s01, -1, -1]], dtype=np.int32)
    with pytest.raises(ValueError):
        grade(bad_after_stop, reads, goal, dropped=False)

    # -1 before STOP
    bad_before_stop = np.array([[-1, 0, -1, -1]], dtype=np.int32)
    with pytest.raises(ValueError):
        grade(bad_before_stop, reads, goal, dropped=False)

    # Illegal swap (i >= j)
    bad_swap = np.array([[1 + 1 * n + 1, 0, -1, -1]], dtype=np.int32)
    with pytest.raises(ValueError):
        grade(bad_swap, reads, goal, dropped=False)

    # Read on STOP
    bad_read_stop = np.array([[True, False, False, False]], dtype=bool)
    with pytest.raises(ValueError):
        grade(tape, bad_read_stop, goal, dropped=False)

    # Read on -1
    bad_read_pad = np.array([[False, True, False, False]], dtype=bool)
    with pytest.raises(ValueError):
        grade(tape, bad_read_pad, goal, dropped=False)
