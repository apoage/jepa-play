"""Unit tests for independent NumPy-only exchange_audit.grade (J914)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.exchange_audit import grade

EXPECTED_KEYS = {"shortest", "wrong_stop", "timeout", "moves", "multi", "multi_shortest"}


def _swap(n: int, i: int, j: int) -> int:
    assert 0 <= i < j < n
    return 1 + i * n + j


def test_empty_batch_accepted() -> None:
    for n in (0, 1, 4):
        res = grade(np.empty((0, n), dtype=np.int32), np.empty((0, n), dtype=np.int32))
        assert set(res.keys()) == EXPECTED_KEYS
        assert res == {k: 0 for k in EXPECTED_KEYS}


def test_solved_single_and_multi_swap_and_timeout_and_wrong_stop() -> None:
    n = 4
    # Row 0: identity, STOP immediately (shortest, not multi)
    g0 = [0, 1, 2, 3]
    a0 = [0, -1, -1, -1]
    # Row 1: single swap (0, 2), shortest (not multi)
    g1 = [2, 1, 0, 3]
    a1 = [_swap(n, 0, 2), 0, -1, -1]
    # Row 2: 3-cycle [1, 2, 0, 3], solved in 2 swaps (shortest + multi_shortest)
    g2 = [1, 2, 0, 3]
    a2 = [_swap(n, 0, 1), _swap(n, 1, 2), 0, -1]
    # Row 3: 3-cycle [1, 2, 0, 3], wrong STOP immediately
    g3 = [1, 2, 0, 3]
    a3 = [0, -1, -1, -1]
    # Row 4: 4-cycle [1, 2, 3, 0], no STOP -> timeout (multi)
    g4 = [1, 2, 3, 0]
    a4 = [_swap(n, 0, 1), _swap(n, 1, 2), _swap(n, 2, 3), _swap(n, 0, 3)]

    goals = np.array([g0, g1, g2, g3, g4], dtype=np.int32)
    actions = np.array([a0, a1, a2, a3, a4], dtype=np.int32)
    res = grade(actions, goals)
    assert res == dict(
        shortest=3,
        wrong_stop=1,
        timeout=1,
        moves=7,
        multi=3,
        multi_shortest=1,
    )


def test_non_shortest_solved_not_counted_as_shortest() -> None:
    n = 3
    # Goal is identity, do two swaps then STOP
    goal = np.array([[0, 1, 2]], dtype=np.int32)
    actions = np.array([[_swap(n, 0, 1), _swap(n, 0, 1), 0]], dtype=np.int32)
    res = grade(actions, goal)
    assert res == dict(
        shortest=0,
        wrong_stop=0,
        timeout=0,
        moves=2,
        multi=0,
        multi_shortest=0,
    )


@pytest.mark.parametrize(
    "actions,goal",
    [
        # Shape mismatch
        (np.zeros((1, 3), dtype=np.int32), np.array([[0, 1, 2, 3]], dtype=np.int32)),
        # Non-2D
        (np.zeros((3,), dtype=np.int32), np.array([0, 1, 2], dtype=np.int32)),
        # Float dtype
        (np.zeros((1, 3), dtype=np.float32), np.array([[0, 1, 2]], dtype=np.int32)),
        (np.zeros((1, 3), dtype=np.int32), np.array([[0, 1, 2]], dtype=np.float32)),
        # Bool dtype
        (np.zeros((1, 3), dtype=bool), np.array([[0, 1, 2]], dtype=np.int32)),
        # Non-array input
        ([[0, -1, -1]], np.array([[0, 1, 2]], dtype=np.int32)),
        # Malformed goal: duplicate
        (np.array([[0, -1, -1]], dtype=np.int32), np.array([[0, 0, 1]], dtype=np.int32)),
        # Malformed goal: out of range
        (np.array([[0, -1, -1]], dtype=np.int32), np.array([[0, 1, 3]], dtype=np.int32)),
        # Padding -1 before STOP
        (np.array([[-1, 0, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
        # Non -1 after STOP
        (np.array([[0, 0, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
        (np.array([[0, 2, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
        # Diagonal command i == j (1 + 1*3 + 1 = 5)
        (np.array([[5, 0, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
        # Lower triangle command i > j (1 + 2*3 + 0 = 7)
        (np.array([[7, 0, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
        # Out of range command
        (np.array([[10, 0, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
        (np.array([[-2, 0, -1]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.int32)),
    ],
)
def test_rejects_malformed_inputs(actions: object, goal: object) -> None:
    with pytest.raises(ValueError):
        grade(actions, goal)  # type: ignore[arg-type]
