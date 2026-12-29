"""Tests for experiments/exchange_world.py (J879)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from experiments.exchange_world import distance, execute, labels, worlds


def _all_perms(n: int) -> np.ndarray:
    return np.array(list(itertools.permutations(range(n))), dtype=np.int32)


def test_worlds_shapes_dtypes_and_quarters():
    x, goal = worlds(seed=123, batch=20, slots=5)
    assert x.shape == (20, 5, 32)
    assert x.dtype == np.float32
    assert goal.shape == (20, 5)
    assert goal.dtype == np.int32

    x2, goal2 = worlds(seed=123, batch=20, slots=5)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(goal, goal2)

    ident = np.arange(5, dtype=np.int32)
    # First quarter: identity
    for r in range(5):
        np.testing.assert_array_equal(goal[r], ident)
    # Second quarter: single swap (distance == 1)
    d = distance(np.broadcast_to(ident, goal.shape), goal)
    assert np.all(d[:5] == 0)
    assert np.all(d[5:10] == 1)
    # All rows are valid permutations
    for r in range(20):
        np.testing.assert_array_equal(np.sort(goal[r]), ident)


def test_all_n4_oracle_distance_and_labels():
    n = 4
    perms = _all_perms(n)  # 24 permutations
    ident = np.broadcast_to(np.arange(n, dtype=np.int32), perms.shape).copy()

    # BFS shortest swap distance from identity to every permutation
    start = tuple(range(n))
    bfs_dist: dict[tuple[int, ...], int] = {start: 0}
    queue = [start]
    while queue:
        cur = queue.pop(0)
        for i in range(n):
            for j in range(i + 1, n):
                nxt = list(cur)
                nxt[i], nxt[j] = nxt[j], nxt[i]
                t = tuple(nxt)
                if t not in bfs_dist:
                    bfs_dist[t] = bfs_dist[cur] + 1
                    queue.append(t)

    d = distance(ident, perms)
    assert d.shape == (len(perms),)
    for r, p in enumerate(perms):
        assert d[r] == bfs_dist[tuple(int(v) for v in p)]

    lbl = labels(ident, perms)
    assert lbl.shape == (len(perms), 1 + n * n)
    assert lbl.dtype == bool

    for r in range(len(perms)):
        if d[r] == 0:
            assert lbl[r, 0] is np.bool_(True)
            assert not np.any(lbl[r, 1:])
        else:
            assert lbl[r, 0] is np.bool_(False)
            assert np.any(lbl[r, 1:]), f"no accepted swap for perm {perms[r]}"
            for idx in np.flatnonzero(lbl[r, 1:]):
                i, j = divmod(int(idx), n)
                assert i < j
                action = np.array([1 + int(idx)], dtype=np.int32)
                nxt = execute(ident[r : r + 1], action)
                assert distance(nxt, perms[r : r + 1])[0] == d[r] - 1

    # Lower triangle and diagonal are always False
    for i in range(n):
        for j in range(i + 1):
            assert not np.any(lbl[:, 1 + i * n + j])


def test_execute_copies_and_rejects_illegal():
    actual = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
    orig = actual.copy()
    action = np.array([0, 1 + 1 * 4 + 3], dtype=np.int32)  # STOP, swap(1, 3)
    out = execute(actual, action)

    # Does not mutate input
    np.testing.assert_array_equal(actual, orig)
    np.testing.assert_array_equal(out[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(out[1], [0, 3, 2, 1])

    with pytest.raises(ValueError):
        execute(actual, np.array([-1, 0], dtype=np.int32))
    with pytest.raises(ValueError):
        execute(actual, np.array([1 + 16, 0], dtype=np.int32))
    with pytest.raises(ValueError):
        execute(actual, np.array([1 + 2 * 4 + 2, 0], dtype=np.int32))  # diagonal
    with pytest.raises(ValueError):
        execute(actual, np.array([1 + 3 * 4 + 1, 0], dtype=np.int32))  # i > j
    with pytest.raises(ValueError):
        execute(actual, np.array([0.0, 0.0], dtype=np.float32))


def test_validation_rejects_bad_perms_and_shapes():
    bad = np.array([[0, 0, 2, 3]], dtype=np.int32)
    good = np.array([[0, 1, 2, 3]], dtype=np.int32)
    with pytest.raises(ValueError):
        labels(bad, good)
    with pytest.raises(ValueError):
        distance(good, bad)
    with pytest.raises(ValueError):
        execute(bad, np.array([0], dtype=np.int32))
    with pytest.raises(ValueError):
        labels(good, np.array([[0, 1, 2]], dtype=np.int32))
    with pytest.raises(ValueError):
        worlds(0, batch=4, slots=1)
