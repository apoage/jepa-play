"""Tests for experiments/return_actions.py (J759)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import ABSTAIN, RETURN, SAVE
from experiments.return_actions import build, execute


def test_build_normal_shapes_and_lure_invariance():
    seeds = [10, 11]
    delays = [1, 2, 3]
    data = build(seeds, delays, overwrite=False)
    n = len(seeds) * len(delays) * 4

    assert data["x"].shape == (n, 9, 32)
    assert data["queries"].shape == (n, 3, 32)
    assert data["labels"].shape == (n, 3)
    assert data["labels"].dtype == bool

    # Lure (index 2) is unit-norm and identical across presentations/delays per seed.
    for s in seeds:
        mask = data["seed"] == s
        lures = data["queries"][mask, 2]
        norms = np.linalg.norm(lures, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)
        for row in lures[1:]:
            assert np.array_equal(row, lures[0])
        # Lure never matches saved bookmark.
        assert not np.any(data["labels"][mask, 2])

    # Exactly one of preview0 / preview1 matches per row, matching slot.
    assert np.all(data["labels"][:, 0] == (data["slot"] == 0))
    assert np.all(data["labels"][:, 1] == (data["slot"] == 1))
    assert np.all(data["labels"].sum(axis=1) == 1)


def test_build_overwrite_retains_latest_both_orderings():
    seeds = [20, 21]
    delays = [1, 3]
    data = build(seeds, delays, overwrite=True)
    n = len(seeds) * len(delays) * 2

    assert data["x"].shape == (n, 9, 32)
    assert data["queries"].shape == (n, 3, 32)
    assert data["labels"].shape == (n, 3)
    assert np.all(data["slot"] == 1)
    assert np.all(data["actions"][:, 1] == SAVE)
    assert np.all(data["actions"][:, 3] == SAVE)

    # Both orderings present for each (seed, delay).
    for s in seeds:
        for d in delays:
            orders = sorted(data["order"][(data["seed"] == s) & (data["delay"] == d)].tolist())
            assert orders == [0, 1]

    # Only preview1 (latest) matches; old bookmark (preview0) and lure are False.
    assert not np.any(data["labels"][:, 0])
    assert np.all(data["labels"][:, 1])
    assert not np.any(data["labels"][:, 2])


def test_execute_oracle_and_old_bookmark_false_return():
    for overwrite in (False, True):
        data = build([30], [1, 2], overwrite=overwrite)
        oracle = np.where(data["labels"], RETURN, ABSTAIN).astype(np.int32)
        res = execute(data, oracle)
        assert res.shape == data["labels"].shape
        assert res.dtype == bool
        assert np.all(res)

    # Old-bookmark false RETURN in overwrite arm must fail (False).
    data_ow = build([30], [1], overwrite=True)
    bad = np.full(data_ow["labels"].shape, ABSTAIN, dtype=np.int32)
    bad[:, 0] = RETURN  # preview0 was overwritten by preview1
    res_ow = execute(data_ow, bad)
    assert not np.any(res_ow[:, 0])
    assert not np.any(res_ow[:, 1])
    assert np.all(res_ow[:, 2])


def test_execute_rejects_invalid_decisions_and_corrupted_data():
    data = build([40], [1], overwrite=False)
    good = np.where(data["labels"], RETURN, ABSTAIN).astype(np.int32)

    # Reject disallowed action id.
    bad_action = good.copy()
    bad_action[0, 0] = SAVE
    with pytest.raises(ValueError, match="RETURN"):
        execute(data, bad_action)

    # Reject wrong shape.
    with pytest.raises(ValueError, match="shape"):
        execute(data, good[:, :2])

    # Reject non-integer dtype.
    with pytest.raises(ValueError, match="integer"):
        execute(data, good.astype(np.float32))

    # Reject corrupted cursor prefix.
    corrupt_x = dict(data)
    corrupt_x["x"] = data["x"].copy()
    corrupt_x["x"][0, 1, 0] += 1.0
    with pytest.raises(ValueError, match="prefix mismatch"):
        execute(corrupt_x, good)

    # Reject corrupted current vector.
    corrupt_cur = dict(data)
    corrupt_cur["current"] = data["current"].copy()
    corrupt_cur["current"][0, 0] += 1.0
    with pytest.raises(ValueError, match="Current vector mismatch"):
        execute(corrupt_cur, good)
