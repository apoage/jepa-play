"""Unit tests for ``experiments.reuse_world`` (J772)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import reuse_world
from experiments.branch_env import (
    ABSTAIN,
    RETURN,
    SAVE,
    VEC_DIM,
)


def test_invalid_condition_raises():
    with pytest.raises(ValueError, match="condition"):
        reuse_world.build([772001], [1], condition="unknown")


def test_build_single_required_matches_slot():
    batch = reuse_world.build([772001, 772002], [1, 2], condition="single")
    slot = np.asarray(batch["env"]["slot"], dtype=np.int32)
    required = np.asarray(batch["required"])
    assert required.dtype == np.bool_
    assert required.shape == (slot.shape[0], 2)
    for i, s in enumerate(slot):
        assert required[i, s]
        assert not required[i, 1 - s]


def test_build_duplicate_required_both_true():
    batch = reuse_world.build([772001], [1, 2], condition="duplicate")
    required = np.asarray(batch["required"])
    assert required.dtype == np.bool_
    assert np.all(required)
    keys = np.asarray(batch["keys"])
    assert np.array_equal(keys[:, 0], keys[:, 1])


def test_build_missing_dedup_cue_and_labels():
    seeds = [772001, 772002]
    delays = [1, 2, 3]
    batch = reuse_world.build(seeds, delays, condition="missing")

    env = batch["env"]
    slot = np.asarray(env["slot"])
    seed = np.asarray(env["seed"])
    labels = np.asarray(env["labels"])
    cue = np.asarray(batch["cue"])
    required = np.asarray(batch["required"])

    assert np.all(slot == 0)
    assert slot.shape[0] == len(seeds) * len(delays) * 2
    assert labels.dtype == np.bool_
    assert not np.any(labels)
    assert required.dtype == np.bool_
    assert not np.any(required)

    for s in seeds:
        mask = seed == s
        expected_rng = np.random.default_rng(7720000 + s)
        expected = expected_rng.standard_normal(VEC_DIM).astype(np.float64)
        expected /= np.linalg.norm(expected)
        expected = expected.astype(np.float32)
        for row_cue in cue[mask]:
            assert np.allclose(row_cue, expected)


def test_execute_missing_rejects_return_and_accepts_abstain():
    batch = reuse_world.build([772001], [1], condition="missing")
    n = int(batch["env"]["x"].shape[0])
    writes = np.zeros((n, 2), dtype=bool)
    cmds_return = np.full((n, 3), RETURN, dtype=np.int32)
    cmds_abstain = np.full((n, 3), ABSTAIN, dtype=np.int32)

    res_ret = reuse_world.execute(batch, writes, cmds_return)
    res_abs = reuse_world.execute(batch, writes, cmds_abstain)

    assert res_ret.dtype == np.bool_
    assert not np.any(res_ret)
    assert np.all(res_abs)


def test_execute_validation_rejects_bad_inputs():
    batch = reuse_world.build([772001], [1], condition="single")
    n = int(batch["env"]["x"].shape[0])
    good_writes = np.zeros((n, 2), dtype=bool)
    good_cmds = np.full((n, 3), ABSTAIN, dtype=np.int32)

    with pytest.raises(ValueError, match="writes"):
        reuse_world.execute(batch, good_writes.astype(np.int32), good_cmds)
    with pytest.raises(ValueError, match="writes"):
        reuse_world.execute(batch, good_writes[:, :1], good_cmds)
    with pytest.raises(ValueError, match="commands"):
        reuse_world.execute(batch, good_writes, good_cmds[:, :2])
    with pytest.raises(ValueError, match="commands"):
        reuse_world.execute(batch, good_writes, good_cmds.astype(np.float32))
    with pytest.raises(ValueError, match="commands"):
        bad_cmds = good_cmds.copy()
        bad_cmds[0, 0] = SAVE
        reuse_world.execute(batch, good_writes, bad_cmds)
