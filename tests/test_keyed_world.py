"""Unit tests for experiments.keyed_world (J768) using tiny CPU fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import keyed_world
from experiments.branch_env import ABSTAIN, RETURN, VEC_DIM


def _exact_key_writes(batch: dict) -> np.ndarray:
    """Explicit exact-key baseline: write slot k iff keys[i, k] == cue[i]."""
    keys = batch["keys"]
    cue = batch["cue"]
    return np.all(keys == cue[:, None, :], axis=-1)


def test_build_shapes_unit_keys_and_no_top_level_slot() -> None:
    batch = keyed_world.build([1, 2], [1, 2])
    assert set(batch.keys()) == {"env", "keys", "cue", "values"}
    assert "slot" not in batch

    env = batch["env"]
    n_total = env["x"].shape[0]
    assert n_total == 2 * 2 * 4
    assert batch["keys"].shape == (n_total, 2, VEC_DIM)
    assert batch["keys"].dtype == np.float32
    assert batch["cue"].shape == (n_total, VEC_DIM)
    assert batch["cue"].dtype == np.float32
    assert batch["values"].shape == (n_total, 2, VEC_DIM)
    assert batch["values"].dtype == np.float32

    norms = np.linalg.norm(batch["keys"], axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    np.testing.assert_array_equal(batch["values"][:, 0], env["x"][:, 1])
    np.testing.assert_array_equal(batch["values"][:, 1], env["x"][:, 3])

    for i in range(n_total):
        slot = int(env["slot"][i])
        np.testing.assert_array_equal(batch["cue"][i], batch["keys"][i, slot])


def test_order_reverses_keys() -> None:
    batch = keyed_world.build([7], [1])
    env = batch["env"]
    idx0 = int(np.where((env["order"] == 0) & (env["slot"] == 0))[0][0])
    idx1 = int(np.where((env["order"] == 1) & (env["slot"] == 0))[0][0])
    np.testing.assert_array_equal(batch["keys"][idx0, 0], batch["keys"][idx1, 1])
    np.testing.assert_array_equal(batch["keys"][idx0, 1], batch["keys"][idx1, 0])


def test_exact_key_rule_executes_perfectly_and_lure_abstains() -> None:
    batch = keyed_world.build([1, 2], [1, 2, 3])
    writes = _exact_key_writes(batch)
    commands, correct = keyed_world.execute(batch, writes)

    assert commands.shape == (batch["env"]["x"].shape[0], 3)
    assert commands.dtype == np.int32
    assert correct.shape == (batch["env"]["x"].shape[0], 3)
    assert correct.dtype == np.bool_
    assert bool(np.all(correct))
    assert bool(np.all(commands[:, 2] == ABSTAIN))


def test_cue_invariance_to_values() -> None:
    batch = keyed_world.build([3], [1])
    env = batch["env"]
    idx_s0 = int(np.where((env["order"] == 0) & (env["slot"] == 0))[0][0])
    idx_s1 = int(np.where((env["order"] == 0) & (env["slot"] == 1))[0][0])
    np.testing.assert_array_equal(batch["values"][idx_s0], batch["values"][idx_s1])
    np.testing.assert_array_equal(batch["keys"][idx_s0], batch["keys"][idx_s1])
    assert not np.array_equal(batch["cue"][idx_s0], batch["cue"][idx_s1])


def test_no_saves_and_constant_actions() -> None:
    batch = keyed_world.build([4], [1])
    n_total = batch["env"]["x"].shape[0]
    labels = batch["env"]["labels"]

    no_writes = np.zeros((n_total, 2), dtype=bool)
    cmds_none, ok_none = keyed_world.execute(batch, no_writes)
    assert bool(np.all(cmds_none == ABSTAIN))
    np.testing.assert_array_equal(ok_none, ~labels)

    always_0 = np.tile(np.array([True, False], dtype=bool), (n_total, 1))
    cmds_0, ok_0 = keyed_world.execute(batch, always_0)
    assert bool(np.all(cmds_0[:, 0] == RETURN))
    assert bool(np.all(cmds_0[:, 1:] == ABSTAIN))
    assert not bool(np.all(ok_0))

    always_1 = np.tile(np.array([False, True], dtype=bool), (n_total, 1))
    cmds_1, ok_1 = keyed_world.execute(batch, always_1)
    assert bool(np.all(cmds_1[:, 1] == RETURN))
    assert bool(np.all(cmds_1[:, 0] == ABSTAIN))
    assert bool(np.all(cmds_1[:, 2] == ABSTAIN))
    assert not bool(np.all(ok_1))


def test_both_writes_rejects_wrong_slot_on_non_duplicate() -> None:
    batch = keyed_world.build([5], [1])
    env = batch["env"]
    n_total = env["x"].shape[0]
    both = np.ones((n_total, 2), dtype=bool)
    cmds, ok = keyed_world.execute(batch, both)

    assert bool(np.all(cmds[:, 1] == RETURN))
    assert bool(np.all(cmds[:, 0] == ABSTAIN))
    assert bool(np.all(cmds[:, 2] == ABSTAIN))

    slot0_mask = env["slot"] == 0
    slot1_mask = env["slot"] == 1
    assert bool(np.all(~ok[slot0_mask, 0]))
    assert bool(np.all(~ok[slot0_mask, 1]))
    assert bool(np.all(ok[slot0_mask, 2]))
    assert bool(np.all(ok[slot1_mask]))


def test_duplicate_keys_overwrite_and_both_saves() -> None:
    batch = keyed_world.build([6, 7], [1, 2], duplicate=True)
    env = batch["env"]
    n_total = env["x"].shape[0]
    assert n_total == 2 * 2 * 2
    assert bool(np.all(env["slot"] == 1))

    np.testing.assert_array_equal(batch["keys"][:, 0], batch["keys"][:, 1])
    np.testing.assert_array_equal(batch["cue"], batch["keys"][:, 0])

    writes = _exact_key_writes(batch)
    assert bool(np.all(writes))

    cmds, ok = keyed_world.execute(batch, writes)
    assert bool(np.all(ok))
    assert bool(np.all(cmds[:, 0] == ABSTAIN))
    assert bool(np.all(cmds[:, 1] == RETURN))
    assert bool(np.all(cmds[:, 2] == ABSTAIN))


def test_execute_validates_writes_shape_and_dtype() -> None:
    batch = keyed_world.build([8], [1])
    n_total = batch["env"]["x"].shape[0]
    with pytest.raises(ValueError, match="shape"):
        keyed_world.execute(batch, np.zeros((n_total, 3), dtype=bool))
    with pytest.raises(ValueError, match="dtype"):
        keyed_world.execute(batch, np.zeros((n_total, 2), dtype=np.int32))
