"""Unit tests for experiments.joint_batch (J406-joint-batch).

Uses DEV fixtures only (revision_seed=1402, revision_n=2,
memory_seeds=(1402, 1403)) and untrained init params. No optimizer steps.
"""

from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import joint_batch


def _dev_batch():
    return joint_batch.training_batch(
        revision_seed=1402,
        revision_n=2,
        memory_seeds=(1402, 1403),
    )


def test_schema_counts_determinism_and_padding():
    b1 = _dev_batch()
    b2 = _dev_batch()

    assert set(b1.keys()) == {"obs", "actions", "valid", "reset", "keys"}
    # Revision: n=2 * delays=2 * sides=2 * kinds=3 = 24
    # Memory: seeds=2 * delays=2 * orders=2 * goals=2 * modes=7 = 112
    n_rev = 24
    n_mem = 112
    n_total = n_rev + n_mem

    assert b1["obs"].shape == (n_total, 12, 78)
    assert b1["obs"].dtype == np.float32
    assert b1["actions"].shape == (n_total, 12)
    assert b1["actions"].dtype == np.int32
    assert b1["valid"].shape == (n_total, 12)
    assert b1["valid"].dtype == np.bool_
    assert b1["reset"].shape == (n_total, 12)
    assert b1["reset"].dtype == np.bool_
    assert not np.any(b1["reset"])
    assert b1["keys"].shape == (n_total, 7)
    assert b1["keys"].dtype == np.int32

    for k in b1:
        assert np.array_equal(b1[k], b2[k])

    # Revision keys: task=0, mode_index=0, col6=0
    rev_keys = b1["keys"][:n_rev]
    assert np.all(rev_keys[:, 0] == 0)
    assert np.all(rev_keys[:, 5] == 0)
    assert np.all(rev_keys[:, 6] == 0)
    assert set(rev_keys[:, 2].tolist()) == {1, 2}

    # Memory keys: task=1, mode_index in 0..6, col6=0
    mem_keys = b1["keys"][n_rev:]
    assert np.all(mem_keys[:, 0] == 1)
    assert set(mem_keys[:, 5].tolist()) == set(range(7))
    assert np.all(mem_keys[:, 6] == 0)
    assert set(mem_keys[:, 2].tolist()) == {1, 2}

    # Right-zero padding and contiguous valid mask
    for r in range(n_total):
        v = b1["valid"][r]
        n_valid = int(np.sum(v))
        assert n_valid > 0
        assert np.all(v[:n_valid])
        assert not np.any(v[n_valid:])
        assert np.all(b1["obs"][r, n_valid:] == 0.0)
        assert np.all(b1["actions"][r, n_valid:] == 0)


def test_selection_mask_offsets_and_valid_gate():
    keys = jnp.asarray(
        [
            [0, 0, 1, 0, 0, 0, 0],  # rev d=1 -> none
            [0, 0, 2, 0, 0, 0, 0],  # rev d=2 -> t=3
            [1, 0, 1, 0, 0, 0, 0],  # mem d=1 -> none
            [1, 0, 2, 0, 0, 3, 0],  # mem d=2 -> t=4
            [1, 0, 2, 0, 0, 3, 0],  # mem d=2 but masked out by valid
        ],
        dtype=jnp.int32,
    )
    valid = jnp.ones((5, 12), dtype=bool)
    valid = valid.at[4, 4].set(False)

    mask = np.asarray(joint_batch.selection_mask(keys, valid))
    assert mask.shape == (5, 12)
    assert not np.any(mask[0])
    assert np.where(mask[1])[0].tolist() == [3]
    assert not np.any(mask[2])
    assert np.where(mask[3])[0].tolist() == [4]
    assert not np.any(mask[4])


def test_loss_arithmetic_and_empty_selection(monkeypatch):
    # Deterministic fake states [B=2, T=6, D=2] and logits [B=2, T=6, A=3]
    states = jnp.zeros((2, 6, 2), dtype=jnp.float32)
    states = states.at[0, 2].set(jnp.array([1.0, 0.0]))
    states = states.at[0, 3].set(jnp.array([3.0, 4.0]))  # diff=(2,4), sq_sum=20
    states = states.at[1, 3].set(jnp.array([0.0, 1.0]))
    states = states.at[1, 4].set(jnp.array([0.0, 3.0]))  # diff=(0,2), sq_sum=4

    logits = jnp.zeros((2, 6, 3), dtype=jnp.float32)
    obs = jnp.zeros((2, 6, 78), dtype=jnp.float32)
    actions = jnp.zeros((2, 6), dtype=jnp.int32)
    valid = jnp.ones((2, 6), dtype=bool).at[:, 5].set(False)
    reset = jnp.zeros((2, 6), dtype=bool)
    keys = jnp.asarray(
        [
            [0, 0, 2, 0, 0, 0, 0],  # rev d=2 -> t=3
            [1, 0, 2, 0, 0, 1, 0],  # mem d=2 -> t=4
        ],
        dtype=jnp.int32,
    )

    fake_chain_fit = types.SimpleNamespace(
        scan_policy=lambda params, o, r, arm: (states, logits)
    )
    monkeypatch.setattr(joint_batch, "_get_chain_fit", lambda: fake_chain_fit)

    expected_ce = float(jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits[:, :5], actions[:, :5])))
    # 2 selected frames * D=2 = 4 coordinates; sum sq diffs = 20 + 4 = 24 -> mean = 6.0
    expected_stable = expected_ce + 6.0

    l_plain = float(joint_batch.loss({}, obs, actions, valid, reset, keys, arm="plain"))
    l_stable = float(joint_batch.loss({}, obs, actions, valid, reset, keys, arm="stable"))
    assert np.isclose(l_plain, expected_ce, atol=1e-6)
    assert np.isclose(l_stable, expected_stable, atol=1e-6)

    # Empty selection adds exact 0.0
    d1_keys = keys.at[:, 2].set(1)
    l_stable_empty = float(joint_batch.loss({}, obs, actions, valid, reset, d1_keys, arm="stable"))
    assert l_stable_empty == l_plain

    with pytest.raises(ValueError, match="Unknown arm"):
        joint_batch.loss({}, obs, actions, valid, reset, keys, arm="invalid")


def test_jit_and_no_key_leakage_with_untrained_init():
    from experiments import memory_fit

    batch = _dev_batch()
    params = memory_fit.init_memory_params(1402)
    obs = jnp.asarray(batch["obs"][:8], dtype=jnp.float32)
    actions = jnp.asarray(batch["actions"][:8], dtype=jnp.int32)
    valid = jnp.asarray(batch["valid"][:8], dtype=bool)
    reset = jnp.asarray(batch["reset"][:8], dtype=bool)
    keys = jnp.asarray(batch["keys"][:8], dtype=jnp.int32)

    jit_plain = jax.jit(lambda p, o, a, v, r, k: joint_batch.loss(p, o, a, v, r, k, arm="plain"))
    jit_stable = jax.jit(lambda p, o, a, v, r, k: joint_batch.loss(p, o, a, v, r, k, arm="stable"))

    l_p1 = float(jit_plain(params, obs, actions, valid, reset, keys))
    l_p2 = float(jit_plain(params, obs, actions, valid, reset, keys + 99))
    l_s = float(jit_stable(params, obs, actions, valid, reset, keys))

    assert np.isfinite(l_p1)
    assert np.isfinite(l_s)
    assert l_p1 == l_p2
    assert l_s >= l_p1
