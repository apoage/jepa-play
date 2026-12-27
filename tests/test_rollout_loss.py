"""Unit tests for J485-rollout-loss (CPU-only, synthetic/random inputs)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import joint_batch, rollout_loss
from jepa_play import read_action


def _make_fake_params(seed: int = 1402):
    rng = np.random.default_rng(seed)
    return {
        name: jnp.asarray(rng.normal(0.0, 0.1, size=shape), dtype=jnp.float32)
        for name, shape in read_action.PARAM_SHAPES.items()
    }


def _make_fake_batch(seed: int = 1402, batch_size: int = 4, seq_len: int = 12):
    rng = np.random.default_rng(seed)
    obs = jnp.asarray(rng.normal(0.0, 0.2, size=(batch_size, seq_len, 78)), dtype=jnp.float32)
    actions = jnp.asarray(rng.integers(0, read_action.NUM_ACTIONS, size=(batch_size, seq_len)), dtype=jnp.int32)
    valid = np.ones((batch_size, seq_len), dtype=bool)
    valid[0, 6:] = False
    valid[2, 5:] = False
    valid_j = jnp.asarray(valid, dtype=jnp.bool_)
    reset = jnp.zeros((batch_size, seq_len), dtype=jnp.bool_)
    # task=0 d=2 -> t=3; task=1 d=2 -> t=4; task=0 d=1 -> unselected; task=1 d=1 -> unselected
    keys = jnp.asarray(
        [
            [0, 0, 2, 0, 0, 0, 0],
            [1, 0, 2, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )
    return obs, actions, valid_j, reset, keys


def _reference_loss(params, obs, actions, valid, keys, arm: str):
    batch_size, seq_len, _ = obs.shape
    with jax.default_matmul_precision("highest"):
        h = jnp.broadcast_to(params["h0"], (batch_size, read_action.STATE_DIM))
        states = []
        logits = []
        for t in range(seq_len):
            out = read_action.step(params, obs[:, t, :], h)
            h = out.state
            states.append(h)
            logits.append(out.logits)
        states_arr = jnp.stack(states, axis=1)
        logits_arr = jnp.stack(logits, axis=1)

        valid_f = valid.astype(jnp.float32)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits_arr, actions)
        ce_loss = jnp.sum(ce * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)

        mask = joint_batch.selection_mask(keys, valid)
        selected_diffs_stable = []
        selected_diffs_extra = []
        for b in range(batch_size):
            for t in range(1, seq_len):
                if bool(mask[b, t]):
                    s_prev = states_arr[b, t - 1]
                    s_curr = states_arr[b, t]
                    selected_diffs_stable.append((s_curr - s_prev) ** 2)
                    if arm == "double":
                        selected_diffs_extra.append((s_curr - s_prev) ** 2)
                    elif arm == "rollout":
                        o_t = obs[b, t]
                        out1 = read_action.step(params, o_t[None, :], s_curr[None, :])
                        out2 = read_action.step(params, o_t[None, :], out1.state)
                        selected_diffs_extra.append((out2.state[0] - s_prev) ** 2)

        if not selected_diffs_stable:
            return ce_loss

        stab_loss = jnp.mean(jnp.stack(selected_diffs_stable, axis=0))
        extra_loss = jnp.mean(jnp.stack(selected_diffs_extra, axis=0))
        return ce_loss + stab_loss + extra_loss


@pytest.mark.parametrize("arm", ("double", "rollout"))
def test_numerical_reference_and_gradients(arm: str):
    params = _make_fake_params(1402)
    obs, actions, valid, reset, keys = _make_fake_batch(1402)

    got_val, got_grad = jax.value_and_grad(
        lambda p: rollout_loss.loss(p, obs, actions, valid, reset, keys, arm=arm)
    )(params)
    ref_val, ref_grad = jax.value_and_grad(
        lambda p: _reference_loss(p, obs, actions, valid, keys, arm=arm)
    )(params)

    assert np.isfinite(float(got_val))
    np.testing.assert_allclose(np.asarray(got_val), np.asarray(ref_val), rtol=1e-5, atol=1e-6)
    for k in params:
        assert np.all(np.isfinite(np.asarray(got_grad[k])))
        np.testing.assert_allclose(
            np.asarray(got_grad[k]), np.asarray(ref_grad[k]), rtol=1e-4, atol=1e-5
        )


@pytest.mark.parametrize("arm", ("double", "rollout"))
def test_jit_empty_selection_exact_zero_penalty(arm: str):
    params = _make_fake_params(1402)
    obs, actions, valid, reset, _ = _make_fake_batch(1402)
    # All d=1 so selection_mask is all False
    keys_empty = jnp.asarray([[0, 0, 1, 0, 0, 0, 0]] * obs.shape[0], dtype=jnp.int32)

    jit_loss = jax.jit(lambda p: rollout_loss.loss(p, obs, actions, valid, reset, keys_empty, arm=arm))
    jit_base = jax.jit(lambda p: joint_batch.loss(p, obs, actions, valid, reset, keys_empty, arm="stable"))
    val, grad = jax.value_and_grad(jit_loss)(params)
    base_val = jit_base(params)

    assert np.isfinite(float(val))
    np.testing.assert_array_equal(np.asarray(val), np.asarray(base_val))
    for k in params:
        assert np.all(np.isfinite(np.asarray(grad[k])))


@pytest.mark.parametrize("arm", ("double", "rollout"))
def test_padding_is_ignored(arm: str):
    params = _make_fake_params(1402)
    obs, actions, valid, reset, keys = _make_fake_batch(1402)

    rng = np.random.default_rng(999)
    obs_mod = np.array(obs, copy=True)
    act_mod = np.array(actions, copy=True)
    pad = ~np.array(valid)
    obs_mod[pad] = rng.normal(5.0, 2.0, size=obs_mod[pad].shape).astype(np.float32)
    act_mod[pad] = 3

    v1 = rollout_loss.loss(params, obs, actions, valid, reset, keys, arm=arm)
    v2 = rollout_loss.loss(
        params,
        jnp.asarray(obs_mod),
        jnp.asarray(act_mod),
        valid,
        reset,
        keys,
        arm=arm,
    )
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v2), rtol=0.0, atol=1e-7)


def test_reject_unknown_arm():
    params = _make_fake_params(1402)
    obs, actions, valid, reset, keys = _make_fake_batch(1402)
    with pytest.raises(ValueError, match="Unknown arm"):
        rollout_loss.loss(params, obs, actions, valid, reset, keys, arm="unknown")
