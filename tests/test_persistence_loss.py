"""Tests for J464-persistence-loss (experiments/persistence_loss.py)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from experiments import chain_fit, joint_batch, persistence_loss


def _make_tiny_params(seed: int = 1402) -> dict[str, jax.Array]:
    from experiments import memory_fit

    return memory_fit.init_memory_params(seed)


def _make_key(task: int, col1: int, d: int, col3: int, col4: int) -> list[int]:
    return [task, col1, d, col3, col4, 0, 0]


def test_selection_mask_filters_strictly():
    keys = jnp.asarray(
        [
            _make_key(0, 2000, 1, 0, 20),  # valid: d=1 -> t=9
            _make_key(0, 2031, 2, 1, 21),  # valid: d=2 -> t=10
            _make_key(1, 2000, 1, 0, 20),  # wrong task
            _make_key(0, 1999, 1, 0, 20),  # col1 below range
            _make_key(0, 2032, 2, 0, 21),  # col1 above range
            _make_key(0, 2005, 3, 0, 20),  # d not in {1, 2}
            _make_key(0, 2005, 1, 0, 19),  # col4 not in {20, 21}
            _make_key(0, 2005, 2, 0, 22),  # col4 not in {20, 21}
            _make_key(0, 2010, 1, 0, 20),  # valid key, but t=9 marked invalid
        ],
        dtype=jnp.int32,
    )
    valid = jnp.ones((keys.shape[0], 12), dtype=jnp.bool_)
    valid = valid.at[8, 9].set(False)

    mask = np.asarray(jax.jit(persistence_loss.selection_mask)(keys, valid))
    assert mask.shape == (9, 12)
    assert mask.dtype == np.bool_

    expected = np.zeros((9, 12), dtype=bool)
    expected[0, 9] = True
    expected[1, 10] = True
    np.testing.assert_array_equal(mask, expected)


def test_empty_mask_equals_joint_batch_stable_and_finite_grads():
    params = _make_tiny_params(1402)
    rng = np.random.default_rng(1402)
    b, t = 4, 12
    obs = jnp.asarray(rng.normal(size=(b, t, 78)).astype(np.float32))
    actions = jnp.asarray(rng.integers(0, 5, size=(b, t), dtype=np.int32))
    valid = jnp.ones((b, t), dtype=jnp.bool_)
    reset = jnp.zeros((b, t), dtype=jnp.bool_)
    keys = jnp.asarray(
        [
            _make_key(0, 100, 1, 0, 20),
            _make_key(1, 2000, 2, 0, 20),
            _make_key(0, 2000, 3, 0, 20),
            _make_key(0, 2000, 1, 0, 10),
        ],
        dtype=jnp.int32,
    )

    p_loss = jax.jit(persistence_loss.loss)(params, obs, actions, valid, reset, keys)
    s_loss = jax.jit(lambda p, o, a, v, r, k: joint_batch.loss(p, o, a, v, r, k, arm="stable"))(
        params, obs, actions, valid, reset, keys
    )
    assert np.isfinite(float(p_loss))
    np.testing.assert_allclose(np.asarray(p_loss), np.asarray(s_loss), rtol=0.0, atol=0.0)

    grads = jax.jit(jax.grad(persistence_loss.loss))(params, obs, actions, valid, reset, keys)
    for name, g in grads.items():
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite grad for {name}"


def test_numeric_hand_control_and_finite_grads():
    params = _make_tiny_params(1402)
    rng = np.random.default_rng(1402 + 1)
    b, t = 3, 12
    obs = jnp.asarray(rng.normal(size=(b, t, 78)).astype(np.float32))
    actions = jnp.asarray(rng.integers(0, 5, size=(b, t), dtype=np.int32))
    valid = jnp.ones((b, t), dtype=jnp.bool_)
    reset = jnp.zeros((b, t), dtype=jnp.bool_)
    keys = jnp.asarray(
        [
            _make_key(0, 2000, 1, 0, 20),  # selected at t=9
            _make_key(0, 2031, 2, 1, 21),  # selected at t=10
            _make_key(0, 5, 2, 0, 0),      # excluded (joint stable still applies)
        ],
        dtype=jnp.int32,
    )

    with jax.default_matmul_precision("highest"):
        base = float(joint_batch.loss(params, obs, actions, valid, reset, keys, arm="stable"))
        states, _ = chain_fit.scan_policy(params, obs, reset, arm="carry")
        st = np.asarray(states, dtype=np.float64)
        d0 = st[0, 9] - st[0, 8]
        d1 = st[1, 10] - st[1, 9]
        expected_pen = float(np.mean(np.concatenate([d0 * d0, d1 * d1])))
        expected_total = base + expected_pen

    got, grads = jax.jit(jax.value_and_grad(persistence_loss.loss))(
        params, obs, actions, valid, reset, keys
    )
    assert np.isfinite(float(got))
    np.testing.assert_allclose(float(got), expected_total, rtol=1e-5, atol=1e-6)
    for name, g in grads.items():
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite grad for {name}"
