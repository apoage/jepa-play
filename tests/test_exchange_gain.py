"""Tiny CPU unit tests for experiments/exchange_gain.py (J913)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import exchange_control
from experiments import exchange_gain


def _swap_operator(slots: int) -> dict[str, jax.Array]:
    """Synthetic operator parameters whose routing implements exact pair swap.

    For features [recv_flag, send_flag, is_self]:
      - recv=0, send=0, self=1 -> high (stay)
      - recv=1, send=1, self=0 -> high (swap to partner)
      - everything else        -> low
    """
    # Use a 2-unit hidden layer: h0 detects (self & ~recv), h1 detects (recv & send & ~self).
    w1 = jnp.array(
        [
            [-10.0, 10.0],
            [0.0, 10.0],
            [10.0, -10.0],
        ],
        dtype=jnp.float32,
    )
    b1 = jnp.array([-5.0, -15.0], dtype=jnp.float32)
    w2 = jnp.array([20.0, 20.0], dtype=jnp.float32)
    b2 = jnp.array(0.0, dtype=jnp.float32)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def test_sample_deterministic_and_legal() -> None:
    batch, slots = 16, 4
    c1 = exchange_gain.sample(batch, slots)
    c2 = exchange_gain.sample(batch, slots)
    assert c1.dtype == np.int32
    assert c1.shape == (batch,)
    np.testing.assert_array_equal(c1, c2)

    legal = np.array(
        [1 + i * slots + j for i in range(slots) for j in range(i + 1, slots)],
        dtype=np.int32,
    )
    assert set(c1.tolist()).issubset(set(legal.tolist()))

    # Verify exact match with default_rng(915000).integers over row-major upper triangle.
    rng = np.random.default_rng(915000)
    expected = legal[rng.integers(0, len(legal), size=batch)]
    np.testing.assert_array_equal(c1, expected)


def test_sample_edge_cases() -> None:
    empty = exchange_gain.sample(0, 1)
    assert empty.shape == (0,)
    assert empty.dtype == np.int32
    with pytest.raises(ValueError):
        exchange_gain.sample(2, 1)


def test_gain_oracle_sign_and_values() -> None:
    slots, dim = 4, 32
    op = _swap_operator(slots)

    # Orthogonal unit-basis vectors in slots 0..3.
    base = jnp.eye(slots, dim, dtype=jnp.float32)
    # World 0: goal is swap(0, 1) -> cmd(0, 1) should have positive gain (+4.0).
    # World 1: goal is base       -> cmd(0, 1) should have negative gain (-4.0).
    # World 2: goal is swap(0, 1) -> cmd(2, 3) breaks slots 2 and 3, gain -4.0.
    z = jnp.stack([base, base, base], axis=0)
    goal_swap01 = base.at[0].set(base[1]).at[1].set(base[0])
    goal = jnp.stack([goal_swap01, base, goal_swap01], axis=0)
    cmd = jnp.array([1 + 0 * slots + 1, 1 + 0 * slots + 1, 1 + 2 * slots + 3], dtype=jnp.int32)

    g = exchange_gain.gain(op, z, goal, cmd)
    assert g.dtype == jnp.float32
    assert g.shape == (3,)
    np.testing.assert_allclose(np.asarray(g), np.array([4.0, -4.0, -4.0], dtype=np.float32), atol=1e-5)


def test_gain_has_no_gradient_to_latent_or_operator() -> None:
    slots, dim = 4, 32
    op = _swap_operator(slots)
    base = jnp.eye(slots, dim, dtype=jnp.float32)[None, :, :]
    goal = base.at[0, 0].set(base[0, 1]).at[0, 1].set(base[0, 0])
    cmd = jnp.array([1 + 0 * slots + 1], dtype=jnp.int32)

    def sum_gain(op_p, z_p, g_p):
        return jnp.sum(exchange_gain.gain(op_p, z_p, g_p, cmd))

    g_op, g_z, g_goal = jax.grad(sum_gain, argnums=(0, 1, 2))(op, base, goal)
    assert jnp.allclose(g_z, 0.0)
    assert jnp.allclose(g_goal, 0.0)
    for leaf in g_op.values():
        assert jnp.allclose(leaf, 0.0)


def test_loss_matches_formula_and_is_differentiable() -> None:
    key = jax.random.PRNGKey(0)
    k_h, k_z, k_g = jax.random.split(key, 3)
    head = exchange_control.init(k_h)
    z = jax.random.normal(k_z, (4, 4, 32), dtype=jnp.float32)
    goal = jax.random.normal(k_g, (4, 4, 32), dtype=jnp.float32)
    cmd = jnp.asarray(exchange_gain.sample(4, 4), dtype=jnp.int32)
    target = jnp.array([1.0, -0.5, 0.0, 2.0], dtype=jnp.float32)

    val, grads = jax.value_and_grad(exchange_gain.loss)(head, z, goal, cmd, target)
    assert val.dtype == jnp.float32
    assert jnp.isfinite(val)

    all_logits = exchange_control.logits(head, z, goal)
    expected = jnp.mean(
        jnp.square(
            jnp.array(
                [all_logits[b, cmd[b]] - all_logits[b, 0] - target[b] for b in range(4)],
                dtype=jnp.float32,
            )
        )
    )
    np.testing.assert_allclose(float(val), float(expected), atol=1e-6)
    assert any(float(jnp.linalg.norm(g)) > 0.0 for g in grads.values())
