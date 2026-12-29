"""Synthetic CPU tests for experiments/role_discrete.py (J875)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import role_discrete as rd
from experiments import role_operator as op


def _make_scorer_params(w1: jax.Array, b1: jax.Array, w2: jax.Array, b2: float = 0.0):
    return {
        "w1": jnp.asarray(w1, dtype=jnp.float32),
        "b1": jnp.asarray(b1, dtype=jnp.float32),
        "w2": jnp.asarray(w2, dtype=jnp.float32),
        "b2": jnp.asarray(b2, dtype=jnp.float32),
    }


def _make_z(key: jax.Array, b: int, n: int, d: int = 32) -> jax.Array:
    return jax.random.normal(key, (b, n, d), dtype=jnp.float32)


def test_duplicate_collision_not_repaired():
    # Feature 1 is sender flag. Positive weight on sender flag forces all
    # receivers to pick sender 1 (the only flagged actor), producing a duplicate.
    w1 = jnp.zeros((3, 16), dtype=jnp.float32).at[1, 0].set(4.0)
    b1 = jnp.zeros((16,), dtype=jnp.float32)
    w2 = jnp.zeros((16,), dtype=jnp.float32).at[0].set(4.0)
    params = _make_scorer_params(w1, b1, w2)

    flags = jnp.array([[0.0, 1.0, 0.0]], dtype=jnp.float32)
    z = _make_z(jax.random.PRNGKey(0), 1, 3, 32)

    dest = rd.destinations(params, flags)
    assert dest.shape == (1, 3)
    assert jnp.array_equal(dest, jnp.array([[1, 1, 1]]))

    out = rd.hard_step(params, z, flags)
    assert out.shape == (1, 3, 32)
    for recv in range(3):
        assert jnp.array_equal(out[0, recv], z[0, 1])

    stats = rd.route_stats(params, flags)
    assert stats["margin"].shape == (1,)
    assert stats["permutation"].shape == (1,)
    assert stats["finite"].shape == (1,)
    assert bool(stats["finite"][0]) is True
    assert bool(stats["permutation"][0]) is False
    assert float(stats["margin"][0]) > 0.0


def test_noop_self_route():
    # Feature 2 is self_mask (i == j). Positive weight selects identity route.
    w1 = jnp.zeros((3, 16), dtype=jnp.float32).at[2, 0].set(4.0)
    b1 = jnp.zeros((16,), dtype=jnp.float32)
    w2 = jnp.zeros((16,), dtype=jnp.float32).at[0].set(4.0)
    params = _make_scorer_params(w1, b1, w2)

    flags = jnp.array([[0.0, 1.0, 0.0, 1.0]], dtype=jnp.float32)
    z = _make_z(jax.random.PRNGKey(1), 1, 4, 32)

    dest = rd.destinations(params, flags)
    assert jnp.array_equal(dest, jnp.array([[0, 1, 2, 3]]))

    out = rd.hard_step(params, z, flags)
    assert jnp.array_equal(out, z)

    stats = rd.route_stats(params, flags)
    assert bool(stats["finite"][0]) is True
    assert bool(stats["permutation"][0]) is True
    assert float(stats["margin"][0]) > 0.0


def test_tie_zero_margin():
    # All-zero scorer produces uniform routing weights across all senders.
    w1 = jnp.zeros((3, 16), dtype=jnp.float32)
    b1 = jnp.zeros((16,), dtype=jnp.float32)
    w2 = jnp.zeros((16,), dtype=jnp.float32)
    params = _make_scorer_params(w1, b1, w2)

    flags = jnp.array([[0.0, 1.0, 0.0]], dtype=jnp.float32)
    z = _make_z(jax.random.PRNGKey(2), 1, 3, 32)

    dest = rd.destinations(params, flags)
    # JAX argmax breaks exact ties to the lowest index (0).
    assert jnp.array_equal(dest, jnp.array([[0, 0, 0]]))

    out = rd.hard_step(params, z, flags)
    for recv in range(3):
        assert jnp.array_equal(out[0, recv], z[0, 0])

    stats = rd.route_stats(params, flags)
    assert bool(stats["finite"][0]) is True
    assert bool(stats["permutation"][0]) is False
    assert float(stats["margin"][0]) == 0.0


def test_hand_authored_swap_route():
    # With exactly two actors flagged (1.0) and one unflagged (0.0), a scorer
    # that rewards recv=1 & send=1 & not-self swaps the two flagged actors while
    # leaving the unflagged actor on itself.
    # Features: [recv, send, self]
    w1 = jnp.zeros((3, 16), dtype=jnp.float32)
    # Unit 0: active only when recv=1, send=1, self=0 (swap flagged pair)
    w1 = w1.at[:, 0].set(jnp.array([2.0, 2.0, -3.0]))
    # Unit 1: active only when recv=0, send=0, self=1 (keep unflagged self)
    w1 = w1.at[:, 1].set(jnp.array([-2.0, -2.0, 3.0]))
    b1 = jnp.zeros((16,), dtype=jnp.float32).at[0].set(-3.0).at[1].set(-2.0)
    w2 = jnp.zeros((16,), dtype=jnp.float32).at[0].set(5.0).at[1].set(5.0)
    params = _make_scorer_params(w1, b1, w2)

    flags = jnp.array([[1.0, 0.0, 1.0]], dtype=jnp.float32)
    z = _make_z(jax.random.PRNGKey(3), 1, 3, 32)

    dest = rd.destinations(params, flags)
    assert jnp.array_equal(dest, jnp.array([[2, 1, 0]]))

    out = rd.hard_step(params, z, flags)
    assert jnp.array_equal(out[0, 0], z[0, 2])
    assert jnp.array_equal(out[0, 1], z[0, 1])
    assert jnp.array_equal(out[0, 2], z[0, 0])

    stats = rd.route_stats(params, flags)
    assert bool(stats["finite"][0]) is True
    assert bool(stats["permutation"][0]) is True
    assert float(stats["margin"][0]) > 0.0


def test_permutation_equivariance_unique_scores():
    # Use the swap-pair scorer on worlds with a unique argmax per receiver.
    w1 = jnp.zeros((3, 16), dtype=jnp.float32)
    w1 = w1.at[:, 0].set(jnp.array([2.0, 2.0, -3.0]))
    w1 = w1.at[:, 1].set(jnp.array([-2.0, -2.0, 3.0]))
    b1 = jnp.zeros((16,), dtype=jnp.float32).at[0].set(-3.0).at[1].set(-2.0)
    w2 = jnp.zeros((16,), dtype=jnp.float32).at[0].set(5.0).at[1].set(5.0)
    params = _make_scorer_params(w1, b1, w2)

    flags = jnp.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=jnp.float32)
    z = _make_z(jax.random.PRNGKey(4), 2, 3, 32)
    perm = jnp.array([2, 0, 1])

    out = rd.hard_step(params, z, flags)
    out_perm = rd.hard_step(params, z[:, perm, :], flags[:, perm])
    assert jnp.array_equal(out_perm, out[:, perm, :])

    stats = rd.route_stats(params, flags)
    stats_perm = rd.route_stats(params, flags[:, perm])
    assert jnp.allclose(stats_perm["margin"], stats["margin"])
    assert jnp.array_equal(stats_perm["permutation"], stats["permutation"])
    assert jnp.array_equal(stats_perm["finite"], stats["finite"])
