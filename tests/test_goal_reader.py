"""Tiny CPU tests for experiments/goal_reader.py (J895)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import goal_reader


def _normalize(a: jax.Array) -> jax.Array:
    return a / jnp.linalg.norm(a, axis=-1, keepdims=True)


def test_param_count_and_shapes() -> None:
    p = goal_reader.init(jax.random.PRNGKey(0))
    assert set(p.keys()) == {"w1", "b1", "w2", "b2", "unknown"}
    assert p["w1"].shape == (3, 16)
    assert p["b1"].shape == (16,)
    assert p["w2"].shape == (16,)
    assert p["b2"].shape == ()
    assert p["unknown"].shape == ()
    total = sum(int(v.size) for v in p.values())
    assert total == 82
    assert jnp.all(p["b1"] == 0)
    assert p["b2"] == 0
    assert p["unknown"] == 0


def test_logits_read_loss_and_grads_arbitrary_d() -> None:
    p = goal_reader.init(jax.random.PRNGKey(1))
    k1, k2 = jax.random.split(jax.random.PRNGKey(2))
    for d in (1, 5, 11):
        b, n = 2, 4
        x = _normalize(jax.random.normal(k1, (b, n, d)))
        q = _normalize(jax.random.normal(k2, (b, n, d)))
        lg = goal_reader.logits(p, x, q)
        assert lg.shape == (b, n, n + 1)
        assert jnp.all(jnp.isfinite(lg))

        pred = goal_reader.read(p, x, q)
        assert pred.shape == (b, n)
        assert pred.dtype == jnp.int32

        labels = jnp.array([[0, 1, 2, n], [n, 3, 1, 0]], dtype=jnp.int32)
        val, grads = jax.value_and_grad(goal_reader.loss)(p, x, q, labels)
        assert val.shape == ()
        assert jnp.isfinite(val)
        for name, g in grads.items():
            assert g.shape == p[name].shape
            assert jnp.all(jnp.isfinite(g))


def test_permutation_equivariance() -> None:
    p = goal_reader.init(jax.random.PRNGKey(3))
    k1, k2 = jax.random.split(jax.random.PRNGKey(4))
    b, n, d = 2, 4, 6
    x = _normalize(jax.random.normal(k1, (b, n, d)))
    q = _normalize(jax.random.normal(k2, (b, n, d)))

    perm_x = jnp.array([2, 0, 3, 1], dtype=jnp.int32)
    perm_q = jnp.array([3, 1, 0, 2], dtype=jnp.int32)

    lg = goal_reader.logits(p, x, q)
    lg_perm = goal_reader.logits(p, x[:, perm_x, :], q[:, perm_q, :])

    expected_candidates = lg[:, perm_q, :][:, :, perm_x]
    expected_unk = lg[:, perm_q, n : n + 1]
    expected = jnp.concatenate([expected_candidates, expected_unk], axis=-1)
    assert jnp.allclose(lg_perm, expected, atol=1e-5)


def test_ties_not_excluded_in_second_place_features() -> None:
    # Identical unit vectors: all s_ij == 1.0, so max_{k!=j} s_ik and max_{r!=i} s_rj must be 1.0.
    b, n, d = 1, 3, 4
    vec = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    x = jnp.broadcast_to(vec, (b, n, d))
    q = jnp.broadcast_to(vec, (b, n, d))

    feats = goal_reader._pairwise_features(x, q)
    assert feats.shape == (b, n, n, 3)
    assert jnp.allclose(feats, 1.0)
    assert jnp.all(jnp.isfinite(feats))
