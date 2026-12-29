"""Tiny CPU tests for experiments/report_match.py (J910)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from experiments import report_match

EXPECTED_COUNTS = {
    "bilinear": 31 * 31 + 1,
    "mlp": 62 * 32 + 32 + 32 * 1 + 1,
}


def _param_count(params: dict[str, jax.Array]) -> int:
    return sum(int(v.size) for v in params.values())


@pytest.mark.parametrize("kind", report_match.KINDS)
def test_init_determinism_dtype_shapes_and_counts(kind: str) -> None:
    key = jax.random.PRNGKey(0)
    p1 = report_match.init(key, kind)
    p2 = report_match.init(key, kind)

    assert isinstance(p1, dict)
    assert set(p1.keys()) == set(p2.keys())
    for name, val in p1.items():
        assert isinstance(val, jax.Array)
        assert val.dtype == jnp.float32
        assert jnp.array_equal(val, p2[name])

    assert _param_count(p1) == EXPECTED_COUNTS[kind]

    if kind == "bilinear":
        assert p1["W"].shape == (31, 31)
        assert p1["b"].shape == ()
        assert jnp.all(p1["W"] == 0.0)
        assert p1["b"] == 0.0
    else:
        assert p1["W1"].shape == (62, 32)
        assert p1["b1"].shape == (32,)
        assert p1["W2"].shape == (32, 1)
        assert p1["b2"].shape == ()
        assert jnp.all(p1["b1"] == 0.0)
        assert p1["b2"] == 0.0


@pytest.mark.parametrize("kind", report_match.KINDS)
def test_logits_shape_and_finite_nonzero_grads(kind: str) -> None:
    k_init, k_q, k_k = jax.random.split(jax.random.PRNGKey(42), 3)
    p = report_match.init(k_init, kind)
    query = jax.random.normal(k_q, (3, 31), dtype=jnp.float32)
    keys = jax.random.normal(k_k, (3, 5, 31), dtype=jnp.float32)

    out = report_match.logits(p, query, keys, kind)
    assert out.shape == (3, 5)
    assert out.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out))

    target = jnp.arange(15, dtype=jnp.float32).reshape(3, 5) / 10.0

    def loss_fn(params: dict[str, jax.Array]) -> jax.Array:
        pred = report_match.logits(params, query, keys, kind)
        return jnp.mean((pred - target) ** 2)

    grads = jax.grad(loss_fn)(p)
    for name, g in grads.items():
        assert g.shape == p[name].shape
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad for {name}"
        assert float(jnp.max(jnp.abs(g))) > 0.0, f"zero grad for {name}"


@pytest.mark.parametrize("kind", report_match.KINDS)
def test_temporal_equivariance_and_no_cross_time_leakage(kind: str) -> None:
    k_init, k_q, k_k, k_alt = jax.random.split(jax.random.PRNGKey(7), 4)
    p = report_match.init(k_init, kind)
    if kind == "bilinear":
        p = {
            "W": jax.random.normal(k_init, (31, 31), dtype=jnp.float32),
            "b": jnp.array(0.25, dtype=jnp.float32),
        }

    query = jax.random.normal(k_q, (2, 31), dtype=jnp.float32)
    keys = jax.random.normal(k_k, (2, 6, 31), dtype=jnp.float32)
    perm = jnp.array([4, 1, 5, 0, 3, 2])

    out = report_match.logits(p, query, keys, kind)
    out_perm = report_match.logits(p, query, keys[:, perm, :], kind)
    assert jnp.allclose(out_perm, out[:, perm], atol=1e-6, rtol=1e-5)

    keys_mod = keys.at[:, 2, :].set(jax.random.normal(k_alt, (2, 31), dtype=jnp.float32))
    out_mod = report_match.logits(p, query, keys_mod, kind)
    keep = jnp.array([0, 1, 3, 4, 5])
    assert jnp.array_equal(out_mod[:, keep], out[:, keep])
