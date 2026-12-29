"""Tests for experiments/exchange_control.py (J878)."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exchange_control as ec


def test_init_shapes_and_dtypes():
    p = ec.init(jax.random.PRNGKey(0))
    assert set(p.keys()) == {"w1", "b1", "w2", "b2", "stop"}
    assert p["w1"].shape == (4, 16)
    assert p["b1"].shape == (16,)
    assert p["w2"].shape == (16,)
    assert p["b2"].shape == ()
    assert p["stop"].shape == ()


def test_legal_masking_and_stop():
    p = ec.init(jax.random.PRNGKey(1))
    k1, k2 = jax.random.split(jax.random.PRNGKey(2))
    b, n = 3, 4
    z = jax.random.normal(k1, (b, n, 32))
    goal = jax.random.normal(k2, (b, n, 32))

    out = ec.logits(p, z, goal)
    assert out.shape == (b, 1 + n * n)
    assert jnp.allclose(out[:, 0], p["stop"])

    for i in range(n):
        for j in range(n):
            idx = 1 + i * n + j
            if i < j:
                assert jnp.all(out[:, idx] > -1e8)
            else:
                assert jnp.all(out[:, idx] == -1e9)

    sel = ec.select(p, z, goal)
    assert sel.shape == (b,)
    assert sel.dtype == jnp.int32
    assert jnp.array_equal(sel, jnp.argmax(out, axis=-1).astype(jnp.int32))


def test_finite_gradients():
    p = ec.init(jax.random.PRNGKey(3))
    k1, k2 = jax.random.split(jax.random.PRNGKey(4))
    b, n = 2, 4
    z = jax.random.normal(k1, (b, n, 32))
    goal = jax.random.normal(k2, (b, n, 32))

    acceptable = jnp.zeros((b, 1 + n * n), dtype=bool)
    acceptable = acceptable.at[0, 1 + 0 * n + 2].set(True)
    acceptable = acceptable.at[0, 1 + 1 * n + 3].set(True)
    acceptable = acceptable.at[1, 0].set(True)

    val, grads = jax.value_and_grad(ec.loss)(p, z, goal, acceptable)
    assert jnp.isfinite(val)
    for name, g in grads.items():
        assert g.shape == p[name].shape
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad for {name}"


def test_permutation_semantics():
    p = ec.init(jax.random.PRNGKey(5))
    k1, k2 = jax.random.split(jax.random.PRNGKey(6))
    b, n = 2, 4
    z = jax.random.normal(k1, (b, n, 32))
    goal = jax.random.normal(k2, (b, n, 32))

    # Reversing both z and goal with a permutation pi flips pairs (i, j) -> (pi[i], pi[j]).
    # When pi[i] < pi[j], the MLP logit for (i, j) equals the logit for (pi[i], pi[j]).
    perm = jnp.array([1, 3, 0, 2])
    z_p = z[:, perm, :]
    g_p = goal[:, perm, :]

    out = ec.logits(p, z, goal)
    out_p = ec.logits(p, z_p, g_p)

    # STOP is invariant to slot permutation.
    assert jnp.allclose(out[:, 0], out_p[:, 0])

    # For any pair (a, b) with a < b and perm[a] < perm[b], logits match directly.
    for a in range(n):
        for c in range(a + 1, n):
            pa, pc = int(perm[a]), int(perm[c])
            if pa < pc:
                assert jnp.allclose(
                    out_p[:, 1 + a * n + c],
                    out[:, 1 + pa * n + pc],
                    atol=1e-5,
                )


def test_zero_norms():
    p = ec.init(jax.random.PRNGKey(7))
    b, n = 2, 3
    z = jnp.zeros((b, n, 32), dtype=jnp.float32)
    goal = jnp.zeros((b, n, 32), dtype=jnp.float32)

    out = ec.logits(p, z, goal)
    assert jnp.all(jnp.isfinite(out))

    acceptable = jnp.zeros((b, 1 + n * n), dtype=bool).at[:, 0].set(True)
    val, grads = jax.value_and_grad(ec.loss)(p, z, goal, acceptable)
    assert jnp.isfinite(val)
    for name, g in grads.items():
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad for {name} on zero norms"
