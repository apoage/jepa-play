"""Fixture tests for experiments/write_gate.py (J764, no real training)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from experiments import write_gate


def test_predict_causal_and_padding() -> None:
    logits = jnp.array([-10.0, 10.0, 0.0, -10.0, 0.0, 0.0], dtype=jnp.float32)
    b, t, d = 2, 4, write_gate.VEC_DIM
    v0 = jnp.ones((d,), dtype=jnp.float32)
    v1 = jnp.full((d,), 3.0, dtype=jnp.float32)
    v_pad = jnp.full((d,), 99.0, dtype=jnp.float32)

    x = jnp.stack(
        [
            jnp.stack([v0, v1, v_pad, v_pad]),
            jnp.stack([v0, v_pad, v_pad, v_pad]),
        ]
    )
    actions = jnp.array([[1, 0, 1, 1], [1, 1, 1, 1]], dtype=jnp.int32)
    mask = jnp.array([[True, True, False, False], [True, False, False, False]])

    out = write_gate.predict(logits, x, actions, mask)
    assert out.shape == (b, d)
    assert out.dtype == jnp.float32
    assert jnp.allclose(out[0], v0, atol=1e-4)
    assert jnp.allclose(out[1], v0, atol=1e-4)

    # Modifying padded positions must not affect output.
    x_alt = x.at[0, 2:].set(-123.0).at[1, 1:].set(456.0)
    out_alt = write_gate.predict(logits, x_alt, actions, mask)
    assert jnp.allclose(out, out_alt, atol=0.0)


def test_predict_zero_mask_returns_zeros() -> None:
    logits = jnp.full((write_gate.NUM_ACTIONS,), 5.0, dtype=jnp.float32)
    x = jnp.ones((3, 5, write_gate.VEC_DIM), dtype=jnp.float32)
    actions = jnp.zeros((3, 5), dtype=jnp.int32)
    mask = jnp.zeros((3, 5), dtype=jnp.bool_)

    out = write_gate.predict(logits, x, actions, mask)
    assert jnp.all(out == 0.0)


def test_gradients_only_for_executed_valid_actions() -> None:
    logits = jnp.zeros((write_gate.NUM_ACTIONS,), dtype=jnp.float32)
    x = jnp.ones((2, 3, write_gate.VEC_DIM), dtype=jnp.float32)
    actions = jnp.array([[0, 2, 5], [2, 2, 4]], dtype=jnp.int32)
    mask = jnp.array([[True, True, False], [True, False, False]])
    target = jnp.zeros((2, write_gate.VEC_DIM), dtype=jnp.float32)

    def loss_fn(p: jax.Array) -> jax.Array:
        pred = write_gate.predict(p, x, actions, mask)
        return jnp.mean(jnp.sum((pred - target) ** 2, axis=-1))

    grads = jax.grad(loss_fn)(logits)
    assert grads.shape == (write_gate.NUM_ACTIONS,)
    assert grads.dtype == jnp.float32
    assert float(jnp.abs(grads[0])) > 0.0
    assert float(jnp.abs(grads[2])) > 0.0
    # Unused or masked-only actions receive zero gradient.
    for unused in (1, 3, 4, 5):
        assert float(grads[unused]) == 0.0


def test_fit_arms_single_step_smoke_and_shuffle_mask() -> None:
    n, t, d = 16, 4, write_gate.VEC_DIM
    key = jax.random.PRNGKey(0)
    k_x, k_t = jax.random.split(key)
    x = jax.random.normal(k_x, (n, t, d), dtype=jnp.float32)
    target = jax.random.normal(k_t, (n, d), dtype=jnp.float32)
    actions = jnp.tile(jnp.array([0, 1, 2, 3], dtype=jnp.int32), (n, 1))
    mask = jnp.array(
        [[True, True, True, i % 2 == 0] for i in range(n)],
        dtype=jnp.bool_,
    )

    for arm in write_gate.ARMS:
        logits, losses = write_gate.fit(x, actions, mask, target, seed=11, arm=arm, steps=1)
        assert logits.shape == (write_gate.NUM_ACTIONS,)
        assert logits.dtype == jnp.float32
        assert losses.shape == (1,)
        assert bool(jnp.all(jnp.isfinite(logits)))
        assert bool(jnp.all(jnp.isfinite(losses)))

    # Erased arm only updates logit 0 on a 1-step fit.
    erased_logits, _ = write_gate.fit(x, actions, mask, target, seed=11, arm="erased", steps=1)
    assert jnp.all(erased_logits[1:] == 0.0)
    assert float(jnp.abs(erased_logits[0])) > 0.0

    with pytest.raises(ValueError, match="Unknown arm"):
        write_gate.fit(x, actions, mask, target, seed=11, arm="bogus", steps=1)
