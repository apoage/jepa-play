"""CPU toy shape, purity, ablation, and finite-gradient tests for effect_predictor (J829)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import pytest

from experiments.effect_predictor import VALID_ARMS, infer, init, step


def _toy_batch(seed: int = 0, batch_size: int = 8):
    key = jax.random.PRNGKey(seed)
    k_x, k_y, k_a = jax.random.split(key, 3)
    x = jax.random.normal(k_x, (batch_size, 2, 3), dtype=jnp.float32)
    y = jnp.where(jax.random.normal(k_y, (batch_size, 2, 2)) >= 0.0, 1.0, -1.0).astype(jnp.float32)
    a = jax.random.randint(k_a, (batch_size,), minval=0, maxval=2, dtype=jnp.int32)
    return x, y, a


def test_init_and_infer_shapes_and_ablate():
    state = init(seed=42, width=24)
    x, _, _ = _toy_batch(seed=1, batch_size=6)

    logits, latents = infer(state, x, ablate=False)
    assert logits.shape == (6, 2)
    assert latents.shape == (6, 2, 24)
    assert logits.dtype == jnp.float32
    assert latents.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(logits))
    assert jnp.all(jnp.isfinite(latents))

    logits_ab, latents_ab = infer(state, x, ablate=True)
    assert logits_ab.shape == (6, 2)
    assert latents_ab.shape == (6, 2, 24)
    assert jnp.allclose(latents_ab, latents[:, jnp.array([1, 0]), :])
    assert jnp.allclose(logits_ab, logits[:, jnp.array([1, 0])])


@pytest.mark.parametrize("arm", VALID_ARMS)
def test_step_jit_finite_loss_and_params(arm: str):
    state = init(seed=7, width=24)
    x, y, a = _toy_batch(seed=3, batch_size=8)

    jit_step = functools.partial(jax.jit, static_argnames=("arm",))(step)
    new_state, loss = jit_step(state, x, y, a, arm=arm)

    assert loss.shape == ()
    assert loss.dtype == jnp.float32
    assert jnp.isfinite(loss)
    assert int(new_state.step_count) == 1

    # All updated parameters must remain finite FP32.
    for leaf in jax.tree.leaves(new_state.params):
        assert leaf.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(leaf))

    # Outcome encoder should move only in forecast/shuffled arms, not direct.
    outcome_diff = sum(
        float(jnp.max(jnp.abs(p1 - p0)))
        for p0, p1 in zip(
            jax.tree.leaves(state.params["outcome"]),
            jax.tree.leaves(new_state.params["outcome"]),
        )
    )
    if arm == "direct":
        assert outcome_diff == 0.0
    else:
        assert outcome_diff > 0.0


def test_same_param_structure_across_arms():
    s0 = init(seed=11, width=16)
    x, y, a = _toy_batch(seed=5, batch_size=4)
    shapes0 = jax.tree.map(lambda t: t.shape, s0.params)

    for arm in VALID_ARMS:
        s1, _ = step(s0, x, y, a, arm=arm)
        shapes1 = jax.tree.map(lambda t: t.shape, s1.params)
        assert shapes0 == shapes1


def test_invalid_arm_raises():
    state = init(seed=0, width=8)
    x, y, a = _toy_batch(seed=0, batch_size=4)
    with pytest.raises(ValueError, match="Unknown arm"):
        step(state, x, y, a, arm="invalid")
