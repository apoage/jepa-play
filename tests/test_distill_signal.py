"""CPU-only unit tests for experiments.distill_signal (J653)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from experiments import distill_signal
from jepa_play import predictive


def _synthetic_batch(seed: int = 0, batch_size: int = 4, seq_len: int = 5) -> dict[str, jax.Array]:
    keys = jax.random.split(jax.random.PRNGKey(seed), 5)
    x = jax.random.normal(keys[0], (batch_size, seq_len, predictive.OBS_DIM), dtype=jnp.float32)
    mask = jax.random.bernoulli(keys[1], p=0.8, shape=(batch_size, seq_len))
    future = jax.random.normal(keys[2], (batch_size, 2, predictive.OBS_DIM), dtype=jnp.float32)
    goals = jax.random.normal(keys[3], (batch_size, 2, predictive.OBS_DIM), dtype=jnp.float32)
    labels = jax.random.randint(keys[4], (batch_size, 2), 0, 2, dtype=jnp.int32)
    return {
        "x": x,
        "mask": mask,
        "future": future,
        "goals": goals,
        "labels": labels,
    }


def test_teacher_predictions_shape_and_no_target_access():
    params = predictive.init(jax.random.PRNGKey(11), width=16)
    batch = _synthetic_batch(seed=1, batch_size=6, seq_len=4)
    preds = distill_signal.teacher_predictions(params, batch)
    assert preds.shape == (6, 2, predictive.OBS_DIM)
    assert bool(jnp.all(jnp.isfinite(preds)))


def test_gram_mse_zero_when_identical_or_scaled():
    x = jax.random.normal(jax.random.PRNGKey(2), (4, 2, predictive.OBS_DIM), dtype=jnp.float32)
    assert float(distill_signal.gram_mse(x, x)) < 1e-10
    assert float(distill_signal.gram_mse(x, 3.5 * x)) < 1e-8


def test_gram_mse_positive_when_different():
    k1, k2 = jax.random.split(jax.random.PRNGKey(3))
    a = jax.random.normal(k1, (4, 2, predictive.OBS_DIM), dtype=jnp.float32)
    b = jax.random.normal(k2, (4, 2, predictive.OBS_DIM), dtype=jnp.float32)
    assert float(distill_signal.gram_mse(a, b)) > 1e-3


def test_distill_loss_equals_base_plus_gram_mse():
    params = predictive.init(jax.random.PRNGKey(12), width=16)
    target = predictive.initial_target(params)
    batch = _synthetic_batch(seed=4, batch_size=5, seq_len=4)
    teacher = jax.random.normal(jax.random.PRNGKey(99), (5, 2, predictive.OBS_DIM), dtype=jnp.float32)
    batch["teacher"] = teacher
    key = jax.random.PRNGKey(7)

    model = distill_signal.make_model()
    base = predictive.loss(params, target, batch, key, arm="jepa")
    student = distill_signal.teacher_predictions(params, batch)
    expected = base + 1.0 * distill_signal.gram_mse(student, teacher)
    actual = model.loss(params, target, batch, key, arm="jepa")
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)


def test_distill_loss_stop_gradient_on_teacher():
    params = predictive.init(jax.random.PRNGKey(13), width=16)
    target = predictive.initial_target(params)
    batch = _synthetic_batch(seed=5, batch_size=3, seq_len=4)
    teacher = jax.random.normal(jax.random.PRNGKey(100), (3, 2, predictive.OBS_DIM), dtype=jnp.float32)
    key = jax.random.PRNGKey(8)
    model = distill_signal.make_model()

    def loss_wrt_teacher(t):
        b = dict(batch)
        b["teacher"] = t
        return model.loss(params, target, b, key, arm="jepa")

    grad_t = jax.grad(loss_wrt_teacher)(teacher)
    assert float(jnp.max(jnp.abs(grad_t))) == 0.0


def test_make_model_forwards_supervised_and_ema():
    params = predictive.init(jax.random.PRNGKey(11), width=16)
    target = predictive.initial_target(params)
    batch = _synthetic_batch(seed=6, batch_size=4, seq_len=4)
    key = jax.random.PRNGKey(9)
    model = distill_signal.make_model()

    sup_base = predictive.loss(params, target, batch, key, arm="supervised")
    sup_model = model.loss(params, target, batch, key, arm="supervised")
    np.testing.assert_allclose(np.asarray(sup_model), np.asarray(sup_base), rtol=1e-6, atol=1e-6)

    new_target = model.update_target(target, params, decay=0.99)
    ref_target = predictive.update_target(target, params, decay=0.99)
    for k in ref_target:
        np.testing.assert_allclose(np.asarray(new_target[k]), np.asarray(ref_target[k]), rtol=1e-6, atol=1e-6)
