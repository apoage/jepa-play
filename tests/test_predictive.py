"""Unit tests for jepa_play.predictive (J598-jepa-core)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play import predictive


def _make_batch(key, n=8, t=6):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = jax.random.normal(k1, (n, t, 32), dtype=jnp.float32)
    mask = jnp.ones((n, t), dtype=jnp.bool_)
    mask = mask.at[:, -2:].set(False)
    future = jax.random.normal(k2, (n, 2, 32), dtype=jnp.float32)
    goals = jax.random.normal(k3, (n, 2, 32), dtype=jnp.float32)
    labels = jax.random.randint(k4, (n, 2), 0, 2, dtype=jnp.int32)
    return {
        "x": x,
        "mask": mask,
        "future": future,
        "goals": goals,
        "labels": labels,
    }


def test_shapes_and_param_counts():
    key = jax.random.PRNGKey(0)
    params = predictive.init(key, width=112)
    counts = predictive.parameter_counts(params)
    assert counts["total"] == predictive.count_params(params)
    assert 60_000 <= counts["total"] <= 72_000
    assert counts["jepa_active"] + counts["supervised"] == counts["total"]
    assert counts["supervised_active"] + counts["predictor"] == counts["total"]

    batch = _make_batch(jax.random.PRNGKey(1), n=5, t=6)
    target = predictive.initial_target(params)
    assert set(target.keys()) == set(predictive.ENCODER_KEYS)

    enc_full = predictive.encode(params, batch["x"])
    enc_tgt = predictive.encode(target, batch["x"])
    assert enc_full.shape == (5, 6, 32)
    assert np.allclose(enc_full, enc_tgt)

    h = predictive.context(params, batch["x"], batch["mask"])
    assert h.shape == (5, 112)

    actions = jnp.array([0, 1, 0, 1, 0], dtype=jnp.int32)
    pred = predictive.predict(params, h, actions)
    assert pred.shape == (5, 32)

    logits = predictive.supervised(params, h, batch["goals"][:, 0, :])
    assert logits.shape == (5, 2)


def test_action_effects_are_distinct():
    params = predictive.init(jax.random.PRNGKey(2), width=112)
    h = jax.random.normal(jax.random.PRNGKey(3), (4, 112), dtype=jnp.float32)
    p0 = predictive.predict(params, h, jnp.zeros((4,), dtype=jnp.int32))
    p1 = predictive.predict(params, h, jnp.ones((4,), dtype=jnp.int32))
    assert not jnp.allclose(p0, p1)
    assert float(jnp.linalg.norm(p0 - p1)) > 1e-2


def test_mask_prevents_updates():
    params = predictive.init(jax.random.PRNGKey(4), width=112)
    x = jax.random.normal(jax.random.PRNGKey(5), (4, 6, 32), dtype=jnp.float32)
    mask = jnp.array(
        [
            [True, True, True, False, False, False],
            [True, False, False, False, False, False],
            [False, False, False, False, False, False],
            [True, True, False, True, False, False],
        ],
        dtype=jnp.bool_,
    )
    h_base = predictive.context(params, x, mask)
    # Perturb only masked-out positions
    x_perturbed = x + (~mask)[:, :, None] * 100.0
    h_pert = predictive.context(params, x_perturbed, mask)
    assert jnp.allclose(h_base, h_pert, atol=1e-6)
    # All-False row must remain zero
    assert jnp.allclose(h_base[2], 0.0, atol=1e-6)


def test_jepa_no_label_or_goal_leakage():
    params = predictive.init(jax.random.PRNGKey(6), width=112)
    target = predictive.initial_target(params)
    batch = _make_batch(jax.random.PRNGKey(7), n=8, t=6)
    loss_key = jax.random.PRNGKey(8)

    l1 = predictive.loss(params, target, batch, loss_key, arm="jepa")
    batch_flipped = dict(batch)
    batch_flipped["labels"] = 1 - batch["labels"]
    batch_flipped["goals"] = batch["goals"] * -10.0
    l2 = predictive.loss(params, target, batch_flipped, loss_key, arm="jepa")
    assert jnp.allclose(l1, l2, atol=1e-7)

    # Without labels/goals keys at all, JEPA loss still works
    batch_minimal = {k: batch[k] for k in ("x", "mask", "future")}
    l3 = predictive.loss(params, target, batch_minimal, loss_key, arm="jepa")
    assert jnp.allclose(l1, l3, atol=1e-7)


def test_stopped_target_gradients_and_arm_isolation():
    params = predictive.init(jax.random.PRNGKey(9), width=112)
    target = predictive.initial_target(params)
    batch = _make_batch(jax.random.PRNGKey(10), n=8, t=6)
    loss_key = jax.random.PRNGKey(11)

    def jepa_fn(p, t):
        return predictive.loss(p, t, batch, loss_key, arm="jepa")

    grads_p, grads_t = jax.grad(jepa_fn, argnums=(0, 1))(params, target)
    # Target encoder must receive zero gradient
    for k in predictive.ENCODER_KEYS:
        assert jnp.allclose(grads_t[k], 0.0, atol=1e-7)
    # Supervised head unused in JEPA arm
    for k in predictive.SUP_KEYS:
        assert jnp.allclose(grads_p[k], 0.0, atol=1e-7)
    # Online encoder and predictor receive nonzero gradients
    assert float(jnp.linalg.norm(grads_p["enc_w1"])) > 0.0
    assert float(jnp.linalg.norm(grads_p["pred_w_a"])) > 0.0

    def sup_fn(p, t):
        return predictive.loss(p, t, batch, loss_key, arm="supervised")

    s_grads_p, s_grads_t = jax.grad(sup_fn, argnums=(0, 1))(params, target)
    for k in predictive.ENCODER_KEYS:
        assert jnp.allclose(s_grads_t[k], 0.0, atol=1e-7)
    for k in predictive.PRED_KEYS:
        assert jnp.allclose(s_grads_p[k], 0.0, atol=1e-7)
    assert float(jnp.linalg.norm(s_grads_p["sup_w1"])) > 0.0


def test_ema_update_target():
    params = predictive.init(jax.random.PRNGKey(12), width=112)
    target = predictive.initial_target(params)
    new_params = {k: v + 1.0 for k, v in params.items()}
    updated = predictive.update_target(target, new_params, decay=0.9)
    assert set(updated.keys()) == set(predictive.ENCODER_KEYS)
    for k in predictive.ENCODER_KEYS:
        expected = 0.9 * target[k] + 0.1 * new_params[k]
        assert jnp.allclose(updated[k], expected, atol=1e-6)


def test_invalid_arm_raises():
    params = predictive.init(jax.random.PRNGKey(13), width=112)
    target = predictive.initial_target(params)
    batch = _make_batch(jax.random.PRNGKey(14), n=4, t=6)
    with pytest.raises(ValueError, match="Unknown arm"):
        predictive.loss(params, target, batch, jax.random.PRNGKey(15), arm="bogus")
