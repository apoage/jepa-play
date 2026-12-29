"""Unit tests for experiments.forecast_policy (J853)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import forecast_policy as fp
from experiments import inspect_core as ic
from jepa_play import predictive


def _make_batch(key: jax.Array, n: int = 4, t: int = 5, num_actions: int = fp.NUM_ACTIONS) -> dict[str, jax.Array]:
    kx, kp, ka, kf = jax.random.split(key, 4)
    return {
        "x": jax.random.normal(kx, (n, t, fp.OBS_DIM)),
        "prev": jax.random.randint(kp, (n, t), 0, num_actions + 1),
        "actions": jax.random.randint(ka, (n, t), 0, num_actions),
        "mask": jnp.ones((n, t), dtype=jnp.bool_),
        "future": jax.random.normal(kf, (n, t, fp.OBS_DIM)),
        "predict_mask": jnp.ones((n, t), dtype=jnp.bool_),
    }


def test_init_params_replaces_policy_w():
    key = jax.random.PRNGKey(0)
    params = fp.init_params(key, width=fp.WIDTH, num_actions=fp.NUM_ACTIONS)
    assert params["policy_w"].shape == (fp.OBS_DIM, fp.NUM_ACTIONS)
    assert params["policy_b"].shape == (fp.NUM_ACTIONS,)
    assert jnp.all(jnp.isfinite(params["policy_w"]))


def test_logits_shapes_and_swap():
    key = jax.random.PRNGKey(1)
    params = fp.init_params(key, width=fp.WIDTH, num_actions=fp.NUM_ACTIONS)
    h1 = jax.random.normal(jax.random.PRNGKey(2), (fp.WIDTH,))
    h2 = jax.random.normal(jax.random.PRNGKey(3), (2, 3, fp.WIDTH))

    l1 = fp.logits(params, h1)
    l2 = fp.logits(params, h2)
    l1_swap = fp.logits(params, h1, swap=True)
    assert l1.shape == (fp.NUM_ACTIONS,)
    assert l2.shape == (2, 3, fp.NUM_ACTIONS)
    assert l1_swap.shape == (fp.NUM_ACTIONS,)
    assert not jnp.allclose(l1, l1_swap)

    # Verify exact inner product definition with no skip
    for a in range(fp.NUM_ACTIONS):
        pred_a = ic._predict_latent(params, h1, jnp.asarray(a, dtype=jnp.int32))
        expected = jnp.dot(pred_a, params["policy_w"][:, a]) + params["policy_b"][a]
        assert jnp.allclose(l1[a], expected, atol=1e-5)


def test_step_shapes_and_swap():
    key = jax.random.PRNGKey(4)
    params = fp.init_params(key, width=fp.WIDTH, num_actions=fp.NUM_ACTIONS)
    n = 3
    h = jnp.zeros((n, fp.WIDTH), dtype=jnp.float32)
    x = jax.random.normal(jax.random.PRNGKey(5), (n, fp.OBS_DIM))
    prev = jnp.full((n,), fp.NUM_ACTIONS, dtype=jnp.int32)

    h_new, out = fp.step(params, h, x, prev)
    h_swap, out_swap = fp.step(params, h, x, prev, swap=True)
    assert h_new.shape == (n, fp.WIDTH)
    assert out.shape == (n, fp.NUM_ACTIONS)
    assert jnp.allclose(h_new, h_swap)
    assert not jnp.allclose(out, out_swap)


def test_compute_loss_arms_finite_and_grads():
    key = jax.random.PRNGKey(6)
    k_p, k_e, k_i, k_l = jax.random.split(key, 4)
    params = fp.init_params(k_p, width=fp.WIDTH, num_actions=fp.NUM_ACTIONS)
    ema = predictive.initial_target(params)
    exp = _make_batch(k_e)
    intv = _make_batch(k_i)

    for arm in fp.ARMS:
        loss, grads = jax.value_and_grad(
            lambda p: fp.compute_loss(p, ema, exp, intv, k_l, arm=arm)
        )(params)
        assert jnp.isfinite(loss), f"non-finite loss for arm={arm}"
        assert jnp.isfinite(grads["policy_w"]).all(), f"non-finite policy_w grad for arm={arm}"
        assert jnp.isfinite(grads["aux_w"]).all(), f"non-finite aux_w grad for arm={arm}"
        # Even in policy-only arm, auxiliary predictor receives gradient through forecast logits
        assert jnp.linalg.norm(grads["aux_w"]) > 0.0
