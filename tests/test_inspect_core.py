"""CPU fixture-only unit tests for experiments/inspect_core.py (J780)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import inspect_core as ic
from jepa_play import predictive


def _make_fixture(n: int = 4, t: int = 6, seed: int = 0) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)

    def one(offset: int) -> dict:
        r = np.random.default_rng(seed + offset)
        x = r.normal(size=(n, t, ic.OBS_DIM)).astype(np.float32)
        prev = r.integers(0, 4, size=(n, t), dtype=np.int32)
        prev[:, 0] = 4
        actions = r.integers(0, 4, size=(n, t), dtype=np.int32)
        mask = np.ones((n, t), dtype=bool)
        mask[0, -2:] = False
        mask[1, -1:] = False
        predict_mask = mask.copy()
        predict_mask[:, -1] = False
        future = r.normal(size=(n, t, ic.OBS_DIM)).astype(np.float32)
        # Put poison values in padded positions to verify masking.
        x[~mask] = 1e4
        future[~predict_mask] = -1e4
        return {
            "x": x,
            "prev": prev,
            "actions": actions,
            "mask": mask,
            "future": future,
            "predict_mask": predict_mask,
        }

    return one(100), one(200)


def test_param_layout_and_count():
    params = ic.init_params(jax.random.PRNGKey(0))
    for k in predictive.SUP_KEYS + predictive.PRED_KEYS:
        assert k not in params
    for k in predictive.ENCODER_KEYS + predictive.GRU_KEYS:
        assert k in params
    assert params["prev_emb"].shape == (5, 32)
    assert params["policy_w"].shape == (38, 4)
    assert params["policy_b"].shape == (4,)
    assert params["aux_cmd_emb"].shape == (4, 38)
    assert params["aux_w"].shape == (38, 32)
    assert params["aux_b"].shape == (32,)
    assert ic.count_params(params) > 0


def test_step_shapes_and_causality():
    params = ic.init_params(jax.random.PRNGKey(1))
    n = 3
    h0 = jnp.zeros((n, ic.WIDTH), dtype=jnp.float32)
    x = jnp.ones((n, ic.OBS_DIM), dtype=jnp.float32)
    prev = jnp.array([4, 0, 1], dtype=jnp.int32)
    h1, logits = ic.step(params, h0, x, prev)
    assert h1.shape == (n, ic.WIDTH)
    assert logits.shape == (n, ic.NUM_ACTIONS)
    assert jnp.all(jnp.isfinite(h1))
    assert jnp.all(jnp.isfinite(logits))

    # Changing future inputs must not affect earlier step logits.
    exp, _ = _make_fixture(n=2, t=5, seed=2)
    h_seq1, logits1, _ = ic._unroll(params, jnp.asarray(exp["x"]), jnp.asarray(exp["prev"]))
    x_mod = exp["x"].copy()
    x_mod[:, 3:, :] += 5.0
    h_seq2, logits2, _ = ic._unroll(params, jnp.asarray(x_mod), jnp.asarray(exp["prev"]))
    assert np.allclose(np.asarray(logits1[:, :3, :]), np.asarray(logits2[:, :3, :]), atol=1e-6)
    assert np.allclose(np.asarray(h_seq1[:, :3, :]), np.asarray(h_seq2[:, :3, :]), atol=1e-6)


def test_padding_invariance_and_ema_stopgrad():
    params = ic.init_params(jax.random.PRNGKey(3))
    ema = predictive.initial_target(params)
    exp, intv = _make_fixture(n=4, t=6, seed=3)

    for arm in ic.ARMS:
        key = jax.random.PRNGKey(10)
        l1 = ic.compute_loss(params, ema, exp, intv, key, arm=arm)
        assert jnp.isfinite(l1)

        # Modify padded future values on non-predict_mask positions.
        exp2 = dict(exp)
        intv2 = dict(intv)
        f1 = exp["future"].copy()
        f1[~exp["predict_mask"]] = 999.0
        exp2["future"] = f1
        f2 = intv["future"].copy()
        f2[~intv["predict_mask"]] = -999.0
        intv2["future"] = f2
        l2 = ic.compute_loss(params, ema, exp2, intv2, key, arm=arm)
        assert np.allclose(np.asarray(l1), np.asarray(l2), atol=1e-5)

    # EMA stopgrad: gradient w.r.t. ema must be zero.
    grads_ema = jax.grad(lambda e: ic.compute_loss(params, e, exp, intv, jax.random.PRNGKey(4), arm="jepa"))(ema)
    for v in grads_ema.values():
        assert np.allclose(np.asarray(v), 0.0)


def test_arm_gradients():
    params = ic.init_params(jax.random.PRNGKey(5))
    ema = predictive.initial_target(params)
    exp, intv = _make_fixture(n=4, t=6, seed=5)
    key = jax.random.PRNGKey(6)

    g_pol = jax.grad(lambda p: ic.compute_loss(p, ema, exp, intv, key, arm="policy"))(params)
    for k in ic.AUX_KEYS:
        assert np.allclose(np.asarray(g_pol[k]), 0.0)
    assert jnp.linalg.norm(g_pol["policy_w"]) > 0

    g_jepa = jax.grad(lambda p: ic.compute_loss(p, ema, exp, intv, key, arm="jepa"))(params)
    for k in ic.AUX_KEYS:
        assert jnp.linalg.norm(g_jepa[k]) > 0
    assert jnp.linalg.norm(g_jepa["policy_w"]) > 0


def test_shuffle_valid_per_step():
    actions = jnp.arange(24, dtype=jnp.int32).reshape(6, 4)
    valid = jnp.array(
        [
            [True, True, False, True],
            [True, False, True, True],
            [False, True, True, False],
            [True, True, True, True],
            [False, False, True, False],
            [True, False, False, True],
        ]
    )
    out = ic._shuffle_valid_per_step(actions, valid, jax.random.PRNGKey(7))
    assert out.shape == actions.shape
    for t in range(actions.shape[1]):
        m = np.asarray(valid[:, t])
        assert sorted(np.asarray(out[m, t]).tolist()) == sorted(np.asarray(actions[m, t]).tolist())
        assert np.array_equal(np.asarray(out[~m, t]), np.asarray(actions[~m, t]))


def test_unknown_arm_raises():
    params = ic.init_params(jax.random.PRNGKey(0))
    ema = predictive.initial_target(params)
    exp, intv = _make_fixture(n=2, t=4, seed=0)
    with pytest.raises(ValueError):
        ic.compute_loss(params, ema, exp, intv, jax.random.PRNGKey(0), arm="bad")
    with pytest.raises(ValueError):
        ic.fit(exp, intv, seed=0, arm="bad", steps=1, batch_size=2)


def test_fit_smoke_two_steps():
    exp, intv = _make_fixture(n=4, t=6, seed=8)
    for arm in ic.ARMS:
        params, ema, losses = ic.fit(exp, intv, seed=11, arm=arm, steps=2, batch_size=2)
        assert losses.shape == (2,)
        assert jnp.all(jnp.isfinite(losses))
        assert set(ema.keys()) == set(predictive.ENCODER_KEYS)
        assert set(params.keys()) == set(ic.CORE_KEYS + ic.POLICY_KEYS + ic.AUX_KEYS)
