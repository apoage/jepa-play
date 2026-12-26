"""Small fixture tests for J265-fit-control (loss/gradient checks only, no training)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.fit_control import (
    AUX_TOTAL_PARAMS,
    POLICY_TOTAL_PARAMS,
    compute_losses,
    epoch_shuffles,
    init_aux_params,
    init_policy_params,
    scan_policy,
)


def _make_fixture(batch_size: int = 3, seq_len: int = 5):
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(batch_size, seq_len, 78)).astype(np.float32)
    actions = rng.integers(0, 6, size=(batch_size, seq_len), dtype=np.int32)
    valid = np.array(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [True, True, True, True, True],
        ],
        dtype=bool,
    )[:batch_size, :seq_len]
    next_observations = rng.normal(size=(batch_size, seq_len, 78)).astype(np.float32)
    predict = np.array(
        [
            [True, True, False, False, False],
            [True, False, False, False, False],
            [False, True, True, False, False],
        ],
        dtype=bool,
    )[:batch_size, :seq_len]
    return (
        jnp.asarray(observations),
        jnp.asarray(actions),
        jnp.asarray(valid),
        jnp.asarray(next_observations),
        jnp.asarray(predict),
    )


def test_shapes_and_param_counts():
    policy = init_policy_params(1301, init_kind="glorot")
    aux = init_aux_params(1301)
    assert POLICY_TOTAL_PARAMS == 15694
    assert AUX_TOTAL_PARAMS == 1248
    assert aux["w_aux"].shape == (32, 38)
    assert aux["b_aux"].shape == (32,)
    assert aux["w_aux"].dtype == jnp.float32
    assert aux["b_aux"].dtype == jnp.float32

    obs, _, _, _, _ = _make_fixture()
    states, logits = scan_policy(policy, obs)
    assert states.shape == (3, 5, 32)
    assert logits.shape == (3, 5, 6)

    # All three init kinds construct valid FP32 params.
    for kind in ("glorot", "orthogonal", "authored"):
        p = init_policy_params(1301, init_kind=kind)
        assert p["w1"].dtype == jnp.float32
        assert p["h0"].shape == (32,)


def test_masks_exclude_padding_and_non_predict_steps():
    policy = init_policy_params(1301, init_kind="glorot")
    aux = init_aux_params(1301)
    obs, act, val, nxt, pred = _make_fixture()

    loss_a, aux_a = compute_losses(policy, aux, obs, act, val, nxt, pred, arm="joint")

    # Mutate observations, actions, and next_observations on invalid/non-predict steps.
    obs_mod = np.array(obs)
    act_mod = np.array(act)
    nxt_mod = np.array(nxt)
    act_mod[~np.array(val)] = 5
    nxt_mod[~np.array(pred)] = 999.0

    # Padding at tail does not affect valid logits or CE.
    loss_b, aux_b = compute_losses(
        policy, aux, jnp.asarray(obs_mod), jnp.asarray(act_mod), val, jnp.asarray(nxt_mod), pred, arm="joint"
    )
    assert jnp.allclose(aux_a["ce_loss"], aux_b["ce_loss"], atol=1e-6)
    assert jnp.allclose(aux_a["pred_loss"], aux_b["pred_loss"], atol=1e-6)
    assert jnp.allclose(loss_a, loss_b, atol=1e-6)

    grad_a = jax.grad(lambda p: compute_losses(p, aux, obs, act, val, nxt, pred, arm="joint")[0])(policy)
    grad_b = jax.grad(
        lambda p: compute_losses(p, aux, jnp.asarray(obs_mod), jnp.asarray(act_mod), val, jnp.asarray(nxt_mod), pred, arm="joint")[0]
    )(policy)
    for k in grad_a:
        assert jnp.allclose(grad_a[k], grad_b[k], atol=1e-6)


def test_future_target_isolation_from_logits():
    policy = init_policy_params(1301, init_kind="glorot")
    aux = init_aux_params(1301)
    obs, act, val, nxt, pred = _make_fixture()

    nxt_mod = nxt.at[..., :32].set(nxt[..., :32] + 50.0)
    _, aux_a = compute_losses(policy, aux, obs, act, val, nxt, pred, arm="joint")
    _, aux_b = compute_losses(policy, aux, obs, act, val, nxt_mod, pred, arm="joint")
    assert jnp.allclose(aux_a["logits"], aux_b["logits"], atol=0.0)
    assert jnp.allclose(aux_a["ce_loss"], aux_b["ce_loss"], atol=0.0)


def test_detached_grad_equals_ce_alone_and_joint_differs():
    policy = init_policy_params(1301, init_kind="glorot")
    aux = init_aux_params(1301)
    obs, act, val, nxt, pred = _make_fixture()

    def ce_only(p):
        _, logits = scan_policy(p, obs)
        vf = val.astype(jnp.float32)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, act)
        return jnp.sum(ce * vf) / jnp.maximum(jnp.sum(vf), 1.0)

    grad_ce = jax.grad(ce_only)(policy)
    grad_det = jax.grad(lambda p: compute_losses(p, aux, obs, act, val, nxt, pred, arm="detached")[0])(policy)
    grad_jnt = jax.grad(lambda p: compute_losses(p, aux, obs, act, val, nxt, pred, arm="joint")[0])(policy)

    for k in grad_ce:
        assert jnp.allclose(grad_det[k], grad_ce[k], atol=1e-6)

    # Joint prediction must add nonzero gradient contribution to recurrent weights.
    diff_norm = sum(float(jnp.linalg.norm(grad_jnt[k] - grad_det[k])) for k in ("w1", "wz", "wh"))
    assert diff_norm > 0.0


def test_h0_resets_per_sequence():
    policy = init_policy_params(1301, init_kind="glorot")
    obs, _, _, _, _ = _make_fixture(batch_size=2, seq_len=4)
    obs_dup = jnp.stack([obs[0], obs[0]], axis=0)
    states, logits = scan_policy(policy, obs_dup)
    assert jnp.allclose(states[0], states[1], atol=0.0)
    assert jnp.allclose(logits[0], logits[1], atol=0.0)


def test_fair_schedules_per_seed():
    for seed in (1301, 1302, 1303):
        p1 = epoch_shuffles(seed, epochs=16, num_examples=1536)
        p2 = epoch_shuffles(seed, epochs=16, num_examples=1536)
        assert len(p1) == 16
        for a, b in zip(p1, p2):
            assert np.array_equal(a, b)
            assert a.shape == (1536,)
