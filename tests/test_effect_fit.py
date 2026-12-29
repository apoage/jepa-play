"""CPU fixture tests for experiments.effect_fit (J793)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import effect_fit, inspect_core, inspect_missing
from jepa_play import predictive


def _make_fixture(n: int = 8, t: int = 5, seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, t, effect_fit.OBS_DIM)).astype(np.float32)
    future = rng.normal(size=(n, t, effect_fit.OBS_DIM)).astype(np.float32)
    prev = rng.integers(0, effect_fit.NUM_ACTIONS + 1, size=(n, t), dtype=np.int32)
    actions = rng.integers(0, effect_fit.NUM_ACTIONS, size=(n, t), dtype=np.int32)
    mask = np.ones((n, t), dtype=bool)
    mask[:, -1] = False
    predict_mask = mask.copy()
    return {
        "x": jnp.asarray(x),
        "prev": jnp.asarray(prev),
        "actions": jnp.asarray(actions),
        "mask": jnp.asarray(mask),
        "future": jnp.asarray(future),
        "predict_mask": jnp.asarray(predict_mask),
    }


def test_effect_observation_masking():
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.normal(size=(4, 5, effect_fit.OBS_DIM)).astype(np.float32))
    actions = jnp.asarray(
        [
            [
                inspect_missing.ADVANCE,
                inspect_missing.INSPECT,
                inspect_missing.SAME,
                inspect_missing.DIFFERENT,
                inspect_missing.ABSTAIN,
            ]
        ]
        * 4,
        dtype=jnp.int32,
    )
    eff = effect_fit.effect_observation(x, actions)
    assert eff.shape == x.shape
    # ADVANCE -> all zeros
    assert jnp.allclose(eff[:, 0, :], 0.0)
    # INSPECT -> same current product, zero sign
    assert jnp.allclose(eff[:, 1, :-1], x[:, 1, :-1])
    assert jnp.allclose(eff[:, 1, -1], 0.0)
    # Other actions -> all zeros
    assert jnp.allclose(eff[:, 2:, :], 0.0)


def test_gradient_isolation_from_ema_and_future():
    exp = _make_fixture(seed=10)
    intv = _make_fixture(seed=11)
    params = inspect_core.init_params(
        jax.random.PRNGKey(2), width=effect_fit.WIDTH, num_actions=effect_fit.NUM_ACTIONS
    )
    ema = predictive.initial_target(params)

    for arm in ("effect", "scrambled"):
        # No gradient flows into EMA parameters
        ema_grads = jax.grad(
            lambda e: effect_fit.compute_loss(
                params, e, exp, intv, jax.random.PRNGKey(3), arm=arm
            )
        )(ema)
        for v in ema_grads.values():
            assert jnp.allclose(v, 0.0)

        # No gradient flows into future observation features [..., :-1]
        def loss_future(fut):
            eb = {**exp, "future": fut}
            return effect_fit.compute_loss(
                params, ema, eb, intv, jax.random.PRNGKey(3), arm=arm
            )

        fut_grad = jax.grad(loss_future)(exp["future"])
        assert jnp.allclose(fut_grad[..., :-1], 0.0)
        assert jnp.allclose(fut_grad[..., -1], 0.0)


def test_future_sign_invariance_on_advance_and_reveal_indicator():
    exp = _make_fixture(seed=20)
    intv = _make_fixture(seed=21)
    params = inspect_core.init_params(
        jax.random.PRNGKey(4), width=effect_fit.WIDTH, num_actions=effect_fit.NUM_ACTIONS
    )
    ema = predictive.initial_target(params)

    # Flip nonzero future signs (+ -> -): reveal indicator (future[..., -1] != 0) is unchanged.
    fut_exp = exp["future"].at[..., -1].set(-exp["future"][..., -1])
    fut_int = intv["future"].at[..., -1].set(-intv["future"][..., -1])
    exp_flipped = {**exp, "future": fut_exp}
    int_flipped = {**intv, "future": fut_int}

    for arm in ("effect", "scrambled"):
        l1 = effect_fit.compute_loss(params, ema, exp, intv, jax.random.PRNGKey(5), arm=arm)
        l2 = effect_fit.compute_loss(
            params, ema, exp_flipped, int_flipped, jax.random.PRNGKey(5), arm=arm
        )
        assert jnp.allclose(l1, l2, atol=1e-6)

    # Also invariant to arbitrary future values on ADVANCE rows and masked-out rows.
    exp_adv = {**exp, "actions": jnp.full_like(exp["actions"], inspect_missing.ADVANCE)}
    int_adv = {**intv, "actions": jnp.full_like(intv["actions"], inspect_missing.ADVANCE)}
    exp_adv2 = {**exp_adv, "future": exp_adv["future"] * 0.0}
    int_adv2 = {**int_adv, "future": int_adv["future"] * 0.0}
    l_a1 = effect_fit.compute_loss(
        params, ema, exp_adv, int_adv, jax.random.PRNGKey(6), arm="effect"
    )
    l_a2 = effect_fit.compute_loss(
        params, ema, exp_adv2, int_adv2, jax.random.PRNGKey(6), arm="effect"
    )
    assert jnp.allclose(l_a1, l_a2, atol=1e-6)


def test_terminal_masking():
    exp = _make_fixture(seed=30)
    intv = _make_fixture(seed=31)
    # Mark final timestep False in both mask and predict_mask
    exp["mask"] = exp["mask"].at[:, -1].set(False)
    exp["predict_mask"] = exp["predict_mask"].at[:, -1].set(False)
    intv["predict_mask"] = intv["predict_mask"].at[:, -1].set(False)

    params = inspect_core.init_params(
        jax.random.PRNGKey(7), width=effect_fit.WIDTH, num_actions=effect_fit.NUM_ACTIONS
    )
    ema = predictive.initial_target(params)

    exp_mod = {
        **exp,
        "x": exp["x"].at[:, -1, :].set(999.0),
        "future": exp["future"].at[:, -1, :].set(-999.0),
    }
    int_mod = {
        **intv,
        "x": intv["x"].at[:, -1, :].set(999.0),
        "future": intv["future"].at[:, -1, :].set(-999.0),
    }
    l1 = effect_fit.compute_loss(params, ema, exp, intv, jax.random.PRNGKey(8), arm="effect")
    l2 = effect_fit.compute_loss(params, ema, exp_mod, int_mod, jax.random.PRNGKey(8), arm="effect")
    assert jnp.allclose(l1, l2, atol=1e-5)


def test_delegate_and_unknown_arm_and_no_new_params():
    exp = _make_fixture(n=4, t=4, seed=40)
    intv = _make_fixture(n=4, t=4, seed=41)
    p_jepa, e_jepa, l_jepa = effect_fit.fit(exp, intv, seed=0, arm="jepa", steps=1, batch_size=2)
    p_ref, e_ref, l_ref = inspect_core.fit(
        exp, intv, seed=0, arm="jepa", steps=1, batch_size=2, num_actions=5
    )
    assert jnp.allclose(l_jepa, l_ref)
    assert set(p_jepa.keys()) == set(p_ref.keys())

    p_eff, e_eff, l_eff = effect_fit.fit(exp, intv, seed=0, arm="effect", steps=1, batch_size=2)
    assert set(p_eff.keys()) == set(p_ref.keys())
    assert inspect_core.count_params(p_eff) == inspect_core.count_params(p_ref)
    assert l_eff.shape == (1,)
    assert jnp.all(jnp.isfinite(l_eff))

    with pytest.raises(ValueError):
        effect_fit.fit(exp, intv, seed=0, arm="nonexistent", steps=1, batch_size=2)


def test_reveal_gradient_tracks_true_inspections_only(monkeypatch):
    x = _make_fixture()
    x["actions"] = jnp.tile(jnp.array([0, 1, 0, 1, 1]), (8, 1))
    params = inspect_core.init_params(jax.random.PRNGKey(5), num_actions=5)
    ema = predictive.initial_target(params)
    # Force all auxiliary commands to ADVANCE. Supervision still uses actual actions.
    monkeypatch.setattr(inspect_core, "_shuffle_valid_per_step", lambda a, *args: jnp.zeros_like(a))

    def grad(future):
        b = dict(x, future=future)
        return jax.grad(lambda p: effect_fit.compute_loss(
            p, ema, b, b, jax.random.PRNGKey(6), arm="scrambled"))(params)

    revealed = x["future"]
    masked = revealed.at[:, [0, 2, 4], -1].set(0)
    g = grad(revealed)
    other = grad(-masked)
    for k in g:
        np.testing.assert_array_equal(g[k], other[k])
    absent = grad(jnp.zeros_like(masked))
    np.testing.assert_allclose(absent["aux_b"][0] - g["aux_b"][0], 1, atol=1e-5)
