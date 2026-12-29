"""Independent J700 audit probes; synthetic arrays only, no fitting or scoring."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import goal_register as gr, live_predictor, register_fit as rf
from experiments import visible_bridge as vb
from jepa_play import policy_step, predictive, recurrent


@pytest.fixture
def bundle():
    base = recurrent.init_params(41)
    base['read_w'] = jnp.zeros((32,), dtype=jnp.float32)
    base['read_b'] = jnp.zeros((1,), dtype=jnp.float32)
    w, b = policy_step._canonical_alignment_rows()
    base['w1'] = base['w1'].at[:64].set(w)
    base['b1'] = base['b1'].at[:64].set(b)
    params = predictive.init(jax.random.PRNGKey(42), width=38)
    target = predictive.initial_target(params)
    h0 = jnp.concatenate([live_predictor.initial_state(base, params), jnp.ones((1,))])
    return dict(base=base, params=params, target=target, h0=h0,
                read_map=jax.random.normal(jax.random.PRNGKey(43), (7, 66)) * .1,
                bridge=jnp.ones((7, 33)))


def test_real_feature_cut_parity_multitick_jit(bundle):
    obs = jax.random.normal(jax.random.PRNGKey(44), (6, 2, 78))
    obs = obs.at[1:3, :, 32:64].set(0)
    aug = gr.augment(bundle, jnp.zeros((65,)))
    gs = jnp.broadcast_to(aug['h0'], (2, 103))
    vs = jnp.broadcast_to(bundle['h0'], (2, 71))
    gstep = jax.jit(lambda o, s: gr.step(aug, o, s, arm='cut'))
    vstep = jax.jit(lambda o, s: vb.step(bundle, o, s, arm='zero'))
    with jax.default_matmul_precision('highest'):
        for o in obs:
            gout, vout = gstep(o, gs), vstep(o, vs)
            np.testing.assert_array_equal(gout.state[:, :71], vout.state)
            np.testing.assert_array_equal(gout.logits, vout.logits)
            np.testing.assert_array_equal(gout.action, vout.action)
            np.testing.assert_array_equal(gout.segment_latent, gout.state)
            gs, vs = gout.state, vout.state


def test_real_feature_scan_gradient_matches_finite_difference(bundle):
    obs = jax.random.normal(jax.random.PRNGKey(45), (2, 5, 78))
    obs = obs.at[:, 3:, 32:64].set(0)
    act = jnp.zeros((2, 5), dtype=jnp.int32)
    valid = jnp.ones((2, 5), dtype=bool)
    def loss(g):
        return rf._loss_fn(g, bundle, obs, act, valid, gr)
    gate = jnp.zeros((65,))
    with jax.default_matmul_precision('highest'):
        value, grad = jax.jit(jax.value_and_grad(loss))(gate)
        assert np.isfinite(value)
        assert np.all(np.isfinite(grad))
        assert np.linalg.norm(grad) > 0
        delta = jnp.zeros((65,)).at[-1].set(.001)
        fd = (loss(gate + delta) - loss(gate - delta)) / .002
    np.testing.assert_allclose(grad[-1], fd, rtol=.03, atol=.003)


def test_real_feature_missing_goal_gradient_finite(bundle):
    obs = jnp.zeros((1, 3, 78)).at[:, :, :32].set(.2)
    act = jnp.zeros((1, 3), dtype=jnp.int32)
    valid = jnp.ones((1, 3), dtype=bool)
    def loss(g):
        return rf._loss_fn(g, bundle, obs, act, valid, gr)
    value, grad = jax.jit(jax.value_and_grad(loss))(jnp.zeros((65,)))
    assert np.isfinite(value)
    assert np.all(np.isfinite(grad)), f'nonfinite gate derivatives: {np.count_nonzero(~np.isfinite(grad))}/65'
