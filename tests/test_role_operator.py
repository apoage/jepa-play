"""CPU unit tests for experiments/role_operator.py (J867)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from experiments import role_operator
from jepa_play import predictive


def _unit_obs(key: jax.Array, batch: int, n_actors: int, dim: int = 32) -> jax.Array:
    raw = jax.random.normal(key, (batch, n_actors, dim), dtype=jnp.float32)
    return raw / (jnp.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8)


def _sample_flags(key: jax.Array, batch: int, n_actors: int) -> jax.Array:
    # Half active exchanges (two participants), half no-op.
    rows = []
    keys = jax.random.split(key, batch)
    for i, k in enumerate(keys):
        if i % 2 == 0 and n_actors >= 2:
            idx = jax.random.choice(k, n_actors, shape=(2,), replace=False)
            f = jnp.zeros((n_actors,), dtype=jnp.float32).at[idx].set(1.0)
        else:
            f = jnp.zeros((n_actors,), dtype=jnp.float32)
        rows.append(f)
    return jnp.stack(rows, axis=0)


def test_init_keys_and_shapes():
    params = role_operator.init(jax.random.PRNGKey(0))
    expected_keys = set(predictive.ENCODER_KEYS) | {"w1", "b1", "w2", "b2"}
    assert set(params.keys()) == expected_keys
    assert params["w1"].shape == (3, 16)
    assert params["b1"].shape == (16,)
    assert params["w2"].shape == (16,)
    assert params["b2"].shape == ()
    assert jnp.all(params["b1"] == 0.0)
    assert float(params["b2"]) == 0.0
    for v in params.values():
        assert jnp.all(jnp.isfinite(v))


def test_routing_softmax_and_novel_actor_counts():
    params = role_operator.init(jax.random.PRNGKey(1))
    for n_actors in (2, 4, 7):
        flags = _sample_flags(jax.random.PRNGKey(10 + n_actors), batch=3, n_actors=n_actors)
        w = role_operator.routing(params, flags)
        assert w.shape == (3, n_actors, n_actors)
        assert jnp.all(jnp.isfinite(w))
        assert jnp.allclose(jnp.sum(w, axis=-1), 1.0, atol=1e-5)
        assert jnp.all(w >= 0.0)


def test_equivariance_under_actor_permutation():
    params = role_operator.init(jax.random.PRNGKey(2))
    x = _unit_obs(jax.random.PRNGKey(3), batch=4, n_actors=5)
    flags = _sample_flags(jax.random.PRNGKey(4), batch=4, n_actors=5)
    z = predictive.encode(params, x)
    perm = jnp.array([3, 0, 4, 1, 2])

    w = role_operator.routing(params, flags)
    w_perm = role_operator.routing(params, flags[:, perm])
    assert jnp.allclose(w_perm, w[:, perm, :][:, :, perm], atol=1e-5)

    y = role_operator.step(params, z, flags)
    y_perm = role_operator.step(params, z[:, perm, :], flags[:, perm])
    assert jnp.allclose(y_perm, y[:, perm, :], atol=1e-5)


@pytest.mark.parametrize("arm", ["jepa", "shuffled", "supervised"])
def test_loss_finite_and_differentiable(arm: str):
    key = jax.random.PRNGKey(5)
    k_p, k_x, k_f, k_fl, k_l = jax.random.split(key, 5)
    params = role_operator.init(k_p)
    ema = role_operator.initial_ema(params)
    x = _unit_obs(k_x, batch=4, n_actors=4)
    flags = _sample_flags(k_fl, batch=4, n_actors=4)
    # Construct future by swapping the two flagged actors in x.
    future = _unit_obs(k_f, batch=4, n_actors=4)

    val, grads = jax.value_and_grad(role_operator.loss)(
        params, ema, x, flags, future, k_l, arm
    )
    assert val.shape == ()
    assert jnp.isfinite(val)
    for k, g in grads.items():
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad for {k} in arm {arm}"


@pytest.mark.parametrize("arm", ["jepa", "shuffled"])
def test_ema_gradient_is_stopped(arm: str):
    key = jax.random.PRNGKey(6)
    k_p, k_x, k_f, k_fl, k_l = jax.random.split(key, 5)
    params = role_operator.init(k_p)
    ema = role_operator.initial_ema(params)
    x = _unit_obs(k_x, batch=4, n_actors=4)
    flags = _sample_flags(k_fl, batch=4, n_actors=4)
    future = _unit_obs(k_f, batch=4, n_actors=4)

    ema_grads = jax.grad(
        lambda e: role_operator.loss(params, e, x, flags, future, k_l, arm)
    )(ema)
    for k, g in ema_grads.items():
        assert jnp.all(g == 0.0), f"EMA grad not stopped for {k} in arm {arm}"


def test_no_cross_batch_leakage_in_routing_and_step():
    params = role_operator.init(jax.random.PRNGKey(7))
    x = _unit_obs(jax.random.PRNGKey(8), batch=3, n_actors=4)
    flags = _sample_flags(jax.random.PRNGKey(9), batch=3, n_actors=4)
    z = predictive.encode(params, x)

    y_base = role_operator.step(params, z, flags)
    flags_mod = flags.at[1].set(jnp.array([0.0, 1.0, 0.0, 1.0]))
    y_mod = role_operator.step(params, z, flags_mod)

    assert jnp.allclose(y_base[0], y_mod[0], atol=1e-6)
    assert jnp.allclose(y_base[2], y_mod[2], atol=1e-6)
