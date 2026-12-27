"""Unit tests for experiments.vector_cell (J570-vector-cell)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import vector_cell
from jepa_play import policy_step, read_action, recurrent


def _make_aligned_base(seed: int = 11) -> dict[str, jax.Array]:
    legacy = recurrent.init_params(seed)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    legacy["w1"] = legacy["w1"].at[:64, :].set(jnp.asarray(canon_w1))
    legacy["b1"] = legacy["b1"].at[:64].set(jnp.asarray(canon_b1))
    return read_action.upgrade(legacy)


def _param_count(params: dict[str, jax.Array]) -> int:
    return int(sum(np.prod(v.shape) for v in params.values()))


def test_init_and_param_counts() -> None:
    base = _make_aligned_base(11)

    p_dense = vector_cell.init(base, "dense")
    p_vec = vector_cell.init(base, "vector")
    p_scr = vector_cell.init(base, "scramble")

    vector_cell.validate(p_dense, "dense")
    vector_cell.validate(p_vec, "vector")
    vector_cell.validate(p_scr, "scramble")

    assert _param_count(p_dense) == 15727
    assert _param_count(p_vec) == 16074
    assert _param_count(p_scr) == 16074

    assert np.allclose(np.asarray(p_vec["eq_mrho"]), -3.0)
    assert np.all(np.asarray(p_vec["eq_ws"]) == 0.0)
    assert np.all(np.asarray(p_vec["eq_wlam"]) == 0.0)
    assert np.all(np.asarray(p_vec["eq_wc"]) == 0.0)
    assert np.all(np.asarray(p_vec["eq_wg"]) == 0.0)
    assert np.all(np.asarray(p_vec["eq_blam"]) == 0.0)
    assert np.allclose(np.asarray(p_vec["eq_bc"]), 0.1)
    assert np.all(np.asarray(p_vec["eq_bg"]) == 0.0)


def test_validate_rejects_bad_inputs() -> None:
    base = _make_aligned_base(12)
    p_vec = vector_cell.init(base, "vector")

    with pytest.raises(ValueError):
        vector_cell.validate(p_vec, "unknown")

    # Wrong schema (vector keys passed as dense)
    with pytest.raises(ValueError):
        vector_cell.validate(p_vec, "dense")

    # Missing key
    missing = dict(p_vec)
    del missing["eq_mrho"]
    with pytest.raises(ValueError):
        vector_cell.validate(missing, "vector")

    # Non-finite
    bad_nan = dict(p_vec)
    bad_nan["eq_bc"] = jnp.asarray([jnp.nan], dtype=jnp.float32)
    with pytest.raises(ValueError):
        vector_cell.validate(bad_nan, "vector")

    # Wrong dtype
    bad_dtype = dict(p_vec)
    bad_dtype["eq_mrho"] = p_vec["eq_mrho"].astype(jnp.float16)
    with pytest.raises(ValueError):
        vector_cell.validate(bad_dtype, "vector")

    # h0 out of bounds
    bad_h0 = dict(p_vec)
    bad_h0["h0"] = jnp.full((32,), 1.5, dtype=jnp.float32)
    with pytest.raises(ValueError):
        vector_cell.validate(bad_h0, "vector")

    # Alignment broken
    bad_align = dict(p_vec)
    bad_align["w1"] = p_vec["w1"].at[0, 0].set(2.0)
    with pytest.raises(ValueError):
        vector_cell.validate(bad_align, "vector")


def test_dense_delegates_unmodified() -> None:
    base = _make_aligned_base(13)
    p_dense = vector_cell.init(base, "dense")
    key = jax.random.PRNGKey(13)
    k1, k2 = jax.random.split(key)
    obs = jax.random.normal(k1, (5, 78), dtype=jnp.float32)
    state = jax.random.normal(k2, (5, 32), dtype=jnp.float32)

    ref = policy_step.step(base, obs, state, aligned=True)
    got = vector_cell.step(p_dense, obs, state, arm="dense")

    assert jnp.array_equal(got.state, ref.state)
    assert jnp.array_equal(got.logits, ref.logits)
    assert jnp.array_equal(got.action, ref.action)
    assert jnp.array_equal(got.margin, ref.margin)
    assert jnp.array_equal(got.segment_latent, ref.segment_latent)


def test_near_zero_rho_parity_and_scalar_batch() -> None:
    base = _make_aligned_base(11)
    p_vec = vector_cell.init(base, "vector")
    p_vec["eq_mrho"] = jnp.full((32,), -30.0, dtype=jnp.float32)

    key = jax.random.PRNGKey(11)
    k1, k2 = jax.random.split(key)
    obs = jax.random.normal(k1, (4, 78), dtype=jnp.float32)
    state = jax.random.normal(k2, (4, 32), dtype=jnp.float32)

    ref = policy_step.step(base, obs, state, aligned=True)
    got_v = vector_cell.step(p_vec, obs, state, arm="vector")
    got_s = vector_cell.step(p_vec, obs, state, arm="scramble")

    assert jnp.allclose(got_v.state, ref.state, atol=1e-6)
    assert jnp.allclose(got_v.logits, ref.logits, atol=1e-6)
    assert jnp.allclose(got_s.state, ref.state, atol=1e-6)
    assert jnp.allclose(got_s.logits, ref.logits, atol=1e-6)

    # Scalar vs batched parity
    got_scalar = vector_cell.step(p_vec, obs[0], state[0], arm="vector")
    assert got_scalar.state.shape == (32,)
    assert got_scalar.logits.shape == (7,)
    assert jnp.allclose(got_scalar.state, got_v.state[0], atol=1e-6)
    assert jnp.allclose(got_scalar.logits, got_v.logits[0], atol=1e-6)


def test_scramble_differs_from_vector_when_ws_nonzero() -> None:
    base = _make_aligned_base(12)
    p_vec = vector_cell.init(base, "vector")
    p_vec["eq_mrho"] = jnp.zeros((32,), dtype=jnp.float32)
    p_vec["eq_ws"] = jnp.ones((24, 2), dtype=jnp.float32) * 0.2

    key = jax.random.PRNGKey(12)
    k1, k2 = jax.random.split(key)
    obs = jax.random.normal(k1, (78,), dtype=jnp.float32)
    state = jax.random.normal(k2, (32,), dtype=jnp.float32)

    out_v = vector_cell.step(p_vec, obs, state, arm="vector")
    out_s = vector_cell.step(p_vec, obs, state, arm="scramble")
    assert not jnp.allclose(out_v.logits, out_s.logits)


def test_gradients_finite_and_segment_latent_detached() -> None:
    base = _make_aligned_base(13)
    p_vec = vector_cell.init(base, "vector")
    key = jax.random.PRNGKey(13)
    k1, k2 = jax.random.split(key)
    obs = jax.random.normal(k1, (3, 78), dtype=jnp.float32)
    state = jax.random.normal(k2, (3, 32), dtype=jnp.float32)

    def loss_logits(p):
        out = vector_cell.step(p, obs, state, arm="vector")
        return jnp.sum(out.logits**2)

    grads = jax.grad(loss_logits)(p_vec)
    for k, g in grads.items():
        assert bool(jnp.all(jnp.isfinite(g))), f"Non-finite grad for {k}"

    def loss_latent(p):
        out = vector_cell.step(p, obs, state, arm="vector")
        return jnp.sum(out.segment_latent**2)

    latent_grads = jax.grad(loss_latent)(p_vec)
    for k, g in latent_grads.items():
        assert bool(jnp.all(g == 0.0)), f"segment_latent leaked grad to {k}"
