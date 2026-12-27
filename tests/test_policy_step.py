"""Unit tests for jepa_play.policy_step (J496-policy-step)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import answer_skip
from jepa_play import policy_step, read_action, recurrent

DEV_SEED = 1402


def _make_aligned_params(seed: int = DEV_SEED) -> dict[str, jax.Array]:
    params = read_action.upgrade(recurrent.init_params(seed))
    canon_w1, canon_b1 = answer_skip.canonical_alignment_rows()
    params["w1"] = params["w1"].at[: policy_step.ALIGNED_ROWS, :].set(jnp.asarray(canon_w1))
    params["b1"] = params["b1"].at[: policy_step.ALIGNED_ROWS].set(jnp.asarray(canon_b1))
    return params


def _assert_output_bitwise_equal(
    actual: recurrent.StepOutput, expected: recurrent.StepOutput
) -> None:
    for field in ("state", "logits", "action", "margin", "segment_latent"):
        a = np.asarray(getattr(actual, field))
        b = np.asarray(getattr(expected, field))
        assert a.dtype == b.dtype, f"{field} dtype mismatch: {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{field} shape mismatch: {a.shape} != {b.shape}"
        assert np.array_equal(a, b), f"{field} not bitwise equal"


def test_default_aligned_bitwise_matches_answer_skip_single_and_batched() -> None:
    params = _make_aligned_params(DEV_SEED)
    key = jax.random.PRNGKey(DEV_SEED)
    k_obs, k_state, k_bobs, k_bstate = jax.random.split(key, 4)

    obs = jax.random.normal(k_obs, (recurrent.OBS_DIM,), dtype=jnp.float32)
    state = jax.random.normal(k_state, (recurrent.STATE_DIM,), dtype=jnp.float32)

    out_default = policy_step.step(params, obs, state)
    out_explicit = policy_step.step(params, obs, state, aligned=True)
    expected = answer_skip.step(params, obs, state, variant="aligned")
    _assert_output_bitwise_equal(out_default, expected)
    _assert_output_bitwise_equal(out_explicit, expected)

    batch_obs = jax.random.normal(k_bobs, (4, 3, recurrent.OBS_DIM), dtype=jnp.float32)
    batch_state = jax.random.normal(k_bstate, (4, 3, recurrent.STATE_DIM), dtype=jnp.float32)
    b_out = policy_step.step(params, batch_obs, batch_state)
    b_exp = answer_skip.step(params, batch_obs, batch_state, variant="aligned")
    _assert_output_bitwise_equal(b_out, b_exp)


def test_unaligned_bitwise_matches_read_action_single_and_batched() -> None:
    params = _make_aligned_params(DEV_SEED)
    key = jax.random.PRNGKey(DEV_SEED + 1)
    k_obs, k_state, k_bobs, k_bstate = jax.random.split(key, 4)

    obs = jax.random.normal(k_obs, (recurrent.OBS_DIM,), dtype=jnp.float32)
    state = jax.random.normal(k_state, (recurrent.STATE_DIM,), dtype=jnp.float32)

    out = policy_step.step(params, obs, state, aligned=False)
    expected = read_action.step(params, obs, state)
    _assert_output_bitwise_equal(out, expected)

    batch_obs = jax.random.normal(k_bobs, (5, recurrent.OBS_DIM), dtype=jnp.float32)
    batch_state = jax.random.normal(k_bstate, (5, recurrent.STATE_DIM), dtype=jnp.float32)
    b_out = policy_step.step(params, batch_obs, batch_state, aligned=False)
    b_exp = read_action.step(params, batch_obs, batch_state)
    _assert_output_bitwise_equal(b_out, b_exp)


def test_jit_bitwise_equivalence() -> None:
    params = _make_aligned_params(DEV_SEED)
    key = jax.random.PRNGKey(DEV_SEED + 2)
    k_obs, k_state = jax.random.split(key, 2)
    obs = jax.random.normal(k_obs, (3, recurrent.OBS_DIM), dtype=jnp.float32)
    state = jax.random.normal(k_state, (3, recurrent.STATE_DIM), dtype=jnp.float32)

    jit_aligned = jax.jit(lambda p, o, s: policy_step.step(p, o, s, aligned=True))
    jit_raw = jax.jit(lambda p, o, s: policy_step.step(p, o, s, aligned=False))
    jit_answer_skip = jax.jit(
        lambda p, o, s: answer_skip.step(p, o, s, variant="aligned")
    )
    jit_read_action = jax.jit(read_action.step)

    _assert_output_bitwise_equal(
        jit_aligned(params, obs, state),
        jit_answer_skip(params, obs, state),
    )
    _assert_output_bitwise_equal(
        jit_raw(params, obs, state),
        jit_read_action(params, obs, state),
    )


def test_segment_latent_is_detached() -> None:
    params = _make_aligned_params(DEV_SEED)
    key = jax.random.PRNGKey(DEV_SEED + 3)
    k_obs, k_state = jax.random.split(key, 2)
    obs = jax.random.normal(k_obs, (recurrent.OBS_DIM,), dtype=jnp.float32)
    state = jax.random.normal(k_state, (recurrent.STATE_DIM,), dtype=jnp.float32)

    for aligned in (True, False):
        def latent_loss(p, o, s):
            return jnp.sum(policy_step.step(p, o, s, aligned=aligned).segment_latent ** 2)

        grads_p, grads_o, grads_s = jax.grad(latent_loss, argnums=(0, 1, 2))(
            params, obs, state
        )
        for name, g in grads_p.items():
            assert np.all(np.asarray(g) == 0.0), f"Non-zero grad for param {name}"
        assert np.all(np.asarray(grads_o) == 0.0)
        assert np.all(np.asarray(grads_s) == 0.0)


def test_validate_alignment_accepts_canonical_and_rejects_invalid() -> None:
    params = _make_aligned_params(DEV_SEED)
    policy_step.validate_alignment(params)
    answer_skip.validate_alignment(params)

    # Missing keys
    for key in ("w1", "b1"):
        bad = {k: v for k, v in params.items() if k != key}
        with pytest.raises(ValueError, match="Missing required parameter"):
            policy_step.validate_alignment(bad)

    # Wrong dtype
    bad_dtype = dict(params)
    bad_dtype["w1"] = params["w1"].astype(jnp.float16)
    with pytest.raises(ValueError, match="dtype"):
        policy_step.validate_alignment(bad_dtype)

    # Wrong shape
    bad_shape = dict(params)
    bad_shape["b1"] = jnp.zeros((10,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="shape"):
        policy_step.validate_alignment(bad_shape)

    # Non-finite in head
    bad_nan = dict(params)
    bad_nan["w1"] = params["w1"].at[0, 0].set(jnp.nan)
    with pytest.raises(ValueError, match="non-finite"):
        policy_step.validate_alignment(bad_nan)

    bad_inf = dict(params)
    bad_inf["b1"] = params["b1"].at[0].set(jnp.inf)
    with pytest.raises(ValueError, match="non-finite"):
        policy_step.validate_alignment(bad_inf)

    # Modified canonical rows / biases
    bad_w1 = dict(params)
    bad_w1["w1"] = params["w1"].at[0, 0].set(2.0)
    with pytest.raises(ValueError, match="canonical aligned rows"):
        policy_step.validate_alignment(bad_w1)

    bad_b1 = dict(params)
    bad_b1["b1"] = params["b1"].at[0].set(0.5)
    with pytest.raises(ValueError, match="canonical zero biases"):
        policy_step.validate_alignment(bad_b1)
