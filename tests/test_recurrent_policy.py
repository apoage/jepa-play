"""Synthetic numerical unit tests for experiments/recurrent_policy.py (J259)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.recurrent_policy import (
    NUM_ACTIONS,
    OBS_DIM,
    PARAM_SHAPES,
    STATE_DIM,
    TOTAL_PARAMS,
    init_params,
    param_fingerprint,
    step,
    validate_params,
)

SEED = 259


def _numpy_step(
    params_np: dict[str, np.ndarray],
    obs_np: np.ndarray,
    state_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.concatenate([obs_np, state_np], axis=-1)
    u = np.maximum(x @ params_np["w1"].T + params_np["b1"], 0.0)
    z = 1.0 / (1.0 + np.exp(-(u @ params_np["wz"].T + params_np["bz"])))
    candidate = np.tanh(u @ params_np["wh"].T + params_np["bh"])
    next_state = (1.0 - z) * state_np + z * candidate
    logits = next_state @ params_np["wa"].T + params_np["ba"]
    action = np.argmax(logits, axis=-1)
    sorted_logits = np.sort(logits, axis=-1)
    margin = sorted_logits[..., -1] - sorted_logits[..., -2]
    return next_state, logits, action, margin


def test_shapes_dtype_and_count() -> None:
    assert TOTAL_PARAMS == 15694
    for kind in ("glorot", "orthogonal"):
        params = init_params(SEED, kind=kind)
        validate_params(params)
        count = sum(int(np.prod(v.shape)) for v in params.values())
        assert count == 15694
        for key, shape in PARAM_SHAPES.items():
            assert params[key].shape == shape
            assert params[key].dtype == jnp.float32
        for bias_key in ("b1", "bz", "bh", "ba", "h0"):
            assert np.all(np.asarray(params[bias_key]) == 0.0)


def test_init_determinism_and_orthogonal() -> None:
    p1 = init_params(SEED, kind="glorot")
    p2 = init_params(SEED, kind="glorot")
    assert param_fingerprint(p1) == param_fingerprint(p2)

    p3 = init_params(SEED + 1, kind="glorot")
    assert param_fingerprint(p1) != param_fingerprint(p3)

    po = init_params(SEED, kind="orthogonal")
    assert param_fingerprint(p1) != param_fingerprint(po)
    # Rows of (state, hidden) / (action, state) orthogonal matrices have unit norm
    for key in ("w1", "wz", "wh", "wa"):
        w = np.asarray(po[key])
        gram = w @ w.T
        assert np.allclose(gram, np.eye(w.shape[0]), atol=1e-5)

    with pytest.raises(ValueError):
        init_params(SEED, kind="unknown")


def test_validate_params_rejects_bad_inputs() -> None:
    params = init_params(SEED, kind="glorot")

    missing = {k: v for k, v in params.items() if k != "h0"}
    with pytest.raises(ValueError, match="key mismatch"):
        validate_params(missing)

    extra = dict(params)
    extra["extra"] = jnp.zeros((1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="key mismatch"):
        validate_params(extra)

    bad_shape = dict(params)
    bad_shape["ba"] = jnp.zeros((NUM_ACTIONS + 1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="shape"):
        validate_params(bad_shape)

    bad_dtype = dict(params)
    bad_dtype["ba"] = jnp.zeros((NUM_ACTIONS,), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="dtype"):
        validate_params(bad_dtype)

    bad_finite = dict(params)
    bad_finite["ba"] = jnp.full((NUM_ACTIONS,), jnp.nan, dtype=jnp.float32)
    with pytest.raises(ValueError, match="non-finite"):
        validate_params(bad_finite)


@pytest.mark.parametrize("kind", ["glorot", "orthogonal"])
def test_jit_eager_batch_numpy_parity_16_steps(kind: str) -> None:
    rng = np.random.default_rng(SEED)
    params = init_params(SEED, kind=kind)
    params_np = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    fp_before = param_fingerprint(params)

    batch_size = 4
    obs_seq_np = rng.standard_normal((16, batch_size, OBS_DIM)).astype(np.float32)
    obs_seq = jnp.asarray(obs_seq_np)

    jit_step = jax.jit(step)

    state_eager = jnp.broadcast_to(params["h0"], (batch_size, STATE_DIM))
    state_jit = state_eager
    state_single = params["h0"]
    state_np = np.broadcast_to(params_np["h0"], (batch_size, STATE_DIM)).copy()
    state_np_orig = state_np.copy()

    for t in range(16):
        out_eager = step(params, obs_seq[t], state_eager)
        out_jit = jit_step(params, obs_seq[t], state_jit)
        out_single = jit_step(params, obs_seq[t, 0], state_single)
        next_np, logits_np, action_np, margin_np = _numpy_step(
            params_np, obs_seq_np[t], state_np
        )

        # Eager vs NumPy
        assert np.allclose(np.asarray(out_eager.state), next_np, atol=1e-5, rtol=1e-5)
        assert np.allclose(np.asarray(out_eager.logits), logits_np, atol=1e-5, rtol=1e-5)
        assert np.array_equal(np.asarray(out_eager.action), action_np)
        assert np.allclose(np.asarray(out_eager.margin), margin_np, atol=1e-5, rtol=1e-5)
        assert np.allclose(
            np.asarray(out_eager.segment_latent), np.asarray(out_eager.state), atol=0.0
        )

        # JIT vs Eager
        assert np.allclose(np.asarray(out_jit.state), np.asarray(out_eager.state), atol=1e-5)
        assert np.allclose(np.asarray(out_jit.logits), np.asarray(out_eager.logits), atol=1e-5)
        assert np.array_equal(np.asarray(out_jit.action), np.asarray(out_eager.action))
        assert np.allclose(np.asarray(out_jit.margin), np.asarray(out_eager.margin), atol=1e-5)

        # Single item vs batch[0]
        assert np.allclose(np.asarray(out_single.state), np.asarray(out_jit.state)[0], atol=1e-5)
        assert np.allclose(np.asarray(out_single.logits), np.asarray(out_jit.logits)[0], atol=1e-5)
        assert int(out_single.action) == int(out_jit.action[0])
        assert np.allclose(np.asarray(out_single.margin), np.asarray(out_jit.margin)[0], atol=1e-5)

        state_eager = out_eager.state
        state_jit = out_jit.state
        state_single = out_single.state
        state_np = next_np

    # Input state and params fingerprint unchanged
    assert np.all(np.asarray(params["h0"]) == state_np_orig[0])
    assert param_fingerprint(params) == fp_before


def test_tie_breaking_and_reset() -> None:
    params = init_params(SEED, kind="glorot")
    zero_params = {k: jnp.zeros_like(v) for k, v in params.items()}
    validate_params(zero_params)

    obs = jnp.ones((OBS_DIM,), dtype=jnp.float32)
    out = step(zero_params, obs, zero_params["h0"])
    # All logits are 0 -> lowest index tie break chooses 0, margin is 0
    assert int(out.action) == 0
    assert float(out.margin) == 0.0

    # Resetting to h0 reproduces the exact same output
    out2 = step(zero_params, obs, zero_params["h0"])
    assert np.array_equal(np.asarray(out.state), np.asarray(out2.state))
    assert np.array_equal(np.asarray(out.logits), np.asarray(out2.logits))


def test_gradients_and_decoder_isolation() -> None:
    rng = np.random.default_rng(SEED)
    params = init_params(SEED, kind="glorot")
    obs = jnp.asarray(rng.standard_normal((OBS_DIM,)).astype(np.float32))
    state = jnp.asarray(rng.standard_normal((STATE_DIM,)).astype(np.float32))

    # Gradient flows through logits to state weights
    def logits_loss(p):
        out = step(p, obs, state)
        return jnp.sum(out.logits**2)

    grads_logits = jax.grad(logits_loss)(params)
    assert float(jnp.linalg.norm(grads_logits["wa"])) > 0.0
    assert float(jnp.linalg.norm(grads_logits["w1"])) > 0.0

    # Gradient through segment_latent (expression path) is strictly zero
    def segment_loss(p):
        out = step(p, obs, state)
        return jnp.sum(out.segment_latent**2)

    grads_seg = jax.grad(segment_loss)(params)
    for key, g in grads_seg.items():
        assert np.all(np.asarray(g) == 0.0), f"Non-zero decoder grad for {key}"


def test_hand_authored_params_fingerprint_distinguishable() -> None:
    rand_params = init_params(SEED, kind="glorot")
    authored = {k: jnp.zeros_like(v) for k, v in rand_params.items()}
    authored["ba"] = jnp.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    validate_params(authored)

    assert param_fingerprint(authored) != param_fingerprint(rand_params)

    obs = jnp.zeros((OBS_DIM,), dtype=jnp.float32)
    out = step(authored, obs, authored["h0"])
    assert int(out.action) == 2
    assert np.isclose(float(out.margin), 2.0, atol=1e-6)
