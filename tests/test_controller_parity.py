"""J597-controller-parity: DEV numerical parity tests for jepa_play.memory_controller.

Compares ``jepa_play.memory_controller`` against the archived J588 reference
``experiments.read_cell.step(..., arm="normal")`` on synthetic aligned weights
and valid DEV trajectories from ``experiments.vector_batch.build([11, 12, 13])``.

Uses lazy imports of ``jepa_play.memory_controller`` with no fallback or skip.
"""

from __future__ import annotations

import importlib
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import learned_write, read_cell, vector_batch
from jepa_play import policy_step, read_action, recurrent

ATOL = 1e-5
DEV_SEEDS = [11, 12, 13]


def _load_controller():
    """Lazy import so collection succeeds before integration."""
    return importlib.import_module("jepa_play.memory_controller")


def _make_aligned_params(seed: int = 13) -> Dict[str, jax.Array]:
    """Build nontrivial random FP32 J588 params with canonical J273 alignment."""
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 14)

    base: Dict[str, jax.Array] = {}
    # Replace random weights with nontrivial bounded values while preserving shapes.
    w1 = jax.random.normal(keys[0], recurrent.PARAM_SHAPES["w1"], dtype=jnp.float32) * 0.25
    b1 = jax.random.normal(keys[1], recurrent.PARAM_SHAPES["b1"], dtype=jnp.float32) * 0.1

    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    w1 = w1.at[: policy_step.ALIGNED_ROWS, :].set(jnp.asarray(canon_w1, dtype=jnp.float32))
    b1 = b1.at[: policy_step.ALIGNED_ROWS].set(jnp.asarray(canon_b1, dtype=jnp.float32))

    base["w1"] = w1
    base["b1"] = b1
    base["wz"] = jax.random.normal(keys[2], recurrent.PARAM_SHAPES["wz"], dtype=jnp.float32) * 0.2
    base["bz"] = jax.random.normal(keys[3], recurrent.PARAM_SHAPES["bz"], dtype=jnp.float32) * 0.1
    base["wh"] = jax.random.normal(keys[4], recurrent.PARAM_SHAPES["wh"], dtype=jnp.float32) * 0.2
    base["bh"] = jax.random.normal(keys[5], recurrent.PARAM_SHAPES["bh"], dtype=jnp.float32) * 0.1
    base["wa"] = jax.random.normal(keys[6], recurrent.PARAM_SHAPES["wa"], dtype=jnp.float32) * 0.25
    base["ba"] = jax.random.normal(keys[7], recurrent.PARAM_SHAPES["ba"], dtype=jnp.float32) * 0.1
    base["h0"] = jnp.clip(
        jax.random.normal(keys[8], recurrent.PARAM_SHAPES["h0"], dtype=jnp.float32) * 0.1,
        -0.5,
        0.5,
    )
    base["read_w"] = jax.random.normal(keys[12], read_action.PARAM_SHAPES["read_w"], dtype=jnp.float32) * 0.2
    base["read_b"] = jax.random.normal(keys[13], read_action.PARAM_SHAPES["read_b"], dtype=jnp.float32) * 0.1

    lw_params = learned_write.init(base)
    lw_params["write_w"] = (
        jax.random.normal(keys[9], (read_cell.BASE_DIM,), dtype=jnp.float32) * 0.3
    )
    lw_params["write_b"] = (
        jax.random.normal(keys[10], (1,), dtype=jnp.float32) * 0.1
    )

    rc_params = read_cell.init(lw_params)
    rc_params["read_map"] = (
        jax.random.normal(
            keys[11], (read_cell.NUM_ACTIONS, read_cell.FEATURE_DIM), dtype=jnp.float32
        )
        * 0.2
    )
    return rc_params


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _assert_step_parity(actual: recurrent.StepOutput, expected: recurrent.StepOutput) -> None:
    assert isinstance(actual, recurrent.StepOutput)
    assert actual.state.shape == expected.state.shape
    assert actual.logits.shape == expected.logits.shape
    assert actual.action.shape == expected.action.shape
    assert actual.margin.shape == expected.margin.shape
    assert actual.segment_latent.shape == expected.segment_latent.shape

    assert actual.state.dtype == jnp.float32
    assert actual.logits.dtype == jnp.float32
    assert actual.margin.dtype == jnp.float32
    assert actual.segment_latent.dtype == jnp.float32

    assert _max_abs(actual.state, expected.state) <= ATOL
    assert _max_abs(actual.logits, expected.logits) <= ATOL
    assert _max_abs(actual.margin, expected.margin) <= ATOL
    assert _max_abs(actual.segment_latent, expected.segment_latent) <= ATOL
    assert np.array_equal(np.asarray(actual.action), np.asarray(expected.action))


def test_validate_accepts_valid_and_initial_state_matches():
    mc = _load_controller()
    params = _make_aligned_params()
    read_cell.validate(params)
    mc.validate(params)

    state0 = mc.initial_state(params)
    assert state0.shape == (read_cell.STATE_DIM,)
    assert state0.dtype == jnp.float32
    assert np.array_equal(np.asarray(state0), np.asarray(params["h0"]))
    assert np.all(np.asarray(state0)[read_cell.BASE_DIM :] == 0.0)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: {k: v for k, v in p.items() if k != "read_map"},
        lambda p: {**p, "extra_key": jnp.zeros((1,), dtype=jnp.float32)},
        lambda p: {**p, "read_map": jnp.zeros((7, 32), dtype=jnp.float32)},
        lambda p: {**p, "write_w": p["write_w"].astype(jnp.float16)},
        lambda p: {**p, "write_b": jnp.array([jnp.nan], dtype=jnp.float32)},
        lambda p: {**p, "read_map": p["read_map"].at[0, 0].set(jnp.inf)},
        lambda p: {**p, "h0": p["h0"].at[read_cell.BASE_DIM].set(1.0)},
        lambda p: {**p, "w1": p["w1"].at[0, 0].set(9.0)},
        lambda p: {**p, "b1": p["b1"].at[0].set(1.0)},
    ],
    ids=[
        "missing_key",
        "extra_key",
        "wrong_shape",
        "wrong_dtype",
        "nan_param",
        "inf_param",
        "nonzero_h0_tail",
        "bad_alignment_w1",
        "bad_alignment_b1",
    ],
)
def test_validate_rejects_invalid_params(mutator):
    mc = _load_controller()
    bad = mutator(_make_aligned_params())
    with pytest.raises((ValueError, TypeError)):
        mc.validate(bad)


def test_batched_dev_trajectory_parity_and_jit():
    mc = _load_controller()
    params = _make_aligned_params()
    batch = vector_batch.build(DEV_SEEDS)
    obs_seq = jnp.asarray(batch["obs"], dtype=jnp.float32)  # (B, T, 78)
    valid_seq = np.asarray(batch["valid"], dtype=bool)  # (B, T)
    B, T, _ = obs_seq.shape

    state_ref = jnp.broadcast_to(params["h0"], (B, read_cell.STATE_DIM))
    state_act = jnp.broadcast_to(mc.initial_state(params), (B, read_cell.STATE_DIM))

    jit_step = jax.jit(mc.step)

    for t in range(T):
        obs_t = obs_seq[:, t, :]
        ref_out = read_cell.step(params, obs_t, state_ref, arm="normal")
        act_out = mc.step(params, obs_t, state_act)
        jit_out = jit_step(params, obs_t, state_act)

        valid_mask = valid_seq[:, t]
        if np.any(valid_mask):
            _assert_step_parity(
                recurrent.StepOutput(
                    state=act_out.state[valid_mask],
                    logits=act_out.logits[valid_mask],
                    action=act_out.action[valid_mask],
                    margin=act_out.margin[valid_mask],
                    segment_latent=act_out.segment_latent[valid_mask],
                ),
                recurrent.StepOutput(
                    state=ref_out.state[valid_mask],
                    logits=ref_out.logits[valid_mask],
                    action=ref_out.action[valid_mask],
                    margin=ref_out.margin[valid_mask],
                    segment_latent=ref_out.segment_latent[valid_mask],
                ),
            )
            _assert_step_parity(
                recurrent.StepOutput(
                    state=jit_out.state[valid_mask],
                    logits=jit_out.logits[valid_mask],
                    action=jit_out.action[valid_mask],
                    margin=jit_out.margin[valid_mask],
                    segment_latent=jit_out.segment_latent[valid_mask],
                ),
                recurrent.StepOutput(
                    state=ref_out.state[valid_mask],
                    logits=ref_out.logits[valid_mask],
                    action=ref_out.action[valid_mask],
                    margin=ref_out.margin[valid_mask],
                    segment_latent=ref_out.segment_latent[valid_mask],
                ),
            )

        state_ref = ref_out.state
        state_act = jit_out.state


def test_scalar_dev_trajectory_parity_and_jit():
    mc = _load_controller()
    params = _make_aligned_params()
    batch = vector_batch.build(DEV_SEEDS)
    obs_seq = jnp.asarray(batch["obs"], dtype=jnp.float32)  # (B, T, 78)
    valid_seq = np.asarray(batch["valid"], dtype=bool)  # (B, T)

    jit_step = jax.jit(mc.step)

    # Check the first 3 episodes step-by-step in scalar mode.
    for b in range(min(3, obs_seq.shape[0])):
        state_ref = params["h0"]
        state_act = mc.initial_state(params)
        for t in range(obs_seq.shape[1]):
            if not valid_seq[b, t]:
                break
            obs_t = obs_seq[b, t, :]
            ref_out = read_cell.step(params, obs_t, state_ref, arm="normal")
            act_out = mc.step(params, obs_t, state_act)
            jit_out = jit_step(params, obs_t, state_act)
            _assert_step_parity(act_out, ref_out)
            _assert_step_parity(jit_out, ref_out)
            state_ref = ref_out.state
            state_act = jit_out.state


def test_segment_latent_is_detached():
    mc = _load_controller()
    params = _make_aligned_params()
    batch = vector_batch.build(DEV_SEEDS)
    obs0 = jnp.asarray(batch["obs"][0, 0], dtype=jnp.float32)
    state0 = mc.initial_state(params)

    def loss_fn(p, s):
        out = mc.step(p, obs0, s)
        return jnp.sum(out.segment_latent)

    grad_p, grad_s = jax.grad(loss_fn, argnums=(0, 1))(params, state0)
    assert float(np.max(np.abs(np.asarray(grad_s)))) == 0.0
    for k, g in grad_p.items():
        assert float(np.max(np.abs(np.asarray(g)))) == 0.0, f"non-zero grad for {k}"
