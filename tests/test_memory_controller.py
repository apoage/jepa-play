"""Unit tests for jepa_play.memory_controller (J596)."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import learned_write, read_cell
from jepa_play import memory_controller, policy_step, read_action, recurrent


def _make_aligned_base(seed: int = 11) -> dict[str, jax.Array]:
    params = recurrent.init_params(seed, kind="glorot")
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    params["w1"] = params["w1"].at[: policy_step.ALIGNED_ROWS, :].set(canon_w1)
    params["b1"] = params["b1"].at[: policy_step.ALIGNED_ROWS].set(canon_b1)
    return read_action.upgrade(params)


def _make_params(seed: int = 11, nonzero_head: bool = True) -> dict[str, jax.Array]:
    base = _make_aligned_base(seed)
    lw_params = learned_write.init(base)
    rc_params = read_cell.init(lw_params)
    if nonzero_head:
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 100)
        k1, k2, k3 = jax.random.split(key, 3)
        rc_params["write_w"] = jax.random.normal(k1, (32,), dtype=jnp.float32) * 0.25
        rc_params["write_b"] = jax.random.normal(k2, (1,), dtype=jnp.float32) * 0.25
        rc_params["read_map"] = jax.random.normal(k3, (7, 33), dtype=jnp.float32) * 0.25
    return rc_params


def test_no_experiments_import():
    path = Path(memory_controller.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("experiments")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                assert not node.module.startswith("experiments")


def test_schema_and_param_count():
    params = _make_params(seed=11)
    memory_controller.validate(params)
    assert memory_controller.TOTAL_PARAMS == 16023
    assert set(params.keys()) == set(memory_controller.PARAM_SHAPES.keys())
    total = sum(int(np.prod(v.shape)) for v in params.values())
    assert total == 16023


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_matches_archived_read_cell_scalar_and_batched(seed: int):
    params = _make_params(seed=seed, nonzero_head=True)
    memory_controller.validate(params)

    key = jax.random.PRNGKey(seed)
    k_obs, k_state = jax.random.split(key)

    # Scalar episode rollout (6 steps)
    state_new = memory_controller.initial_state(params)
    state_ref = params["h0"]
    for t in range(6):
        obs = jax.random.normal(jax.random.fold_in(k_obs, t), (78,), dtype=jnp.float32)
        out_new = memory_controller.step(params, obs, state_new)
        out_ref = read_cell.step(params, obs, state_ref, arm="normal")

        assert float(jnp.max(jnp.abs(out_new.state - out_ref.state))) <= 1e-5
        assert float(jnp.max(jnp.abs(out_new.logits - out_ref.logits))) <= 1e-5
        assert float(jnp.max(jnp.abs(out_new.margin - out_ref.margin))) <= 1e-5
        assert (
            float(jnp.max(jnp.abs(out_new.segment_latent - out_ref.segment_latent)))
            <= 1e-5
        )
        assert int(out_new.action) == int(out_ref.action)

        state_new = out_new.state
        state_ref = out_ref.state

    # Batched (2, 4) single step
    obs_b = jax.random.normal(k_obs, (2, 4, 78), dtype=jnp.float32)
    state_b = jax.random.normal(k_state, (2, 4, 64), dtype=jnp.float32)
    out_new_b = memory_controller.step(params, obs_b, state_b)
    out_ref_b = read_cell.step(params, obs_b, state_b, arm="normal")

    assert float(jnp.max(jnp.abs(out_new_b.state - out_ref_b.state))) <= 1e-5
    assert float(jnp.max(jnp.abs(out_new_b.logits - out_ref_b.logits))) <= 1e-5
    assert float(jnp.max(jnp.abs(out_new_b.margin - out_ref_b.margin))) <= 1e-5
    assert (
        float(jnp.max(jnp.abs(out_new_b.segment_latent - out_ref_b.segment_latent)))
        <= 1e-5
    )
    assert np.array_equal(np.asarray(out_new_b.action), np.asarray(out_ref_b.action))


def test_jit_matches_eager():
    params = _make_params(seed=12)
    obs = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(11), 201), (3, 78), dtype=jnp.float32)
    state = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(11), 202), (3, 64), dtype=jnp.float32)

    step_jit = jax.jit(memory_controller.step)
    out_e = memory_controller.step(params, obs, state)
    out_j = step_jit(params, obs, state)

    assert float(jnp.max(jnp.abs(out_e.state - out_j.state))) <= 1e-5
    assert float(jnp.max(jnp.abs(out_e.logits - out_j.logits))) <= 1e-5
    assert float(jnp.max(jnp.abs(out_e.margin - out_j.margin))) <= 1e-5
    assert (
        float(jnp.max(jnp.abs(out_e.segment_latent - out_j.segment_latent))) <= 1e-5
    )
    assert np.array_equal(np.asarray(out_e.action), np.asarray(out_j.action))


def test_segment_latent_detached_from_params_and_state():
    params = _make_params(seed=13)
    obs = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(11), 301), (78,), dtype=jnp.float32)
    state = memory_controller.initial_state(params)

    def latent_loss(p, s):
        out = memory_controller.step(p, obs, s)
        return jnp.sum(out.segment_latent**2)

    grad_p, grad_s = jax.grad(latent_loss, argnums=(0, 1))(params, state)
    for k, g in grad_p.items():
        assert float(jnp.max(jnp.abs(g))) == 0.0, f"non-zero grad for {k}"
    assert float(jnp.max(jnp.abs(grad_s))) == 0.0


def test_zero_goal_produces_zero_read_delta():
    params = _make_params(seed=11)
    obs = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(11), 401), (78,), dtype=jnp.float32)
    obs = obs.at[32:64].set(0.0)
    state = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(11), 402), (64,), dtype=jnp.float32)

    out = memory_controller.step(params, obs, state)
    base_params = {k: params[k] for k in read_action.PARAM_SHAPES}
    base_params["h0"] = params["h0"][:32]
    base_out = policy_step.step(base_params, obs, state[:32], aligned=True)

    assert float(jnp.max(jnp.abs(out.logits - base_out.logits))) <= 1e-6


def test_validate_rejects_bad_inputs():
    base = _make_params(seed=11)

    # Extra key
    bad = dict(base)
    bad["extra"] = jnp.zeros((1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="mismatch"):
        memory_controller.validate(bad)

    # Missing key
    bad = dict(base)
    del bad["read_map"]
    with pytest.raises(ValueError, match="mismatch"):
        memory_controller.validate(bad)

    # Non-zero accumulator tail
    bad = dict(base)
    bad["h0"] = base["h0"].at[32].set(0.1)
    with pytest.raises(ValueError, match="accumulator tail"):
        memory_controller.validate(bad)

    # Base h0 out of bounds
    bad = dict(base)
    bad["h0"] = base["h0"].at[0].set(1.5)
    with pytest.raises(ValueError, match="h0"):
        memory_controller.validate(bad)

    # Bad dtype
    bad = dict(base)
    bad["write_w"] = base["write_w"].astype(jnp.float16)
    with pytest.raises(ValueError, match="dtype"):
        memory_controller.validate(bad)

    # Bad shape
    bad = dict(base)
    bad["read_map"] = jnp.zeros((6, 33), dtype=jnp.float32)
    with pytest.raises(ValueError, match="shape"):
        memory_controller.validate(bad)

    # Non-finite value
    bad = dict(base)
    bad["write_b"] = jnp.asarray([jnp.nan], dtype=jnp.float32)
    with pytest.raises(ValueError, match="non-finite"):
        memory_controller.validate(bad)

    # Misaligned w1
    bad = dict(base)
    bad["w1"] = base["w1"].at[0, 0].set(0.5)
    with pytest.raises(ValueError, match="aligned"):
        memory_controller.validate(bad)
