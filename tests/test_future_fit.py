"""Focused CPU tests for J308-future-fit (DEV 1402, mock data, no training)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import future_fit as j308
from experiments import memory_fit as j295
from jepa_play import read_action

DEV_SEED = 1402


@dataclass(frozen=True)
class MockFuturePairs:
    inputs: np.ndarray
    index: np.ndarray
    match: np.ndarray


def _make_mock_data(rng: np.random.Generator, batch_size: int = 4, p_batch_size: int = 4):
    obs_b = jnp.asarray(
        rng.normal(size=(batch_size, 6, read_action.OBS_DIM)).astype(np.float32)
    )
    act_b = jnp.asarray(
        rng.integers(0, read_action.NUM_ACTIONS, size=(batch_size, 6), dtype=np.int32)
    )
    val_b = jnp.ones((batch_size, 6), dtype=bool)

    p_inputs = jnp.asarray(
        rng.normal(size=(p_batch_size, 16, read_action.OBS_DIM)).astype(np.float32)
    )
    p_index = jnp.asarray(rng.integers(0, 8, size=(p_batch_size,), dtype=np.int32))
    # One-hot tie-free binary outcome match per row.
    side = rng.integers(0, 2, size=(p_batch_size,))
    p_match_np = np.zeros((p_batch_size, 2), dtype=np.float32)
    p_match_np[np.arange(p_batch_size), side] = 1.0
    p_match = jnp.asarray(p_match_np)
    return obs_b, act_b, val_b, p_inputs, p_index, p_match


def _make_nonzero_head(rng: np.random.Generator):
    return {
        "aux_w": jnp.asarray(
            rng.normal(scale=0.1, size=(read_action.STATE_DIM, 2)).astype(np.float32)
        ),
        "aux_b": jnp.asarray(rng.normal(scale=0.1, size=(2,)).astype(np.float32)),
    }


def test_aux_gradient_reaches_recurrence_only_in_joint():
    rng = np.random.default_rng(DEV_SEED)
    params = j295.init_memory_params(DEV_SEED)
    aux_head = _make_nonzero_head(rng)
    obs_b, act_b, val_b, p_in, p_idx, p_mat = _make_mock_data(rng)

    def _ce_only(p):
        loss, _ = j295.compute_ce_loss(p, obs_b, act_b, val_b)
        return loss

    ce_grads = jax.grad(_ce_only)(params)

    def _arm_grads(arm: str):
        def _loss(p):
            total, _ = j308.compute_losses(
                p, aux_head, obs_b, act_b, val_b, p_in, p_idx, p_mat, arm=arm
            )
            return total

        return jax.grad(_loss)(params)

    joint_g = _arm_grads("joint")
    detached_g = _arm_grads("detached")
    direct_g = _arm_grads("direct")

    # Detached: auxiliary head is stop_gradient'd, so param grads == pure CE grads.
    for key in params:
        assert np.allclose(detached_g[key], ce_grads[key], atol=1e-6, rtol=1e-6), (
            f"detached grad differed from CE grad for {key}"
        )

    # Joint: auxiliary gradient flows into recurrence (different from CE grads).
    joint_diff = max(
        float(jnp.max(jnp.abs(joint_g[k] - ce_grads[k]))) for k in params
    )
    assert joint_diff > 1e-5, f"joint aux grad did not reach recurrence (max diff={joint_diff})"

    # Direct: direct fork CE gradient flows into policy (different from CE grads).
    direct_diff = max(
        float(jnp.max(jnp.abs(direct_g[k] - ce_grads[k]))) for k in params
    )
    assert direct_diff > 1e-5, f"direct grad did not reach policy (max diff={direct_diff})"

    # After j295.mask_grads, frozen comparison rows w1[:64], b1[:64] are strictly zero.
    for arm_g in (joint_g, detached_g, direct_g):
        masked = j295.mask_grads(arm_g)
        assert float(jnp.max(jnp.abs(masked["w1"][:64]))) == 0.0
        assert float(jnp.max(jnp.abs(masked["b1"][:64]))) == 0.0


def test_prefix_batch_schedule_deterministic_and_cycling():
    sched_a = j308.prefix_batch_schedule(
        fit_seed=DEV_SEED,
        total_updates=1440,
        num_prefixes=1536,
        prefix_batch_size=32,
    )
    sched_b = j308.prefix_batch_schedule(
        fit_seed=DEV_SEED,
        total_updates=1440,
        num_prefixes=1536,
        prefix_batch_size=32,
    )
    assert sched_a.shape == (1440, 32)
    assert np.array_equal(sched_a, sched_b)

    # First 48 minibatches (48 * 32 = 1536) must be a full permutation of 0..1535.
    first_perm = sched_a[:48].reshape(-1)
    assert np.array_equal(np.sort(first_perm), np.arange(1536, dtype=np.int32))


def test_tie_free_labels_validation():
    good = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    j308._validate_tie_free_match(good)

    tied = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="tied"):
        j308._validate_tie_free_match(tied)


def test_refuse_overwrite(tmp_path: Path):
    out = tmp_path / "existing"
    out.mkdir()
    (out / "marker.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        j308._refuse_overwrite(out)


def test_dev_pipeline_shapes_and_rollout(tmp_path):
    import optax
    from experiments import future_eval, future_pairs

    pairs = future_pairs.build_pairs((DEV_SEED,))
    params = j295.init_memory_params(DEV_SEED)
    state = {"params": params, "aux_head": j308.init_aux_head()}
    opt = optax.adam(.003).init(state)
    base = _make_mock_data(np.random.default_rng(DEV_SEED))[:3]
    updated, _, _ = jax.eval_shape(
        j308._compiled_step(.003), state, opt, *base, pairs.inputs,
        pairs.index, pairs.match, jnp.asarray(0, jnp.int32)
    )
    assert jax.tree.structure(updated) == jax.tree.structure(state)
    out = tmp_path / "dev"
    future_eval.run_evaluation(
        {DEV_SEED: {arm: params for arm in j308.ARMS}}, out,
        seeds=(DEV_SEED,), legacy_seed=DEV_SEED, legacy_count=2,
    )
    assert len((out / "traces.jsonl").read_text().splitlines()) == 3 * 3 * 28
