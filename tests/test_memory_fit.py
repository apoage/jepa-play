"""Focused DEV-only tests for J295-memory-fit (no real fits or optimizer updates)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import memory_fit
from experiments import memory_world
from jepa_play import read_action


def test_memory_demo_batch_dev_seed_shapes_and_masks():
    batch = memory_fit.memory_demo_batch(seeds=(1402,), delays=(1, 2), start_group_id=100)
    expected_n = 1 * 2 * 2 * 2 * len(memory_world.MODES)  # 56
    assert batch.observations.shape == (expected_n, j257.MAX_OPS, read_action.OBS_DIM)
    assert batch.actions.shape == (expected_n, j257.MAX_OPS)
    assert batch.valid.shape == (expected_n, j257.MAX_OPS)
    assert batch.next_observations.shape == (expected_n, j257.MAX_OPS, read_action.OBS_DIM)
    assert batch.predict.shape == (expected_n, j257.MAX_OPS)
    assert batch.groups.shape == (expected_n,)

    assert np.all(batch.groups == 100)
    assert not np.any(batch.predict)
    assert np.all(batch.next_observations == 0.0)
    assert np.all(batch.valid[:, 0])
    assert np.all((batch.actions >= 0) & (batch.actions < read_action.NUM_ACTIONS))


def test_init_memory_params_and_forward_loss_grad_sanity():
    params = memory_fit.init_memory_params(2501)
    read_action.validate_params(params)
    assert read_action.TOTAL_PARAMS == 15727
    assert np.all(np.asarray(params["read_w"]) == 0.0)
    assert np.all(np.asarray(params["read_b"]) == 0.0)

    legacy = j273.init_arm_params(2501, "aligned")
    assert np.array_equal(
        np.asarray(params["w1"][: j273.FIXED_ROWS, :]),
        np.asarray(legacy["w1"][: j273.FIXED_ROWS, :]),
    )
    assert np.array_equal(
        np.asarray(params["b1"][: j273.FIXED_ROWS]),
        np.asarray(legacy["b1"][: j273.FIXED_ROWS]),
    )

    batch = memory_fit.memory_demo_batch(seeds=(1402,), delays=(1,), start_group_id=0)
    obs = jnp.asarray(batch.observations[:8], dtype=jnp.float32)
    acts = jnp.asarray(batch.actions[:8], dtype=jnp.int32)
    valid = jnp.asarray(batch.valid[:8], dtype=bool)

    def _loss_fn(p):
        loss, _ = memory_fit.compute_ce_loss(p, obs, acts, valid)
        return loss

    loss, grads = jax.value_and_grad(_loss_fn)(params)
    assert bool(jnp.isfinite(loss))
    assert float(loss) > 0.0

    masked = memory_fit.mask_grads(grads)
    assert np.all(np.asarray(masked["w1"][: j273.FIXED_ROWS, :]) == 0.0)
    assert np.all(np.asarray(masked["b1"][: j273.FIXED_ROWS]) == 0.0)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in masked.values())


def test_refuse_overwrite_nonempty_dir(tmp_path):
    target = tmp_path / "nonempty"
    target.mkdir()
    (target / "sentinel.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        memory_fit.run_fit(target)
