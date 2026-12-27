"""Unit tests for J352-boundary-fit (CPU-only, no optimizer steps)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import boundary_fit as j352
from experiments import memory_fit
from experiments import sensor_fit as j346
from jepa_play import read_action


def _fake_dataset(n: int = 4, *, seed: int = 1402):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, 8, read_action.OBS_DIM)).astype(np.float32)
    actions = rng.integers(0, read_action.NUM_ACTIONS, size=(n, 2), dtype=np.int32)
    packets = rng.integers(0, 2, size=(n, 2), dtype=np.int32)
    valid = np.ones((n, 2), dtype=bool)
    # Mark half the rows as stage-2 invalid with proper zero padding.
    for i in range(1, n, 2):
        valid[i, 1] = False
        actions[i, 1] = 0
        packets[i, 1] = 0
        obs[i, 4:, :] = 0.0
    packets[:, 0] = valid[:, 1]
    return obs, actions, packets, valid


def test_loss_masking_and_padding():
    params = memory_fit.init_memory_params(2501)
    obs, actions, packets, valid = _fake_dataset(4)

    # Change invalid stage-2 observations; loss must be identical.
    obs_pert = obs.copy()
    obs_pert[1, 4:, :] = 123.0
    obs_pert[3, 4:, :] = -456.0
    loss_a, logits_a = j352.compute_bce_loss(
        params, jnp.asarray(obs), jnp.asarray(actions), jnp.asarray(packets), jnp.asarray(valid)
    )
    loss_b, _ = j352.compute_bce_loss(
        params,
        jnp.asarray(obs_pert),
        jnp.asarray(actions),
        jnp.asarray(packets),
        jnp.asarray(valid),
    )
    assert np.isclose(float(loss_a), float(loss_b), atol=1e-6)
    assert logits_a.shape == (4, 8, read_action.NUM_ACTIONS)

    # Manual check: sum over valid final-marker logits divided by total valid decisions.
    stage_logits = np.asarray(logits_a)[:, [3, 7], :]
    exec_logits = np.stack(
        [
            stage_logits[np.arange(4), 0, actions[:, 0]],
            stage_logits[np.arange(4), 1, actions[:, 1]],
        ],
        axis=1,
    )
    bce = np.asarray(
        optax.sigmoid_binary_cross_entropy(
            jnp.asarray(exec_logits), jnp.asarray(packets, dtype=jnp.float32)
        )
    )
    expected = float(np.sum(bce * valid) / np.sum(valid))
    assert np.isclose(float(loss_a), expected, atol=1e-6)

    # Validation rejects non-zero padded invalid fields.
    bad_actions = actions.copy()
    bad_actions[1, 1] = 2
    with pytest.raises(ValueError, match="invalid actions"):
        j352._validate_dataset_arrays(obs, bad_actions, packets, valid)

    bad_packets = packets.copy()
    bad_packets[1, 1] = 1
    with pytest.raises(ValueError, match="invalid packets"):
        j352._validate_dataset_arrays(obs, actions, bad_packets, valid)

    with pytest.raises(ValueError, match="invalid stage 2 observations"):
        j352._validate_dataset_arrays(obs_pert, actions, packets, valid)


def test_continuous_vs_restarted_scan():
    params = memory_fit.init_memory_params(2501)
    obs, _, _, _ = _fake_dataset(2)
    obs_j = jnp.asarray(obs)

    states_c, logits_c = j352.scan_policy(params, obs_j, restart=False)
    states_r, logits_r = j352.scan_policy(params, obs_j, restart=True)

    # Stage 1 (frames 0..3) must match exactly between carry and restart.
    assert np.allclose(np.asarray(states_c[:, :4]), np.asarray(states_r[:, :4]), atol=1e-6)
    assert np.allclose(np.asarray(logits_c[:, :4]), np.asarray(logits_r[:, :4]), atol=1e-6)

    # Stage 2 (frames 4..7) of restart must match scanning stage 2 from h0.
    states_s2, logits_s2 = memory_fit.scan_policy(params, obs_j[:, 4:, :])
    assert np.allclose(np.asarray(states_r[:, 4:]), np.asarray(states_s2), atol=1e-6)
    assert np.allclose(np.asarray(logits_r[:, 4:]), np.asarray(logits_s2), atol=1e-6)


def test_mocked_loader_roundtrip(tmp_path: Path, monkeypatch):
    obs, actions, packets, valid = _fake_dataset(4)
    fake_mod = types.ModuleType("experiments.boundary_data")
    fake_mod.training_data = lambda seeds=(): (obs, actions, packets, valid)
    monkeypatch.setattr(j352, "_import_boundary_data", lambda: fake_mod)

    # Shrink constants for a fast mocked manifest without running any optimizer step.
    monkeypatch.setattr(j352, "TRAIN_SEEDS", (1402,))
    monkeypatch.setattr(j352, "DEFAULT_EPOCHS", 2)
    monkeypatch.setattr(j352, "DEFAULT_BATCH_SIZE", 2)

    d_hash = j352.dataset_hash(obs, actions, packets, valid)
    counts = j352.sample_counts(actions, packets, valid)
    expected_updates = 2 * (4 // 2)

    checkpoints = {}
    fits = {}
    for arm in j352.ARMS:
        checkpoints[arm] = {}
        fits[arm] = {}
        for seed in j352.FIT_SEEDS:
            params = memory_fit.init_memory_params(seed)
            fp = read_action.param_fingerprint(params)
            fname = j352._ckpt_filename(arm, seed)
            j346._save_params_npz(tmp_path / fname, params)
            key = str(seed)
            checkpoints[arm][key] = {
                "fit_seed": seed,
                "path": fname,
                "initial_fingerprint": fp,
                "fingerprint": fp,
            }
            fits[arm][key] = {
                "arm": arm,
                "fit_seed": seed,
                "initial_fingerprint": fp,
                "final_fingerprint": fp,
                "frozen_rows_byte_equal": True,
                "finite_loss": True,
                "update_count": expected_updates,
                "history": [{"epoch": 0, "bce_loss": 0.5}, {"epoch": 1, "bce_loss": 0.4}],
            }

    manifest = {
        "experiment": j352.EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(j352.PROTOCOL),
        "arms": list(j352.ARMS),
        "train_seeds": [1402],
        "num_train_examples": 4,
        "fit_seeds": list(j352.FIT_SEEDS),
        "epochs": 2,
        "batch_size": 2,
        "lr": j352.DEFAULT_LR,
        "total_params": read_action.TOTAL_PARAMS,
        "dataset_hash": d_hash,
        "sample_counts": counts,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    for arm in j352.ARMS:
        loaded = j352.load_frozen(tmp_path, arm)
        assert set(loaded.keys()) == set(j352.FIT_SEEDS)
        for seed, p in loaded.items():
            assert read_action.param_fingerprint(p) == checkpoints[arm][str(seed)]["fingerprint"]

    # Refuse overwrite of non-empty root.
    with pytest.raises(FileExistsError):
        j352.run_fit(tmp_path, train_seeds=(1402,))


def test_second_loss_reaches_first_frames_only_when_carrying():
    from experiments import boundary_data

    obs, actions, packets, valid = boundary_data.training_data(seeds=(1402,))
    params = memory_fit.init_memory_params(2501)
    second_only = valid.copy()
    second_only[:, 0] = False
    assert second_only.any()

    def second_loss(frames, restart):
        return j352.compute_bce_loss(
            params, frames, jnp.asarray(actions), jnp.asarray(packets),
            jnp.asarray(second_only), restart=restart,
        )[0]

    for restart in (True, False):
        grad = np.asarray(jax.grad(second_loss)(jnp.asarray(obs), restart))
        assert np.isfinite(grad).all()
        assert not grad[~valid[:, 1]].any()
        assert grad[:, 4:].any()
        assert bool(grad[:, :4].any()) == (not restart)


def test_reject_second_stage_after_miss():
    samples = _fake_dataset()
    samples[2][0, 0] = 0
    with pytest.raises(ValueError, match="Second stage"):
        j352.dataset_hash(*samples)
