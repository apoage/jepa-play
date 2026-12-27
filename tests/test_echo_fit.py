"""Unit tests for J355-echo-fit (CPU-only, DEV seed 1402, no optimizer updates)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import echo_fit as j355
from experiments import memory_fit
from experiments import sensor_fit as j346
from jepa_play import read_action


def _fake_dataset(n: int = 8, *, seed: int = 1402):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, j355.MAX_STEPS, read_action.OBS_DIM)).astype(np.float32)
    actions = rng.integers(
        0, read_action.NUM_ACTIONS, size=(n, j355.MAX_STEPS), dtype=np.int32
    )
    packets = rng.integers(0, 2, size=(n, j355.MAX_STEPS), dtype=np.int32)
    valid = np.zeros((n, j355.MAX_STEPS), dtype=bool)
    # Mix termination lengths 1..5 across episodes and zero-pad invalid steps.
    for i in range(n):
        length = (i % j355.MAX_STEPS) + 1
        valid[i, :length] = True
        actions[i, length:] = 0
        packets[i, length:] = 0
        obs[i, length:, :] = 0.0
    return obs, actions, packets, valid


def test_loss_masking_alignment_and_padding():
    params = memory_fit.init_memory_params(2501)
    obs, actions, packets, valid = _fake_dataset(8)

    # Perturbing invalid (post-termination) observations must not change loss.
    obs_pert = obs.copy()
    obs_pert[~valid] = 999.0

    loss_a, logits_a = j355.compute_bce_loss(
        params,
        jnp.asarray(obs),
        jnp.asarray(actions),
        jnp.asarray(packets),
        jnp.asarray(valid),
    )
    loss_b, logits_b = j355.compute_bce_loss(
        params,
        jnp.asarray(obs_pert),
        jnp.asarray(actions),
        jnp.asarray(packets),
        jnp.asarray(valid),
    )
    assert logits_a.shape == (8, j355.MAX_STEPS, read_action.NUM_ACTIONS)
    assert np.isclose(float(loss_a), float(loss_b), atol=1e-6)
    assert np.allclose(
        np.asarray(logits_a)[valid], np.asarray(logits_b)[valid], atol=1e-6
    )

    # Manual check: sum over valid executed (b, t, actions[b, t]) / total valid count.
    logits_np = np.asarray(logits_a)
    b_idx = np.arange(8)[:, None]
    t_idx = np.arange(j355.MAX_STEPS)[None, :]
    exec_logits = logits_np[b_idx, t_idx, actions]
    bce = np.asarray(
        optax.sigmoid_binary_cross_entropy(
            jnp.asarray(exec_logits), jnp.asarray(packets, dtype=jnp.float32)
        )
    )
    expected = float(np.sum(bce * valid) / np.sum(valid))
    assert np.isclose(float(loss_a), expected, atol=1e-6)

    # Validation rejects non-zero padded invalid fields and non-contiguous masks.
    bad_actions = actions.copy()
    bad_actions[0, 1] = 2  # episode 0 has length 1
    with pytest.raises(ValueError, match="invalid actions"):
        j355._validate_dataset_arrays(obs, bad_actions, packets, valid)

    bad_packets = packets.copy()
    bad_packets[0, 1] = 1
    with pytest.raises(ValueError, match="invalid packets"):
        j355._validate_dataset_arrays(obs, actions, bad_packets, valid)

    with pytest.raises(ValueError, match="invalid observations"):
        j355._validate_dataset_arrays(obs_pert, actions, packets, valid)

    bad_valid = valid.copy()
    bad_valid[0, 0] = False
    with pytest.raises(ValueError, match="step 0 must be valid"):
        j355._validate_dataset_arrays(obs, actions, packets, bad_valid)

    gap_valid = valid.copy()
    gap_valid[0, 2] = True
    with pytest.raises(ValueError, match="contiguous prefix"):
        j355._validate_dataset_arrays(obs, actions, packets, gap_valid)


def test_causal_frame_alignment():
    params = memory_fit.init_memory_params(2501)
    obs, _, _, _ = _fake_dataset(4)
    obs_future = obs.copy()
    obs_future[:, 3:, :] += 10.0

    _, logits_a = memory_fit.scan_policy(params, jnp.asarray(obs))
    _, logits_b = memory_fit.scan_policy(params, jnp.asarray(obs_future))
    # Frames 0..2 must not depend on future frames 3..4.
    assert np.allclose(
        np.asarray(logits_a[:, :3, :]), np.asarray(logits_b[:, :3, :]), atol=1e-6
    )


def test_sample_counts_and_terminal_inspection():
    _, actions, packets, valid = _fake_dataset(8)
    # Force episode 0 (length 1) to terminal inspection action 1 with hit=1.
    actions[0, 0] = 1
    packets[0, 0] = 1
    counts = j355.sample_counts(actions, packets, valid)
    assert counts["total_rows"] == 8
    assert counts["total_valid"] == int(np.sum(valid))
    assert set(counts["by_delay"].keys()) == {"1", "3"}
    assert counts["by_delay"]["1"]["episodes"] == 4
    assert counts["by_delay"]["3"]["episodes"] == 4
    assert counts["steps"]["0"]["valid"] == 8
    assert counts["terminal_inspection_count"] >= 1
    assert counts["terminal_inspection_hits"] >= 1


def _write_mock_manifest(tmp_path: Path, obs, actions, packets, valid, monkeypatch):
    fake_mod = types.ModuleType("experiments.echo_world")
    fake_mod.training_data = lambda seeds=(): (obs, actions, packets, valid)
    monkeypatch.setattr(j355, "_import_echo_world", lambda: fake_mod)

    monkeypatch.setattr(j355, "TRAIN_SEEDS", (1402,))
    monkeypatch.setattr(j355, "DEFAULT_EPOCHS", 2)
    monkeypatch.setattr(j355, "DEFAULT_BATCH_SIZE", 4)

    d_hash = j355.dataset_hash(obs, actions, packets, valid)
    counts = j355.sample_counts(actions, packets, valid)
    expected_updates = 2 * (obs.shape[0] // 4)

    checkpoints = {}
    fits = {}
    for seed in j355.FIT_SEEDS:
        params = memory_fit.init_memory_params(seed)
        fp = read_action.param_fingerprint(params)
        fname = j355._ckpt_filename(seed)
        j346._save_params_npz(tmp_path / fname, params)
        key = str(seed)
        checkpoints[key] = {
            "fit_seed": seed,
            "path": fname,
            "initial_fingerprint": fp,
            "fingerprint": fp,
        }
        fits[key] = {
            "fit_seed": seed,
            "initial_fingerprint": fp,
            "final_fingerprint": fp,
            "frozen_rows_byte_equal": True,
            "finite_loss": True,
            "update_count": expected_updates,
            "history": [
                {"epoch": 0, "bce_loss": 0.69},
                {"epoch": 1, "bce_loss": 0.65},
            ],
        }

    manifest = {
        "experiment": j355.EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(j355.PROTOCOL),
        "train_seeds": [1402],
        "num_train_examples": int(obs.shape[0]),
        "fit_seeds": list(j355.FIT_SEEDS),
        "epochs": 2,
        "batch_size": 4,
        "lr": float(j355.DEFAULT_LR),
        "total_params": int(read_action.TOTAL_PARAMS),
        "dataset_hash": d_hash,
        "sample_counts": counts,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path, manifest


def test_mocked_loader_roundtrip_and_strict_checks(tmp_path: Path, monkeypatch):
    obs, actions, packets, valid = _fake_dataset(8)
    manifest_path, manifest = _write_mock_manifest(
        tmp_path, obs, actions, packets, valid, monkeypatch
    )

    loaded = j355.load_frozen(tmp_path)
    assert set(loaded.keys()) == set(j355.FIT_SEEDS)

    # Exclusive output refuses non-empty directory.
    with pytest.raises((FileExistsError, ValueError)):
        j346._refuse_overwrite(tmp_path)

    # Tampered dataset hash fails.
    bad = json.loads(json.dumps(manifest))
    bad["dataset_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset hash mismatch"):
        j355.load_frozen(tmp_path)

    # Tampered update_count fails.
    bad = json.loads(json.dumps(manifest))
    bad["fits"]["2501"]["update_count"] = 999
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="update_count mismatch"):
        j355.load_frozen(tmp_path)

    # A lossless widening preserves the normalized fingerprint but changes storage.
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    np.savez(tmp_path / j355._ckpt_filename(2501),
             **{k: np.asarray(v, dtype=np.float64) for k, v in loaded[2501].items()})
    with pytest.raises(ValueError, match="stored as FP32"):
        j355.load_frozen(tmp_path)
