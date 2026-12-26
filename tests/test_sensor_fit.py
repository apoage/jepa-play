"""CPU-only unit tests for J346-sensor-fit (no optimizer updates, DEV seed 1402)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import memory_fit
from experiments import sensor_fit
from jepa_play import read_action

DEV_SEED = 1402


def _make_dev_data(rng_seed: int = DEV_SEED, n: int = 8):
    rng = np.random.default_rng(rng_seed)
    obs = rng.normal(0.0, 0.2, size=(n, 4, read_action.OBS_DIM)).astype(np.float32)
    lengths = np.array([3, 4] * (n // 2), dtype=np.int32)
    actions = rng.integers(0, read_action.NUM_ACTIONS, size=(n,), dtype=np.int32)
    packets = rng.integers(0, 2, size=(n,), dtype=np.int32)
    return obs, lengths, actions, packets


def _install_mock_sensor_world(monkeypatch, obs, lengths, actions, packets_obs, packets_shuf):
    mod = types.ModuleType("experiments.sensor_world")

    def training_data(*, seeds=None, shuffled=False):
        pkts = packets_shuf if shuffled else packets_obs
        return (
            np.array(obs, copy=True),
            np.array(lengths, copy=True),
            np.array(actions, copy=True),
            np.array(pkts, copy=True),
        )

    mod.training_data = training_data
    monkeypatch.setattr(sensor_fit, "_import_sensor_world", lambda: mod)
    return mod


def _write_mock_root(root: Path, obs, lengths, actions, packets_obs, packets_shuf) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    n = int(obs.shape[0])
    expected_updates = sensor_fit.DEFAULT_EPOCHS * (n // sensor_fit.DEFAULT_BATCH_SIZE)
    dataset_hashes = {
        "observed": sensor_fit.dataset_hash(obs, lengths, actions, packets_obs),
        "shuffled": sensor_fit.dataset_hash(obs, lengths, actions, packets_shuf),
    }
    checkpoints = {"observed": {}, "shuffled": {}}
    fits = {"observed": {}, "shuffled": {}}

    for arm in sensor_fit.ARMS:
        for seed in sensor_fit.FIT_SEEDS:
            params = memory_fit.init_memory_params(seed)
            fp = read_action.param_fingerprint(params)
            filename = sensor_fit._ckpt_filename(arm, seed)
            sensor_fit._save_params_npz(root / filename, params)
            checkpoints[arm][str(seed)] = {
                "fit_seed": seed,
                "path": filename,
                "initial_fingerprint": fp,
                "fingerprint": fp,
            }
            fits[arm][str(seed)] = {
                "fit_seed": seed,
                "initial_fingerprint": fp,
                "final_fingerprint": fp,
                "frozen_rows_byte_equal": True,
                "finite_loss": True,
                "update_count": expected_updates,
                "history": [
                    {"epoch": float(e), "bce_loss": 0.693}
                    for e in range(sensor_fit.DEFAULT_EPOCHS)
                ],
            }

    manifest = {
        "experiment": sensor_fit.EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(sensor_fit.PROTOCOL),
        "arms": list(sensor_fit.ARMS),
        "train_seeds": list(sensor_fit.TRAIN_SEEDS),
        "num_train_examples": n,
        "fit_seeds": list(sensor_fit.FIT_SEEDS),
        "epochs": sensor_fit.DEFAULT_EPOCHS,
        "batch_size": sensor_fit.DEFAULT_BATCH_SIZE,
        "lr": sensor_fit.DEFAULT_LR,
        "total_params": read_action.TOTAL_PARAMS,
        "dataset_hashes": dataset_hashes,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def test_compute_bce_loss_matches_manual_and_masks_padding():
    obs, lengths, actions, packets = _make_dev_data(DEV_SEED, n=4)
    params = memory_fit.init_memory_params(sensor_fit.FIT_SEEDS[0])

    # Modify right-padded frame (index 3) for examples whose true length is 3.
    obs_mod = np.array(obs, copy=True)
    for i, length in enumerate(lengths):
        if length == 3:
            obs_mod[i, 3, :] = 123.0

    loss_a, logits_a = sensor_fit.compute_bce_loss(
        params,
        jnp.asarray(obs),
        jnp.asarray(lengths),
        jnp.asarray(actions),
        jnp.asarray(packets),
    )
    loss_b, _ = sensor_fit.compute_bce_loss(
        params,
        jnp.asarray(obs_mod),
        jnp.asarray(lengths),
        jnp.asarray(actions),
        jnp.asarray(packets),
    )
    assert np.allclose(np.asarray(loss_a), np.asarray(loss_b), atol=1e-7)

    # Verify exact match with manual sigmoid BCE on the single executed logit at last frame.
    manual_losses = []
    for i in range(obs.shape[0]):
        logit_val = logits_a[i, int(lengths[i]) - 1, int(actions[i])]
        manual_losses.append(
            float(optax.sigmoid_binary_cross_entropy(logit_val, jnp.float32(packets[i])))
        )
    assert np.allclose(np.asarray(loss_a), np.mean(manual_losses), atol=1e-6)

    # Verify mask_grads zeroes frozen comparison rows without running any optimizer step.
    def _loss_fn(p):
        loss, _ = sensor_fit.compute_bce_loss(
            p,
            jnp.asarray(obs),
            jnp.asarray(lengths),
            jnp.asarray(actions),
            jnp.asarray(packets),
        )
        return loss

    grads = memory_fit.mask_grads(jax.grad(_loss_fn)(params))
    assert np.all(np.asarray(grads["w1"][:64]) == 0.0)
    assert np.all(np.asarray(grads["b1"][:64]) == 0.0)


def test_mocked_load_frozen_roundtrip_and_strict_checks(tmp_path, monkeypatch):
    obs, lengths, actions, packets_obs = _make_dev_data(DEV_SEED, n=8)
    packets_shuf = 1 - packets_obs
    _install_mock_sensor_world(monkeypatch, obs, lengths, actions, packets_obs, packets_shuf)

    root = tmp_path / "frozen"
    manifest = _write_mock_root(root, obs, lengths, actions, packets_obs, packets_shuf)

    for arm in sensor_fit.ARMS:
        loaded = sensor_fit.load_frozen(root, arm)
        assert list(loaded.keys()) == list(sensor_fit.FIT_SEEDS)
        for seed, params in loaded.items():
            assert read_action.param_fingerprint(params) == read_action.param_fingerprint(
                memory_fit.init_memory_params(seed)
            )

    with pytest.raises(ValueError, match="Unknown arm"):
        sensor_fit.load_frozen(root, "invalid")

    # Refuse overwrite on non-empty root.
    with pytest.raises(FileExistsError):
        sensor_fit._refuse_overwrite(root)

    # Dataset hash mismatch must fail load.
    bad_hash_manifest = json.loads(json.dumps(manifest))
    bad_hash_manifest["dataset_hashes"]["observed"] = "0" * 64
    (root / "manifest.json").write_text(json.dumps(bad_hash_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset hash mismatch"):
        sensor_fit.load_frozen(root, "observed")

    # Non-finite loss flag must fail load.
    bad_loss_manifest = json.loads(json.dumps(manifest))
    bad_loss_manifest["fits"]["observed"]["2501"]["finite_loss"] = False
    (root / "manifest.json").write_text(json.dumps(bad_loss_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="finite loss"):
        sensor_fit.load_frozen(root, "observed")

    # Update count mismatch must fail load.
    bad_upd_manifest = json.loads(json.dumps(manifest))
    bad_upd_manifest["fits"]["observed"]["2501"]["update_count"] = 123
    (root / "manifest.json").write_text(json.dumps(bad_upd_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="update_count mismatch"):
        sensor_fit.load_frozen(root, "observed")


def test_real_world_checkpoint_and_evaluator_contract(tmp_path, monkeypatch):
    from experiments import sensor_world, sensor_eval

    seeds = (DEV_SEED,)
    monkeypatch.setattr(sensor_fit, "TRAIN_SEEDS", seeds)
    monkeypatch.setattr(sensor_fit, "DEFAULT_BATCH_SIZE", 8)
    obs, lengths, actions, packets = sensor_world.training_data(seeds)
    shuffled = sensor_world.training_data(seeds, shuffled=True)[-1]
    _write_mock_root(tmp_path, obs, lengths, actions, packets, shuffled)
    result = sensor_eval.evaluate(tmp_path, seeds=seeds)
    assert result["total_traces"] == 132
    for d in ("1", "2", "3"):
        assert result["policies"]["script"][d]["passed_groups"] == 1
        assert result["policies"]["left"][d]["passed_groups"] == 0
