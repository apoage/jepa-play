"""DEV tests for J370-gate-start (mocks only, no optimizer updates)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_fit
from experiments import echo_latch
from experiments import echo_latch_fit as j366
from experiments import gate_start as j370
from jepa_play import read_action

DEV_SEED = 1402


def _mock_dataset(n: int = 64):
    rng = np.random.default_rng(DEV_SEED)
    obs = np.zeros((n, j370.MAX_STEPS, read_action.OBS_DIM), dtype=np.float32)
    actions = np.zeros((n, j370.MAX_STEPS), dtype=np.int32)
    packets = np.zeros((n, j370.MAX_STEPS), dtype=np.int32)
    valid = np.zeros((n, j370.MAX_STEPS), dtype=bool)
    for i in range(n):
        length = int(rng.integers(1, j370.MAX_STEPS + 1))
        valid[i, :length] = True
        obs[i, :length] = rng.normal(0.0, 0.1, (length, read_action.OBS_DIM)).astype(np.float32)
        actions[i, :length] = rng.integers(0, read_action.NUM_ACTIONS, size=length, dtype=np.int32)
        packets[i, :length] = rng.integers(0, 2, size=length, dtype=np.int32)
    return obs, actions, packets, valid


def _install_world_mock(monkeypatch, dataset):
    fake_world = types.SimpleNamespace(training_data=lambda seeds=None: dataset)
    monkeypatch.setattr(j366, "_import_echo_world", lambda: fake_world)


def _write_mock_root(
    root: Path,
    dataset,
    *,
    initial_fn,
    experiment_id: str,
    protocol: Dict,
    mutate_manifest=None,
):
    root.mkdir(parents=True, exist_ok=True)
    obs, actions, packets, valid = dataset
    d_hash = echo_fit.dataset_hash(obs, actions, packets, valid)
    counts = echo_fit.sample_counts(actions, packets, valid)
    expected_updates = j366.DEFAULT_EPOCHS * (obs.shape[0] // j366.DEFAULT_BATCH_SIZE)

    checkpoints = {}
    fits = {}
    for arm in j366.ARMS:
        disconnected = arm == "disconnected"
        for seed in j366.FIT_SEEDS:
            init_theta = initial_fn(seed)
            final_theta = (init_theta + np.float32(0.01)).astype(np.float32)
            init_params = echo_latch.assemble(init_theta, disconnected=disconnected)
            final_params = echo_latch.assemble(final_theta, disconnected=disconnected)
            filename = j366._ckpt_filename(arm, seed)
            j366._save_theta_npz(root / filename, final_theta)
            key = j366._entry_key(arm, seed)
            init_tfp = j366.theta_fingerprint(init_theta)
            final_tfp = j366.theta_fingerprint(final_theta)
            init_fp = read_action.param_fingerprint(init_params)
            final_fp = read_action.param_fingerprint(final_params)
            checkpoints[key] = {
                "arm": arm,
                "fit_seed": seed,
                "path": filename,
                "initial_theta_fingerprint": init_tfp,
                "theta_fingerprint": final_tfp,
                "initial_fingerprint": init_fp,
                "fingerprint": final_fp,
            }
            fits[key] = {
                "arm": arm,
                "fit_seed": seed,
                "initial_theta_fingerprint": init_tfp,
                "final_theta_fingerprint": final_tfp,
                "initial_fingerprint": init_fp,
                "final_fingerprint": final_fp,
                "frozen_constants_byte_equal": True,
                "finite_loss": True,
                "finite_updates": True,
                "update_count": expected_updates,
                "history": [
                    {"epoch": float(e), "bce_loss": 0.5 - 0.01 * e}
                    for e in range(j366.DEFAULT_EPOCHS)
                ],
            }

    manifest = {
        "experiment": experiment_id,
        "frozen": True,
        "protocol": dict(protocol),
        "arms": list(j366.ARMS),
        "train_seeds": list(j366.TRAIN_SEEDS),
        "num_train_examples": int(obs.shape[0]),
        "fit_seeds": list(j366.FIT_SEEDS),
        "epochs": int(j366.DEFAULT_EPOCHS),
        "batch_size": int(j366.DEFAULT_BATCH_SIZE),
        "lr": float(j366.DEFAULT_LR),
        "total_params": int(read_action.TOTAL_PARAMS),
        "theta_size": j366.THETA_SIZE,
        "dataset_hash": d_hash,
        "sample_counts": counts,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    if mutate_manifest is not None:
        mutate_manifest(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_initial_sets_only_two_gate_slots():
    base = echo_latch.initial(DEV_SEED)
    got = j370.initial(DEV_SEED)
    assert got.dtype == np.float32
    assert got.shape == (j370.THETA_SIZE,)
    assert np.array_equal(got[:291].view(np.uint32), base[:291].view(np.uint32))
    assert float(got[291]) == -8.0
    assert float(got[292]) == 4.0
    assert np.array_equal(got.view(np.uint32), j370.initial(DEV_SEED).view(np.uint32))

    # Gate sigmoid values: ~0.982 when flag=0, ~0.018 when flag=1.
    open_val = float(1.0 / (1.0 + np.exp(-float(got[292]))))
    closed_val = float(1.0 / (1.0 + np.exp(-(float(got[291]) + float(got[292])))))
    assert abs(open_val - 0.98201379) < 1e-5
    assert abs(closed_val - 0.01798621) < 1e-5


def test_nonzero_gradients_at_initial_no_optimizer():
    obs, actions, packets, valid = _mock_dataset(8)
    theta = jnp.asarray(j370.initial(DEV_SEED), dtype=jnp.float32)

    def _loss_fn(th):
        params = echo_latch.assemble(th, disconnected=False)
        loss, _ = echo_fit.compute_bce_loss(
            params,
            jnp.asarray(obs, dtype=jnp.float32),
            jnp.asarray(actions, dtype=jnp.int32),
            jnp.asarray(packets, dtype=jnp.int32),
            jnp.asarray(valid, dtype=bool),
        )
        return loss

    loss, grad = jax.value_and_grad(_loss_fn)(theta)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.linalg.norm(grad)) > 0.0


def test_both_loaders_and_no_interchange(tmp_path, monkeypatch):
    dataset = _mock_dataset(64)
    _install_world_mock(monkeypatch, dataset)

    j366_root = tmp_path / "j366"
    j370_root = tmp_path / "j370"
    _write_mock_root(
        j366_root,
        dataset,
        initial_fn=echo_latch.initial,
        experiment_id=j366.EXPERIMENT_ID,
        protocol=j366.PROTOCOL,
    )
    _write_mock_root(
        j370_root,
        dataset,
        initial_fn=j370.initial,
        experiment_id=j370.EXPERIMENT_ID,
        protocol=j370.PROTOCOL,
    )

    loaded_366 = j366.load_frozen(j366_root)
    loaded_370 = j370.load_frozen(j370_root)
    expected_keys = {(arm, seed) for arm in j366.ARMS for seed in j366.FIT_SEEDS}
    assert set(loaded_366.keys()) == expected_keys
    assert set(loaded_370.keys()) == expected_keys

    # Strict identity/protocol separation: no interchange allowed.
    with pytest.raises(ValueError, match="Unexpected experiment"):
        j370.load_frozen(j366_root)
    with pytest.raises(ValueError, match="Unexpected experiment"):
        j366.load_frozen(j370_root)

    # Even if experiment id is forged, protocol mismatch rejects interchange.
    forged_root = tmp_path / "forged"
    _write_mock_root(
        forged_root,
        dataset,
        initial_fn=echo_latch.initial,
        experiment_id=j370.EXPERIMENT_ID,
        protocol=j366.PROTOCOL,
    )
    with pytest.raises(ValueError, match="Protocol mismatch"):
        j370.load_frozen(forged_root)


def test_run_fit_refuses_overwrite(tmp_path):
    (tmp_path / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        j370.run_fit(tmp_path)
