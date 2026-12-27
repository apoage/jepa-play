"""DEV tests for J366-latch-fit (mocks only, no optimizer updates)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Dict

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_fit
from experiments import echo_latch_fit as j366
from jepa_play import read_action


def _fake_initial(seed: int) -> np.ndarray:
    return np.random.default_rng(int(seed)).normal(0.0, 0.05, j366.THETA_SIZE).astype(np.float32)


def _fake_assemble(theta, disconnected: bool = False) -> Dict[str, jnp.ndarray]:
    params = dict(j366._expected_base_params(disconnected=disconnected))
    th = jnp.asarray(theta, dtype=jnp.float32)
    wa_shape = params["wa"].shape
    ba_shape = params["ba"].shape
    rw_shape = params["read_w"].shape
    rb_shape = params["read_b"].shape
    t_off = 0
    params["wh"] = params["wh"].at[16, 60:88].set(th[t_off : t_off + 28])
    t_off += 28
    params["bh"] = params["bh"].at[16].set(th[t_off])
    t_off += 1
    wa_n = int(np.prod(wa_shape))
    ba_n = int(np.prod(ba_shape))
    rw_n = int(np.prod(rw_shape))
    rb_n = int(np.prod(rb_shape))
    params["wa"] = th[t_off : t_off + wa_n].reshape(wa_shape)
    t_off += wa_n
    params["ba"] = th[t_off : t_off + ba_n].reshape(ba_shape)
    t_off += ba_n
    params["read_w"] = th[t_off : t_off + rw_n].reshape(rw_shape)
    t_off += rw_n
    params["read_b"] = th[t_off : t_off + rb_n].reshape(rb_shape)
    # Latch slice theta[260:293]: wh[15,:30], bh[15], wz[15,30], bz[15]
    l_off = 260
    params["wh"] = params["wh"].at[15, :30].set(th[l_off : l_off + 30])
    l_off += 30
    params["bh"] = params["bh"].at[15].set(th[l_off])
    l_off += 1
    params["wz"] = params["wz"].at[15, 30].set(th[l_off])
    l_off += 1
    params["bz"] = params["bz"].at[15].set(th[l_off])
    return params


def _fake_verify_frozen(params, disconnected: bool = False) -> bool:
    base = j366._expected_base_params(disconnected=disconnected)
    return j366.verify_frozen_constants_byte_equal(base, params)


def _mock_dataset(n: int = 64):
    rng = np.random.default_rng(1402)
    obs = np.zeros((n, j366.MAX_STEPS, read_action.OBS_DIM), dtype=np.float32)
    actions = np.zeros((n, j366.MAX_STEPS), dtype=np.int32)
    packets = np.zeros((n, j366.MAX_STEPS), dtype=np.int32)
    valid = np.zeros((n, j366.MAX_STEPS), dtype=bool)
    for i in range(n):
        length = int(rng.integers(1, j366.MAX_STEPS + 1))
        valid[i, :length] = True
        obs[i, :length] = rng.normal(0.0, 0.1, (length, read_action.OBS_DIM)).astype(np.float32)
        actions[i, :length] = rng.integers(0, read_action.NUM_ACTIONS, size=length, dtype=np.int32)
        packets[i, :length] = rng.integers(0, 2, size=length, dtype=np.int32)
    return obs, actions, packets, valid


def _install_mocks(monkeypatch, dataset):
    fake_latch = types.SimpleNamespace(
        initial=_fake_initial,
        assemble=_fake_assemble,
        verify_frozen=_fake_verify_frozen,
    )
    fake_world = types.SimpleNamespace(training_data=lambda seeds=None: dataset)
    monkeypatch.setattr(j366, "_import_echo_latch", lambda: fake_latch)
    monkeypatch.setattr(j366, "_import_echo_world", lambda: fake_world)


def _write_mock_root(root: Path, dataset, *, mutate_manifest=None):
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
            init_theta = _fake_initial(seed)
            final_theta = (init_theta + np.float32(0.01)).astype(np.float32)
            init_params = _fake_assemble(init_theta, disconnected=disconnected)
            final_params = _fake_assemble(final_theta, disconnected=disconnected)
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
        "experiment": j366.EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(j366.PROTOCOL),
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


def test_load_frozen_valid_mock(tmp_path, monkeypatch):
    dataset = _mock_dataset(64)
    _install_mocks(monkeypatch, dataset)
    _write_mock_root(tmp_path, dataset)

    loaded = j366.load_frozen(tmp_path)
    expected_keys = {(arm, seed) for arm in j366.ARMS for seed in j366.FIT_SEEDS}
    assert set(loaded.keys()) == expected_keys
    for (arm, _seed), params in loaded.items():
        base = j366._expected_base_params(disconnected=(arm == "disconnected"))
        assert j366.verify_frozen_constants_byte_equal(base, params)


def test_load_frozen_rejects_corrupted_manifest_and_dtype(tmp_path, monkeypatch):
    dataset = _mock_dataset(64)
    _install_mocks(monkeypatch, dataset)

    bad_root = tmp_path / "bad_hash"
    _write_mock_root(bad_root, dataset, mutate_manifest=lambda m: m.__setitem__("dataset_hash", "0" * 64))
    with pytest.raises(ValueError, match="Dataset hash mismatch"):
        j366.load_frozen(bad_root)

    bad_exp = tmp_path / "bad_exp"
    _write_mock_root(bad_exp, dataset, mutate_manifest=lambda m: m.__setitem__("experiment", "other"))
    with pytest.raises(ValueError, match="Unexpected experiment"):
        j366.load_frozen(bad_exp)

    bad_dtype = tmp_path / "bad_dtype"
    _write_mock_root(bad_dtype, dataset)
    ckpt = bad_dtype / j366._ckpt_filename("connected", j366.FIT_SEEDS[0])
    np.savez(ckpt, theta=np.zeros((j366.THETA_SIZE,), dtype=np.float64))
    with pytest.raises(ValueError, match="float32"):
        j366.load_frozen(bad_dtype)


def test_verify_frozen_constants_detects_edit():
    base = j366._expected_base_params(disconnected=False)
    assert j366.verify_frozen_constants_byte_equal(base, base)

    # Editing plastic + latch slices is allowed.
    ok = dict(base)
    ok["wh"] = base["wh"].at[16, 60].set(jnp.float32(0.5))
    ok["wh"] = ok["wh"].at[15, 0].set(jnp.float32(0.75))
    ok["bh"] = base["bh"].at[16].set(jnp.float32(0.25))
    ok["bh"] = ok["bh"].at[15].set(jnp.float32(-0.25))
    ok["wz"] = base["wz"].at[15, 30].set(jnp.float32(0.3))
    ok["bz"] = base["bz"].at[15].set(jnp.float32(-0.1))
    assert j366.verify_frozen_constants_byte_equal(base, ok)

    # Editing frozen entries is rejected.
    bad_h0 = dict(base)
    bad_h0["h0"] = base["h0"].at[0].set(jnp.float32(1e-5))
    assert not j366.verify_frozen_constants_byte_equal(base, bad_h0)

    bad_wh = dict(base)
    bad_wh["wh"] = base["wh"].at[15, 30].set(jnp.float32(1.0))
    assert not j366.verify_frozen_constants_byte_equal(base, bad_wh)

    bad_wz = dict(base)
    bad_wz["wz"] = base["wz"].at[15, 29].set(jnp.float32(1.0))
    assert not j366.verify_frozen_constants_byte_equal(base, bad_wz)

    bad_bz = dict(base)
    bad_bz["bz"] = base["bz"].at[16].set(jnp.float32(1.0))
    assert not j366.verify_frozen_constants_byte_equal(base, bad_bz)


def test_compute_bce_loss_masking():
    obs, actions, packets, valid = _mock_dataset(8)
    params = _fake_assemble(_fake_initial(1402), disconnected=False)
    loss, logits = echo_fit.compute_bce_loss(
        params,
        jnp.asarray(obs, dtype=jnp.float32),
        jnp.asarray(actions, dtype=jnp.int32),
        jnp.asarray(packets, dtype=jnp.int32),
        jnp.asarray(valid, dtype=bool),
    )
    assert logits.shape == (8, j366.MAX_STEPS, read_action.NUM_ACTIONS)
    assert bool(jnp.isfinite(loss))


def test_run_fit_refuses_overwrite(tmp_path):
    (tmp_path / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        j366.run_fit(tmp_path)
