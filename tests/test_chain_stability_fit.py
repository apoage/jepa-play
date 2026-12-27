"""Unit tests for experiments.chain_stability_fit (mocks only, no real training)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import chain_fit, chain_stability_fit


def _make_mock_batch(n: int = 2, t: int = 12, seed: int = 1402):
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n, t, chain_fit.OBS_DIM)).astype(np.float32)
    actions = rng.integers(0, 7, size=(n, t), dtype=np.int32)
    valid = np.ones((n, t), dtype=bool)
    valid[:, -2:] = False
    reset = np.zeros((n, t), dtype=bool)
    reset[:, 5] = True
    keys = np.arange(n * 7, dtype=np.int32).reshape(n, 7)
    return {"obs": obs, "actions": actions, "valid": valid, "reset": reset, "keys": keys}


def _make_mock_params(seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "w1": jnp.asarray(rng.standard_normal((128, 120)).astype(np.float32)),
        "b1": jnp.asarray(rng.standard_normal((128,)).astype(np.float32)),
        "h0": jnp.asarray(np.full((32,), 0.1, dtype=np.float32)),
        "extra": jnp.asarray(np.zeros((207,), dtype=np.float32)),
    }


def _mock_read_action():
    def validate_params(params):
        if "h0" not in params or "w1" not in params or "b1" not in params:
            raise ValueError("Missing required keys")

    def param_fingerprint(params):
        h = hashlib.sha256()
        for k in sorted(params.keys()):
            arr = np.ascontiguousarray(np.asarray(params[k], dtype=np.float32))
            h.update(k.encode("utf-8"))
            h.update(arr.tobytes())
        return h.hexdigest()

    return SimpleNamespace(
        STATE_DIM=32,
        OBS_DIM=78,
        NUM_ACTIONS=7,
        TOTAL_PARAMS=chain_stability_fit.TOTAL_PARAMS,
        validate_params=validate_params,
        param_fingerprint=param_fingerprint,
    )


def _mock_memory_fit(params_by_seed):
    def init_memory_params(seed: int):
        return {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in params_by_seed[seed].items()}

    def verify_frozen_rows_byte_equal(init_p, final_p):
        w_ok = np.array_equal(
            np.asarray(init_p["w1"], dtype=np.float32)[:64].view(np.uint32),
            np.asarray(final_p["w1"], dtype=np.float32)[:64].view(np.uint32),
        )
        b_ok = np.array_equal(
            np.asarray(init_p["b1"], dtype=np.float32)[:64].view(np.uint32),
            np.asarray(final_p["b1"], dtype=np.float32)[:64].view(np.uint32),
        )
        return bool(w_ok and b_ok)

    def mask_grads(grads):
        out = dict(grads)
        out["w1"] = out["w1"].at[:64].set(0.0)
        out["b1"] = out["b1"].at[:64].set(0.0)
        return out

    return SimpleNamespace(
        init_memory_params=init_memory_params,
        verify_frozen_rows_byte_equal=verify_frozen_rows_byte_equal,
        mask_grads=mask_grads,
    )


def _write_valid_mock_run(tmp_path: Path, batch, ra, mf):
    b_hash = chain_fit.batch_hash(batch)
    checkpoints = {}
    fits = {}
    for arm in chain_stability_fit.ARMS:
        for seed in chain_stability_fit.FIT_SEEDS:
            init_p = mf.init_memory_params(seed)
            init_fp = ra.param_fingerprint(init_p)
            final_p = dict(init_p)
            final_p["extra"] = init_p["extra"] + (0.25 if arm == "weighted" else 0.5)
            final_fp = ra.param_fingerprint(final_p)
            key = f"{arm}_{seed}"
            fname = chain_stability_fit._ckpt_filename(arm, seed)
            np.savez(
                tmp_path / fname,
                **{k: np.asarray(v, dtype=np.float32) for k, v in final_p.items()},
            )
            checkpoints[key] = {
                "arm": arm,
                "fit_seed": seed,
                "path": fname,
                "initial_fingerprint": init_fp,
                "fingerprint": final_fp,
            }
            fits[key] = {
                "arm": arm,
                "fit_seed": seed,
                "initial_fingerprint": init_fp,
                "final_fingerprint": final_fp,
                "frozen_rows_byte_equal": True,
                "history": [
                    {"epoch": float(e), "loss": 1.0}
                    for e in range(chain_stability_fit.DEFAULT_EPOCHS)
                ],
            }
    manifest = {
        "experiment": chain_stability_fit.EXPERIMENT_ID,
        "frozen": True,
        "arms": list(chain_stability_fit.ARMS),
        "fit_seeds": list(chain_stability_fit.FIT_SEEDS),
        "train_seed": chain_stability_fit.TRAIN_SEED,
        "train_n": chain_stability_fit.TRAIN_N,
        "num_train_examples": int(batch["obs"].shape[0]),
        "batch_hash": b_hash,
        "epochs": chain_stability_fit.DEFAULT_EPOCHS,
        "batch_size": chain_stability_fit.DEFAULT_BATCH_SIZE,
        "lr": chain_stability_fit.DEFAULT_LR,
        "rng_offset": chain_stability_fit.DEFAULT_RNG_OFFSET,
        "h0_clip": list(chain_stability_fit.H0_CLIP),
        "matmul_precision": "highest",
        "neutral_ce_weight": 2.0,
        "stability_weight": 1.0,
        "total_params": chain_stability_fit.TOTAL_PARAMS,
        "frozen_params": chain_stability_fit.FROZEN_PARAMS,
        "trainable_params": chain_stability_fit.TRAINABLE_PARAMS,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def test_load_all_valid_and_tamper_checks(tmp_path: Path):
    batch = _make_mock_batch(n=2, t=12, seed=1402)
    params_by_seed = {s: _make_mock_params(s) for s in chain_stability_fit.FIT_SEEDS}
    ra = _mock_read_action()
    mf = _mock_memory_fit(params_by_seed)
    cp = SimpleNamespace(training_batch=lambda seed, n: batch)

    manifest = _write_valid_mock_run(tmp_path, batch, ra, mf)

    with (
        mock.patch.object(chain_stability_fit, "_get_read_action", return_value=ra),
        mock.patch.object(chain_stability_fit, "_get_memory_fit", return_value=mf),
        mock.patch.object(chain_stability_fit, "_get_chain_preview", return_value=cp),
        mock.patch.object(chain_fit, "_get_read_action", return_value=ra),
    ):
        loaded = chain_stability_fit.load_all(tmp_path)
        expected_keys = {
            f"{a}_{s}" for a in chain_stability_fit.ARMS for s in chain_stability_fit.FIT_SEEDS
        }
        assert set(loaded.keys()) == expected_keys
        np.testing.assert_allclose(np.asarray(loaded["weighted_2901"]["extra"]), 0.25)
        np.testing.assert_allclose(np.asarray(loaded["stable_2903"]["extra"]), 0.5)

        # Tamper dtype (float64 instead of raw FP32).
        ckpt_path = tmp_path / manifest["checkpoints"]["stable_2903"]["path"]
        original = ckpt_path.read_bytes()
        with np.load(ckpt_path) as data:
            raw = {k: data[k].astype(np.float64) for k in data.files}
        np.savez(ckpt_path, **raw)
        with pytest.raises(ValueError, match="float32"):
            chain_stability_fit.load_all(tmp_path)
        ckpt_path.write_bytes(original)

        # Tamper epoch history (NaN loss).
        bad = json.loads(json.dumps(manifest))
        bad["fits"]["weighted_2902"]["history"][0]["loss"] = float("nan")
        (tmp_path / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="epoch history"):
            chain_stability_fit.load_all(tmp_path)

        # Tamper epoch order.
        bad = json.loads(json.dumps(manifest))
        bad["fits"]["weighted_2902"]["history"][0]["epoch"] = 1.0
        (tmp_path / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="epoch history"):
            chain_stability_fit.load_all(tmp_path)

        # Tamper config (lr).
        bad = json.loads(json.dumps(manifest))
        bad["lr"] = 0.01
        (tmp_path / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="Training schedule mismatch"):
            chain_stability_fit.load_all(tmp_path)

        # Tamper batch_hash.
        bad = json.loads(json.dumps(manifest))
        bad["batch_hash"] = "0" * 64
        (tmp_path / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="Training batch does not match"):
            chain_stability_fit.load_all(tmp_path)

        # Tamper checkpoint frozen row (breaks final fingerprint).
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with np.load(ckpt_path) as data:
            arrs = {k: data[k].copy() for k in data.files}
        arrs["w1"][0, 0] += 1.0
        np.savez(ckpt_path, **arrs)
        with pytest.raises(ValueError, match="Final fingerprint mismatch"):
            chain_stability_fit.load_all(tmp_path)
        ckpt_path.write_bytes(original)

        # Missing one checkpoint entry.
        bad = json.loads(json.dumps(manifest))
        del bad["checkpoints"]["stable_2903"]
        (tmp_path / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="keys mismatch"):
            chain_stability_fit.load_all(tmp_path)


def test_run_fit_refuses_overwrite(tmp_path: Path):
    target = tmp_path / "out"
    target.mkdir()
    (target / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="non-empty"):
        chain_stability_fit.run_fit(target)


def test_protocol_constants_match_contract():
    assert chain_stability_fit.ARMS == ("weighted", "stable")
    assert chain_stability_fit.FIT_SEEDS == (2901, 2902, 2903)
    assert chain_stability_fit.TRAIN_SEED == 384000
    assert chain_stability_fit.TRAIN_N == 32
    assert chain_stability_fit.DEFAULT_EPOCHS == 16
    assert chain_stability_fit.DEFAULT_BATCH_SIZE == 64
    assert chain_stability_fit.DEFAULT_LR == 0.003
    assert chain_stability_fit.DEFAULT_RNG_OFFSET == 10000
    assert chain_stability_fit.H0_CLIP == (-1.0, 1.0)
