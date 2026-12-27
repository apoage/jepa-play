"""Unit tests for experiments.chain_fit (no optimizer updates, DEV/mocks only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import chain_fit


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
    # Minimal flat dict matching TOTAL_PARAMS = 15727 with frozen rows w1[:64], b1[:64].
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

    def step(params, obs_t, state):
        # Simple deterministic step depending on state and obs_t.
        new_state = jnp.tanh(state + obs_t[:, :32] * 0.1)
        logits = jnp.zeros((obs_t.shape[0], 7), dtype=jnp.float32)
        logits = logits.at[:, 0].set(jnp.sum(new_state, axis=-1))
        return SimpleNamespace(state=new_state, logits=logits)

    return SimpleNamespace(
        STATE_DIM=32,
        OBS_DIM=78,
        NUM_ACTIONS=7,
        TOTAL_PARAMS=chain_fit.TOTAL_PARAMS,
        validate_params=validate_params,
        param_fingerprint=param_fingerprint,
        step=step,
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

    return SimpleNamespace(
        init_memory_params=init_memory_params,
        verify_frozen_rows_byte_equal=verify_frozen_rows_byte_equal,
    )


def _write_valid_mock_run(tmp_path: Path, batch, params_by_seed, ra, mf):
    b_hash = chain_fit.batch_hash(batch)
    checkpoints = {}
    fits = {}
    for arm in chain_fit.ARMS:
        for seed in chain_fit.FIT_SEEDS:
            init_p = mf.init_memory_params(seed)
            init_fp = ra.param_fingerprint(init_p)
            final_p = dict(init_p)
            final_p["extra"] = init_p["extra"] + 0.5
            final_fp = ra.param_fingerprint(final_p)
            key = f"{arm}_{seed}"
            fname = chain_fit._ckpt_filename(arm, seed)
            np.savez(tmp_path / fname, **{k: np.asarray(v, dtype=np.float32) for k, v in final_p.items()})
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
                "history": [{"epoch": float(e), "ce_loss": 1.0} for e in range(chain_fit.DEFAULT_EPOCHS)],
            }
    manifest = {
        "experiment": chain_fit.EXPERIMENT_ID,
        "frozen": True,
        "arms": list(chain_fit.ARMS),
        "fit_seeds": list(chain_fit.FIT_SEEDS),
        "train_seed": chain_fit.TRAIN_SEED,
        "train_n": chain_fit.TRAIN_N,
        "num_train_examples": int(batch["obs"].shape[0]),
        "batch_hash": b_hash,
        "epochs": chain_fit.DEFAULT_EPOCHS,
        "batch_size": chain_fit.DEFAULT_BATCH_SIZE,
        "lr": chain_fit.DEFAULT_LR,
        "rng_offset": chain_fit.DEFAULT_RNG_OFFSET,
        "h0_clip": list(chain_fit.H0_CLIP),
        "matmul_precision": "highest",
        "total_params": chain_fit.TOTAL_PARAMS,
        "frozen_params": chain_fit.FROZEN_PARAMS,
        "trainable_params": chain_fit.TRAINABLE_PARAMS,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def test_epoch_permutations_deterministic():
    p1 = chain_fit.epoch_permutations(2901, 4, 16)
    p2 = chain_fit.epoch_permutations(2901, 4, 16)
    rng = np.random.default_rng(2901 + 10000)
    expected = [rng.permutation(16) for _ in range(4)]
    for a, b, c in zip(p1, p2, expected):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)


def test_validate_batch_and_hash():
    b1 = _make_mock_batch(n=2, t=12, seed=1402)
    b2 = _make_mock_batch(n=2, t=12, seed=2402)
    assert chain_fit.batch_hash(b1) == chain_fit.batch_hash(b1)
    assert chain_fit.batch_hash(b1) != chain_fit.batch_hash(b2)
    assert len(chain_fit.batch_hash(b1)) == 64

    bad = dict(b1)
    bad["obs"] = bad["obs"].copy()
    bad["obs"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        chain_fit.validate_batch(bad)


def test_scan_policy_carry_vs_restart_and_ce():
    ra = _mock_read_action()
    params = _make_mock_params(1402)
    batch = _make_mock_batch(n=2, t=12, seed=1402)
    obs = jnp.asarray(batch["obs"])
    act = jnp.asarray(batch["actions"])
    val = jnp.asarray(batch["valid"])
    rst = jnp.asarray(batch["reset"])

    with mock.patch.object(chain_fit, "_get_read_action", return_value=ra):
        s_carry, l_carry = chain_fit.scan_policy(params, obs, rst, arm="carry")
        s_restart, l_restart = chain_fit.scan_policy(params, obs, rst, arm="restart")
        assert s_carry.shape == (2, 12, 32)
        assert l_carry.shape == (2, 12, 7)
        # Before reset (t < 5), carry and restart are identical.
        np.testing.assert_allclose(np.asarray(s_carry[:, :5]), np.asarray(s_restart[:, :5]))
        # At reset (t == 5), restart resets to h0 so states differ.
        assert not np.allclose(np.asarray(s_carry[:, 5]), np.asarray(s_restart[:, 5]))

        loss, _ = chain_fit.compute_ce_loss(params, obs, act, val, rst, arm="restart")
        assert np.isfinite(float(loss))


def test_load_frozen_valid_and_failures(tmp_path: Path):
    batch = _make_mock_batch(n=2, t=12, seed=1402)
    params_by_seed = {s: _make_mock_params(s) for s in chain_fit.FIT_SEEDS}
    ra = _mock_read_action()
    mf = _mock_memory_fit(params_by_seed)
    cp = SimpleNamespace(training_batch=lambda seed, n: batch)

    manifest = _write_valid_mock_run(tmp_path, batch, params_by_seed, ra, mf)

    with (
        mock.patch.object(chain_fit, "_get_read_action", return_value=ra),
        mock.patch.object(chain_fit, "_get_memory_fit", return_value=mf),
        mock.patch.object(chain_fit, "_get_chain_preview", return_value=cp),
    ):
        loaded = chain_fit.load_frozen(tmp_path, "carry", 2901)
        assert "h0" in loaded
        np.testing.assert_allclose(np.asarray(loaded["extra"]), 0.5)

        with pytest.raises(ValueError, match="Unknown arm"):
            chain_fit.load_frozen(tmp_path, "bad", 2901)
        with pytest.raises(ValueError, match="Unknown fit seed"):
            chain_fit.load_frozen(tmp_path, "carry", 9999)

        for name in ("carry_2901", "restart_2903"):
            path = tmp_path / manifest["checkpoints"][name]["path"]
            original = path.read_bytes()
            with np.load(path) as data:
                raw = {k: data[k].astype(np.float64) for k in data.files}
            np.savez(path, **raw)
            with pytest.raises(ValueError):
                chain_fit.load_frozen(tmp_path, "carry", 2901)
            path.write_bytes(original)
        bad = json.loads(json.dumps(manifest))
        bad["fits"]["restart_2903"]["history"][0]["ce_loss"] = float("nan")
        (tmp_path / "manifest.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="epoch history"):
            chain_fit.load_frozen(tmp_path, "carry", 2901)
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))

        # Corrupt frozen row in one checkpoint (not even the one requested).
        bad_path = tmp_path / chain_fit._ckpt_filename("restart", 2903)
        with np.load(bad_path) as data:
            arrs = {k: data[k].copy() for k in data.files}
        arrs["w1"][0, 0] += 1.0
        np.savez(bad_path, **arrs)
        with pytest.raises(ValueError, match="Final fingerprint mismatch"):
            chain_fit.load_frozen(tmp_path, "carry", 2901)

        # Corrupt manifest batch_hash.
        bad_manifest = dict(manifest)
        bad_manifest["batch_hash"] = "0" * 64
        (tmp_path / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="Training batch does not match"):
            chain_fit.load_frozen(tmp_path, "carry", 2901)


def test_refuse_overwrite(tmp_path: Path):
    target = tmp_path / "out"
    target.mkdir()
    chain_fit._refuse_overwrite(target)  # empty dir allowed
    (target / "file.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="non-empty"):
        chain_fit._refuse_overwrite(target)
