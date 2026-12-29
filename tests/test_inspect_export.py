"""Synthetic fixture tests for experiments.inspect_export."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments import inspect_core, inspect_export, live_inspect_replay


def _make_synthetic_archive(path: Path, *, seed: int = 0, mutate=None) -> Path:
    params = inspect_core.init_params(
        jax.random.PRNGKey(seed),
        width=inspect_core.WIDTH,
        num_actions=inspect_export.NUM_ACTIONS,
    )
    payload: dict[str, np.ndarray] = {}
    for k, v in params.items():
        arr = np.asarray(v, dtype=np.float32)
        payload[f"p_{k}"] = arr
    for k, v in inspect_core.predictive.initial_target(params).items():
        payload[f"t_{k}"] = np.asarray(v)
    payload["losses"] = np.linspace(1.0, 0.1, inspect_export.LOSS_STEPS, dtype=np.float32)
    if mutate is not None:
        mutate(payload)
    np.savez(path, **payload)
    return path


def test_export_valid_synthetic_and_replay_load(tmp_path: Path):
    src = _make_synthetic_archive(tmp_path / "src.npz")
    out = tmp_path / "out"
    manifest = inspect_export.export_policy(src, out, seed=99)

    npz_path = out / "policy-99.npz"
    assert npz_path.is_file()
    with np.load(npz_path, allow_pickle=False) as f:
        expected_keys = [f"p_{k}" for k in inspect_export.EXPORT_KEYS]
        assert f.files == expected_keys
        for k in f.files:
            assert k.startswith("p_")
            assert f[k].dtype == np.float32
            assert np.isfinite(f[k]).all()

    loaded = live_inspect_replay.load(out, 99)
    assert tuple(loaded.keys()) == inspect_export.EXPORT_KEYS

    manifest_text = (out / "manifest.json").read_text(encoding="utf-8")
    parsed = json.loads(manifest_text)
    assert parsed == manifest
    assert parsed["format"] == inspect_export.EXPORT_FORMAT
    assert parsed["seed"] == 99
    assert parsed["param_count"] == 12737
    assert parsed["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert parsed["active_npz_sha256"] == hashlib.sha256(npz_path.read_bytes()).hexdigest()
    assert str(tmp_path) not in manifest_text
    assert str(src) not in manifest_text
    assert str(out) not in manifest_text


def test_refuses_overwrite(tmp_path: Path):
    src = _make_synthetic_archive(tmp_path / "src.npz")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        inspect_export.export_policy(src, out, seed=99)


def test_rejects_extra_or_missing_keys(tmp_path: Path):
    src_extra = _make_synthetic_archive(
        tmp_path / "extra.npz",
        mutate=lambda d: d.__setitem__("opt_step", np.array([1], dtype=np.int32)),
    )
    with pytest.raises(ValueError, match="keys mismatch"):
        inspect_export.export_policy(src_extra, tmp_path / "out1", seed=99)

    src_missing = _make_synthetic_archive(
        tmp_path / "missing.npz",
        mutate=lambda d: d.pop("t_enc_w1"),
    )
    with pytest.raises(ValueError, match="keys mismatch"):
        inspect_export.export_policy(src_missing, tmp_path / "out2", seed=99)


def test_rejects_bad_dtype_shape_nonfinite(tmp_path: Path):
    src_dtype = _make_synthetic_archive(
        tmp_path / "dtype.npz",
        mutate=lambda d: d.__setitem__("losses", d["losses"].astype(np.float64)),
    )
    with pytest.raises(ValueError, match="dtype"):
        inspect_export.export_policy(src_dtype, tmp_path / "out_d", seed=99)

    src_shape = _make_synthetic_archive(
        tmp_path / "shape.npz",
        mutate=lambda d: d.__setitem__("losses", d["losses"][:-1]),
    )
    with pytest.raises(ValueError, match="shape"):
        inspect_export.export_policy(src_shape, tmp_path / "out_s", seed=99)

    def _nan(d):
        arr = d["p_policy_w"].copy()
        arr[0, 0] = np.nan
        d["p_policy_w"] = arr

    src_nan = _make_synthetic_archive(tmp_path / "nan.npz", mutate=_nan)
    with pytest.raises(ValueError, match="non-finite"):
        inspect_export.export_policy(src_nan, tmp_path / "out_n", seed=99)


def test_release_seed_11_enforces_pinned_digests(tmp_path: Path):
    src = _make_synthetic_archive(tmp_path / "src.npz")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Source archive sha256 mismatch"):
        inspect_export.export_policy(src, out, seed=11)
    assert not out.exists()


def test_cli_roundtrip(tmp_path: Path):
    src = _make_synthetic_archive(tmp_path / "src.npz")
    out = tmp_path / "cli_out"
    rc = inspect_export.main([str(src), str(out), "--seed", "99"])
    assert rc == 0
    assert (out / "policy-99.npz").is_file()
    assert (out / "manifest.json").is_file()
