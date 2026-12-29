"""Unit tests for J746-single-fit using synthetic mocks only."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments import single_fit


def _make_raw_batch(n_rows: int = 8, seq_len: int = 6, obs_dim: int = 64):
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((n_rows, seq_len, obs_dim)).astype(np.float32)
    act = rng.integers(0, 7, size=(n_rows, seq_len), dtype=np.int32)
    val = np.ones((n_rows, seq_len), dtype=bool)
    return obs, act, val


def _make_input_dir(tmp_path: Path) -> Path:
    in_dir = tmp_path / "input"
    for name in ("base", "pred", "read", "compact", "trained"):
        (in_dir / name).mkdir(parents=True, exist_ok=True)
    return in_dir


def test_assemble_mixed_arm_concatenates_raw_and_mixed():
    raw_obs, raw_act, raw_val = _make_raw_batch(n_rows=8)
    mix_obs = raw_obs + 1.0
    mix_act = (raw_act + 1) % 7
    mix_val = np.zeros_like(raw_val)

    class FakeSignalBatch:
        called_with = None

        @staticmethod
        def transform_mixed_timing_batch(obs, act, val, *, n_seeds):
            FakeSignalBatch.called_with = (obs.shape, n_seeds)
            return mix_obs, mix_act, mix_val

    obs, act, val = single_fit.assemble_mixed_arm(
        raw_obs, raw_act, raw_val, n_seeds=2, signal_batch=FakeSignalBatch
    )
    assert FakeSignalBatch.called_with == (raw_obs.shape, 2)
    assert obs.shape == (16, 6, 64)
    assert np.array_equal(obs[:8], raw_obs)
    assert np.array_equal(obs[8:], mix_obs)
    assert np.array_equal(act[:8], raw_act)
    assert np.array_equal(act[8:], mix_act)
    assert np.array_equal(val[:8], raw_val)
    assert np.array_equal(val[8:], mix_val)


def test_assemble_mixed_arm_rejects_mismatched_rows():
    raw_obs, raw_act, raw_val = _make_raw_batch(n_rows=8)

    class BadSignalBatch:
        @staticmethod
        def transform_mixed_timing_batch(obs, act, val, *, n_seeds):
            return obs[:4], act[:4], val[:4]

    with pytest.raises(ValueError, match="Original batch rows"):
        single_fit.assemble_mixed_arm(
            raw_obs, raw_act, raw_val, n_seeds=2, signal_batch=BadSignalBatch
        )


def test_assemble_pulse_arm_tiles_rows_twice():
    raw_obs, raw_act, raw_val = _make_raw_batch(n_rows=8)
    p_obs = raw_obs * 2.0
    p_act = raw_act
    p_val = raw_val

    class FakeRegisterFit:
        called_with = None

        @staticmethod
        def transform_timing_batch(obs, act, val, *, n_seeds):
            FakeRegisterFit.called_with = (obs.shape, n_seeds)
            return p_obs, p_act, p_val

    obs, act, val = single_fit.assemble_pulse_arm(
        raw_obs, raw_act, raw_val, n_seeds=2, register_fit=FakeRegisterFit
    )
    assert FakeRegisterFit.called_with == (raw_obs.shape, 2)
    assert obs.shape == (16, 6, 64)
    assert np.array_equal(obs[:8], p_obs)
    assert np.array_equal(obs[8:], p_obs)
    assert np.array_equal(act[:8], p_act)
    assert np.array_equal(act[8:], p_act)
    assert np.array_equal(val[:8], p_val)
    assert np.array_equal(val[8:], p_val)


def test_refuse_overwrite_blocks_file_and_nonempty_dir(tmp_path: Path):
    file_path = tmp_path / "existing.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        single_fit._refuse_overwrite(file_path)

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "a").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        single_fit._refuse_overwrite(nonempty)

    empty = tmp_path / "empty"
    empty.mkdir()
    single_fit._refuse_overwrite(empty)


def test_save_gate_npz_rejects_bad_shape_dtype_or_nan(tmp_path: Path):
    with pytest.raises(ValueError, match="Invalid gate array"):
        single_fit._save_gate_npz(tmp_path / "bad_shape.npz", np.zeros((64,), dtype=np.float32))

    bad = np.zeros((65,), dtype=np.float32)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="Invalid gate array"):
        single_fit._save_gate_npz(tmp_path / "bad_nan.npz", bad)

    ok_path = tmp_path / "ok.npz"
    ok = np.arange(65, dtype=np.float32)
    single_fit._save_gate_npz(ok_path, ok)
    with np.load(ok_path) as data:
        assert list(data.keys()) == ["gate"]
        assert data["gate"].shape == (65,)
        assert data["gate"].dtype == np.float32
        assert np.array_equal(data["gate"], ok)


def test_main_enforces_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    in_dir = _make_input_dir(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(single_fit.jax, "default_backend", lambda: "cpu")
    with pytest.raises(RuntimeError, match="requires a GPU device"):
        single_fit.main([str(in_dir), str(out_dir)])


def _install_fake_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    bundle: dict[str, Any],
    mutate_in_fit: bool = False,
):
    raw_obs, raw_act, raw_val = _make_raw_batch(n_rows=8)
    fit_calls = []

    tb = types.ModuleType("experiments.timing_batch")
    tb.build = lambda seeds: (raw_obs, raw_act, raw_val)

    tf = types.ModuleType("experiments.timing_fit")
    tf._validate_batch = lambda batch: batch

    vb = types.ModuleType("experiments.visible_bridge")
    vb.load_bundle = lambda *args, **kwargs: bundle

    sb = types.ModuleType("experiments.signal_batch")
    sb.transform_mixed_timing_batch = lambda obs, act, val, *, n_seeds: (
        obs + 0.5,
        act,
        val,
    )

    gr = types.ModuleType("experiments.goal_register")

    def _fit_gate(b, obs_np, act_np, val_np, *, fit_seed, epochs, batch_size, learning_rate, goal_register):
        fit_calls.append(
            {
                "n_examples": int(obs_np.shape[0]),
                "fit_seed": int(fit_seed),
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "learning_rate": float(learning_rate),
            }
        )
        if mutate_in_fit:
            b["w"][0] = 999.0
        gate = np.full((65,), float(len(fit_calls)), dtype=np.float32)
        return gate, {"total_steps": 4, "final_loss": 0.123}

    rf = types.ModuleType("experiments.register_fit")
    rf.transform_timing_batch = lambda obs, act, val, *, n_seeds: (obs, act, val)
    rf.fit_gate = _fit_gate

    cp = types.ModuleType("experiments.checkpoint_panel")
    cp.numeric_tree_digest = lambda tree: str(tree["w"].tobytes().hex())

    for mod_name, mod in (
        ("experiments.timing_batch", tb),
        ("experiments.timing_fit", tf),
        ("experiments.visible_bridge", vb),
        ("experiments.signal_batch", sb),
        ("experiments.goal_register", gr),
        ("experiments.register_fit", rf),
        ("experiments.checkpoint_panel", cp),
    ):
        monkeypatch.setattr(single_fit, "_get_" + mod_name.split(".")[-1], lambda mod=mod: mod)

    return fit_calls


def test_run_single_fit_writes_both_arms_and_checks_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    in_dir = _make_input_dir(tmp_path)
    out_dir = tmp_path / "out"
    bundle = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    fit_calls = _install_fake_modules(monkeypatch, bundle=bundle, mutate_in_fit=False)

    res = single_fit.run_single_fit(
        in_dir,
        out_dir,
        seeds=(100, 101),
        device_label="mock-gpu:0",
    )

    assert len(fit_calls) == 2
    assert fit_calls[0] == {
        "n_examples": 16,
        "fit_seed": 2902,
        "epochs": 4,
        "batch_size": 64,
        "learning_rate": 0.01,
    }
    assert fit_calls[1] == fit_calls[0]

    for arm in ("mixed", "pulse"):
        npz_path = out_dir / f"{arm}.npz"
        json_path = out_dir / f"{arm}.json"
        assert npz_path.is_file()
        assert json_path.is_file()
        with np.load(npz_path) as data:
            assert data["gate"].shape == (65,)
            assert data["gate"].dtype == np.float32
            assert np.all(np.isfinite(data["gate"]))
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        assert meta["arm"] == arm
        assert meta["steps"] == 4
        assert meta["device"] == "mock-gpu:0"
        assert meta["input_digest"] == meta["digest_after"]
        assert res[arm]["input_digest"] == meta["input_digest"]


def test_run_single_fit_aborts_on_digest_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    in_dir = _make_input_dir(tmp_path)
    out_dir = tmp_path / "out"
    bundle = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    _install_fake_modules(monkeypatch, bundle=bundle, mutate_in_fit=True)

    with pytest.raises(RuntimeError, match="digest drifted"):
        single_fit.run_single_fit(
            in_dir,
            out_dir,
            seeds=(100, 101),
            device_label="mock-gpu:0",
        )
