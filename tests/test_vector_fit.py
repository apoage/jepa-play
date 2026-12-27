"""CPU mock tests for J572-vector-fit (no real fits, DEV seeds 11..13 only)."""

from __future__ import annotations

import json
import sys
import experiments
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import vector_fit


def _make_base_params(seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        "h0": jnp.asarray(rng.uniform(-0.2, 0.2, size=(32,)), dtype=jnp.float32),
        "w1": jnp.asarray(rng.normal(0.0, 0.1, size=(96, 78)), dtype=jnp.float32),
        "b1": jnp.asarray(rng.normal(0.0, 0.1, size=(96,)), dtype=jnp.float32),
        "w_state": jnp.asarray(rng.normal(0.0, 0.1, size=(32, 32)), dtype=jnp.float32),
        "w_out": jnp.asarray(rng.normal(0.0, 0.1, size=(32, 7)), dtype=jnp.float32),
        "b_out": jnp.zeros((7,), dtype=jnp.float32),
    }


def _make_mock_cell():
    mod = types.ModuleType("experiments.vector_cell")

    def init(params, arm):
        out = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
        if arm in ("vector", "scramble"):
            out["v_gate"] = jnp.zeros((32,), dtype=jnp.float32)
        elif arm != "dense":
            raise ValueError(f"Unknown arm: {arm}")
        return out

    def validate(params, arm):
        if arm not in ("dense", "vector", "scramble"):
            raise ValueError(f"Unknown arm: {arm}")
        required = {"h0", "w1", "b1", "w_state", "w_out", "b_out"}
        if arm in ("vector", "scramble"):
            required.add("v_gate")
        if set(params.keys()) != required:
            raise ValueError(f"Schema mismatch for {arm}: {set(params.keys())}")
        for k, v in params.items():
            arr = np.asarray(v)
            if arr.dtype != np.float32:
                raise ValueError(f"Expected float32 for {k}, got {arr.dtype}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in {k}")
        h0 = np.asarray(params["h0"])
        if np.any(h0 < -1.0) or np.any(h0 > 1.0):
            raise ValueError("h0 out of [-1, 1]")

    def step(params, obs, state, *, arm):
        x = obs @ params["w1"].T + params["b1"]
        h = state @ params["w_state"] + jnp.tanh(x[:, :32])
        if arm == "vector":
            h = h + params["v_gate"]
        elif arm == "scramble":
            h = h + params["v_gate"][::-1]
        elif arm != "dense":
            raise ValueError(f"Unknown arm: {arm}")
        new_state = jnp.tanh(h)
        logits = new_state @ params["w_out"] + params["b_out"]
        return types.SimpleNamespace(state=new_state, logits=logits)

    mod.init = init
    mod.validate = validate
    mod.step = step
    return mod


def _make_mock_batch(seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(0.0, 1.0, size=(8, 9, 78)).astype(np.float32),
        "actions": rng.integers(0, 7, size=(8, 9), dtype=np.int32),
        "valid": rng.random(size=(8, 9)) > 0.25,
    }


def _mock_mask_grads(grads):
    out = dict(grads)
    out["w1"] = out["w1"].at[:64].set(0.0)
    out["b1"] = out["b1"].at[:64].set(0.0)
    return out


def test_scan_and_grad_masks_canonical_rows():
    cell = _make_mock_cell()
    batch = _make_mock_batch(11)
    obs = jnp.asarray(batch["obs"])
    actions = jnp.asarray(batch["actions"])
    valid = jnp.asarray(batch["valid"])

    for arm in vector_fit.ARMS:
        params = cell.init(_make_base_params(11), arm)
        opt = optax.adam(0.001)
        train_step = vector_fit.make_train_step(
            opt, arm=arm, mask_grads_fn=_mock_mask_grads, step_fn=cell.step
        )
        opt_state = opt.init(params)
        new_params, _opt_state, loss, acc = train_step(
            params, opt_state, obs, actions, valid
        )
        assert np.isfinite(float(loss))
        assert 0.0 <= float(acc) <= 1.0
        assert np.array_equal(np.asarray(new_params["w1"][:64]), np.asarray(params["w1"][:64]))
        assert np.array_equal(np.asarray(new_params["b1"][:64]), np.asarray(params["b1"][:64]))
        assert np.all(np.asarray(new_params["h0"]) >= -1.0)
        assert np.all(np.asarray(new_params["h0"]) <= 1.0)


def test_run_fit_mock_end_to_end_and_no_overwrite(monkeypatch, tmp_path: Path):
    cell = _make_mock_cell()
    batch = _make_mock_batch(12)
    checkpoints = {
        "rotated_2901": _make_base_params(11),
        "rotated_2902": _make_base_params(12),
        "rotated_2903": _make_base_params(13),
    }

    rev_mod = types.ModuleType("experiments.reverse_fit")
    rev_mod.load_all = lambda _fit_dir: checkpoints

    mem_mod = types.ModuleType("experiments.memory_fit")
    mem_mod.mask_grads = _mock_mask_grads

    monkeypatch.setitem(sys.modules, "experiments.vector_cell", cell)
    monkeypatch.setattr(experiments, "vector_cell", cell, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.reverse_fit", rev_mod)
    monkeypatch.setattr(experiments, "reverse_fit", rev_mod, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.memory_fit", mem_mod)
    monkeypatch.setattr(experiments, "memory_fit", mem_mod, raising=False)

    out_dir = tmp_path / "fit_out"
    result = vector_fit.run_fit(
        tmp_path / "j500",
        out_dir,
        batch=batch,
        steps=2,
        lr=0.001,
        log_steps=(0, 1, 2),
    )

    assert result["experiment"] == "J572-vector-fit"
    assert result["arms"] == ["dense", "vector", "scramble"]
    assert len(result["batch_hash"]) == 64

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for arm in ("dense", "vector", "scramble"):
        for key in ("rotated_2901", "rotated_2902", "rotated_2903"):
            ckpt = out_dir / arm / f"{key}.npz"
            assert ckpt.is_file()
            with np.load(ckpt) as data:
                if arm == "dense":
                    assert "v_gate" not in data.files
                else:
                    assert "v_gate" in data.files
            assert set(metrics["metrics"][arm][key].keys()) == {"0", "1", "2"}
            assert set(metrics["metrics"][arm][key]["0"].keys()) == {"loss", "valid_acc"}

    with pytest.raises(FileExistsError):
        vector_fit.run_fit(tmp_path / "j500", out_dir, batch=batch, steps=1)
