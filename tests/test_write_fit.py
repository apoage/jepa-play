"""Mock CPU tests for experiments.write_fit (J585-write-fit)."""

from __future__ import annotations

import json
import sys
import experiments
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import write_fit
from jepa_play import recurrent


def _make_mock_base_params(seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        "h0": jnp.asarray(rng.normal(size=(4,)).astype(np.float32)),
        "frozen_w": jnp.asarray(rng.normal(size=(4, 3)).astype(np.float32)),
        "frozen_b": jnp.asarray(rng.normal(size=(3,)).astype(np.float32)),
    }


def _install_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_obs_dim: int = 4,
    num_actions: int = 3,
    batch_size: int = 4,
    seq_len: int = 5,
) -> None:
    policies = {
        name: _make_mock_base_params(2901 + i)
        for i, name in enumerate(write_fit.EXPECTED_POLICIES)
    }

    contrast_live_mod = types.ModuleType("experiments.contrast_live")

    def _load_dense_policies(fit_dir, *, expected_names=write_fit.EXPECTED_POLICIES):
        return {str(n): dict(policies[str(n)]) for n in expected_names}

    contrast_live_mod.load_dense_policies = _load_dense_policies

    learned_write_mod = types.ModuleType("experiments.learned_write")

    def _init(base):
        out = dict(base)
        h0 = jnp.asarray(base["h0"], dtype=jnp.float32)
        out["h0"] = jnp.concatenate([h0, jnp.zeros_like(h0)], axis=0)
        out["write_w"] = jnp.zeros((num_obs_dim,), dtype=jnp.float32)
        out["write_b"] = jnp.zeros((1,), dtype=jnp.float32)
        return out

    def _validate(params):
        required = {"h0", "frozen_w", "frozen_b", "write_w", "write_b"}
        if set(params.keys()) != required:
            raise ValueError(f"Bad keys: {set(params.keys())}")
        for k, v in params.items():
            arr = jnp.asarray(v)
            if arr.dtype != jnp.float32:
                raise TypeError(f"Bad dtype for {k}: {arr.dtype}")
            if not bool(jnp.all(jnp.isfinite(arr))):
                raise ValueError(f"Non-finite in {k}")
        if params["h0"].shape != (8,):
            raise ValueError(f"Bad h0 shape: {params['h0'].shape}")

    def _step(params, observation, state, *, arm="normal"):
        # For "normal", writer sees observation; for "constant", writer sees zero.
        obs_for_write = observation if arm == "normal" else jnp.zeros_like(observation)
        score = jnp.sum(obs_for_write * params["write_w"], axis=-1) + params["write_b"][0]
        base_logits = obs_for_write[..., :num_actions] @ jnp.eye(num_actions, dtype=jnp.float32)
        logits = base_logits.at[..., 1].add(score)
        logits = logits.at[..., 2].add(-score)
        action = jnp.argmax(logits, axis=-1)
        top2, _ = jax.lax.top_k(logits, 2)
        margin = top2[..., 0] - top2[..., 1]
        next_state = state + jnp.float32(0.01) * jnp.concatenate(
            [obs_for_write, jnp.zeros_like(obs_for_write)], axis=-1
        )
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=action,
            margin=margin,
            segment_latent=jax.lax.stop_gradient(next_state[..., :4]),
        )

    learned_write_mod.init = _init
    learned_write_mod.validate = _validate
    learned_write_mod.step = _step

    vector_batch_mod = types.ModuleType("experiments.vector_batch")

    def _build(seeds):
        rng = np.random.default_rng(11)
        obs = rng.normal(size=(batch_size, seq_len, num_obs_dim)).astype(np.float32)
        targets = (obs[:, :, 0] > 0).astype(np.int32) + 1  # actions 1 or 2
        mask = np.ones((batch_size, seq_len), dtype=np.float32)
        mask[:, -1] = 0.0
        return {"observations": obs, "targets": targets, "valid": mask}

    vector_batch_mod.build = _build
    vector_batch_mod.DELAYS = (1, 2)

    monkeypatch.setitem(sys.modules, "experiments.contrast_live", contrast_live_mod)
    monkeypatch.setattr(experiments, "contrast_live", contrast_live_mod, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.learned_write", learned_write_mod)
    monkeypatch.setattr(experiments, "learned_write", learned_write_mod, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.vector_batch", vector_batch_mod)
    monkeypatch.setattr(experiments, "vector_batch", vector_batch_mod, raising=False)


def test_run_fit_writes_outputs_and_preserves_frozen_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mocks(monkeypatch)
    out_dir = tmp_path / "fit_out"
    fit_dir = tmp_path / "dense_in"
    fit_dir.mkdir()

    metrics = write_fit.run_fit(
        fit_dir,
        out_dir=out_dir,
        seeds=(11, 12, 13),
        delays=(1, 2),
        steps=10,
        learning_rate=0.05,
        log_steps=(0, 5, 10),
    )

    assert metrics["experiment_id"] == "J585-write-fit"
    assert len(metrics["batch_hash"]) == 64
    assert (out_dir / "metrics.json").is_file()
    loaded_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert loaded_metrics["batch_hash"] == metrics["batch_hash"]

    for arm in write_fit.TRAIN_ARMS:
        for i, name in enumerate(write_fit.EXPECTED_POLICIES):
            npz_path = out_dir / arm / f"{name}.npz"
            assert npz_path.is_file()
            base = _make_mock_base_params(2901 + i)
            with np.load(npz_path, allow_pickle=False) as data:
                expected_h0 = np.concatenate(
                    [np.asarray(base["h0"]), np.zeros((4,), dtype=np.float32)], axis=0
                )
                assert np.array_equal(data["h0"], expected_h0)
                assert np.array_equal(data["frozen_w"], np.asarray(base["frozen_w"]))
                assert np.array_equal(data["frozen_b"], np.asarray(base["frozen_b"]))
                assert data["write_w"].shape == (4,)
                assert data["write_b"].shape == (1,)
                assert np.all(np.isfinite(data["write_w"]))
                assert np.all(np.isfinite(data["write_b"]))
            hist = metrics["arms"][arm][name]
            assert set(hist.keys()) == {"0", "5", "10"}


def test_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch)
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "sentinel.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_fit.run_fit(tmp_path, out_dir=out_dir, seeds=(11,), steps=1)


def test_cli_main_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch)
    fit_dir = tmp_path / "dense_cli"
    fit_dir.mkdir()
    out_dir = tmp_path / "out_cli"

    monkeypatch.setattr(write_fit, "STEPS", 2)
    monkeypatch.setattr(write_fit, "LOG_STEPS", (0, 2))
    rc = write_fit.main(["--fit", str(fit_dir), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "normal" / "rotated_2901.npz").is_file()
    assert (out_dir / "constant" / "rotated_2903.npz").is_file()


def test_real_vector_batch_interface(tmp_path, monkeypatch):
    from experiments import vector_batch
    _install_mocks(monkeypatch)
    monkeypatch.setattr(write_fit, "_get_vector_batch", lambda: vector_batch)
    with pytest.raises(ValueError, match="fixed vector_batch"):
        write_fit.run_fit(tmp_path, out_dir=tmp_path / "wrong", seeds=[11], delays=[1])
    # Stop at the optimizer boundary after extracting the real DEV inputs.
    result = write_fit.run_fit(tmp_path, out_dir=tmp_path / "real", seeds=[11], arms=())
    batch = vector_batch.build([11])
    assert result["batch_hash"] == write_fit._batch_hash(
        batch["obs"], batch["actions"], batch["valid"].astype(np.float32)
    )
