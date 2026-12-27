"""Toy unit tests for J622-visibility-fit (experiments/visibility_fit.py)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import visibility_fit
from jepa_play import predictive


def _make_fake_visibility_cell(feat_dim: int = 66, state_dim: int = 145):
    def initial_state(base, params):
        return jnp.concatenate(
            [jnp.zeros((state_dim - 1,), dtype=jnp.float32), jnp.ones((1,), dtype=jnp.float32)]
        )

    def features(base, params, target, obs_t, state, *, arm="normal"):
        # Deterministic linear feature depending on arm for testing.
        scale = 1.0 if arm == "normal" else -0.5
        feat = jnp.broadcast_to(
            obs_t[:, :1] * scale, (obs_t.shape[0], feat_dim)
        )
        # Put a strong signal on feature index 0 for target class 3.
        f0 = obs_t[:, 0:1] * scale
        f_rest = jnp.zeros((obs_t.shape[0], feat_dim - 1), dtype=jnp.float32)
        feat = jnp.concatenate([f0, f_rest], axis=-1)
        base_logits = jnp.zeros((obs_t.shape[0], 7), dtype=jnp.float32)
        next_state = state
        return next_state, base_logits, feat

    return SimpleNamespace(initial_state=initial_state, features=features)


def _make_fake_vector_batch(batch_size: int = 4, seq_len: int = 5):
    def build(seeds):
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(batch_size, seq_len, 78)).astype(np.float32)
        obs[:, :, 0] = np.linspace(-1.0, 1.0, seq_len)[None, :]
        targets = np.full((batch_size, seq_len), 3, dtype=np.int32)
        mask = np.ones((batch_size, seq_len), dtype=np.float32)
        return {"observations": obs, "targets": targets, "mask": mask}

    return SimpleNamespace(DELAYS=(1, 2), build=build)


def _make_fake_predictive_eval():
    def load_checkpoint(path):
        params = predictive.init(jax.random.PRNGKey(11), width=112)
        target = predictive.initial_target(params)
        return params, target

    return SimpleNamespace(load_checkpoint=load_checkpoint)


def _setup_toy_dirs(tmp_path: Path):
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    base_dir.mkdir()
    (pred_dir / "jepa").mkdir(parents=True)
    for fname in visibility_fit.BASE_FILENAMES:
        np.savez(base_dir / fname, h0=np.zeros((32,), dtype=np.float32))
    for seed in visibility_fit.PREDICTIVE_SEEDS:
        np.savez(pred_dir / "jepa" / f"{seed}.npz", dummy=np.zeros((1,), dtype=np.float32))
    return base_dir, pred_dir


def test_load_sources_maps_internal_keys_to_j464_names(tmp_path, monkeypatch):
    base_dir, pred_dir = _setup_toy_dirs(tmp_path)
    monkeypatch.setattr(
        visibility_fit,
        "load_dense_policy",
        lambda path: {"h0": jnp.zeros((32,), dtype=jnp.float32), "path_flag": jnp.array(1.0)},
    )
    monkeypatch.setattr(
        visibility_fit, "_get_predictive_eval", _make_fake_predictive_eval
    )

    base_p, params, target = visibility_fit.load_sources(
        base_dir, pred_dir, "rotated_2901"
    )
    assert "h0" in base_p
    assert "gru_w_hh" in params
    assert set(target) == set(predictive.ENCODER_KEYS)

    with pytest.raises(ValueError):
        visibility_fit.load_sources(base_dir, pred_dir, "combination_mixed_s2901")


def test_run_fit_toy_writes_expected_artifacts_and_metrics(tmp_path, monkeypatch):
    base_dir, pred_dir = _setup_toy_dirs(tmp_path)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(
        visibility_fit,
        "load_dense_policy",
        lambda path: {"h0": jnp.zeros((32,), dtype=jnp.float32)},
    )
    monkeypatch.setattr(
        visibility_fit, "_get_predictive_eval", _make_fake_predictive_eval
    )
    monkeypatch.setattr(
        visibility_fit, "_get_visibility_cell", _make_fake_visibility_cell
    )
    monkeypatch.setattr(
        visibility_fit, "_get_vector_batch", _make_fake_vector_batch
    )

    metrics = visibility_fit.run_fit(
        base_dir,
        pred_dir,
        out_dir=out_dir,
        seeds=(622000, 622001),
        steps=10,
        log_steps=(0, 10),
    )

    assert metrics["experiment_id"] == "J622-visibility-fit"
    assert metrics["read_map_shape"] == [7, 66]
    assert metrics["budget"]["trainable_params"] == 462
    assert len(metrics["batch_hash"]) == 64

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()
    loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert loaded["batch_hash"] == metrics["batch_hash"]

    for arm in ("normal", "shuffled"):
        for name in ("rotated_2901", "rotated_2902", "rotated_2903"):
            p = out_dir / arm / f"{name}.npz"
            assert p.is_file()
            with np.load(p) as data:
                assert list(data.files) == ["read_map"]
                rm = data["read_map"]
                assert rm.shape == (7, 66)
                assert rm.dtype == np.float32
                assert np.all(np.isfinite(rm))


def test_run_fit_refuses_overwrite(tmp_path, monkeypatch):
    base_dir, pred_dir = _setup_toy_dirs(tmp_path)
    out_dir = tmp_path / "out_existing"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError):
        visibility_fit.run_fit(base_dir, pred_dir, out_dir=out_dir)


def test_run_fit_rejects_wrong_feature_dim(tmp_path, monkeypatch):
    base_dir, pred_dir = _setup_toy_dirs(tmp_path)
    out_dir = tmp_path / "out_bad_dim"

    monkeypatch.setattr(
        visibility_fit,
        "load_dense_policy",
        lambda path: {"h0": jnp.zeros((32,), dtype=jnp.float32)},
    )
    monkeypatch.setattr(
        visibility_fit, "_get_predictive_eval", _make_fake_predictive_eval
    )
    monkeypatch.setattr(
        visibility_fit,
        "_get_visibility_cell",
        lambda: _make_fake_visibility_cell(feat_dim=33),
    )
    monkeypatch.setattr(
        visibility_fit, "_get_vector_batch", _make_fake_vector_batch
    )

    with pytest.raises(ValueError, match="feature dim 66"):
        visibility_fit.run_fit(
            base_dir,
            pred_dir,
            out_dir=out_dir,
            seeds=(622000,),
            steps=2,
            log_steps=(0, 2),
        )

@pytest.mark.parametrize("defect", ["missing", "width", "target"])
def test_reject_malformed_predictor(tmp_path, monkeypatch, defect):
    base, pred = _setup_toy_dirs(tmp_path)
    monkeypatch.setattr(visibility_fit, "load_dense_policy", lambda _: {"h0": jnp.zeros(32)})
    online = predictive.init(jax.random.PRNGKey(11), width=113 if defect == "width" else 112)
    target = predictive.initial_target(online)
    if defect == "missing":
        del online["pred_w_h"]
    if defect == "target":
        target[next(iter(target))] = np.zeros(1, np.float32)
    np.savez(pred / "jepa/11.npz", **{"p__"+k: v for k,v in online.items()},
             **{"t__"+k: v for k,v in target.items()})
    with pytest.raises(ValueError, match="keys differ|shape"):
        visibility_fit.load_sources(base, pred, "rotated_2901")
