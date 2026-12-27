"""Unit tests for experiments.predictive_fit using mocked sibling modules."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import predictive_fit


def _make_mock_world():
    mod = types.ModuleType("experiments.predictive_world")

    def build(seeds, delays, layouts):
        n = len(seeds) * len(delays) * len(layouts) * 2
        rng = np.random.default_rng(12345)
        x = rng.normal(size=(n, 6, 32)).astype(np.float32)
        mask = np.ones((n, 6), dtype=bool)
        future = rng.normal(size=(n, 2, 32)).astype(np.float32)
        goals = rng.normal(size=(n, 2, 32)).astype(np.float32)
        labels = rng.integers(0, 2, size=(n, 2), dtype=np.int32)
        meta = np.arange(n, dtype=np.int32)
        return {
            "x": x,
            "mask": mask,
            "future": future,
            "goals": goals,
            "labels": labels,
            "seed": meta,
            "delay": np.ones(n, dtype=np.int32),
            "layout": np.zeros(n, dtype=np.int32),
            "order": np.zeros(n, dtype=np.int32),
        }

    mod.build = build
    return mod


def _make_mock_predictive():
    mod = types.ModuleType("jepa_play.predictive")

    def init(key, width=112):
        k1, k2, k3 = jax.random.split(key, 3)
        return {
            "enc_w": jax.random.normal(k1, (32, 32), dtype=jnp.float32) * 0.1,
            "pred_w": jax.random.normal(k2, (width, 32), dtype=jnp.float32) * 0.1,
            "sup_w": jax.random.normal(k3, (width, 2), dtype=jnp.float32) * 0.1,
        }

    def initial_target(params):
        return {"enc_w": params["enc_w"]}

    def update_target(target, params, decay=0.99):
        return {"enc_w": decay * target["enc_w"] + (1.0 - decay) * params["enc_w"]}

    def encode(encoder_or_full_params, vectors):
        return vectors @ encoder_or_full_params["enc_w"]

    def context(params, x, mask):
        m = mask.astype(jnp.float32)[..., None]
        pooled = (x * m).sum(axis=1) / jnp.maximum(m.sum(axis=1), 1.0)
        return pooled @ params["enc_w"]

    def loss(params, target, batch, key, *, arm):
        enc_f = encode(params, batch["future"])
        tgt_f = jax.lax.stop_gradient(encode(target, batch["future"]))
        if arm == "jepa":
            return jnp.mean((enc_f - tgt_f) ** 2) + 0.01 * jnp.mean(params["pred_w"] ** 2)
        if arm == "supervised":
            logits = jnp.mean(batch["goals"], axis=-1) * jnp.sum(params["sup_w"])
            labels = batch["labels"].astype(jnp.float32)
            return jnp.mean((logits - labels) ** 2)
        raise ValueError(f"Unknown arm: {arm}")

    mod.init = init
    mod.initial_target = initial_target
    mod.update_target = update_target
    mod.encode = encode
    mod.context = context
    mod.loss = loss
    return mod


def test_run_fit_writes_checkpoints_and_metrics(tmp_path: Path, monkeypatch):
    mock_world = _make_mock_world()
    mock_pred = _make_mock_predictive()
    monkeypatch.setitem(sys.modules, "experiments.predictive_world", mock_world)
    monkeypatch.setitem(sys.modules, "jepa_play.predictive", mock_pred)

    out_dir = tmp_path / "fit_out"
    metrics = predictive_fit.run_fit(
        out_dir=out_dir,
        width=16,
        seeds=(11, 12, 13),
        steps=10,
        batch_size=8,
        train_seed_start=0,
        train_seed_end=3,
        report_steps=(0, 5, 10),
    )

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["config"]["width"] == 16
    assert loaded["config"]["seeds"] == [11, 12, 13]
    assert loaded["config"]["report_steps"] == [0, 5, 10]
    assert loaded["n_train"] == 16

    for arm in ("jepa", "supervised"):
        for seed in (11, 12, 13):
            ckpt = out_dir / arm / f"{seed}.npz"
            assert ckpt.exists()
            with np.load(ckpt) as npz:
                keys = set(npz.files)
                assert {"p__enc_w", "p__pred_w", "p__sup_w", "t__enc_w"} == keys
                assert npz["p__pred_w"].shape == (16, 32)
                for k in keys:
                    assert np.all(np.isfinite(npz[k]))
            rec = metrics["runs"][arm][str(seed)]
            assert rec["finite"] is True
            assert set(rec["losses"].keys()) == {"0", "5", "10"}
            assert rec["batch_hash"] == metrics["runs"]["jepa"][str(seed)]["batch_hash"]
            assert rec["batch_hash"] == metrics["runs"]["supervised"][str(seed)]["batch_hash"]


def test_run_fit_refuses_overwrite(tmp_path: Path, monkeypatch):
    mock_world = _make_mock_world()
    mock_pred = _make_mock_predictive()
    monkeypatch.setitem(sys.modules, "experiments.predictive_world", mock_world)
    monkeypatch.setitem(sys.modules, "jepa_play.predictive", mock_pred)

    out_dir = tmp_path / "fit_no_overwrite"
    predictive_fit.run_fit(
        out_dir=out_dir,
        width=8,
        seeds=(11,),
        steps=2,
        batch_size=4,
        train_seed_start=0,
        train_seed_end=2,
        report_steps=(0, 2),
    )
    with pytest.raises(FileExistsError):
        predictive_fit.run_fit(
            out_dir=out_dir,
            width=8,
            seeds=(11,),
            steps=2,
            batch_size=4,
            train_seed_start=0,
            train_seed_end=2,
            report_steps=(0, 2),
        )


def test_cli_main_scales_width(tmp_path: Path, monkeypatch):
    mock_world = _make_mock_world()
    mock_pred = _make_mock_predictive()
    monkeypatch.setitem(sys.modules, "experiments.predictive_world", mock_world)
    monkeypatch.setitem(sys.modules, "jepa_play.predictive", mock_pred)

    out_dir = tmp_path / "cli_fit"
    rc = predictive_fit.main(
        [
            "--out",
            str(out_dir),
            "--width",
            "24",
            "--seeds",
            "11",
            "--steps",
            "4",
            "--batch-size",
            "4",
            "--train-seed-start",
            "0",
            "--train-seed-end",
            "2",
        ]
    )
    assert rc == 0
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"]["width"] == 24
    assert metrics["runs"]["jepa"]["11"]["width"] == 24
    with np.load(out_dir / "jepa" / "11.npz") as npz:
        assert npz["p__pred_w"].shape == (24, 32)
