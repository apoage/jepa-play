"""CPU-only unit tests for experiments/live_prediction_fit.py (J612)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import live_prediction_fit as lpf
from jepa_play import policy_step, read_action


def _make_aligned_base(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base: dict[str, np.ndarray] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        base[key] = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    base["w1"][: policy_step.ALIGNED_ROWS, :] = canon_w1
    base["b1"][: policy_step.ALIGNED_ROWS] = canon_b1
    return base


def _make_predictive_ckpt(seed: int = 0) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    params = {"w": rng.normal(0.0, 0.1, size=(4, 4)).astype(np.float32)}
    target = {"w": rng.normal(0.0, 0.1, size=(4, 4)).astype(np.float32)}
    return params, target


def _write_sources(base_dir: Path, pred_dir: Path) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    jepa_dir = pred_dir / "jepa"
    jepa_dir.mkdir(parents=True, exist_ok=True)
    for idx, (name, pseed) in enumerate(zip(lpf.EXPECTED_POLICIES, lpf.PREDICTIVE_SEEDS)):
        np.savez(base_dir / f"{name}.npz", **_make_aligned_base(idx))
        params, target = _make_predictive_ckpt(100 + idx)
        arrays = {f"p__{k}": v for k, v in params.items()}
        arrays.update({f"t__{k}": v for k, v in target.items()})
        np.savez(jepa_dir / f"{pseed}.npz", **arrays)


def _mock_siblings(monkeypatch: pytest.MonkeyPatch, *, num_episodes: int = 4, t_max: int = 5):
    def fake_load_checkpoint(path: Path):
        params: dict[str, np.ndarray] = {}
        target: dict[str, np.ndarray] = {}
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if key.startswith("p__"):
                    params[key[3:]] = np.asarray(data[key], dtype=np.float32)
                elif key.startswith("t__"):
                    target[key[3:]] = np.asarray(data[key], dtype=np.float32)
        return params, target

    def fake_initial_state(base, params):
        return jnp.zeros((32 + 4,), dtype=jnp.float32)

    def fake_features(base, params, target, observation, state, *, arm="normal"):
        batch = observation.shape[0]
        base_logits = jnp.zeros((batch, 7), dtype=jnp.float32)
        feat = jnp.zeros((batch, 33), dtype=jnp.float32)
        signal = observation[:, 0]
        feat = feat.at[:, 0].set(signal if arm == "normal" else -signal)
        feat = feat.at[:, 32].set(1.0)
        return state + 0.0, base_logits, feat

    def fake_build(seeds):
        rng = np.random.default_rng(7)
        obs = rng.normal(0.0, 1.0, size=(num_episodes, t_max, 78)).astype(np.float32)
        # Make label 0 vs 1 linearly separable by obs[..., 0].
        obs[:, :, 0] = np.where(np.arange(t_max)[None, :] % 2 == 0, 2.0, -2.0)
        actions = np.where(obs[:, :, 0] > 0, 0, 1).astype(np.int32)
        valid = np.ones((num_episodes, t_max), dtype=bool)
        valid[:, -1] = False
        return {"obs": obs, "actions": actions, "valid": valid}

    fake_pe = types.SimpleNamespace(load_checkpoint=fake_load_checkpoint)
    fake_lp = types.SimpleNamespace(initial_state=fake_initial_state, features=fake_features)
    fake_vb = types.SimpleNamespace(DELAYS=(1, 2), build=fake_build)

    monkeypatch.setattr(lpf, "_get_predictive_eval", lambda: fake_pe)
    monkeypatch.setattr(lpf, "_get_live_predictor", lambda: fake_lp)
    monkeypatch.setattr(lpf, "_get_vector_batch", lambda: fake_vb)


def test_constants_match_brief():
    assert lpf.TRAIN_SEEDS == tuple(range(612000, 612064))
    assert lpf.TRAIN_DELAYS == (1, 2)
    assert lpf.STEPS == 500
    assert lpf.LEARNING_RATE == 0.05
    assert lpf.READ_MAP_SHAPE == (7, 33)
    assert lpf.POLICY_TO_PREDICTIVE == {
        "rotated_2901": "11",
        "rotated_2902": "12",
        "rotated_2903": "13",
    }


def test_load_sources_pairs_and_validates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    _write_sources(base_dir, pred_dir)
    _mock_siblings(monkeypatch)

    base, params, target = lpf.load_sources(base_dir, pred_dir, "rotated_2902")
    assert base["w1"].dtype == jnp.float32
    assert params["w"].shape == (4, 4)
    assert target["w"].shape == (4, 4)

    with pytest.raises(ValueError, match="Unknown policy name"):
        lpf.load_sources(base_dir, pred_dir, "rotated_9999")

    # Unaligned base should fail validation.
    bad_base = _make_aligned_base(0)
    bad_base["w1"][0, 0] = 9.0
    np.savez(base_dir / "rotated_2901.npz", **bad_base)
    with pytest.raises(ValueError, match="canonical aligned rows"):
        lpf.load_sources(base_dir, pred_dir, "rotated_2901")


def test_load_sources_rejects_nonfinite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    _write_sources(base_dir, pred_dir)
    _mock_siblings(monkeypatch)

    bad_params, target = _make_predictive_ckpt(1)
    bad_params["w"][0, 0] = np.nan
    arrays = {f"p__{k}": v for k, v in bad_params.items()}
    arrays.update({f"t__{k}": v for k, v in target.items()})
    np.savez(pred_dir / "jepa" / "11.npz", **arrays)

    with pytest.raises(FloatingPointError, match="Non-finite"):
        lpf.load_sources(base_dir, pred_dir, "rotated_2901")


def test_run_fit_outputs_and_convergence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    out_dir = tmp_path / "out"
    _write_sources(base_dir, pred_dir)
    _mock_siblings(monkeypatch)

    metrics = lpf.run_fit(
        base_dir,
        pred_dir,
        out_dir=out_dir,
        seeds=(612000, 612001),
        steps=20,
        log_steps=(0, 10, 20),
    )

    assert metrics["experiment_id"] == "J612-live-fit"
    assert metrics["budget"]["total_fits"] == 6
    assert metrics["budget"]["trainable_params"] == 231
    assert set(metrics["provenance"]["pairs"].keys()) == set(lpf.EXPECTED_POLICIES)

    for arm in lpf.TRAIN_ARMS:
        for name in lpf.EXPECTED_POLICIES:
            ckpt = out_dir / arm / f"{name}.npz"
            assert ckpt.is_file()
            with np.load(ckpt, allow_pickle=False) as data:
                assert data.files == ["read_map"]
                rm = data["read_map"]
                assert rm.shape == (7, 33)
                assert rm.dtype == np.float32
                assert bool(np.all(np.isfinite(rm)))
            hist = metrics["arms"][arm][name]
            assert hist["20"]["loss"] < hist["0"]["loss"]

    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["batch_hash"] == metrics["batch_hash"]


def test_refuse_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    out_dir = tmp_path / "out"
    _write_sources(base_dir, pred_dir)
    _mock_siblings(monkeypatch)

    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        lpf.run_fit(base_dir, pred_dir, out_dir=out_dir, seeds=(612000,), steps=1)

    out_file = tmp_path / "out_file"
    out_file.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        lpf.main(["--base", str(base_dir), "--predictive", str(pred_dir), "--out", str(out_file)])


def test_main_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    out_dir = tmp_path / "cli_out"
    _write_sources(base_dir, pred_dir)
    _mock_siblings(monkeypatch)

    orig_run_fit = lpf.run_fit
    monkeypatch.setattr(
        lpf,
        "run_fit",
        lambda b, p, *, out_dir: orig_run_fit(
            b, p, out_dir=out_dir, seeds=(612000,), steps=2, log_steps=(0, 2)
        ),
    )

    rc = lpf.main(["--base", str(base_dir), "--predictive", str(pred_dir), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "metrics.json").is_file()

def test_incomplete_dense_policy_rejected(tmp_path):
    base = _make_aligned_base()
    del base["read_w"]
    (tmp_path / "jepa").mkdir()
    np.savez(tmp_path / "jepa" / "11.npz", ignored=0)
    np.savez(tmp_path / "rotated_2901.npz", **base)
    with pytest.raises(ValueError, match="read_w"):
        lpf.load_sources(tmp_path, tmp_path, "rotated_2901")
