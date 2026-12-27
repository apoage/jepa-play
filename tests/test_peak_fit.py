"""CPU mock tests for experiments.peak_fit (J682-peak-fit)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import peak_fit, timing_fit


def _make_mock_cell():
    def initial_state(base, pred_params):
        return base["h0"]

    def step(base, pred_params, target_params, read_map, obs_t, state, *, arm="normal"):
        # Simple linear state update + logits using trainable w1, b1, h0, read_map.
        h = jnp.tanh(obs_t @ base["w1"][: obs_t.shape[-1], : state.shape[-1]] + state)
        logits = h @ read_map + base["b1"][: read_map.shape[-1]]
        return SimpleNamespace(state=h, logits=logits)

    return SimpleNamespace(initial_state=initial_state, step=step)


def _make_mock_bundle(obs_dim: int = 4, state_dim: int = 3, n_classes: int = 2) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    return {
        "base": {
            "h0": rng.normal(0.0, 0.2, size=(state_dim,)).astype(np.float32),
            "w1": rng.normal(0.0, 0.1, size=(68, state_dim)).astype(np.float32),
            "b1": rng.normal(0.0, 0.1, size=(68,)).astype(np.float32),
        },
        "params": {"p": np.zeros((1,), dtype=np.float32)},
        "target": {"t": np.zeros((1,), dtype=np.float32)},
        "read_map": rng.normal(0.0, 0.2, size=(state_dim, n_classes)).astype(np.float32),
    }


def _make_mock_batch(n_examples: int = 6, seq_len: int = 5, obs_dim: int = 4, n_classes: int = 2):
    rng = np.random.default_rng(7)
    obs = rng.normal(0.0, 1.0, size=(n_examples, seq_len, obs_dim)).astype(np.float32)
    actions = rng.integers(0, n_classes, size=(n_examples, seq_len), dtype=np.int32)
    valid = np.ones((n_examples, seq_len), dtype=bool)
    # Mask some padded positions and one entire episode.
    valid[0, 3:] = False
    valid[1, :] = False
    valid[2, 4] = False
    return {"obs": obs, "actions": actions, "valid": valid}


def test_peak_masked_loss_matches_mean_when_weight_zero():
    logits = jnp.array(
        [
            [[2.0, 0.0], [0.0, 3.0], [5.0, -5.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    actions = jnp.array([[0, 0, 1], [1, 1, 1]], dtype=jnp.int32)
    valid = jnp.array([[True, True, False], [False, False, False]], dtype=bool)

    token_ce = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
    mask = valid.astype(jnp.float32)
    expected = jnp.sum(token_ce * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    got = peak_fit.peak_masked_loss(logits, actions, valid, peak_weight=0.0)
    assert np.allclose(np.asarray(got), np.asarray(expected), atol=1e-6)


def test_peak_masked_loss_exact_value_and_finite_zero_masked_grads():
    logits = jnp.array(
        [
            [[0.1, 0.9], [2.5, -1.5], [10.0, -10.0]],  # valid: 0, 1; padded: 2
            [[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]],      # entirely masked
            [[0.2, 0.8], [0.7, 0.3], [0.0, 0.0]],      # valid: 0 only
        ],
        dtype=jnp.float32,
    )
    actions = jnp.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=np.int32)
    valid = jnp.array(
        [
            [True, True, False],
            [False, False, False],
            [True, False, False],
        ],
        dtype=bool,
    )

    token_ce = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
    mean_ce = (token_ce[0, 0] + token_ce[0, 1] + token_ce[2, 0]) / 3.0
    ep0_max = jnp.maximum(token_ce[0, 0], token_ce[0, 1])
    ep2_max = token_ce[2, 0]
    peak_ce = (ep0_max + ep2_max) / 2.0
    expected = 0.5 * mean_ce + 0.5 * peak_ce

    loss, grads = jax.value_and_grad(
        lambda l: peak_fit.peak_masked_loss(l, actions, valid, peak_weight=0.5)
    )(logits)

    assert np.allclose(np.asarray(loss), np.asarray(expected), atol=1e-6)
    grads_np = np.asarray(grads)
    assert np.all(np.isfinite(grads_np))
    # Masked positions and entirely masked episode must have exact zero grad.
    assert np.all(grads_np[0, 2] == 0.0)
    assert np.all(grads_np[1] == 0.0)
    assert np.all(grads_np[2, 1:] == 0.0)


def test_train_policy_parity_with_timing_fit_and_frozen_rows(monkeypatch):
    mock_cell = _make_mock_cell()
    monkeypatch.setattr(peak_fit, "_get_visibility_cell", lambda: mock_cell)
    monkeypatch.setattr(timing_fit, "_get_visibility_cell", lambda: mock_cell)

    bundle = _make_mock_bundle()
    batch = _make_mock_batch()

    base_ref, rm_ref, m_ref = timing_fit.train_policy(
        bundle, batch, fit_seed=2901, epochs=2, batch_size=4, learning_rate=3e-4
    )
    base_zero, rm_zero, m_zero = peak_fit.train_policy(
        bundle,
        batch,
        fit_seed=2901,
        epochs=2,
        batch_size=4,
        learning_rate=3e-4,
        peak_weight=0.0,
    )

    for k in base_ref:
        assert np.allclose(np.asarray(base_zero[k]), np.asarray(base_ref[k]), atol=1e-6)
    assert np.allclose(np.asarray(rm_zero), np.asarray(rm_ref), atol=1e-6)
    assert m_zero["total_steps"] == m_ref["total_steps"]
    assert m_zero["total_valid_tokens"] == m_ref["total_valid_tokens"]

    # Frozen rows exact for peak_weight=0.5 as well.
    base_peak, rm_peak, m_peak = peak_fit.train_policy(
        bundle,
        batch,
        fit_seed=2901,
        epochs=2,
        batch_size=4,
        learning_rate=3e-4,
        peak_weight=0.5,
    )
    assert np.array_equal(np.asarray(base_peak["w1"][:64]), bundle["base"]["w1"][:64])
    assert np.array_equal(np.asarray(base_peak["b1"][:64]), bundle["base"]["b1"][:64])
    assert np.all(np.abs(np.asarray(base_peak["h0"])) <= peak_fit.H0_CLIP)
    assert np.all(np.isfinite(np.asarray(rm_peak)))
    assert np.isfinite(m_peak["final_loss"])


def test_run_peak_fit_saves_wide_only_and_refuses_overwrite(monkeypatch, tmp_path: Path):
    mock_cell = _make_mock_cell()
    batch = _make_mock_batch()
    bundle = _make_mock_bundle()

    monkeypatch.setattr(peak_fit, "_get_visibility_cell", lambda: mock_cell)
    monkeypatch.setattr(
        peak_fit,
        "_get_timing_batch",
        lambda: SimpleNamespace(build=lambda seeds: batch),
    )
    monkeypatch.setattr(
        peak_fit,
        "_get_breadth_fit",
        lambda: SimpleNamespace(
            _refuse_overwrite=timing_fit._refuse_overwrite,
            _load_compact_bundle=lambda *args, **kwargs: (bundle, int(bundle["h0"].shape[0]) if "h0" in bundle else 3),
        ),
    )

    out_dir = tmp_path / "out"
    summary = peak_fit.run_peak_fit(
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        wide_seeds=(640000, 640001),
        wide_epochs=2,
        batch_size=4,
    )

    assert summary["experiment_id"] == "J682-peak-fit"
    assert list(summary["conditions"].keys()) == ["wide"]
    assert not (out_dir / "narrow").exists()

    npz_path = out_dir / "wide" / "rotated_2901.npz"
    assert npz_path.is_file()
    with np.load(npz_path, allow_pickle=False) as data:
        assert "read_map" in data.files
        for key in data.files:
            assert data[key].dtype != object
            assert np.all(np.isfinite(data[key]))

    metrics_path = out_dir / "metrics.json"
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["peak_weight"] == 0.5
    assert loaded["policies"]["wide"]["rotated_2901"]["total_steps"] == 4

    with pytest.raises(FileExistsError):
        peak_fit.run_peak_fit(
            tmp_path,
            tmp_path,
            tmp_path,
            tmp_path,
            out_dir=out_dir,
            expected_names=("rotated_2901",),
        )


def test_cli_matches_breadth_fit_flags():
    parser = peak_fit._build_parser()
    args = parser.parse_args(
        [
            "--base", "/b",
            "--predictive", "/p",
            "--fit", "/f",
            "--compact", "/c",
            "--out", "/o",
        ]
    )
    assert args.base == Path("/b")
    assert args.predictive == Path("/p")
    assert args.fit == Path("/f")
    assert args.compact == Path("/c")
    assert args.out == Path("/o")
