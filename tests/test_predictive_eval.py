"""Synthetic unit tests for experiments.predictive_eval."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import predictive_eval as pe


def _make_full_rank_leaves(rng: np.random.Generator, n_seeds: int, dim: int = 32):
    """Return [n_seeds, 2, dim] orthogonal/diverse vectors with high rank and std."""
    fut0 = rng.normal(loc=0.0, scale=1.0, size=(n_seeds, dim)).astype(np.float32)
    fut1 = -fut0 + 0.1 * rng.normal(size=(n_seeds, dim)).astype(np.float32)
    return np.stack([fut0, fut1], axis=1)


def test_effective_rank_and_degenerate():
    rng = np.random.default_rng(0)
    full = rng.normal(size=(256, 32)).astype(np.float32)
    assert pe.effective_rank(full) > 20.0
    assert pe.mean_coord_std(full) > 0.5

    zeros = np.zeros((32, 32), dtype=np.float32)
    assert pe.effective_rank(zeros) == 0.0
    assert pe.mean_coord_std(zeros) == 0.0

    constant = np.ones((32, 32), dtype=np.float32) * 3.0
    assert pe.effective_rank(constant) == 0.0
    assert pe.mean_coord_std(constant) == 0.0

    with_nan = full.copy()
    with_nan[0, 0] = np.nan
    assert pe.effective_rank(with_nan) == 0.0
    assert pe.mean_coord_std(with_nan) == 0.0


def test_strict_ties_fail():
    preds = np.zeros((2, 2, 4), dtype=np.float32)
    target_future = np.array(
        [
            [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    target_goals = target_future.copy()
    labels = np.array([[0, 1], [0, 1]], dtype=np.int32)
    sup_logits = np.zeros((2, 2, 2), dtype=np.float32)

    assert not np.any(pe.score_matching(preds, target_future))
    assert not np.any(pe.score_choice(preds, target_goals, labels))
    row_ok, item_ok = pe.score_supervised(sup_logits, labels)
    assert not np.any(row_ok)
    assert not np.any(item_ok)


def test_score_cell_and_controls():
    rng = np.random.default_rng(7)
    n_seeds = 32
    leaves = _make_full_rank_leaves(rng, n_seeds)
    # Two orders per world seed.
    target_future = np.concatenate([leaves, leaves], axis=0)
    preds = target_future.copy()
    target_goals = target_future.copy()
    labels = np.tile(np.array([[0, 1]], dtype=np.int32), (2 * n_seeds, 1))
    world_seeds = np.concatenate([np.arange(n_seeds), np.arange(n_seeds)])
    sup_logits = np.zeros((2 * n_seeds, 2, 2), dtype=np.float32)
    sup_logits[:, 0, 0] = 2.0
    sup_logits[:, 1, 1] = 2.0

    m = pe.score_cell(preds, target_future, target_goals, sup_logits, labels, world_seeds)
    assert m["total_groups"] == 32
    assert m["match_groups"] == 32
    assert m["choice_groups"] == 32
    assert m["mean_match_groups"] == 0
    assert m["mean_choice_groups"] == 0
    assert m["rev_match_groups"] == 0
    assert m["rev_choice_groups"] == 0
    assert m["supervised_groups"] == 32
    assert m["supervised_item_acc"] == pytest.approx(1.0)
    assert m["target_eff_rank"] >= 8.0
    assert m["pred_eff_rank"] >= 8.0
    assert m["target_mean_std"] >= 0.1
    assert m["pred_mean_std"] >= 0.1


def test_group_requires_all_orders():
    row_ok = np.array([True, False, True, True], dtype=bool)
    world_seeds = np.array([0, 0, 1, 1], dtype=np.int32)
    passed, total = pe.count_strict_groups(row_ok, world_seeds)
    assert (passed, total) == (1, 2)


def test_gate_per_seed_thresholds():
    good_cell = {
        "total_groups": 32,
        "match_groups": 29,
        "choice_groups": 29,
        "mean_match_groups": 0,
        "mean_choice_groups": 0,
        "rev_match_groups": 0,
        "rev_choice_groups": 0,
        "target_eff_rank": 12.0,
        "pred_eff_rank": 12.0,
        "target_mean_std": 0.5,
        "pred_mean_std": 0.5,
    }
    good_d3 = dict(good_cell, match_groups=26, choice_groups=26)
    cells = {
        "d1_l0": good_cell,
        "d1_l1": good_cell,
        "d3_l0": good_d3,
        "d3_l1": good_d3,
    }
    ok, reasons = pe.evaluate_gate_for_seed(cells)
    assert ok and reasons == []

    # Drop d1_l1 match_groups by 1 -> fail.
    bad_cells = dict(cells, d1_l1=dict(good_cell, match_groups=28))
    ok, reasons = pe.evaluate_gate_for_seed(bad_cells)
    assert not ok
    assert any("d1_l1: match_groups 28 < 29" in r for r in reasons)

    # Low effective rank -> fail.
    low_rank = dict(cells, d3_l0=dict(good_d3, pred_eff_rank=7.5))
    ok, reasons = pe.evaluate_gate_for_seed(low_rank)
    assert not ok
    assert any("pred_eff_rank" in r for r in reasons)

    # Insufficient margin over reversed control -> fail.
    high_rev = dict(cells, d3_l1=dict(good_d3, rev_choice_groups=15))
    ok, reasons = pe.evaluate_gate_for_seed(high_rev)
    assert not ok
    assert any("choice margin over rev" in r for r in reasons)


def test_end_to_end_cli_with_mocked_siblings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(123)
    test_seeds = tuple(range(599000, 599032))
    delays = (1, 3)
    layouts = (0, 1)

    rows_x = []
    rows_mask = []
    rows_future = []
    rows_goals = []
    rows_labels = []
    rows_seed = []
    rows_delay = []
    rows_layout = []
    rows_order = []

    for d in delays:
        for l in layouts:
            leaves = _make_full_rank_leaves(rng, len(test_seeds))
            for i, s in enumerate(test_seeds):
                for order in (0, 1):
                    # Store leaves in x[:, 0:2, :] so mock predictor can return them directly.
                    x = np.zeros((6, 32), dtype=np.float32)
                    x[0] = leaves[i, 0]
                    x[1] = leaves[i, 1]
                    mask = np.zeros((6,), dtype=bool)
                    mask[:2] = True
                    rows_x.append(x)
                    rows_mask.append(mask)
                    rows_future.append(leaves[i])
                    rows_goals.append(leaves[i])
                    rows_labels.append(np.array([0, 1], dtype=np.int32))
                    rows_seed.append(s)
                    rows_delay.append(d)
                    rows_layout.append(l)
                    rows_order.append(order)

    fake_dataset = {
        "x": np.stack(rows_x),
        "mask": np.stack(rows_mask),
        "future": np.stack(rows_future),
        "goals": np.stack(rows_goals),
        "labels": np.stack(rows_labels),
        "seed": np.array(rows_seed, dtype=np.int32),
        "delay": np.array(rows_delay, dtype=np.int32),
        "layout": np.array(rows_layout, dtype=np.int32),
        "order": np.array(rows_order, dtype=np.int32),
    }

    fake_world = types.ModuleType("experiments.predictive_world")
    fake_world.build = lambda seeds, delays, layouts: fake_dataset

    fake_model = types.ModuleType("jepa_play.predictive")
    fake_model.encode = lambda params, vectors: vectors
    fake_model.context = lambda params, x, mask: x[:, :2, :]
    fake_model.predict = lambda params, h, actions: jnp.where(
        actions[:, None] == 0, h[:, 0, :], h[:, 1, :]
    )
    fake_model.supervised = lambda params, h, goals: jnp.stack(
        [
            -jnp.sum((h[:, 0, :] - goals) ** 2, axis=-1),
            -jnp.sum((h[:, 1, :] - goals) ** 2, axis=-1),
        ],
        axis=-1,
    )

    monkeypatch.setitem(sys.modules, "experiments.predictive_world", fake_world)
    monkeypatch.setitem(sys.modules, "jepa_play.predictive", fake_model)

    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    for arm in pe.ARMS:
        arm_dir = fit_dir / arm
        arm_dir.mkdir(parents=True)
        for s in pe.MODEL_SEEDS:
            np.savez(
                arm_dir / f"{s}.npz",
                p__w=np.ones((1,), dtype=np.float32),
                t__w=np.ones((1,), dtype=np.float32),
            )

    rc = pe.main(["--fit", str(fit_dir), "--out", str(out_dir)])
    assert rc == 0

    scores = json.loads((out_dir / "scores.json").read_text())
    assert scores["gate_passed"] is True
    for s in pe.MODEL_SEEDS:
        assert scores["gate"][str(s)]["passed"] is True
        cell = scores["arms"]["jepa"][str(s)]["d1_l0"]
        assert cell["match_groups"] == 32
        assert cell["choice_groups"] == 32
        assert cell["supervised_groups"] == 32

    with np.load(out_dir / "audit.npz", allow_pickle=False) as audit:
        assert "jepa_s11__preds" in audit.files
        assert "jepa_s11__target_future" in audit.files
        assert "jepa_s11__target_goals" in audit.files
        assert "jepa_s11__sup_logits" in audit.files
        assert "supervised_s13__preds" in audit.files
        assert "labels" in audit.files
