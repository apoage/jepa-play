"""Synthetic unit tests for experiments.mixed_controls (J607)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import mixed_controls as mc
from experiments.predictive_eval import score_choice, score_matching


def _unit(vec: np.ndarray) -> np.ndarray:
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _make_synthetic_audit(
    seeds: tuple[int, ...] = mc.TEST_SEEDS,
    delays: tuple[int, ...] = mc.TEST_DELAYS,
    layouts: tuple[int, ...] = mc.TEST_LAYOUTS,
    orders: tuple[int, ...] = mc.TEST_ORDERS,
    rng_seed: int = 11,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    n = len(seeds) * len(delays) * len(layouts) * len(orders)
    x = np.zeros((n, 6, mc.VEC_DIM), dtype=np.float32)
    mask = np.zeros((n, 6), dtype=bool)
    future = np.zeros((n, 2, mc.VEC_DIM), dtype=np.float32)
    goals = np.zeros((n, 2, mc.VEC_DIM), dtype=np.float32)
    labels = np.zeros((n, 2), dtype=np.int32)
    seed_arr = np.zeros((n,), dtype=np.int32)
    delay_arr = np.zeros((n,), dtype=np.int32)
    layout_arr = np.zeros((n,), dtype=np.int32)
    order_arr = np.zeros((n,), dtype=np.int32)

    idx = 0
    for s in seeds:
        s_rng = np.random.default_rng(s)
        g0 = _unit(s_rng.standard_normal(mc.VEC_DIM))
        g1 = _unit(s_rng.standard_normal(mc.VEC_DIM))
        neutrals = [
            _unit(s_rng.standard_normal(mc.VEC_DIM)) for _ in range(3)
        ]
        for d in delays:
            for layout in layouts:
                for order in orders:
                    a, b = (g0, g1) if order == 0 else (g1, g0)
                    hist = [mc.START_VEC.copy(), a.copy(), b.copy(), *neutrals[:d]]
                    seq = hist if layout == 0 else [hist[3], hist[0], hist[1], hist[2], *hist[4:]]
                    for t, vec in enumerate(seq):
                        x[idx, t] = vec
                        mask[idx, t] = True

                    future[idx, 0] = mc.mix_destination(a, b)
                    future[idx, 1] = mc.mix_destination(b, a)
                    goals[idx, 0] = mc.mix_destination(g0, g1)
                    goals[idx, 1] = mc.mix_destination(g1, g0)
                    labels[idx, 0] = 0 if order == 0 else 1
                    labels[idx, 1] = 1 if order == 0 else 0
                    seed_arr[idx] = s
                    delay_arr[idx] = d
                    layout_arr[idx] = layout
                    order_arr[idx] = order
                    idx += 1

    # Ensure rng is used harmlessly if desired
    _ = rng
    return {
        "x": x,
        "mask": mask,
        "future": future,
        "goals": goals,
        "labels": labels,
        "seed": seed_arr,
        "delay": delay_arr,
        "layout": layout_arr,
        "order": order_arr,
    }


def test_extract_previews_canonical_and_displaced() -> None:
    audit = _make_synthetic_audit(seeds=(607000, 607001))
    a, b = mc.extract_previews(audit["x"], audit["mask"])
    assert a.shape == (audit["x"].shape[0], mc.VEC_DIM)
    assert b.shape == a.shape
    full = mc.predict_full_oracle(a, b)
    assert np.allclose(full, audit["future"], atol=1e-5)


def test_extract_previews_rejects_missing_or_duplicate_start() -> None:
    audit = _make_synthetic_audit(seeds=(607000,), delays=(1,), layouts=(0,), orders=(0,))
    bad_missing = audit["x"].copy()
    bad_missing[0, 0] = np.zeros(mc.VEC_DIM, dtype=np.float32)
    with pytest.raises(ValueError, match="expected exactly 1 start marker"):
        mc.extract_previews(bad_missing, audit["mask"])

    bad_dup = audit["x"].copy()
    bad_dup[0, 3] = mc.START_VEC.copy()
    with pytest.raises(ValueError, match="expected exactly 1 start marker"):
        mc.extract_previews(bad_dup, audit["mask"])


def test_full_oracle_exact_and_strict_ties_fail() -> None:
    audit = _make_synthetic_audit()
    report = mc.evaluate_audit(audit, check_cardinality=True)
    assert report["full_oracle_exact"] is True
    assert report["full_oracle_max_abs_err"] <= 1e-5

    for cell in report["controls"]["full_oracle"].values():
        assert cell["total_groups"] == 32
        assert cell["match_groups"] == 32
        assert cell["choice_groups"] == 32

    # Strict ties must fail in both matching and choice.
    tied = np.zeros((2, 2, mc.VEC_DIM), dtype=np.float32)
    target = np.zeros((2, 2, mc.VEC_DIM), dtype=np.float32)
    target[:, 0, 0] = 1.0
    target[:, 1, 1] = 1.0
    labels = np.array([[0, 1], [1, 0]], dtype=np.int32)
    assert not np.any(score_matching(tied, target))
    assert not np.any(score_choice(tied, target, labels))


def test_cli_reads_audit_and_rejects_incomplete_grid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    audit = _make_synthetic_audit()
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    np.savez(eval_dir / "audit.npz", **audit)

    rc = mc.main(["--root", str(tmp_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_rows"] == 256
    assert payload["full_oracle_exact"] is True
    assert set(payload["controls"].keys()) == {"raw_copy", "same_side_oracle", "full_oracle"}

    # Drop one order row -> validation must fail.
    bad_audit = {k: v[:-1] for k, v in audit.items()}
    with pytest.raises(ValueError, match="Expected 256 held-out rows"):
        mc.evaluate_audit(bad_audit, check_cardinality=True)
