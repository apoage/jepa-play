"""Focused CPU tests for experiments.alias_dual_score (J730-alias-gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pytest

from experiments.alias_dual_score import (
    CONDITIONS,
    DELAYS,
    EXPECTED_ROWS_PER_MODEL,
    GOAL_TIMINGS,
    GOALS,
    MODELS,
    NUM_PAIRS,
    ORDERS,
    PROJ_DIM,
    SEEDS,
    direct_cosine_diagnostic,
    load_projected,
    main,
    score_root,
)


def _make_projected(*, synonym_noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Create unit-norm FP32 (16, 2, 2, 32) array with orthogonal canonical entities."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((NUM_PAIRS, 2, 2, PROJ_DIM), dtype=np.float32)
    for i in range(NUM_PAIRS):
        c0 = rng.standard_normal(PROJ_DIM).astype(np.float32)
        c0 /= np.linalg.norm(c0)
        c1 = rng.standard_normal(PROJ_DIM).astype(np.float32)
        c1 -= float(np.dot(c1, c0)) * c0
        c1 /= np.linalg.norm(c1)
        arr[i, 0, 0] = c0
        arr[i, 1, 0] = c1
        for ent, canon in ((0, c0), (1, c1)):
            s = canon + synonym_noise * rng.standard_normal(PROJ_DIM).astype(np.float32)
            s /= np.linalg.norm(s)
            arr[i, ent, 1] = s
    return arr


def _write_model_rows(
    root: Path,
    model: str,
    at_goal_fn: Callable[[str, str, int, int, int, int], bool],
    mutate_fn: Callable[[Dict[str, Any]], None] | None = None,
) -> Path:
    rows: List[Dict[str, Any]] = []
    for cond in CONDITIONS:
        for timing in GOAL_TIMINGS:
            for seed in SEEDS:
                for delay in DELAYS:
                    for order in ORDERS:
                        for goal in GOALS:
                            row: Dict[str, Any] = {
                                "model": model,
                                "condition": cond,
                                "goal_timing": timing,
                                "seed": seed,
                                "delay": delay,
                                "order": order,
                                "goal": goal,
                                "at_goal": bool(at_goal_fn(cond, timing, seed, delay, order, goal)),
                                "unsupported_answer": False,
                                "terminated_by": "goal",
                                "reads": 0,
                                "invalid": 0,
                                "digest": f"digest-{model}",
                            }
                            if mutate_fn is not None:
                                mutate_fn(row)
                            rows.append(row)
    model_dir = root / model
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "rows.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def _build_passing_root(tmp_path: Path) -> Path:
    root = tmp_path / "run"

    def orig_fn(cond: str, timing: str, seed: int, delay: int, order: int, goal: int) -> bool:
        return cond == "exact"

    def single_fn(cond: str, timing: str, seed: int, delay: int, order: int, goal: int) -> bool:
        return cond in ("exact", "alias")

    def zero_fn(cond: str, timing: str, seed: int, delay: int, order: int, goal: int) -> bool:
        return cond == "exact"

    _write_model_rows(root, "original", orig_fn)
    _write_model_rows(root, "single", single_fn)
    _write_model_rows(root, "zero", zero_fn)
    return root


def test_passing_root_and_cli(tmp_path: Path) -> None:
    root = _build_passing_root(tmp_path)
    proj = _make_projected(synonym_noise=0.05)
    proj_path = tmp_path / "projected.npy"
    np.save(proj_path, proj)
    out_path = tmp_path / "report.json"

    rc = main(["--root", str(root), "--projected", str(proj_path), "--out", str(out_path)])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["rows_per_model"] == EXPECTED_ROWS_PER_MODEL
    assert report["direct_cosine"]["strict_groups"] == 16
    assert report["passed_overall"] is True
    # Equal to direct cosine (16 vs 16), so no reasoning advantage claimed.
    assert report["reasoning_advantage"] is False
    for d in ("1", "3"):
        g = report["gates_late"][d]
        assert g["alias_groups"] == 16
        assert g["exact_groups"] == 16
        assert g["advantage_vs_swapped"] == 16
        assert g["advantage_vs_zero"] == 16
        assert g["unsupported"] == 0
        assert g["timeouts"] == 0
        assert g["invalid"] == 0
        assert g["reads"] == 0

    with pytest.raises(FileExistsError):
        main(["--root", str(root), "--projected", str(proj_path), "--out", str(out_path)])


def test_direct_cosine_ties_fail() -> None:
    proj = _make_projected(synonym_noise=0.0)
    # Make pair 0 entity 0 synonym equidistant from both canonical vectors.
    mid = proj[0, 0, 0] + proj[0, 1, 0]
    mid /= np.linalg.norm(mid)
    proj[0, 0, 1] = mid
    res = direct_cosine_diagnostic(proj)
    assert res["strict_groups"] == 15
    assert res["ties"] == 2  # both orders
    assert res["wrong_seeds"] == [SEEDS[0]]


def test_load_projected_rejects_bad_norm(tmp_path: Path) -> None:
    proj = _make_projected()
    proj[0, 0, 0] *= 2.0
    p = tmp_path / "bad.npy"
    np.save(p, proj)
    with pytest.raises(ValueError, match="unit length"):
        load_projected(p)


def test_negative_controls_and_exact_loss_fail_gate(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _write_model_rows(root, "original", lambda c, t, s, d, o, g: c == "exact")
    # Single loses 1 exact seed on early and ties zero on late delay 3.
    _write_model_rows(
        root,
        "single",
        lambda c, t, s, d, o, g: (
            (c == "exact" and not (t == "early" and s == SEEDS[0]))
            or (c == "alias" and t == "late" and d == 1)
        ),
    )
    _write_model_rows(root, "zero", lambda c, t, s, d, o, g: c in ("exact", "alias"))
    report = score_root(root, _make_projected())
    assert report["passed_overall"] is False
    assert report["no_exact_losses_vs_original"]["early_delay1"] is False
    assert report["gates_late"]["3"]["passed_zero_advantage"] is False


def test_rejects_duplicate_and_omission(tmp_path: Path) -> None:
    root = _build_passing_root(tmp_path)
    p = root / "single" / "rows.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    # Duplicate first row.
    p.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        score_root(root, _make_projected())

    # Omit first row.
    p.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing"):
        score_root(root, _make_projected())


def test_rejects_raw_vector_leakage(tmp_path: Path) -> None:
    root = tmp_path / "run"
    for m in MODELS:
        _write_model_rows(
            root,
            m,
            lambda c, t, s, d, o, g: c == "exact",
            mutate_fn=(lambda r: r.__setitem__("goal_vec", [0.1] * 16)) if m == "single" else None,
        )
    with pytest.raises(ValueError, match="leakage"):
        score_root(root, _make_projected())


def test_identity_and_early_timeout(tmp_path: Path) -> None:
    root = _build_passing_root(tmp_path)
    f = root / "single" / "rows.jsonl"
    rows = list(map(json.loads, f.read_text().splitlines()))
    row = next(r for r in rows if r["goal_timing"] == "early")
    row["terminated_by"] = "TIMEOUT"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = score_root(root, _make_projected())
    assert not report["early_clean"] and not report["passed_overall"]
    row["digest"] = "different"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="digest"):
        score_root(root, _make_projected())


def test_equal_exact_totals_cannot_hide_a_lost_episode(tmp_path: Path) -> None:
    root = _build_passing_root(tmp_path)
    for model, missed in (("original", SEEDS[0]), ("single", SEEDS[1])):
        _write_model_rows(root, model, lambda c, t, s, d, o, g: c != "swapped" and
                          not (c == "exact" and s == missed and o == g == 0))
    report = score_root(root, _make_projected())
    assert not any(report["no_exact_losses_vs_original"].values())
    assert not report["passed_overall"]
