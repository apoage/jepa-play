"""Unit tests for experiments.novel_wait (J668).

Uses DEV worlds 11..13 and mocks only (no weights, GPU, or real scoring).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments import mixed_world, novel_wait
from experiments.branch_env import VEC_DIM, _unit_vec

DEV_SEEDS = (11, 12, 13)
DELAYS = (1, 3)
LAYOUTS = (0, 1)


def test_build_shapes_dtypes_and_unchanged_fields() -> None:
    base = mixed_world.build(DEV_SEEDS, DELAYS, LAYOUTS)
    nov = novel_wait.build(DEV_SEEDS, DELAYS, LAYOUTS)

    expected_keys = {"x", "mask", "future", "goals", "labels", "seed", "delay", "layout", "order"}
    assert set(nov.keys()) == expected_keys

    n, base_len, dim = base["x"].shape
    assert dim == VEC_DIM
    assert nov["x"].shape == (n, base_len + 8, VEC_DIM)
    assert nov["mask"].shape == (n, base_len + 8)
    assert nov["x"].dtype == np.float32
    assert nov["mask"].dtype == bool

    # Prefix matches mixed_world exactly.
    np.testing.assert_array_equal(nov["x"][:, :base_len, :], base["x"])
    np.testing.assert_array_equal(nov["mask"][:, :base_len], base["mask"])

    # Targets, labels, and metadata are preserved unchanged.
    for key in ("future", "goals", "labels", "seed", "delay", "layout", "order"):
        np.testing.assert_array_equal(nov[key], base[key])
        assert not np.shares_memory(nov[key], base[key])


def test_d3_appends_eight_active_independent_unit_vecs_same_across_layout_order() -> None:
    nov = novel_wait.build(DEV_SEEDS, DELAYS, LAYOUTS)
    base_len = mixed_world.build(DEV_SEEDS, DELAYS, LAYOUTS)["x"].shape[1]

    for seed in DEV_SEEDS:
        rng = np.random.default_rng(novel_wait.NOVEL_RNG_OFFSET + seed)
        expected_tail = np.stack([_unit_vec(rng, dim=VEC_DIM) for _ in range(8)], axis=0)

        rows_d3 = np.where((nov["seed"] == seed) & (nov["delay"] == 3))[0]
        assert len(rows_d3) == 4  # 2 layouts x 2 orders

        seen_lo = set()
        for idx in rows_d3:
            seen_lo.add((int(nov["layout"][idx]), int(nov["order"][idx])))
            assert np.all(nov["mask"][idx, base_len:])
            tail = nov["x"][idx, base_len:, :]
            np.testing.assert_array_equal(tail, expected_tail)
            norms = np.linalg.norm(tail, axis=-1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-6)
        assert seen_lo == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_d1_has_masked_zero_padding() -> None:
    nov = novel_wait.build(DEV_SEEDS, DELAYS, LAYOUTS)
    base_len = mixed_world.build(DEV_SEEDS, DELAYS, LAYOUTS)["x"].shape[1]

    rows_d1 = np.where(nov["delay"] == 1)[0]
    assert len(rows_d1) == len(DEV_SEEDS) * 2 * 2
    assert not np.any(nov["mask"][rows_d1, base_len:])
    assert np.all(nov["x"][rows_d1, base_len:, :] == 0.0)


def test_run_suite_dispatches_and_guards_overwrite(tmp_path: Path) -> None:
    grid_root = tmp_path / "grid"
    aug_root = tmp_path / "augmented"
    out_root = tmp_path / "out"

    calls: list[tuple[Path, Path, str]] = []

    def fake_evaluate_fit(fit_dir: Path, cond_out: Path, **kwargs):
        calls.append((fit_dir, cond_out, kwargs["world"].__name__))
        cond_out.mkdir(parents=True, exist_ok=False)
        return {"gate_passed": True}

    with patch("experiments.novel_wait.predictive_eval.evaluate_fit", side_effect=fake_evaluate_fit):
        novel_wait.main(
            [
                "--grid",
                str(grid_root),
                "--augmented",
                str(aug_root),
                "--root",
                str(out_root),
            ]
        )

    expected = [
        (grid_root / "w38_n128" / "fit", out_root / "small" / "base", "experiments.mixed_world"),
        (grid_root / "w38_n128" / "fit", out_root / "small" / "novel", "experiments.novel_wait"),
        (grid_root / "w112_n128" / "fit", out_root / "large" / "base", "experiments.mixed_world"),
        (grid_root / "w112_n128" / "fit", out_root / "large" / "novel", "experiments.novel_wait"),
        (aug_root / "w38_n128" / "fit", out_root / "augmented" / "base", "experiments.mixed_world"),
        (aug_root / "w38_n128" / "fit", out_root / "augmented" / "novel", "experiments.novel_wait"),
    ]
    assert calls == expected

    # Guard overwrite: running again with the same --root must fail.
    with pytest.raises(FileExistsError):
        novel_wait.run_suite(grid_root, aug_root, out_root)
