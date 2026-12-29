"""Tests for experiments.form_panel (J744)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments import form_panel, mixed_world, name_choice


def _unit_random(rng: np.random.Generator, shape: tuple[int, int], dtype=np.float32) -> np.ndarray:
    arr = rng.standard_normal(shape)
    arr = arr / np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr.astype(dtype)


def test_pack_creates_four_modes_and_preserves_structure(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    first = _unit_random(rng, (46, 32))
    alternate = _unit_random(rng, (46, 32))

    out_dir = tmp_path / "panel"
    datasets = form_panel.pack(first, alternate, out_dir)

    assert set(datasets.keys()) == set(form_panel.MODES)
    for mode in form_panel.MODES:
        path = out_dir / f"{mode}.npz"
        assert path.is_file()
        with np.load(path, allow_pickle=False) as data:
            assert set(data.files) == set(form_panel.EXPECTED_KEYS)
            assert data["x"].shape[0] == 184
            assert data["goals"].shape == (184, 2, 32)
            assert data["future"].shape == (184, 2, 32)
            for k in ("x", "future", "goals"):
                assert np.all(np.isfinite(data[k]))

    # Check shuffled is roll by 2 of alternate
    alt_goals = datasets["alternate"]["goals"]
    shuf_goals = datasets["shuffled"]["goals"]
    expected_shuf = np.roll(alternate, shift=form_panel.SHUFFLE_ROLL, axis=0).reshape(-1, 2, 32)
    idx0 = int(datasets["shuffled"]["seed"][0]) - form_panel.SEEDS[0]
    np.testing.assert_array_equal(shuf_goals[0], expected_shuf[idx0])
    assert not np.array_equal(alt_goals, shuf_goals)

    # Check random matches RANDOM_SEED=703
    rng_rand = np.random.default_rng(form_panel.RANDOM_SEED)
    rand_rows = rng_rand.standard_normal((46, 32))
    rand_rows = (rand_rows / np.linalg.norm(rand_rows, axis=-1, keepdims=True)).astype(np.float32)
    expected_rand = rand_rows.reshape(-1, 2, 32)
    np.testing.assert_array_equal(datasets["random"]["goals"][0], expected_rand[idx0])

    # Check preview placement and future mixing on row 0
    ds0 = datasets["exact"]
    lay = int(ds0["layout"][0])
    ord_idx = int(ds0["order"][0])
    p0 = first.reshape(-1, 2, 32)[int(ds0["seed"][0]) - form_panel.SEEDS[0]]
    ordered = p0 if ord_idx == 0 else p0[::-1]
    np.testing.assert_array_equal(ds0["x"][0, 1 + lay], ordered[0])
    np.testing.assert_array_equal(ds0["x"][0, 2 + lay], ordered[1])
    np.testing.assert_array_equal(ds0["future"][0], mixed_world.mix_pairs(ordered))


def test_pack_rejects_overwrite(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    first = _unit_random(rng, (46, 32))
    alternate = _unit_random(rng, (46, 32))
    out_dir = tmp_path / "panel"
    form_panel.pack(first, alternate, out_dir)
    with pytest.raises(FileExistsError):
        form_panel.pack(first, alternate, out_dir)


def test_pack_validation_errors(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    good = _unit_random(rng, (46, 32))

    # Wrong shape
    with pytest.raises(ValueError, match="shape"):
        form_panel.pack(good[:, :16], good[:, :16], tmp_path / "bad_shape")

    # Wrong dtype (float64)
    with pytest.raises(ValueError, match="float32"):
        form_panel.pack(good.astype(np.float64), good, tmp_path / "bad_dtype")

    # Non-unit row
    bad_unit = good.copy()
    bad_unit[0] *= 2.0
    with pytest.raises(ValueError, match="unit"):
        form_panel.pack(bad_unit, good, tmp_path / "bad_unit")

    # Non-finite value
    bad_nan = good.copy()
    bad_nan[3, 5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        form_panel.pack(bad_nan, good, tmp_path / "bad_nan")


def test_raw_cosine_consistency_with_score_direct_cosine(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    first = _unit_random(rng, (46, 32))
    # Mix exact and random pairs so score is strictly between 0 and 92
    noise = _unit_random(rng, (46, 32))
    alternate = first.copy()
    alternate[:20] = noise[:20]

    datasets = form_panel.pack(first, alternate, tmp_path / "panel")
    ds = datasets["alternate"]
    row_ok = name_choice.score_direct_cosine(ds["x"], ds["goals"], ds["labels"], ds["layout"])
    expected_g, total_g = name_choice.count_strict_cell_groups(
        row_ok, ds["seed"], ds["delay"], ds["layout"]
    )
    assert total_g == 92
    assert form_panel.raw_cosine(first, alternate) == expected_g


def test_raw_cosine_arbitrary_width_and_synthetic_ties() -> None:
    # Arbitrary width D = 5: orthogonal basis for each pair
    first = np.zeros((46, 5), dtype=np.float32)
    alternate = np.zeros((46, 5), dtype=np.float32)
    for p in range(23):
        first[2 * p, 0] = 1.0
        first[2 * p + 1, 1] = 1.0
        alternate[2 * p, 0] = 1.0
        alternate[2 * p + 1, 1] = 1.0

    assert form_panel.raw_cosine(first, alternate) == 92

    # Make pair 0 goal 0 tie equally with both first[0] and first[1]
    alternate[0] = np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0, 0.0, 0.0], dtype=np.float32)
    assert form_panel.raw_cosine(first, alternate) == 88

    # Make pair 1 goal 1 wrong (matches first[2] instead of first[3])
    alternate[3] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert form_panel.raw_cosine(first, alternate) == 84

    # Validation checks on raw_cosine
    with pytest.raises(ValueError, match="Width mismatch"):
        form_panel.raw_cosine(first, alternate[:, :4])
    bad = first.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        form_panel.raw_cosine(bad, alternate)
    bad_norm = first.copy()
    bad_norm[0, 0] = 0.5
    with pytest.raises(ValueError, match="unit"):
        form_panel.raw_cosine(bad_norm, alternate)
