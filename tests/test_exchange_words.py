"""Unit tests for experiments.exchange_words (J889)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.exchange_words import NUM_OBJECTS, NUM_PAIRS, PROJ_DIM, make


def _synthetic_projected(seed: int = 0) -> np.ndarray:
    """Create deterministic unit-length float32 (16, 2, 2, 32) synthetic vectors."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((NUM_PAIRS, 2, 2, PROJ_DIM)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    return (raw / norms).astype(np.float32)


@pytest.mark.parametrize("n", [3, 5, 8, 16])
def test_shapes_dtypes_and_distinct_ids(n: int) -> None:
    proj = _synthetic_projected(1)
    start, exact, alias, shuffled, goal, ids = make(proj, n=n, seed=42, batch=16)
    for arr in (start, exact, alias, shuffled):
        assert arr.shape == (16, n, PROJ_DIM)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
    assert goal.shape == (16, n)
    assert goal.dtype == np.int32
    assert ids.shape == (16, n)
    assert ids.dtype == np.int32

    base = np.arange(n, dtype=np.int32)
    for row in range(16):
        assert np.array_equal(np.sort(goal[row]), base)
        assert len(np.unique(ids[row])) == n
        assert int(ids[row].min()) >= 0
        assert int(ids[row].max()) < NUM_OBJECTS


def test_seed_reproducibility() -> None:
    proj = _synthetic_projected(2)
    out_a = make(proj, n=5, seed=123, batch=20)
    out_b = make(proj, n=5, seed=123, batch=20)
    out_c = make(proj, n=5, seed=124, batch=20)
    for a, b in zip(out_a, out_b):
        assert np.array_equal(a, b)
    assert not np.array_equal(out_a[4], out_c[4])


def test_quarter_structure() -> None:
    proj = _synthetic_projected(3)
    batch = 16
    q = batch // 4
    n = 5
    _, _, _, _, goal, _ = make(proj, n=n, seed=7, batch=batch)
    base = np.arange(n, dtype=np.int32)
    for row in range(q):
        assert np.array_equal(goal[row], base)
    for row in range(q, 2 * q):
        diffs = np.nonzero(goal[row] != base)[0]
        assert len(diffs) == 2
        i, j = diffs
        assert goal[row, i] == j and goal[row, j] == i


def test_label_permutation_and_no_leakage() -> None:
    proj = _synthetic_projected(4)
    objects = proj.reshape(NUM_OBJECTS, 2, PROJ_DIM)
    canon_bank = objects[:, 0, :]
    syn_bank = objects[:, 1, :]

    batch = 12
    n = 5
    start, exact, alias, shuffled, goal, ids = make(proj, n=n, seed=99, batch=batch)
    for row in range(batch):
        row_ids = ids[row]
        row_goal = goal[row]
        assert np.array_equal(start[row], canon_bank[row_ids])
        assert np.array_equal(exact[row], canon_bank[row_ids][row_goal])
        assert np.array_equal(alias[row], syn_bank[row_ids][row_goal])
        expected_shuffled = np.roll(syn_bank[row_ids], shift=1, axis=0)[row_goal]
        assert np.array_equal(shuffled[row], expected_shuffled)
        # Shuffled synonyms must not leak any object's own synonym.
        for slot in range(n):
            assert not np.array_equal(shuffled[row, slot], alias[row, slot])


def test_invalid_inputs_rejected() -> None:
    proj = _synthetic_projected(5)

    with pytest.raises(ValueError, match="float32"):
        make(proj.astype(np.float64), n=3, seed=0, batch=4)
    with pytest.raises(ValueError, match="shape"):
        make(proj[:, :, :, :16], n=3, seed=0, batch=4)

    bad_nan = proj.copy()
    bad_nan[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        make(bad_nan, n=3, seed=0, batch=4)

    bad_norm = proj.copy()
    bad_norm[0, 0, 0] *= 2.0
    with pytest.raises(ValueError, match="unit length"):
        make(bad_norm, n=3, seed=0, batch=4)

    with pytest.raises(ValueError, match="n must be one of"):
        make(proj, n=4, seed=0, batch=4)
    with pytest.raises(ValueError, match="batch"):
        make(proj, n=3, seed=0, batch=-1)
