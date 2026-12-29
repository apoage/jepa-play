"""Unit tests for experiments.keyed_history (J863)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import corroborate, keyed_history


def test_prefix_shape_dtype_and_reports():
    batch = corroborate.build([0, 1], (1,), mode="first_ok")
    out = keyed_history.prefix(batch, sign=1, distractor=(-1, 1), layout="ABAB")
    n = batch["cue"].shape[0]
    assert out.shape == (n, 4, 32)
    assert out.dtype == np.float32

    # Layout ABAB: A=(+1, -1) at 0,2; B=(-1, +1) at 1,3
    assert np.allclose(out[:, :, 31], np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32))

    # A key == cue, so first 31 entries are cue * cue
    expected_a = batch["cue"] * batch["cue"]
    assert np.allclose(out[:, 0, :31], expected_a)
    assert np.allclose(out[:, 2, :31], expected_a)

    # B key is deterministic across sign and mode
    batch_clean = corroborate.build([0, 1], (1,), mode="clean")
    out_clean = keyed_history.prefix(batch_clean, sign=-1, distractor=(-1, 1), layout="ABAB")
    assert np.allclose(out[:, 1, :31], out_clean[:, 1, :31])
    assert np.allclose(out[:, 3, :31], out_clean[:, 3, :31])
    # Clean A reports are (-1, -1)
    assert np.allclose(out_clean[:, 0, 31], -1.0)
    assert np.allclose(out_clean[:, 2, 31], -1.0)


def test_prefix_controls_swap_and_erase():
    batch = corroborate.build([2], (1,), mode="first_flip")
    normal = keyed_history.prefix(batch, sign=1, distractor=(1, -1), layout="AABB")
    swapped = keyed_history.prefix(batch, sign=1, distractor=(1, -1), layout="AABB", control="swap")
    erased = keyed_history.prefix(batch, sign=1, distractor=(1, -1), layout="AABB", control="erase")

    # Reports unchanged under both controls
    assert np.allclose(swapped[:, :, 31], normal[:, :, 31])
    assert np.allclose(erased[:, :, 31], normal[:, :, 31])

    # Swap exchanges A (0,1) and B (2,3) key slots
    assert np.allclose(swapped[:, 0, :31], normal[:, 2, :31])
    assert np.allclose(swapped[:, 1, :31], normal[:, 3, :31])
    assert np.allclose(swapped[:, 2, :31], normal[:, 0, :31])
    assert np.allclose(swapped[:, 3, :31], normal[:, 1, :31])

    # Erase zeros keys only
    assert np.all(erased[:, :, :31] == 0.0)


def test_prefix_validation():
    batch = corroborate.build([0], (1,), mode="clean")
    bad_batch = dict(batch, mode="both_ok")
    with pytest.raises(ValueError):
        keyed_history.prefix(bad_batch, 1, (1, -1), "ABAB")
    with pytest.raises(ValueError):
        keyed_history.prefix(batch, 0, (1, -1), "ABAB")
    with pytest.raises(ValueError):
        keyed_history.prefix(batch, 1, (1, 0), "ABAB")
    with pytest.raises(ValueError):
        keyed_history.prefix(batch, 1, (1, -1), "AAAA")
    with pytest.raises(ValueError):
        keyed_history.prefix(batch, 1, (1, -1), "ABAB", control="bad")


def test_traces_counts_order_masks_and_intervention():
    seeds = [0, 1]
    base_n = corroborate.build(seeds, keyed_history.GAPS, mode="clean")["cue"].shape[0]
    tr = keyed_history.traces(seeds, intervention=False)
    tr_int = keyed_history.traces(seeds, intervention=True)

    assert set(tr.keys()) == {"x", "prev", "actions", "mask", "future", "predict_mask"}
    # 15 old + 12 new = 27 traces per world
    expected_n = 27 * base_n
    assert tr["x"].shape == (expected_n, 16, 32)
    assert tr["future"].shape == (expected_n, 16, 32)
    assert tr["prev"].shape == (expected_n, 16)
    assert tr["actions"].shape == (expected_n, 16)
    assert tr["mask"].shape == (expected_n, 16)
    assert tr["predict_mask"].shape == (expected_n, 16)

    # First block is legacy corroborate padded at end (ticks 12..15)
    assert np.all(tr["x"][:base_n, 12:, :] == 0.0)
    assert np.all(tr["prev"][:base_n, 12:] == 6)
    assert np.all(tr["mask"][:base_n, 12:] == False)
    assert np.all(tr["predict_mask"][:base_n, 12:] == False)

    # Last 12 blocks are keyed history traces
    new_start = 15 * base_n
    assert np.all(tr["prev"][new_start:, 0] == 6)
    assert np.all(tr["prev"][new_start:, 1:4] == 0)
    assert np.all(tr["prev"][new_start:, 4] == 0)
    assert np.all(tr["actions"][new_start:, :4] == 0)
    assert np.all(tr["mask"][new_start:, :4] == True)
    assert np.all(tr["predict_mask"][new_start:, :4] == True)
    assert np.allclose(tr["future"][new_start:, :3, :], tr["x"][new_start:, 1:4, :])
    assert np.allclose(tr["future"][new_start:, 3, :], tr["x"][new_start:, 4, :])

    # Intervention disables prefix CE mask
    assert np.all(tr_int["mask"][new_start:, :4] == False)
    assert np.all(tr_int["predict_mask"][new_start:, :4] == True)
