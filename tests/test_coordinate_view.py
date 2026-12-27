"""Integrity tests for J424-coordinate-view."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import coordinate_view as cv


def _make_mock_batch(seed: int = 1402) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 7 rows:
    #   0: revision (task=0, offset=0)
    #   1: memory (task=1, offset=0, mode=0)
    #   2: memory (task=1, offset=0, mode=1) -> same world offset as row 1
    #   3: memory (task=1, offset=1, mode=0) -> different world offset
    #   4: forced (task=2, offset=0, delay=1, order=0, goal=0, mode=0)
    #   5: forced (task=2, offset=0, delay=2, order=1, goal=1, mode=1) -> same world offset as row 4
    #   6: forced (task=2, offset=1, delay=1, order=0, goal=0, mode=0) -> different world offset
    n, t, d = 7, 12, 78
    obs = rng.standard_normal((n, t, d), dtype=np.float32)
    # Make rows 1 & 2 share identical current/goal on t=0 to test shared transform
    obs[2, 0, :64] = obs[1, 0, :64]
    # Make rows 4 & 5 share identical current/goal on t=0 to test shared transform
    obs[5, 0, :64] = obs[4, 0, :64]
    # Set distinct landmark values and tail fields
    obs[:, :, 0] = 10.0
    obs[:, :, 2] = 20.0
    obs[:, :, 32] = 30.0
    obs[:, :, 34] = 40.0
    obs[:, :, 66] = 1.0
    obs[:, :, 67] = 0.0

    actions = rng.integers(0, 6, size=(n, t), dtype=np.int32)
    valid = rng.random((n, t)) > 0.3
    reset = np.zeros((n, t), dtype=bool)
    keys = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 1, 0],
            [1, 1, 0, 0, 0, 0, 0],
            [2, 0, 1, 0, 0, 0, 0],
            [2, 0, 2, 1, 1, 1, 0],
            [2, 1, 1, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }


def test_identity_exact_copy_and_no_shared_memory():
    batch = _make_mock_batch(1402)
    out = cv.transform(batch, epoch=0, identity=True)

    for k in batch:
        assert np.array_equal(out[k], batch[k])
        assert out[k].dtype == batch[k].dtype
        assert not np.shares_memory(out[k], batch[k])

    out["obs"][0, 0, 0] = -999.0
    assert batch["obs"][0, 0, 0] != -999.0


def test_preserves_landmarks_tail_revision_and_metadata():
    batch = _make_mock_batch(1402)
    out = cv.transform(batch, epoch=3, identity=False)

    # No shared mutable outputs
    for k in batch:
        assert not np.shares_memory(out[k], batch[k])
        if k != "obs":
            assert np.array_equal(out[k], batch[k])

    # Revision row (task=0) completely unchanged
    assert np.array_equal(out["obs"][0], batch["obs"][0])

    # Landmarks 0 and 2 in current (0, 2) and goal (32, 34) preserved
    for idx in (0, 2, 32, 34):
        assert np.array_equal(out["obs"][:, :, idx], batch["obs"][:, :, idx])

    # All fields >= 64 preserved
    assert np.array_equal(out["obs"][:, :, 64:], batch["obs"][:, :, 64:])


def test_shared_per_world_offset_and_distinct_across_offsets_and_epochs():
    batch = _make_mock_batch(1403)
    out0 = cv.transform(batch, epoch=0)
    out1 = cv.transform(batch, epoch=1)

    # Deterministic repeatability
    assert np.array_equal(out0["obs"], cv.transform(batch, epoch=0)["obs"])

    # Shared across modes/order/goal/delays for same (epoch, task, offset)
    assert np.array_equal(out0["obs"][1, 0, :64], out0["obs"][2, 0, :64])
    assert np.array_equal(out0["obs"][4, 0, :64], out0["obs"][5, 0, :64])

    # Actually transformed (not identity) on memory and forced
    assert not np.array_equal(out0["obs"][1, :, :64], batch["obs"][1, :, :64])
    assert not np.array_equal(out0["obs"][4, :, :64], batch["obs"][4, :, :64])

    # Different epochs produce different transforms
    assert not np.array_equal(out0["obs"][1, :, :64], out1["obs"][1, :, :64])
    assert not np.array_equal(out0["obs"][4, :, :64], out1["obs"][4, :, :64])

    # Different world offsets get different permutations/signs
    p0, s0 = cv.sample_signed_permutation(0, 1, 0)
    p1, s1 = cv.sample_signed_permutation(0, 1, 1)
    assert not (np.array_equal(p0, p1) and np.array_equal(s0, s1))

    # Same permutation & signs applied to current and goal across time
    row_src = batch["obs"][1]
    row_out = out0["obs"][1]
    assert np.array_equal(row_out[:, :32], row_src[:, :32][:, p0] * s0)
    assert np.array_equal(row_out[:, 32:64], row_src[:, 32:64][:, p0] * s0)


def test_preserves_vector_norms_and_dot_products():
    batch = _make_mock_batch(1402)
    out = cv.transform(batch, epoch=5)

    for i in (1, 2, 3, 4, 5, 6):
        c_src = batch["obs"][i, :, :32]
        g_src = batch["obs"][i, :, 32:64]
        c_out = out["obs"][i, :, :32]
        g_out = out["obs"][i, :, 32:64]
        np.testing.assert_allclose(
            np.linalg.norm(c_out, axis=-1), np.linalg.norm(c_src, axis=-1), rtol=1e-6
        )
        np.testing.assert_allclose(
            np.linalg.norm(g_out, axis=-1), np.linalg.norm(g_src, axis=-1), rtol=1e-6
        )
        np.testing.assert_allclose(
            np.sum(c_out * g_out, axis=-1), np.sum(c_src * g_src, axis=-1), rtol=1e-5
        )


def test_exact_seed_sequence_contract():
    epoch, task, offset = 2, 2, 7
    movable = np.array([i for i in range(32) if i not in (0, 2)], dtype=np.intp)
    rng = np.random.default_rng(np.random.SeedSequence([424000, epoch, task, offset]))
    expected_perm = rng.permutation(movable)
    expected_signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=30).astype(
        np.float32
    )

    full_perm, full_signs = cv.sample_signed_permutation(epoch, task, offset)
    assert full_perm[0] == 0 and full_perm[2] == 2
    assert full_signs[0] == 1.0 and full_signs[2] == 1.0
    assert np.array_equal(full_perm[movable], expected_perm)
    assert np.array_equal(full_signs[movable], expected_signs)


def test_rejects_invalid_epoch():
    batch = _make_mock_batch(1402)
    with pytest.raises(ValueError):
        cv.transform(batch, epoch=-1)
    with pytest.raises(ValueError):
        cv.transform(batch, epoch=True)  # type: ignore[arg-type]
