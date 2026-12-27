"""Unit tests for J593 shifted_live (mocks/synthetic only, no weights)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from experiments import memory_world, shifted_live
from experiments.branch_env import INSPECT_0, INSPECT_1, VEC_DIM


def _dummy_obs(current_val: float, goal_val: float = 9.0, tail_val: float = 7.0) -> np.ndarray:
    obs = np.full(2 * VEC_DIM + 4, tail_val, dtype=np.float32)
    obs[:VEC_DIM] = current_val
    obs[VEC_DIM : 2 * VEC_DIM] = goal_val
    return obs


def _identity_encode(obs: np.ndarray, previous_action, arm: str) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32).copy()


def test_paired_invariance_neutral0() -> None:
    ref = shifted_live.get_neutral0(11, 1)
    for delay in (1, 3):
        n0_ref = shifted_live.get_neutral0(11, delay)
        for order in (0, 1):
            for goal in (0, 1):
                w = memory_world.make_world(
                    seed=11,
                    delay=delay,
                    order=order,
                    goal=goal,
                    mode="offline_complete",
                )
                n0 = np.asarray(w.node_vecs[memory_world.NEUTRAL_IDS[0]], dtype=np.float32)
                np.testing.assert_array_equal(n0_ref, n0)
    assert ref.shape == (VEC_DIM,)


def test_fifo_shift_and_nonmutation() -> None:
    n0 = np.full(VEC_DIM, 100.0, dtype=np.float32)
    enc_fn = shifted_live.make_shifted_encoder(
        "early", delay=1, neutral0=n0, base_encode=_identity_encode
    )
    seq = [
        (_dummy_obs(1.0), None),
        (_dummy_obs(2.0), INSPECT_0),
        (_dummy_obs(3.0), INSPECT_0),
        (_dummy_obs(4.0), INSPECT_0),
        (_dummy_obs(5.0), INSPECT_0),
    ]
    raw_copies = [o.copy() for o, _ in seq]
    outs = [enc_fn(o, pa, "feedback") for o, pa in seq]

    # Caller obs must never be mutated.
    for (o, _), r in zip(seq, raw_copies):
        np.testing.assert_array_equal(o, r)

    # Current vector [:32] shifted on first 4 steps, then original.
    expected_cur = [100.0, 1.0, 2.0, 3.0, 5.0]
    for out, exp in zip(outs, expected_cur):
        np.testing.assert_array_equal(out[:VEC_DIM], np.full(VEC_DIM, exp, dtype=np.float32))
        # Goal and tail untouched in early variant.
        np.testing.assert_array_equal(out[VEC_DIM : 2 * VEC_DIM], np.full(VEC_DIM, 9.0, dtype=np.float32))
        np.testing.assert_array_equal(out[2 * VEC_DIM :], np.full(4, 7.0, dtype=np.float32))


def test_prefix_stops_on_non_inspect0() -> None:
    n0 = np.full(VEC_DIM, 100.0, dtype=np.float32)
    enc_fn = shifted_live.make_shifted_encoder(
        "early", delay=1, neutral0=n0, base_encode=_identity_encode
    )
    out0 = enc_fn(_dummy_obs(1.0), None, "feedback")
    out1 = enc_fn(_dummy_obs(2.0), INSPECT_1, "feedback")
    out2 = enc_fn(_dummy_obs(3.0), INSPECT_0, "feedback")

    np.testing.assert_array_equal(out0[:VEC_DIM], np.full(VEC_DIM, 100.0, dtype=np.float32))
    np.testing.assert_array_equal(out1[:VEC_DIM], np.full(VEC_DIM, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out2[:VEC_DIM], np.full(VEC_DIM, 3.0, dtype=np.float32))


def test_late_mask_applied_after_shift() -> None:
    n0 = np.full(VEC_DIM, 100.0, dtype=np.float32)
    enc_fn = shifted_live.make_shifted_encoder(
        "late", delay=1, neutral0=n0, base_encode=_identity_encode
    )
    # reveal_step = delay + 3 = 4
    outs = [
        enc_fn(_dummy_obs(float(i + 1), goal_val=9.0), None if i == 0 else INSPECT_0, "feedback")
        for i in range(5)
    ]
    for i in range(4):
        np.testing.assert_array_equal(outs[i][VEC_DIM : 2 * VEC_DIM], np.zeros(VEC_DIM, dtype=np.float32))
    np.testing.assert_array_equal(outs[4][VEC_DIM : 2 * VEC_DIM], np.full(VEC_DIM, 9.0, dtype=np.float32))


def test_reset_fresh_encoder_independent() -> None:
    n0 = np.full(VEC_DIM, 42.0, dtype=np.float32)
    enc_a = shifted_live.make_shifted_encoder("early", delay=1, neutral0=n0, base_encode=_identity_encode)
    enc_a(_dummy_obs(1.0), None, "feedback")
    enc_a(_dummy_obs(2.0), INSPECT_0, "feedback")

    enc_b = shifted_live.make_shifted_encoder("early", delay=1, neutral0=n0, base_encode=_identity_encode)
    out = enc_b(_dummy_obs(10.0), None, "feedback")
    np.testing.assert_array_equal(out[:VEC_DIM], np.full(VEC_DIM, 42.0, dtype=np.float32))


def test_refuse_overwrite(tmp_path: Path) -> None:
    existing = tmp_path / "out"
    existing.mkdir()
    (existing / "marker.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(FileExistsError):
        shifted_live._refuse_overwrite(existing)
