"""Unit tests for J420-feedback-batch using DEV seeds 1402/1403 only."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_env, feedback_batch, joint_batch
from jepa_play.read_action import READ

DEV_SEEDS = (1402, 1403)


def test_encode_hidden_always_zeroes_feedback_slots():
    obs = np.linspace(0.1, 7.8, feedback_batch.PACK_DIM, dtype=np.float32)
    orig = obs.copy()

    for prev in (
        None,
        branch_env.SAVE,
        branch_env.INSPECT_0,
        branch_env.INSPECT_1,
        branch_env.RETURN,
        branch_env.ANSWER,
        branch_env.ABSTAIN,
        READ,
    ):
        out = feedback_batch.encode(obs, prev, "hidden")
        assert out.shape == (feedback_batch.PACK_DIM,)
        assert out.dtype == np.float32
        assert out is not obs
        assert out[66] == 0.0
        assert out[67] == 0.0
        # Preserves slots 64/65 and all other features
        assert np.array_equal(out[:66], orig[:66])
        assert np.array_equal(out[68:], orig[68:])
        # Does not mutate input
        assert np.array_equal(obs, orig)


def test_encode_feedback_one_hot_previous_inspect():
    obs = np.full((feedback_batch.PACK_DIM,), 0.25, dtype=np.float32)
    obs[64] = 0.75
    obs[65] = -0.5
    obs[66] = 9.0
    obs[67] = -9.0

    out0 = feedback_batch.encode(obs, branch_env.INSPECT_0, "feedback")
    assert out0.dtype == np.float32
    assert out0[64] == 0.75
    assert out0[65] == -0.5
    assert out0[66] == 1.0
    assert out0[67] == 0.0

    out1 = feedback_batch.encode(obs, branch_env.INSPECT_1, "feedback")
    assert out1[66] == 0.0
    assert out1[67] == 1.0

    for prev in (
        None,
        branch_env.SAVE,
        branch_env.RETURN,
        branch_env.ANSWER,
        branch_env.ABSTAIN,
        READ,
    ):
        out = feedback_batch.encode(obs, prev, "feedback")
        assert out[66] == 0.0
        assert out[67] == 0.0


def test_encode_validation():
    obs = np.zeros((feedback_batch.PACK_DIM,), dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown arm"):
        feedback_batch.encode(obs, None, "invalid")
    with pytest.raises(ValueError, match="Expected obs shape"):
        feedback_batch.encode(np.zeros((10,), dtype=np.float32), None, "hidden")
    with pytest.raises(ValueError, match="Unknown arm"):
        feedback_batch.training_batch("invalid")


def test_forced_batch_timing_masks_and_no_leakage():
    hidden = feedback_batch._build_forced_batch("hidden", seeds=DEV_SEEDS, delays=(1, 2))
    fb = feedback_batch._build_forced_batch("feedback", seeds=DEV_SEEDS, delays=(1, 2))

    # 2 seeds x 2 delays x 2 orders x 2 goals x 2 modes = 32 episodes
    assert hidden["obs"].shape == (32, feedback_batch.MAX_LEN, feedback_batch.PACK_DIM)
    assert fb["obs"].shape == (32, feedback_batch.MAX_LEN, feedback_batch.PACK_DIM)
    assert hidden["obs"].dtype == np.float32
    assert fb["obs"].dtype == np.float32

    # Same trajectories, targets, valid, reset, and keys across arms
    assert np.array_equal(hidden["actions"], fb["actions"])
    assert np.array_equal(hidden["valid"], fb["valid"])
    assert np.array_equal(hidden["reset"], fb["reset"])
    assert np.array_equal(hidden["keys"], fb["keys"])
    assert not np.any(hidden["reset"])

    # Only slots 66/67 may differ between hidden and feedback
    diff = np.abs(fb["obs"] - hidden["obs"])
    assert np.all(diff[:, :, :66] == 0.0)
    assert np.all(diff[:, :, 68:] == 0.0)

    # Forced episodes must have zero stability-mask selections
    sel = joint_batch.selection_mask(hidden["keys"], hidden["valid"])
    assert int(np.sum(np.asarray(sel))) == 0

    for i in range(32):
        assert hidden["keys"][i, 0] == feedback_batch.TASK_FORCED
        valid_idx = np.nonzero(hidden["valid"][i])[0]
        assert len(valid_idx) == 1
        final_t = int(valid_idx[0])

        # t=0 has no previous action
        assert fb["obs"][i, 0, 66] == 0.0
        assert fb["obs"][i, 0, 67] == 0.0

        # Target is ANSWER (clean, mode_idx=0) or ABSTAIN (conflict, mode_idx=1)
        mode_idx = int(hidden["keys"][i, 5])
        expected_target = branch_env.ANSWER if mode_idx == 0 else branch_env.ABSTAIN
        assert int(hidden["actions"][i, final_t]) == expected_target

        # Padded tail is exact zero
        if final_t + 1 < feedback_batch.MAX_LEN:
            assert np.all(fb["obs"][i, final_t + 1 :] == 0.0)

    # Clean/conflict pairs share final two obs under hidden, diverge in fork feedback
    for pair_idx in range(0, 32, 2):
        clean_i, conflict_i = pair_idx, pair_idx + 1
        final_t = int(np.nonzero(hidden["valid"][clean_i])[0][0])
        assert np.array_equal(
            hidden["obs"][clean_i, final_t - 1 : final_t + 1],
            hidden["obs"][conflict_i, final_t - 1 : final_t + 1],
        )
        # In feedback arm, fork step feedback differs between clean and conflict
        delay = int(hidden["keys"][clean_i, 2])
        fork_feedback_t = delay + 4  # obs index immediately after fork action
        assert not np.array_equal(
            fb["obs"][clean_i, fork_feedback_t, 66:68],
            fb["obs"][conflict_i, fork_feedback_t, 66:68],
        )


def test_training_batch_preserves_revision_and_encodes_memory(monkeypatch):
    def fake_joint_batch():
        obs = np.zeros((2, feedback_batch.MAX_LEN, feedback_batch.PACK_DIM), dtype=np.float32)
        obs[0, :3, 10] = 1.0  # revision
        obs[1, :4, 10] = 2.0  # memory
        obs[1, :4, 66] = 5.0  # should be cleared/overwritten by encode
        actions = np.zeros((2, feedback_batch.MAX_LEN), dtype=np.int32)
        actions[0, 0] = branch_env.INSPECT_0
        actions[1, 0] = branch_env.INSPECT_0
        actions[1, 1] = branch_env.INSPECT_1
        actions[1, 2] = READ
        valid = np.zeros((2, feedback_batch.MAX_LEN), dtype=bool)
        valid[0, :3] = True
        valid[1, :4] = True
        reset = np.zeros((2, feedback_batch.MAX_LEN), dtype=bool)
        keys = np.array(
            [
                [feedback_batch.TASK_REVISION, 0, 1, 0, 0, 0, 0],
                [feedback_batch.TASK_MEMORY, 0, 1, 0, 0, 0, 0],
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

    monkeypatch.setattr(joint_batch, "training_batch", fake_joint_batch)
    monkeypatch.setattr(feedback_batch, "DEFAULT_FORCED_SEEDS", DEV_SEEDS)
    monkeypatch.setattr(feedback_batch, "DEFAULT_FORCED_DELAYS", (1,))

    out_hidden = feedback_batch.training_batch("hidden")
    out_fb = feedback_batch.training_batch("feedback")

    # 2 base + (2 seeds x 1 delay x 2 orders x 2 goals x 2 modes = 16) = 18
    assert out_hidden["obs"].shape[0] == 18
    assert out_fb["obs"].shape[0] == 18

    # Revision row (0) unchanged across arms
    assert np.array_equal(out_hidden["obs"][0], out_fb["obs"][0])

    # Memory row (1) timing in feedback arm
    assert np.array_equal(out_fb["obs"][1, 0, 66:68], [0.0, 0.0])  # t=0: None
    assert np.array_equal(out_fb["obs"][1, 1, 66:68], [1.0, 0.0])  # after INSPECT_0
    assert np.array_equal(out_fb["obs"][1, 2, 66:68], [0.0, 1.0])  # after INSPECT_1
    assert np.array_equal(out_fb["obs"][1, 3, 66:68], [0.0, 0.0])  # after READ

    # Memory row (1) cleared in hidden arm
    assert np.all(out_hidden["obs"][1, :, 66:68] == 0.0)
