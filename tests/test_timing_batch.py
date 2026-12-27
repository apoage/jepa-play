"""Tests for experiments.timing_batch (J640)."""

from __future__ import annotations

import numpy as np

from experiments import branch_env, memory_replay, memory_world, timing_batch

FEEDBACK_SLOT_0 = 66
FEEDBACK_SLOT_1 = 67
GOAL_START = 32
GOAL_END = 64


def test_build_shapes_dtypes_and_padding() -> None:
    seeds = (640000, 640001)
    batch = timing_batch.build(seeds=seeds)

    expected_b = len(seeds) * 2 * 2 * 2 * len(memory_world.MODES) * 2
    assert set(batch.keys()) == {"obs", "actions", "valid"}
    assert batch["obs"].shape == (expected_b, 12, 78)
    assert batch["obs"].dtype == np.float32
    assert batch["actions"].shape == (expected_b, 12)
    assert batch["actions"].dtype == np.int32
    assert batch["valid"].shape == (expected_b, 12)
    assert batch["valid"].dtype == bool

    # Padding must be strictly zero.
    pad = ~batch["valid"]
    assert np.all(batch["obs"][pad] == 0.0)
    assert np.all(batch["actions"][pad] == 0)

    # Every valid action must be a valid MemoryEnv action id in 0..6.
    valid_acts = batch["actions"][batch["valid"]]
    assert np.all((valid_acts >= 0) & (valid_acts <= 6))


def test_paired_goals_feedback_and_no_goal_leakage() -> None:
    batch = timing_batch.build(seeds=(640000,))
    obs = batch["obs"]
    actions = batch["actions"]
    valid = batch["valid"]

    # Default ordering: delays (1,2), orders (0,1), goals (0,1), modes (7), variants ("early","late").
    assert obs.shape[0] == 2 * 2 * 2 * len(memory_world.MODES) * 2

    idx = 0
    for delay in (1, 2):
        reveal_step = delay + 3
        for order in (0, 1):
            for goal in (0, 1):
                for mode in memory_world.MODES:
                    early_idx = idx
                    late_idx = idx + 1
                    idx += 2

                    # Paired early/late targets and valid masks must match exactly.
                    assert np.array_equal(valid[early_idx], valid[late_idx])
                    assert np.array_equal(actions[early_idx], actions[late_idx])

                    t_len = int(np.sum(valid[early_idx]))
                    assert t_len > reveal_step

                    # On late, goal slots [32:64] must be all zero for t < delay + 3.
                    assert np.all(obs[late_idx, :reveal_step, GOAL_START:GOAL_END] == 0.0)
                    # On early, goal slots [32:64] must be populated throughout valid steps.
                    assert np.all(np.any(obs[early_idx, :t_len, GOAL_START:GOAL_END] != 0.0, axis=1))
                    # On late, goal slots [32:64] must match early starting at delay + 3.
                    assert np.array_equal(
                        obs[late_idx, reveal_step:t_len, GOAL_START:GOAL_END],
                        obs[early_idx, reveal_step:t_len, GOAL_START:GOAL_END],
                    )

                    # Previous executed action feedback in slots 66/67.
                    for ep_idx in (early_idx, late_idx):
                        assert obs[ep_idx, 0, FEEDBACK_SLOT_0] == 0.0
                        assert obs[ep_idx, 0, FEEDBACK_SLOT_1] == 0.0
                        for t in range(1, t_len):
                            prev = int(actions[ep_idx, t - 1])
                            expected_0 = 1.0 if prev == branch_env.INSPECT_0 else 0.0
                            expected_1 = 1.0 if prev == branch_env.INSPECT_1 else 0.0
                            assert obs[ep_idx, t, FEEDBACK_SLOT_0] == expected_0
                            assert obs[ep_idx, t, FEEDBACK_SLOT_1] == expected_1

                    # Re-verify replay success.
                    ep_actions = [int(a) for a in actions[early_idx, :t_len]]
                    replayed = memory_replay.replay_episode(delay, order, goal, mode, ep_actions)
                    assert replayed["success"] is True


def test_default_batch_size_3584() -> None:
    batch = timing_batch.build()
    assert batch["obs"].shape == (3584, 12, 78)
    assert batch["actions"].shape == (3584, 12)
    assert batch["valid"].shape == (3584, 12)
