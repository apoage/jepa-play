"""Tests for J571-vector-batch (DEV seeds 11..13 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import feedback_batch, reveal_batch, vector_batch
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1

DEV_SEEDS = (11, 12, 13)


def test_schema_and_d1_parity_to_reveal_batch() -> None:
    vb = vector_batch.build(seeds=DEV_SEEDS)
    rb = reveal_batch.build(seeds=DEV_SEEDS)

    assert set(vb.keys()) == {"obs", "actions", "valid"}

    b = len(DEV_SEEDS) * 2 * 2 * 2 * 3
    assert vb["obs"].shape == (b, 9, 78)
    assert vb["obs"].dtype == np.float32
    assert vb["actions"].shape == (b, 9)
    assert vb["actions"].dtype == np.int32
    assert vb["valid"].shape == (b, 9)
    assert vb["valid"].dtype == np.bool_

    per_delay = 2 * 2 * 3
    for s_idx in range(len(DEV_SEEDS)):
        v_start = s_idx * 2 * per_delay
        r_start = s_idx * per_delay
        v_obs = vb["obs"][v_start : v_start + per_delay]
        v_act = vb["actions"][v_start : v_start + per_delay]
        v_val = vb["valid"][v_start : v_start + per_delay]

        r_obs = rb["obs"][r_start : r_start + per_delay]
        r_act = rb["actions"][r_start : r_start + per_delay]
        r_val = rb["valid"][r_start : r_start + per_delay]

        assert np.array_equal(v_obs[:, :8, :], r_obs)
        assert np.array_equal(v_act[:, :8], r_act)
        assert np.array_equal(v_val[:, :8], r_val)
        assert np.all(v_obs[:, 8, :] == 0.0)
        assert np.all(v_act[:, 8] == 0)
        assert np.all(~v_val[:, 8])


def test_d2_timing_and_no_pre_reveal_goal_leakage() -> None:
    vb = vector_batch.build(seeds=DEV_SEEDS)
    slot0 = feedback_batch.FEEDBACK_SLOT_0
    slot1 = feedback_batch.FEEDBACK_SLOT_1

    idx = 0
    for _seed in DEV_SEEDS:
        for delay in vector_batch.DELAYS:
            fork_t = delay + 3
            for order in vector_batch.ORDERS:
                for goal in vector_batch.GOALS:
                    side = 0 if (order == goal) else 1
                    fork_action = INSPECT_0 if side == 0 else INSPECT_1
                    for variant in vector_batch.VARIANTS:
                        obs = vb["obs"][idx]
                        act = vb["actions"][idx]
                        val = vb["valid"][idx]

                        # Action script, validity mask, and padding.
                        prefix = [INSPECT_0] * fork_t
                        if variant == "never":
                            exp_act = prefix + [ABSTAIN]
                            exp_len = fork_t + 1
                        else:
                            exp_act = prefix + [fork_action, INSPECT_0, INSPECT_0, ANSWER]
                            exp_len = fork_t + 4

                        assert val[:exp_len].all()
                        assert not val[exp_len:].any()
                        assert act[:exp_len].tolist() == exp_act
                        assert np.all(act[exp_len:] == 0)
                        assert np.all(obs[exp_len:] == 0.0)

                        # Goal masking on slots 32:64 with no pre-reveal leakage.
                        goal_slices = obs[:, 32:64]
                        if variant == "early":
                            assert np.all(np.linalg.norm(goal_slices[:exp_len], axis=1) > 0.0)
                        elif variant == "late":
                            assert np.all(goal_slices[:fork_t] == 0.0)
                            assert np.all(
                                np.linalg.norm(goal_slices[fork_t:exp_len], axis=1) > 0.0
                            )
                        elif variant == "never":
                            assert np.all(goal_slices == 0.0)

                        # Executed-action feedback on slots 66/67.
                        assert obs[0, slot0] == 0.0 and obs[0, slot1] == 0.0
                        for t in range(1, fork_t + 1):
                            assert obs[t, slot0] == 1.0 and obs[t, slot1] == 0.0
                        if variant != "never":
                            if side == 0:
                                assert obs[fork_t + 1, slot0] == 1.0
                                assert obs[fork_t + 1, slot1] == 0.0
                            else:
                                assert obs[fork_t + 1, slot0] == 0.0
                                assert obs[fork_t + 1, slot1] == 1.0

                        idx += 1


def test_build_empty_seeds_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        vector_batch.build(seeds=())
