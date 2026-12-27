"""CPU tests for experiments.investigate_batch (J479-investigate-batch)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import combination_batch, feedback_batch, investigate_batch, revisit_score
from experiments.branch_env import ABSTAIN, INSPECT_0, INSPECT_1, RETURN


def test_training_batch_dev_shapes_keys_and_base_preservation():
    seed = 1402
    n = 1
    batch = investigate_batch.training_batch(seed=seed, n=n)
    base = combination_batch.training_batch("mixed")

    expected_new = n * 2 * 2 * 4  # 16 rows
    expected_total = 3200 + expected_new

    assert set(batch.keys()) == {"obs", "actions", "valid", "reset", "keys"}
    assert batch["obs"].shape == (expected_total, 13, 78)
    assert batch["actions"].shape == (expected_total, 13)
    assert batch["valid"].shape == (expected_total, 13)
    assert batch["reset"].shape == (expected_total, 13)
    assert batch["keys"].shape == (expected_total, 7)

    assert batch["obs"].dtype == np.float32
    assert batch["actions"].dtype == np.int32
    assert batch["valid"].dtype == np.bool_
    assert batch["reset"].dtype == np.bool_
    assert batch["keys"].dtype == np.int32

    # First 3200 rows untouched except one padded zero step at t=12.
    np.testing.assert_array_equal(batch["obs"][:3200, :12, :], base["obs"][:3200])
    np.testing.assert_array_equal(batch["actions"][:3200, :12], base["actions"][:3200])
    np.testing.assert_array_equal(batch["valid"][:3200, :12], base["valid"][:3200])
    np.testing.assert_array_equal(batch["reset"][:3200, :12], base["reset"][:3200])
    np.testing.assert_array_equal(batch["keys"][:3200], base["keys"][:3200])

    assert np.all(batch["obs"][:3200, 12, :] == 0.0)
    assert np.all(batch["actions"][:3200, 12] == 0)
    assert not np.any(batch["valid"][:3200, 12])
    assert not np.any(batch["reset"][:3200, 12])

    # New rows: keys, valid mask, reset=False, feedback slots.
    new_obs = batch["obs"][3200:]
    new_act = batch["actions"][3200:]
    new_val = batch["valid"][3200:]
    new_rst = batch["reset"][3200:]
    new_keys = batch["keys"][3200:]

    assert not np.any(new_rst)
    modes = ("branch_hit", "branch_miss", "bridge_hit", "bridge_miss")

    expected_keys = []
    for i in range(n):
        for d in (1, 2):
            for s in (0, 1):
                for mode_idx in range(4):
                    expected_keys.append((0, 3000 + i, d, s, 30 + mode_idx, 0, 0))
    np.testing.assert_array_equal(new_keys, np.asarray(expected_keys, dtype=np.int32))

    slot0 = feedback_batch.FEEDBACK_SLOT_0
    slot1 = feedback_batch.FEEDBACK_SLOT_1

    for row_idx in range(expected_new):
        task, idx, d, s, mode_code, z1, z2 = (int(x) for x in new_keys[row_idx])
        assert (task, z1, z2) == (0, 0, 0)
        mode = modes[mode_code - 30]
        route = revisit_score.expected_route(d, s, mode)
        ep_len = len(route)

        assert ep_len <= 13
        assert np.all(new_val[row_idx, :ep_len])
        assert not np.any(new_val[row_idx, ep_len:])
        np.testing.assert_array_equal(
            new_act[row_idx, :ep_len], np.asarray(route, dtype=np.int32)
        )
        assert np.all(new_act[row_idx, ep_len:] == 0)
        assert np.all(new_obs[row_idx, ep_len:, :] == 0.0)

        # Executed-action feedback slots 66/67
        assert new_obs[row_idx, 0, slot0] == 0.0
        assert new_obs[row_idx, 0, slot1] == 0.0
        for t in range(1, ep_len):
            prev = route[t - 1]
            expected_s0 = 1.0 if prev == INSPECT_0 else 0.0
            expected_s1 = 1.0 if prev == INSPECT_1 else 0.0
            assert new_obs[row_idx, t, slot0] == expected_s0
            assert new_obs[row_idx, t, slot1] == expected_s1


def test_dev_new_rows_witness_collision_and_opposing_labels():
    batch = investigate_batch.training_batch(seed=1402, n=1)
    new_obs = batch["obs"][3200:]
    new_act = batch["actions"][3200:]
    new_keys = batch["keys"][3200:]

    witness_checked = 0
    for row_idx in range(new_keys.shape[0]):
        d = int(new_keys[row_idx, 2])
        mode_code = int(new_keys[row_idx, 4])
        if mode_code == 33:  # bridge_miss
            t1 = d + 5
            t2 = d + 10
            b1 = np.ascontiguousarray(new_obs[row_idx, t1], dtype=np.float32).tobytes()
            b2 = np.ascontiguousarray(new_obs[row_idx, t2], dtype=np.float32).tobytes()
            assert b1 == b2, f"Witness collision failed for row {row_idx} (d={d})"
            assert int(new_act[row_idx, t1]) == RETURN
            assert int(new_act[row_idx, t2]) == ABSTAIN
            assert int(new_act[row_idx, t1]) != int(new_act[row_idx, t2])
            witness_checked += 1

    assert witness_checked == 4  # delays (1, 2) x sides (0, 1)
