"""Tests for J555-reveal-batch."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import feedback_batch, reveal_batch
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1


def test_build_dev_seed_11_schema_and_values() -> None:
    batch = reveal_batch.build(seeds=(11,))

    assert set(batch.keys()) == {"obs", "actions", "valid", "target"}

    b = 1 * 2 * 2 * 3
    assert batch["obs"].shape == (b, 8, 78)
    assert batch["obs"].dtype == np.float32
    assert batch["actions"].shape == (b, 8)
    assert batch["actions"].dtype == np.int32
    assert batch["valid"].shape == (b, 8)
    assert batch["valid"].dtype == np.bool_
    assert batch["target"].shape == (b, 32)
    assert batch["target"].dtype == np.float32

    idx = 0
    for order in reveal_batch.ORDERS:
        for goal in reveal_batch.GOALS:
            side = 0 if (order == goal) else 1
            fork_action = INSPECT_0 if side == 0 else INSPECT_1
            for variant in reveal_batch.VARIANTS:
                obs = batch["obs"][idx]
                act = batch["actions"][idx]
                val = batch["valid"][idx]
                tgt = batch["target"][idx]

                # Target is preview0 - preview1 current vector contrast at t=1 and t=2.
                expected_tgt = obs[1, :32] - obs[2, :32]
                assert np.allclose(tgt, expected_tgt, atol=1e-7)
                assert np.linalg.norm(tgt) > 0.0

                # Action script and validity mask.
                if variant == "never":
                    assert val.tolist() == [True] * 5 + [False] * 3
                    assert act[:5].tolist() == [
                        INSPECT_0,
                        INSPECT_0,
                        INSPECT_0,
                        INSPECT_0,
                        ABSTAIN,
                    ]
                    assert act[5:].tolist() == [0, 0, 0]
                    assert np.all(obs[5:] == 0.0)
                else:
                    assert val.tolist() == [True] * 8
                    assert act.tolist() == [
                        INSPECT_0,
                        INSPECT_0,
                        INSPECT_0,
                        INSPECT_0,
                        fork_action,
                        INSPECT_0,
                        INSPECT_0,
                        ANSWER,
                    ]

                # J547 goal masking on slots 32:64 (delay=1 => reveal at t=4).
                goal_slices = obs[:, 32:64]
                if variant == "early":
                    assert np.all(np.linalg.norm(goal_slices, axis=1) > 0.0)
                elif variant == "late":
                    assert np.all(goal_slices[:4] == 0.0)
                    assert np.all(np.linalg.norm(goal_slices[4:], axis=1) > 0.0)
                elif variant == "never":
                    assert np.all(goal_slices == 0.0)

                # J547 executed-action feedback on slots 66/67.
                slot0 = feedback_batch.FEEDBACK_SLOT_0
                slot1 = feedback_batch.FEEDBACK_SLOT_1
                assert obs[0, slot0] == 0.0 and obs[0, slot1] == 0.0
                for t in range(1, 5):
                    assert obs[t, slot0] == 1.0 and obs[t, slot1] == 0.0
                if variant != "never":
                    if side == 0:
                        assert obs[5, slot0] == 1.0 and obs[5, slot1] == 0.0
                    else:
                        assert obs[5, slot0] == 0.0 and obs[5, slot1] == 1.0

                idx += 1


def test_build_default_768_shape() -> None:
    batch = reveal_batch.build()
    assert batch["obs"].shape == (768, 8, 78)
    assert batch["actions"].shape == (768, 8)
    assert batch["valid"].shape == (768, 8)
    assert batch["target"].shape == (768, 32)


def test_build_empty_seeds_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        reveal_batch.build(seeds=())
