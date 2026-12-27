"""Tests for J491-budget-view pure experimental encoder."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_clock, branch_env, budget_view, feedback_batch, memory_world, revise_world, revisit_world


def test_encode_preserves_other_slots_and_sets_budget_slot():
    base = np.zeros(budget_view.PACK_DIM, dtype=np.float32)
    base[:32] = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    base[32:64] = np.linspace(0.5, -0.5, 32, dtype=np.float32)
    base[64] = 0.25
    base[65] = 0.75
    base[70] = 1.0

    out = budget_view.encode(base, branch_env.INSPECT_0, remaining=12)

    assert out.shape == (budget_view.PACK_DIM,)
    assert out.dtype == np.float32
    assert out is not base
    assert out[budget_view.BUDGET_SLOT] == pytest.approx(12.0 / 16.0)
    assert out[feedback_batch.FEEDBACK_SLOT_0] == 1.0
    assert out[feedback_batch.FEEDBACK_SLOT_1] == 0.0

    # All non-budget, non-feedback slots are preserved identically.
    keep = np.ones(budget_view.PACK_DIM, dtype=bool)
    keep[budget_view.BUDGET_SLOT] = False
    keep[feedback_batch.FEEDBACK_SLOT_0] = False
    keep[feedback_batch.FEEDBACK_SLOT_1] = False
    np.testing.assert_array_equal(out[keep], base[keep])


def test_encode_path_dependent_feedback():
    base = np.zeros(budget_view.PACK_DIM, dtype=np.float32)

    out_none = budget_view.encode(base, None, remaining=8)
    assert out_none[feedback_batch.FEEDBACK_SLOT_0] == 0.0
    assert out_none[feedback_batch.FEEDBACK_SLOT_1] == 0.0
    assert out_none[budget_view.BUDGET_SLOT] == pytest.approx(8.0 / 16.0)

    out_0 = budget_view.encode(base, branch_env.INSPECT_0, remaining=7)
    assert out_0[feedback_batch.FEEDBACK_SLOT_0] == 1.0
    assert out_0[feedback_batch.FEEDBACK_SLOT_1] == 0.0
    assert out_0[budget_view.BUDGET_SLOT] == pytest.approx(7.0 / 16.0)

    out_1 = budget_view.encode(base, branch_env.INSPECT_1, remaining=6)
    assert out_1[feedback_batch.FEEDBACK_SLOT_0] == 0.0
    assert out_1[feedback_batch.FEEDBACK_SLOT_1] == 1.0
    assert out_1[budget_view.BUDGET_SLOT] == pytest.approx(6.0 / 16.0)

    out_other = budget_view.encode(base, branch_env.SAVE, remaining=5)
    assert out_other[feedback_batch.FEEDBACK_SLOT_0] == 0.0
    assert out_other[feedback_batch.FEEDBACK_SLOT_1] == 0.0
    assert out_other[budget_view.BUDGET_SLOT] == pytest.approx(5.0 / 16.0)


@pytest.mark.parametrize("bad_remaining", [0, -1, True, False, 1.5, "5"])
def test_encode_rejects_invalid_remaining(bad_remaining):
    base = np.zeros(budget_view.PACK_DIM, dtype=np.float32)
    with pytest.raises(ValueError):
        budget_view.encode(base, None, bad_remaining)


def test_encode_refuses_to_overwrite_nonzero_budget_slot():
    base = np.zeros(budget_view.PACK_DIM, dtype=np.float32)
    base[budget_view.BUDGET_SLOT] = 0.5
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        budget_view.encode(base, None, remaining=4)


def test_slot_77_zero_on_real_revise_and_revisit_routes_and_distinguishes_collision():
    # Synthetic DEV seed=1402, n=1, delay=1, side=0
    rev_world = next(
        w
        for (i, d, s, kind), w in revise_world.cases(1402, 1, (1,))
        if d == 1 and s == 0 and kind == revise_world.KIND_SWITCH
    )
    rev_env = branch_env.BranchEnv(
        rev_world,
        max_ops=revise_world.budget_for_delay(1),
        extra_forks=frozenset({revise_world.fork_node_for_delay(1)}),
    )
    rev_obs = rev_env.reset()
    rev_acts = revise_world.expert_actions(1, 0, revise_world.KIND_SWITCH)

    raw_rev_seq = []
    bud_rev_seq = []
    for t, a in enumerate(rev_acts):
        packed = branch_clock.pack(rev_obs)
        assert packed[budget_view.BUDGET_SLOT] == 0.0
        prev = None if t == 0 else rev_acts[t - 1]
        rem = revise_world.budget_for_delay(1) - t
        raw_rev_seq.append(feedback_batch.encode(packed, prev, "feedback"))
        bud_rev_seq.append(budget_view.encode(packed, prev, rem))
        rev_obs, _out, _done = rev_env.step(a)

    # Revisit branch_hit counterpart (offline: memory=None)
    revis_world = next(
        w
        for (i, d, s, mode), w in revisit_world.cases(1402, 1, (1,))
        if d == 1 and s == 0 and mode == "branch_hit"
    )
    from dataclasses import replace

    revis_world = replace(revis_world, memory=None)
    revis_env = memory_world.MemoryEnv(revis_world)
    revis_obs = revis_env.reset()

    from experiments import revisit_score

    revis_acts = revisit_score.expected_route(1, 0, "branch_hit")
    raw_revis_seq = []
    bud_revis_seq = []
    for t, a in enumerate(revis_acts):
        assert revis_obs[budget_view.BUDGET_SLOT] == 0.0
        prev = None if t == 0 else revis_acts[t - 1]
        rem = revisit_world.budget_for_delay(1) - t
        raw_revis_seq.append(feedback_batch.encode(revis_obs, prev, "feedback"))
        bud_revis_seq.append(budget_view.encode(revis_obs, prev, rem))
        revis_obs, _out, _done = revis_env.step(a)

    # Verify both routes reached valid terminal state and mismatch is at t = d + 4 = 5.
    mismatch_t = 1 + 4
    assert list(rev_acts[:mismatch_t]) == list(revis_acts[:mismatch_t])
    assert rev_acts[mismatch_t] == branch_env.RETURN
    assert revis_acts[mismatch_t] == branch_env.INSPECT_0

    # Budget view distinguishes the prefix at every step including mismatch_t.
    for t in range(mismatch_t + 1):
        assert bud_rev_seq[t][budget_view.BUDGET_SLOT] != bud_revis_seq[t][budget_view.BUDGET_SLOT]
        # Original feedback slots and all other features are preserved.
        np.testing.assert_array_equal(bud_rev_seq[t][:budget_view.BUDGET_SLOT], raw_rev_seq[t][:budget_view.BUDGET_SLOT])
        np.testing.assert_array_equal(bud_revis_seq[t][:budget_view.BUDGET_SLOT], raw_revis_seq[t][:budget_view.BUDGET_SLOT])
