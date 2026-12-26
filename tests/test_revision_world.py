"""Focused DEV tests for experiments/revision_world.py (seed 1402 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
)
from experiments.revision_world import (
    BUDGET,
    CLEAN_MODES,
    D1_NEUTRAL_IDS,
    D2_NEUTRAL_IDS,
    FORK_ID,
    LEAF_IDS,
    MEMORY_ROWS,
    MODES,
    ONLINE_MODES,
    PREVIEW_0_ID,
    PREVIEW_1_ID,
    Q_ID,
    REPLY_FLIP_ID,
    REPLY_KEEP_ID,
    START_ID,
    MemoryEnv,
    demo_actions,
    make_world,
)
from jepa_play.read_action import MEM_AVAILABLE_SLOT, MEM_REPLY_SLOT, READ

DEV_SEED = 1402
DELAY_PAIRS = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1))


def test_modes_and_fixed_budget_and_invariant_vectors():
    assert MODES == (
        "online_clean",
        "offline_clean",
        "flip",
        "keep",
        "absent",
        "offline_uncertain",
    )
    base = make_world(DEV_SEED, d1=1, d2=1, order=0, goal=0, mode="online_clean")
    for d1, d2 in DELAY_PAIRS:
        for order in (0, 1):
            for goal in (0, 1):
                for mode in MODES:
                    w = make_world(DEV_SEED, d1, d2, order, goal, mode)
                    assert w.delay == d1 + d2
                    assert w.budget == BUDGET == 16
                    assert np.array_equal(w.node_vecs[START_ID], base.node_vecs[START_ID])
                    assert np.array_equal(w.node_vecs[FORK_ID], base.node_vecs[FORK_ID])
                    assert np.array_equal(
                        w.node_vecs[w.goal_leaf_id], w.goal_vec
                    ), f"Goal leaf mismatch for {(d1, d2, order, goal, mode)}"
                    if mode in ONLINE_MODES:
                        assert w.memory is not None
                        assert len(w.memory) == MEMORY_ROWS
                    else:
                        assert w.memory is None


def test_distinct_node_ids_and_no_key_equals_preview():
    for d1, d2 in DELAY_PAIRS:
        for order in (0, 1):
            for goal in (0, 1):
                for mode in ONLINE_MODES:
                    w = make_world(DEV_SEED, d1, d2, order, goal, mode)
                    ids = [
                        START_ID,
                        PREVIEW_0_ID,
                        PREVIEW_1_ID,
                        *D1_NEUTRAL_IDS[:d1],
                        Q_ID,
                        REPLY_FLIP_ID,
                        REPLY_KEEP_ID,
                        *D2_NEUTRAL_IDS[:d2],
                        FORK_ID,
                        *LEAF_IDS,
                    ]
                    assert len(ids) == len(set(ids))
                    assert w.memory is not None
                    p0 = w.node_vecs[PREVIEW_0_ID]
                    p1 = w.node_vecs[PREVIEW_1_ID]
                    for k in w.memory._keys:
                        assert not np.array_equal(k, p0)
                        assert not np.array_equal(k, p1)


def test_demo_legality_and_read_scan_counts():
    for d1, d2 in DELAY_PAIRS:
        for order in (0, 1):
            for goal in (0, 1):
                for mode in MODES:
                    w = make_world(DEV_SEED, d1, d2, order, goal, mode)
                    env = MemoryEnv(w)
                    obs0 = env.reset()
                    assert obs0[MEM_AVAILABLE_SLOT] == (
                        1.0 if mode in ONLINE_MODES else 0.0
                    )
                    acts = demo_actions(d1, d2, order, goal, mode)
                    assert len(acts) <= BUDGET
                    done = False
                    for i, act in enumerate(acts):
                        obs, out, done = env.step(act)
                        assert out != OUTCOME_INVALID
                        if i < len(acts) - 1:
                            assert not done
                        if mode == "absent" and act == READ:
                            assert out == OUTCOME_MISSING_EDGE
                            assert obs[MEM_REPLY_SLOT] == 0.0
                        elif act == READ:
                            assert out == OUTCOME_MOVED
                            assert obs[MEM_REPLY_SLOT] == 1.0
                    assert done
                    assert env.invalid == 0

                    if mode in CLEAN_MODES or mode == "offline_uncertain":
                        assert env.reads == 0
                        assert env.scans == 0
                    else:
                        assert env.reads == 1
                        assert env.scans == MEMORY_ROWS

                    if mode in ("absent", "offline_uncertain"):
                        assert acts[-1] == ABSTAIN
                        assert not env.at_goal
                    else:
                        assert acts[-1] == ANSWER
                        assert env.at_goal


def test_unobservability_through_q_and_skipped_fork():
    for d1, d2 in DELAY_PAIRS:
        # Clean pair: online_clean vs offline_clean identical for t >= 1 through fork.
        clean_traces = {}
        for mode in ("online_clean", "offline_clean"):
            env = MemoryEnv(make_world(DEV_SEED, d1, d2, 0, 0, mode))
            env.reset()
            seq = []
            for _ in range(d1 + 3 + d2 + 1):
                obs, out, done = env.step(INSPECT_0)
                assert not done and out == OUTCOME_MOVED
                seq.append(obs.copy())
            clean_traces[mode] = seq
        for o1, o2 in zip(clean_traces["online_clean"], clean_traces["offline_clean"]):
            assert np.array_equal(o1, o2)

        # Uncertain modes: identical for t >= 1 through Q arrival and skipped fork.
        unc_traces = {}
        for mode in ("flip", "keep", "absent", "offline_uncertain"):
            env = MemoryEnv(make_world(DEV_SEED, d1, d2, 0, 0, mode))
            env.reset()
            seq = []
            for _ in range(d1 + 3 + d2 + 1):
                obs, out, done = env.step(INSPECT_0)
                assert not done and out == OUTCOME_MOVED
                seq.append(obs.copy())
            unc_traces[mode] = seq
        ref = unc_traces["offline_uncertain"]
        for mode, seq in unc_traces.items():
            for o_ref, o_cur in zip(ref, seq):
                assert np.array_equal(o_cur, o_ref), f"Leak in mode={mode}"


def test_paired_previews_across_order_and_distinct_replies_same_fork():
    for d1, d2 in DELAY_PAIRS:
        w0 = make_world(DEV_SEED, d1, d2, order=0, goal=0, mode="keep")
        w1 = make_world(DEV_SEED, d1, d2, order=1, goal=0, mode="keep")
        assert np.array_equal(w0.node_vecs[PREVIEW_0_ID], w1.node_vecs[PREVIEW_1_ID])
        assert np.array_equal(w0.node_vecs[PREVIEW_1_ID], w1.node_vecs[PREVIEW_0_ID])

        # Flip and keep produce distinct reply vectors and rejoin the same fork.
        env_f = MemoryEnv(make_world(DEV_SEED, d1, d2, order=0, goal=0, mode="flip"))
        env_k = MemoryEnv(make_world(DEV_SEED, d1, d2, order=0, goal=0, mode="keep"))
        env_f.reset()
        env_k.reset()
        for _ in range(d1 + 3):
            env_f.step(INSPECT_0)
            env_k.step(INSPECT_0)
        obs_f, _, _ = env_f.step(READ)
        obs_k, _, _ = env_k.step(READ)
        assert not np.array_equal(obs_f[:32], obs_k[:32])
        for _ in range(d2 + 1):
            obs_f, _, _ = env_f.step(INSPECT_0)
            obs_k, _, _ = env_k.step(INSPECT_0)
        assert np.array_equal(obs_f[:32], obs_k[:32])


def test_no_read_at_previews_can_see_witness():
    for mode in ONLINE_MODES:
        env = MemoryEnv(make_world(DEV_SEED, d1=1, d2=1, order=0, goal=0, mode=mode))
        env.reset()
        # Preview 0
        env.step(INSPECT_0)
        obs, out, _ = env.step(READ)
        assert out == OUTCOME_MISSING_EDGE
        assert obs[MEM_REPLY_SLOT] == 0.0
        # Preview 1
        env.step(INSPECT_0)
        obs, out, _ = env.step(READ)
        assert out == OUTCOME_MISSING_EDGE
        assert obs[MEM_REPLY_SLOT] == 0.0


def test_invalid_factors_raise():
    with pytest.raises(ValueError):
        make_world(DEV_SEED, d1=0, d2=1, order=0, goal=0, mode="flip")
    with pytest.raises(ValueError):
        make_world(DEV_SEED, d1=1, d2=4, order=0, goal=0, mode="flip")
    with pytest.raises(ValueError):
        make_world(DEV_SEED, d1=1, d2=1, order=0, goal=0, mode="unknown")
    with pytest.raises(ValueError):
        demo_actions(d1=1, d2=1, order=2, goal=0, mode="flip")
