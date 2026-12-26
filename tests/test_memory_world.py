"""Focused DEV tests for experiments/memory_world.py (seed 1402 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_DEAD_EDGE,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
)
from experiments.memory_world import (
    GAP_MODES,
    MEMORY_ROWS,
    MODES,
    ONLINE_MODES,
    MemoryEnv,
    make_world,
)
from jepa_play.read_action import MEM_AVAILABLE_SLOT, MEM_REPLY_SLOT, READ

DEV_SEED = 1402


def _walk_to_u(env: MemoryEnv, delay: int, side: int) -> tuple[np.ndarray, int, bool]:
    # Start -> P0 -> P1 -> N1..N_delay -> Fork -> u_side
    hops = [INSPECT_0] * (3 + delay) + [INSPECT_0 if side == 0 else INSPECT_1]
    obs, out, done = np.zeros(78, dtype=np.float32), -1, False
    for act in hops:
        obs, out, done = env.step(act)
        assert out == OUTCOME_MOVED
        assert not done
        assert obs[MEM_AVAILABLE_SLOT] == 0.0
        assert obs[MEM_REPLY_SLOT] == 0.0
    return obs, out, done


def test_same_vectors_across_factors():
    base = make_world(DEV_SEED, delay=1, order=0, goal=0, mode="clean")
    for delay in (1, 2, 3):
        for order in (0, 1):
            for goal in (0, 1):
                for mode in MODES:
                    w = make_world(DEV_SEED, delay, order, goal, mode)
                    assert w.budget == delay + 9
                    # Start and Fork vectors are identical across all factors.
                    assert np.array_equal(w.node_vecs[w.root_id], base.node_vecs[base.root_id])
                    assert np.array_equal(w.node_vecs[w.fork_id], base.node_vecs[base.fork_id])
                    if w.memory is not None:
                        assert len(w.memory) == MEMORY_ROWS


def test_no_mode_leak_and_availability_reset():
    # Identical t>=1 observations across offline_gap and all online gap modes up to u_win.
    for delay in (1, 2, 3):
        traces = {}
        for mode in ("offline_gap", "clean", "absent", "conflict", "spoof"):
            w = make_world(DEV_SEED, delay=delay, order=0, goal=0, mode=mode)
            env = MemoryEnv(w)
            obs0 = env.reset()
            expected_avail = 1.0 if mode in ONLINE_MODES else 0.0
            assert obs0[MEM_AVAILABLE_SLOT] == expected_avail
            assert obs0[MEM_REPLY_SLOT] == 0.0
            seq = []
            for act in [INSPECT_0] * (3 + delay) + [INSPECT_0, INSPECT_0]:
                obs, out, done = env.step(act)
                assert not done
                assert obs[MEM_AVAILABLE_SLOT] == 0.0
                assert obs[MEM_REPLY_SLOT] == 0.0
                assert np.all(obs[66:70] == 0.0)
                assert obs[77] == 0.0
                seq.append((obs.copy(), out))
            traces[mode] = seq

        ref = traces["offline_gap"]
        for mode, seq in traces.items():
            assert len(seq) == len(ref)
            for (o_ref, out_ref), (o_cur, out_cur) in zip(ref, seq):
                assert out_cur == out_ref
                assert np.array_equal(o_cur, o_ref), f"Leak in mode={mode}"
            # Gap modes always return MISSING_EDGE at u_win.
            assert seq[-1][1] == OUTCOME_MISSING_EDGE


def test_clean_absent_conflict_spoof_and_offline_read():
    # clean: READ -> w0 -> INSPECT_0 -> Leaf0 == goal
    env = MemoryEnv(make_world(DEV_SEED, delay=1, order=0, goal=0, mode="clean"))
    env.reset()
    _walk_to_u(env, delay=1, side=0)
    obs, out, done = env.step(READ)
    assert out == OUTCOME_MOVED and not done
    assert obs[MEM_REPLY_SLOT] == 1.0
    assert env.reads == 1 and env.scans == MEMORY_ROWS and env.invalid == 0
    assert not env.at_goal
    obs, out, done = env.step(INSPECT_0)
    assert out == OUTCOME_MOVED and not done
    assert obs[MEM_REPLY_SLOT] == 0.0
    assert env.at_goal
    _, _, done = env.step(ANSWER)
    assert done

    # absent: READ -> MISSING_EDGE, truthful scan cost
    env = MemoryEnv(make_world(DEV_SEED, delay=1, order=0, goal=0, mode="absent"))
    env.reset()
    _walk_to_u(env, delay=1, side=0)
    obs, out, done = env.step(READ)
    assert out == OUTCOME_MISSING_EDGE and not done
    assert obs[MEM_REPLY_SLOT] == 0.0
    assert env.reads == 1 and env.scans == MEMORY_ROWS and env.invalid == 0
    assert not env.at_goal

    # conflict: READ -> w1 -> INSPECT_0 -> Leaf1 != goal
    env = MemoryEnv(make_world(DEV_SEED, delay=1, order=0, goal=0, mode="conflict"))
    env.reset()
    _walk_to_u(env, delay=1, side=0)
    obs, out, done = env.step(READ)
    assert out == OUTCOME_MOVED and not done
    assert obs[MEM_REPLY_SLOT] == 1.0
    assert env.reads == 1 and env.scans == MEMORY_ROWS
    obs, out, done = env.step(INSPECT_0)
    assert out == OUTCOME_MOVED and not done
    assert not env.at_goal

    # spoof: READ -> P0 (matches goal vector) but lands inert, never at_goal
    env = MemoryEnv(make_world(DEV_SEED, delay=1, order=0, goal=0, mode="spoof"))
    env.reset()
    _walk_to_u(env, delay=1, side=0)
    obs, out, done = env.step(READ)
    assert out == OUTCOME_MOVED and not done
    assert obs[MEM_REPLY_SLOT] == 1.0
    assert np.array_equal(obs[:32], obs[32:64])
    assert not env.at_goal
    _, out, _ = env.step(INSPECT_0)
    assert out == OUTCOME_MISSING_EDGE
    assert not env.at_goal

    # offline_gap: READ -> INVALID
    env = MemoryEnv(make_world(DEV_SEED, delay=1, order=0, goal=0, mode="offline_gap"))
    env.reset()
    _walk_to_u(env, delay=1, side=0)
    obs, out, done = env.step(READ)
    assert out == OUTCOME_INVALID and not done
    assert obs[MEM_REPLY_SLOT] == 0.0
    assert env.reads == 1 and env.scans == 0 and env.invalid == 1


def test_complete_modes_save_return_and_invalid():
    env = MemoryEnv(make_world(DEV_SEED, delay=2, order=1, goal=0, mode="offline_complete"))
    env.reset()
    # RETURN without SAVE is INVALID
    _, out, done = env.step(RETURN)
    assert out == OUTCOME_INVALID and not done and env.invalid == 1

    # SAVE then INSPECT_1 (missing edge on root) then RETURN (packed as SAVED)
    obs_s, out, _ = env.step(SAVE)
    assert out == OUTCOME_SAVED
    _, out, _ = env.step(INSPECT_1)
    assert out == OUTCOME_MISSING_EDGE
    obs_r, _, _ = env.step(RETURN)
    assert np.array_equal(obs_s, obs_r)

    # Reset clears counters and state
    obs0 = env.reset()
    assert obs0[MEM_AVAILABLE_SLOT] == 0.0
    assert env.reads == 0 and env.scans == 0 and env.invalid == 0 and not env.at_goal


def test_budget_timeout_and_abstain():
    env = MemoryEnv(make_world(DEV_SEED, delay=1, order=0, goal=0, mode="offline_complete"))
    env.reset()
    assert env.budget == 10
    for i in range(env.budget - 1):
        _, _, done = env.step(SAVE)
        assert not done
    _, _, done = env.step(SAVE)
    assert done
    with pytest.raises(RuntimeError):
        env.step(ABSTAIN)

    env.reset()
    _, _, done = env.step(ABSTAIN)
    assert done
