"""DEV tests for experiments.revisit_world on real MemoryEnv."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_env as be
from experiments import feedback_batch as fb
from experiments import memory_world as mw
from experiments import revisit_world as rw


def _strict_route(d: int, s: int, mode: str) -> list[int]:
    prefix = [be.INSPECT_0] * (d + 2) + [be.SAVE, 1 + s, be.INSPECT_0]
    if mode == "branch_hit":
        return prefix + [be.ANSWER]
    if mode == "branch_miss":
        return prefix + [be.RETURN, 2 - s, be.ANSWER]
    if mode == "bridge_hit":
        return prefix + [be.RETURN, 2 - s, mw.READ, be.INSPECT_0, be.INSPECT_0, be.ANSWER]
    if mode == "bridge_miss":
        return prefix + [be.RETURN, 2 - s, mw.READ, be.INSPECT_0, be.INSPECT_0, be.ABSTAIN]
    raise ValueError(f"Unknown mode: {mode}")


def _rollout_encoded(world: object, actions: list[int]) -> tuple[list[np.ndarray], list[int], bool, mw.MemoryEnv]:
    env = mw.MemoryEnv(world)
    obs = env.reset()
    encoded: list[np.ndarray] = [fb.encode(obs, None, "feedback")]
    outcomes: list[int] = []
    done = False
    for act in actions:
        assert not done, "Episode ended early"
        obs, outcome, done = env.step(act)
        outcomes.append(int(outcome))
        if not done:
            encoded.append(fb.encode(obs, act, "feedback"))
    return encoded, outcomes, done, env


def test_cases_counts_modes_and_budget() -> None:
    items = list(rw.cases(seed=1402, n=1, delays=(1, 3, 6)))
    assert len(items) == 1 * 3 * 2 * 4
    for (i, d, s, mode), world in items:
        assert i == 0
        assert d in (1, 3, 6)
        assert s in (0, 1)
        assert mode in rw.MODES
        assert world.mode == mode
        assert world.budget == d + 13


def test_strict_routes_and_input_collision_all_delays() -> None:
    items = list(rw.cases(seed=1402, n=1, delays=(1, 3, 6)))
    grouped: dict[tuple[int, int, int], dict[str, object]] = {}
    for (i, d, s, mode), world in items:
        grouped.setdefault((i, d, s), {})[mode] = world

    for (i, d, s), worlds in grouped.items():
        assert set(worlds.keys()) == set(rw.MODES)

        # Shared prefix P = [INSPECT_0]*(d+2) + [SAVE, 1+s, INSPECT_0]
        p_len = d + 5
        enc_by_mode: dict[str, list[np.ndarray]] = {}
        for mode in rw.MODES:
            route = _strict_route(d, s, mode)
            encoded, outcomes, done, env = _rollout_encoded(worlds[mode], route)
            assert done
            assert env.invalid == 0
            enc_by_mode[mode] = encoded

            if mode == "branch_hit":
                assert env.at_goal
                assert env._terminated_by == "ANSWER"
            elif mode == "branch_miss":
                assert env.at_goal
                assert env._terminated_by == "ANSWER"
            elif mode == "bridge_hit":
                assert env.at_goal
                assert env._terminated_by == "ANSWER"
            elif mode == "bridge_miss":
                assert not env.at_goal
                assert env._terminated_by == "ABSTAIN"
                # Encoded input after P (t = d + 5) must equal encoded input
                # after last inspection (t = d + 10) in raw float32 bytes.
                assert encoded[d + 5].dtype == np.float32
                assert encoded[d + 10].dtype == np.float32
                assert encoded[d + 5].tobytes() == encoded[d + 10].tobytes()

        # Before the last action of P (t = 0 .. p_len - 1), all 4 modes are
        # byte-identical (no goal leaks prior to the first leaf inspection).
        for t in range(p_len):
            ref = enc_by_mode["branch_miss"][t].tobytes()
            for mode in rw.MODES:
                assert enc_by_mode[mode][t].tobytes() == ref, (
                    f"Leak at t={t} for {(i, d, s, mode)}"
                )

        # After P (t = d + 5), branch_miss, bridge_hit, and bridge_miss are
        # identical (only branch_hit sees the goal leaf).
        ref_miss = enc_by_mode["branch_miss"][p_len].tobytes()
        assert enc_by_mode["bridge_hit"][p_len].tobytes() == ref_miss
        assert enc_by_mode["bridge_miss"][p_len].tobytes() == ref_miss
        assert enc_by_mode["branch_hit"][p_len].tobytes() != ref_miss


def test_branch_hit_removes_opposite_fork_edge() -> None:
    for (i, d, s, mode), world in rw.cases(seed=1402, n=1, delays=(1, 3, 6)):
        if mode == "branch_hit":
            fork_id = int(world.fork_id)
            assert (fork_id, 1 - s) not in world.edges
            assert world.goal_leaf_id == rw.BRANCH_TAIL_ID
            assert rw.BRANCH_TAIL_ID in world.node_vecs
            first_leaf = world.edges[(fork_id, s)]
            assert world.edges[(first_leaf, 0)] == rw.BRANCH_TAIL_ID


def test_invalid_args() -> None:
    with pytest.raises(ValueError):
        list(rw.cases(seed=1402, n=0, delays=(1,)))
    with pytest.raises(ValueError):
        list(rw.cases(seed=1402, n=1, delays=()))
