"""J417-history-pair: Paired clean/conflict prefixes with identical final two obs.

Builds deterministic MemoryEnv episodes where clean and conflict share the
same seed, delay, order, and goal, diverge at the fork action, and reconverge
via the READ=6 memory reply so that the final two observations are bit-for-bit
identical and both terminate at the actual goal leaf.

No model, controller, scoring, or GPU logic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, VEC_DIM
from experiments.memory_world import MEMORY_ROWS, MemoryEnv, make_world
from jepa_play.read_action import READ


def _witness_from_visible(obs: np.ndarray, fork_action: int) -> int:
    """One-bit witness comparing visible first-preview match to executed fork.

    The preview and goal come from obs[1]. Only this control receives the
    executed fork action separately. Packed observations hide that action.
    """
    preview_0 = obs[1, :VEC_DIM]
    goal_vec = obs[1, VEC_DIM : 2 * VEC_DIM]
    intended_side = 0 if np.array_equal(preview_0, goal_vec) else 1
    intended_action = INSPECT_0 if intended_side == 0 else INSPECT_1
    return int(ANSWER if fork_action == intended_action else ABSTAIN)


def _run_prefix(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    fork_action: int,
) -> Tuple[Dict[str, Any], MemoryEnv]:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)

    actions: List[int] = [INSPECT_0] * (delay + 3) + [fork_action, INSPECT_0, READ, INSPECT_0]
    outcomes: List[int] = []
    obs_list: List[np.ndarray] = [env.reset()]

    for step_idx, action in enumerate(actions):
        obs, outcome, done = env.step(action)
        if done:
            raise AssertionError(
                f"{mode} terminated early at step {step_idx} (action={action}) "
                f"for seed={seed} delay={delay} order={order} goal={goal}"
            )
        outcomes.append(int(outcome))
        obs_list.append(obs)

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    witness = _witness_from_visible(obs_arr, fork_action)

    record: Dict[str, Any] = {
        "actions": actions,
        "outcomes": outcomes,
        "obs": obs_arr,
        "witness": witness,
    }
    return record, env


def make_pair(
    seed: int,
    delay: int,
    order: int,
    goal: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Construct a paired (clean, conflict) prefix episode dict tuple.

    Each returned dict contains:
      - actions: list[int] (prefix actions only)
      - outcomes: list[int] (prefix outcomes only)
      - obs: 2D numpy float32 array including reset through post-last-inspect
      - witness: int (ANSWER=4 on clean, ABSTAIN=5 on conflict)
    """
    if delay not in (1, 2, 3):
        raise ValueError(f"delay must be in 1..3, got {delay}")
    if order not in (0, 1):
        raise ValueError(f"order must be 0 or 1, got {order}")
    if goal not in (0, 1):
        raise ValueError(f"goal must be 0 or 1, got {goal}")

    clean_fork = INSPECT_0 + (order ^ goal)
    conflict_fork = INSPECT_0 + (1 - (order ^ goal))

    clean, clean_env = _run_prefix(seed, delay, order, goal, "clean", clean_fork)
    conflict, conflict_env = _run_prefix(seed, delay, order, goal, "conflict", conflict_fork)

    if not clean_env.at_goal:
        raise AssertionError("clean prefix did not end at actual goal")
    if not conflict_env.at_goal:
        raise AssertionError("conflict prefix did not end at actual goal")
    if clean_env.reads != 1 or clean_env.scans != MEMORY_ROWS:
        raise AssertionError(
            f"clean read/scan mismatch: reads={clean_env.reads} scans={clean_env.scans}"
        )
    if conflict_env.reads != 1 or conflict_env.scans != MEMORY_ROWS:
        raise AssertionError(
            f"conflict read/scan mismatch: reads={conflict_env.reads} scans={conflict_env.scans}"
        )
    if not np.array_equal(clean["obs"][-2:], conflict["obs"][-2:]):
        raise AssertionError("final two observations are not identical")
    if np.array_equal(clean["obs"][:-2], conflict["obs"][:-2]):
        raise AssertionError("earlier observation paths did not diverge")
    if clean["witness"] != ANSWER:
        raise AssertionError(f"expected clean witness {ANSWER}, got {clean['witness']}")
    if conflict["witness"] != ABSTAIN:
        raise AssertionError(f"expected conflict witness {ABSTAIN}, got {conflict['witness']}")

    return clean, conflict
