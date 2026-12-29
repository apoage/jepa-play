"""Action-neutral paired counterfactual dataset for bookmark restoration (J751).

Builds matched episodes from ``experiments.memory_world.MemoryEnv`` with
``mode="offline_complete"`` and ``goal=0``. Each episode places exactly one
``SAVE`` and one dead-edge ``INSPECT_1`` no-op across the two preview nodes so
that cursor observation trajectories ``x`` are identical across ``slot=0`` and
``slot=1`` and only the executed command sequence differs.
"""

from __future__ import annotations

import copy
from typing import Dict, Sequence

import numpy as np

from experiments.branch_env import (
    INSPECT_0,
    INSPECT_1,
    OUTCOME_DEAD_EDGE,
    OUTCOME_INVALID,
    OUTCOME_MOVED,
    OUTCOME_RESTORED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
    VEC_DIM,
)
from experiments.memory_world import MemoryEnv, make_world

VALID_DELAYS = (1, 2, 3)


def _trace_actions(delay: int, slot: int) -> list[int]:
    """Return the exact action sequence for a given delay and SAVE slot."""
    if delay not in VALID_DELAYS:
        raise ValueError(f"delay must be in {VALID_DELAYS}, got {delay}")
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")

    preview0_cmd = SAVE if slot == 0 else INSPECT_1
    preview1_cmd = INSPECT_1 if slot == 0 else SAVE
    return [
        INSPECT_0,      # start -> preview0
        preview0_cmd,   # SAVE (slot=0) or dead-edge INSPECT_1 (slot=1)
        INSPECT_0,      # preview0 -> preview1
        preview1_cmd,   # dead-edge INSPECT_1 (slot=0) or SAVE (slot=1)
        *[INSPECT_0] * delay,  # preview1 -> neutral_0 -> ... -> neutral_{delay-1}
        INSPECT_0,      # neutral_{delay-1} -> fork
        INSPECT_0,      # fork -> U_0
    ]


def build(seeds: Sequence[int], delays: Sequence[int]) -> Dict[str, np.ndarray]:
    """Build strictly paired counterfactual bookmark-restoration traces.

    For each ``(seed, delay, order, slot)`` with ``order in (0, 1)`` and
    ``slot in (0, 1)``, constructs an actual ``MemoryEnv`` with
    ``mode="offline_complete"`` and ``goal=0``, traces the action-neutral
    prefix ending at ``U_0`` (no terminal), and executes counterfactual
    ``SAVE`` and ``RETURN`` on independent clones of the post-prefix state.

    Returns a dictionary of numpy arrays:
        - ``x``: ``[N, T, 32]`` float32 cursor vector BEFORE each action
        - ``actions``: ``[N, T]`` int32 executed commands
        - ``mask``: ``[N, T]`` bool valid step mask (right padded)
        - ``current``: ``[N, 32]`` float32 cursor vector after history ends
        - ``future``: ``[N, 2, 32]`` float32 counterfactual outcomes
          (index 0: ``SAVE``, index 1: ``RETURN``)
        - ``seed``, ``delay``, ``order``, ``slot``: ``[N]`` int32 metadata
    where ``N = len(seeds) * len(delays) * 4`` and ``T = 6 + max(delays)``.
    """
    seeds_list = [int(s) for s in seeds]
    delays_list = [int(d) for d in delays]
    if not seeds_list:
        raise ValueError("seeds must be non-empty")
    if not delays_list:
        raise ValueError("delays must be non-empty")
    for d in delays_list:
        if d not in VALID_DELAYS:
            raise ValueError(f"delay must be in {VALID_DELAYS}, got {d}")

    n_total = len(seeds_list) * len(delays_list) * 4
    max_t = 6 + max(delays_list)

    x = np.zeros((n_total, max_t, VEC_DIM), dtype=np.float32)
    actions = np.zeros((n_total, max_t), dtype=np.int32)
    mask = np.zeros((n_total, max_t), dtype=bool)
    current = np.zeros((n_total, VEC_DIM), dtype=np.float32)
    future = np.zeros((n_total, 2, VEC_DIM), dtype=np.float32)
    seed_arr = np.zeros((n_total,), dtype=np.int32)
    delay_arr = np.zeros((n_total,), dtype=np.int32)
    order_arr = np.zeros((n_total,), dtype=np.int32)
    slot_arr = np.zeros((n_total,), dtype=np.int32)

    idx = 0
    for seed in seeds_list:
        for delay in delays_list:
            for order in (0, 1):
                for slot in (0, 1):
                    world = make_world(
                        seed=seed,
                        delay=delay,
                        order=order,
                        goal=0,
                        mode="offline_complete",
                    )
                    env = MemoryEnv(world)
                    observation = env.reset()

                    cmds = _trace_actions(delay, slot)
                    for t, cmd in enumerate(cmds):
                        x[idx, t] = observation[:VEC_DIM]
                        actions[idx, t] = cmd
                        mask[idx, t] = True

                        observation, outcome, done = env.step(cmd)
                        if done:
                            raise RuntimeError(
                                f"Unexpected terminal at step {t} "
                                f"(seed={seed}, delay={delay}, order={order}, slot={slot})"
                            )
                        if cmd == SAVE and outcome != OUTCOME_SAVED:
                            raise RuntimeError(f"Expected OUTCOME_SAVED, got {outcome}")
                        if cmd == INSPECT_0 and outcome != OUTCOME_MOVED:
                            raise RuntimeError(f"Expected OUTCOME_MOVED, got {outcome}")
                        if cmd == INSPECT_1 and outcome != OUTCOME_DEAD_EDGE:
                            raise RuntimeError(
                                f"Expected OUTCOME_DEAD_EDGE, got {outcome}"
                            )
                        if outcome == OUTCOME_INVALID or env.invalid != 0:
                            raise RuntimeError(
                                f"Invalid step at t={t} cmd={cmd} outcome={outcome}"
                            )

                    current[idx] = observation[:VEC_DIM]

                    # Independent counterfactual clones from the exact same prefix.
                    clone_save = copy.deepcopy(env)
                    save_obs, save_outcome, save_done = clone_save.step(SAVE)
                    if save_done or save_outcome != OUTCOME_SAVED or clone_save.invalid != 0:
                        raise RuntimeError(
                            f"Invalid counterfactual SAVE outcome={save_outcome} done={save_done}"
                        )
                    future[idx, 0] = save_obs[:VEC_DIM]

                    clone_return = copy.deepcopy(env)
                    ret_obs, ret_outcome, ret_done = clone_return.step(RETURN)
                    if (
                        ret_done
                        or ret_outcome != OUTCOME_RESTORED
                        or clone_return.invalid != 0
                    ):
                        raise RuntimeError(
                            f"Invalid counterfactual RETURN outcome={ret_outcome} done={ret_done}"
                        )
                    future[idx, 1] = ret_obs[:VEC_DIM]

                    seed_arr[idx] = seed
                    delay_arr[idx] = delay
                    order_arr[idx] = order
                    slot_arr[idx] = slot
                    idx += 1

    return {
        "x": x,
        "actions": actions,
        "mask": mask,
        "current": current,
        "future": future,
        "seed": seed_arr,
        "delay": delay_arr,
        "order": order_arr,
        "slot": slot_arr,
    }
