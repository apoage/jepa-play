"""Action-conditioned consequence data for the frozen-budget core (J307).

Builds paired trajectories from J293 MemoryEnv worlds up to and including the
e0 fork, and executes both sides (0 and 1) separately from a fresh reset to
record observed 0/1 match strictly by exact FP32 equality of observed current
and goal vectors at the leaf.

No controller, loss, training, or evaluator truth labels live in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from experiments.branch_env import INSPECT_0, INSPECT_1, OUTCOME_MISSING_EDGE
from experiments.memory_world import MemoryEnv, make_world
from jepa_play.read_action import READ

DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(307000, 307064))
DELAYS: Tuple[int, ...] = (1, 2)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("offline_complete", "online_complete", "clean")
MAX_LEN: int = 16
OBS_DIM: int = 78

_FORK_VEC: np.ndarray = np.eye(32, dtype=np.float32)[0]


@dataclass(frozen=True)
class FuturePairs:
    """Frozen container of fork-prefix observations and side-outcome matches."""

    inputs: np.ndarray  # float32 [N, 16, 78], zero after fork index
    index: np.ndarray  # int32 [N], time index of the e0 fork observation
    match: np.ndarray  # float32 [N, 2], observed 0/1 match for sides 0 and 1


def _is_fork_obs(obs: np.ndarray) -> bool:
    return bool(np.array_equal(obs[:32], _FORK_VEC))


def _run_side(env: MemoryEnv, side: int) -> Tuple[list[np.ndarray], float]:
    """Reset env, walk to e0 fork, execute ``side`` to leaf, return prefix & match."""
    obs = env.reset()
    prefix: list[np.ndarray] = [obs]
    done = False

    while not _is_fork_obs(obs):
        if done:
            raise RuntimeError("Episode terminated before reaching e0 fork.")
        if len(prefix) >= MAX_LEN:
            raise RuntimeError(f"Prefix exceeded MAX_LEN={MAX_LEN} before e0 fork.")
        obs, _outcome, done = env.step(INSPECT_0)
        prefix.append(obs)

    fork_action = INSPECT_0 if side == 0 else INSPECT_1
    obs, _outcome, done = env.step(fork_action)
    if done:
        raise RuntimeError("Episode terminated at fork step.")

    obs, outcome, done = env.step(INSPECT_0)
    if outcome == OUTCOME_MISSING_EDGE:
        if done:
            raise RuntimeError("Episode terminated on MISSING_EDGE before READ.")
        obs, _outcome, done = env.step(READ)

    if done:
        raise RuntimeError("Episode terminated before reaching leaf.")

    obs, _outcome, _done = env.step(INSPECT_0)
    observed_match = 1.0 if np.array_equal(obs[:32], obs[32:64]) else 0.0
    return prefix, observed_match


def build_pairs(seeds: Sequence[int] = DEFAULT_SEEDS) -> FuturePairs:
    """Build FuturePairs in nesting order: seeds x delays x orders x goals x modes."""
    n_rows = len(seeds) * len(DELAYS) * len(ORDERS) * len(GOALS) * len(MODES)
    inputs = np.zeros((n_rows, MAX_LEN, OBS_DIM), dtype=np.float32)
    index = np.zeros((n_rows,), dtype=np.int32)
    match = np.zeros((n_rows, 2), dtype=np.float32)

    row = 0
    for seed in seeds:
        for delay in DELAYS:
            for order in ORDERS:
                for goal in GOALS:
                    for mode in MODES:
                        world = make_world(
                            seed=int(seed),
                            delay=delay,
                            order=order,
                            goal=goal,
                            mode=mode,
                        )
                        prefix_0, match_0 = _run_side(MemoryEnv(world), side=0)
                        prefix_1, match_1 = _run_side(MemoryEnv(world), side=1)

                        if len(prefix_0) != len(prefix_1):
                            raise RuntimeError(
                                f"Prefix length mismatch for seed={seed} delay={delay} "
                                f"order={order} goal={goal} mode={mode}."
                            )
                        for t, (o0, o1) in enumerate(zip(prefix_0, prefix_1)):
                            if not np.array_equal(o0, o1):
                                raise RuntimeError(
                                    f"Prefix obs mismatch at t={t} for seed={seed} "
                                    f"delay={delay} order={order} goal={goal} mode={mode}."
                                )

                        seq_len = len(prefix_0)
                        inputs[row, :seq_len, :] = np.stack(prefix_0, axis=0)
                        index[row] = seq_len - 1
                        match[row, 0] = match_0
                        match[row, 1] = match_1
                        row += 1

    return FuturePairs(inputs=inputs, index=index, match=match)
