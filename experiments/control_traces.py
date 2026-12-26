"""J264-training-traces: Shared, causal demonstration batches for learned policy.

Training data only (seed 1201). No policy fits, no evaluation seeds, no disk
caches, and no teacher LLM. Uses J257 ScriptedBacktrackPolicy(first_side=0)
under the J260 restricted observation view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from experiments.branch_clock import (
    PACK_DIM,
    mirror_pair,
    pack,
    run_episode_view,
)
from experiments.branch_env import (
    INSPECT_0,
    INSPECT_1,
    MAX_OPS,
    NUM_ACTIONS,
    RETURN,
    ScriptedBacktrackPolicy,
    STRATA,
    generate_dev_pairs,
    verify_replay,
)

TRAIN_SEED: int = 1201
PAIRS_PER_STRATUM: int = 128
NUM_EPISODES: int = len(STRATA) * PAIRS_PER_STRATUM * 2 * 2  # 1536
PREDICT_ACTIONS = frozenset({INSPECT_0, INSPECT_1, RETURN})


@dataclass(frozen=True)
class TrainingBatch:
    """Causal demonstration batch with targets and masks kept strictly separate.

    Fields:
        observations: float32 [N, 16, 78] - frozen restricted pack(obs) pre-action at t.
        actions: int32 [N, 16] - action taken at t (0 on padding).
        valid: bool [N, 16] - True for real episode steps including ANSWER/ABSTAIN.
        next_observations: float32 [N, 16, 78] - pack(obs_{t+1}) where predict is True, else 0.
        predict: bool [N, 16] - True only for INSPECT_0/INSPECT_1/RETURN with a following obs.
        groups: int32 [N] - split-hygiene group id shared by a pair and its mirror; never a feature.
    """

    observations: np.ndarray
    actions: np.ndarray
    valid: np.ndarray
    next_observations: np.ndarray
    predict: np.ndarray
    groups: np.ndarray


def training_batch() -> TrainingBatch:
    """Build the deterministic J264 training batch (no arguments, seed 1201 only)."""
    pairs_by_stratum = generate_dev_pairs(
        seed=TRAIN_SEED,
        pairs_per_stratum=PAIRS_PER_STRATUM,
    )

    observations = np.zeros((NUM_EPISODES, MAX_OPS, PACK_DIM), dtype=np.float32)
    actions = np.zeros((NUM_EPISODES, MAX_OPS), dtype=np.int32)
    valid = np.zeros((NUM_EPISODES, MAX_OPS), dtype=bool)
    next_observations = np.zeros((NUM_EPISODES, MAX_OPS, PACK_DIM), dtype=np.float32)
    predict = np.zeros((NUM_EPISODES, MAX_OPS), dtype=bool)
    groups = np.zeros((NUM_EPISODES,), dtype=np.int32)

    ep_idx = 0
    group_id = 0

    for stratum in STRATA:
        for pair in pairs_by_stratum[stratum]:
            mpair = mirror_pair(pair)
            worlds: List = [
                (pair.pair_id, pair.complete),
                (pair.pair_id, pair.missing),
                (mpair.pair_id, mpair.complete),
                (mpair.pair_id, mpair.missing),
            ]
            for pid, world in worlds:
                policy = ScriptedBacktrackPolicy(first_side=0)
                result = run_episode_view(
                    world,
                    policy,
                    view="restricted",
                    pair_id=pid,
                    max_ops=MAX_OPS,
                )
                verify_replay(world, result.trace, max_ops=MAX_OPS)
                if not result.correct:
                    raise RuntimeError(
                        f"ScriptedBacktrackPolicy failed on {world.world_id}"
                    )

                trace = result.trace
                n_steps = len(trace.actions)
                if n_steps == 0 or n_steps > MAX_OPS:
                    raise RuntimeError(
                        f"Unexpected step count {n_steps} for {world.world_id}"
                    )

                groups[ep_idx] = group_id
                for t in range(n_steps):
                    action = int(trace.actions[t])
                    if not (0 <= action < NUM_ACTIONS):
                        raise RuntimeError(f"Invalid action {action} in {world.world_id}")
                    observations[ep_idx, t] = pack(trace.observations[t])
                    actions[ep_idx, t] = action
                    valid[ep_idx, t] = True

                    # Predict next observation ONLY for inspect or restore steps
                    # that have a following observation (and are not terminal).
                    is_last = t == n_steps - 1
                    if (action in PREDICT_ACTIONS) and (not is_last) and (t + 1 < len(trace.observations)):
                        next_observations[ep_idx, t] = pack(trace.observations[t + 1])
                        predict[ep_idx, t] = True

                ep_idx += 1
            group_id += 1

    if ep_idx != NUM_EPISODES:
        raise RuntimeError(f"Expected {NUM_EPISODES} episodes, got {ep_idx}")

    return TrainingBatch(
        observations=observations,
        actions=actions,
        valid=valid,
        next_observations=next_observations,
        predict=predict,
        groups=groups,
    )
