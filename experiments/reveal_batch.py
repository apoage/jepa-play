"""J555-reveal-batch: Supervised delayed-goal reveal batch builder.

Builds a padded FP32 batch of expert trajectories on ``MemoryEnv`` with
``delay=1`` and ``mode="offline_complete"``, using J547 goal-reveal masking
and executed-action feedback (``late_live.make_episode_encoder`` with
``feedback_batch.encode``).

Factors:
  - ``seeds``: default ``range(555000, 555064)`` (64 seeds)
  - ``orders``: ``(0, 1)``
  - ``goals``: ``(0, 1)``
  - ``variants``: ``("early", "late", "never")``

Returns a dict with:
  - ``obs``: ``float32[B, 8, 78]``
  - ``actions``: ``int32[B, 8]``
  - ``valid``: ``bool[B, 8]``
  - ``target``: ``float32[B, 32]`` (``preview0 - preview1`` current vector contrast)
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

from experiments import feedback_batch, late_live
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, VEC_DIM
from experiments.memory_world import (
    FORK_ID,
    LEAF_IDS,
    NEUTRAL_IDS,
    PREVIEW_0_ID,
    PREVIEW_1_ID,
    START_ID,
    U_IDS,
    W_IDS,
    MemoryEnv,
    make_world,
)

EXPERIMENT_ID: str = "J555-reveal-batch"
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(555000, 555064))
DELAY: int = 1
MODE: str = "offline_complete"
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
T_MAX: int = 8
OBS_DIM: int = feedback_batch.PACK_DIM
TARGET_DIM: int = VEC_DIM
PREVIEW_0_TIME: int = 1
PREVIEW_1_TIME: int = 2
FORK_TIME: int = 4


def _build_episode(
    seed: int,
    order: int,
    goal: int,
    variant: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    world = make_world(seed=seed, delay=DELAY, order=order, goal=goal, mode=MODE)
    env = MemoryEnv(world)
    encode_fn = late_live.make_episode_encoder(
        variant=variant,
        delay=DELAY,
        base_encode=feedback_batch.encode,
    )

    side = 0 if (order == goal) else 1
    if variant == "never":
        script = (INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ABSTAIN)
        expected_nodes = (START_ID, PREVIEW_0_ID, PREVIEW_1_ID, NEUTRAL_IDS[0], FORK_ID)
        expected_terminated_by = "ABSTAIN"
    else:
        fork_action = INSPECT_0 if side == 0 else INSPECT_1
        script = (
            INSPECT_0,
            INSPECT_0,
            INSPECT_0,
            INSPECT_0,
            fork_action,
            INSPECT_0,
            INSPECT_0,
            ANSWER,
        )
        expected_nodes = (
            START_ID,
            PREVIEW_0_ID,
            PREVIEW_1_ID,
            NEUTRAL_IDS[0],
            FORK_ID,
            U_IDS[side],
            W_IDS[side],
            LEAF_IDS[side],
        )
        expected_terminated_by = "ANSWER"

    obs_pad = np.zeros((T_MAX, OBS_DIM), dtype=np.float32)
    act_pad = np.zeros((T_MAX,), dtype=np.int32)
    val_pad = np.zeros((T_MAX,), dtype=bool)
    raw_current_vecs = []

    raw_obs = env.reset()
    prev_action: int | None = None
    done = False

    for t, action in enumerate(script):
        if env._cursor_node != expected_nodes[t]:
            raise RuntimeError(
                f"Node mismatch at t={t} for seed={seed} order={order} goal={goal} "
                f"variant={variant}: got {env._cursor_node}, expected {expected_nodes[t]}"
            )
        if done:
            raise RuntimeError(
                f"Episode terminated early at t={t} for seed={seed} order={order} "
                f"goal={goal} variant={variant}"
            )

        raw_current_vecs.append(np.array(raw_obs[:TARGET_DIM], dtype=np.float32, copy=True))
        obs_pad[t] = encode_fn(raw_obs, prev_action, late_live.ARM)
        act_pad[t] = int(action)
        val_pad[t] = True

        raw_obs, _outcome, done = env.step(int(action))
        prev_action = int(action)

    if not done or env._terminated_by != expected_terminated_by:
        raise RuntimeError(
            f"Terminal mismatch for seed={seed} order={order} goal={goal} "
            f"variant={variant}: done={done}, terminated_by={env._terminated_by!r}, "
            f"expected={expected_terminated_by!r}"
        )
    if variant != "never" and env._cursor_node != world.goal_leaf_id:
        raise RuntimeError(
            f"Goal leaf mismatch for seed={seed} order={order} goal={goal} "
            f"variant={variant}: got {env._cursor_node}, expected {world.goal_leaf_id}"
        )
    if env.invalid != 0 or env.reads != 0 or env.scans != 0:
        raise RuntimeError(
            f"Unexpected invalid/read/scan counts for seed={seed} order={order} "
            f"goal={goal} variant={variant}: invalid={env.invalid}, "
            f"reads={env.reads}, scans={env.scans}"
        )

    target = (raw_current_vecs[PREVIEW_0_TIME] - raw_current_vecs[PREVIEW_1_TIME]).astype(
        np.float32, copy=False
    )
    return obs_pad, act_pad, val_pad, target


def build(seeds: Iterable[int] = DEFAULT_SEEDS) -> Dict[str, np.ndarray]:
    """Build the J555 delayed-goal reveal batch.

    Args:
        seeds: Iterable of integer seeds. Defaults to ``range(555000, 555064)``.

    Returns:
        Dict with keys ``obs`` (float32[B, 8, 78]), ``actions`` (int32[B, 8]),
        ``valid`` (bool[B, 8]), and ``target`` (float32[B, 32]).
    """
    obs_list = []
    act_list = []
    val_list = []
    tgt_list = []

    for seed in seeds:
        seed_int = int(seed)
        for order in ORDERS:
            for goal in GOALS:
                for variant in VARIANTS:
                    obs_ep, act_ep, val_ep, tgt_ep = _build_episode(
                        seed=seed_int,
                        order=order,
                        goal=goal,
                        variant=variant,
                    )
                    obs_list.append(obs_ep)
                    act_list.append(act_ep)
                    val_list.append(val_ep)
                    tgt_list.append(tgt_ep)

    if not obs_list:
        raise ValueError("seeds must be non-empty")

    return {
        "obs": np.stack(obs_list, axis=0).astype(np.float32, copy=False),
        "actions": np.stack(act_list, axis=0).astype(np.int32, copy=False),
        "valid": np.stack(val_list, axis=0).astype(bool, copy=False),
        "target": np.stack(tgt_list, axis=0).astype(np.float32, copy=False),
    }
