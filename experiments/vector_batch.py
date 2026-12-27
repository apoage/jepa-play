"""J571-vector-batch: Supervised multi-delay delayed-goal batch builder.

Builds a padded FP32 batch of expert trajectories on ``MemoryEnv`` with
``delays=(1, 2)`` and ``mode="offline_complete"``, using J547 goal-reveal
masking and executed-action feedback (``late_live.make_episode_encoder``
with ``feedback_batch.encode``).

Factors:
  - ``seeds``: default ``range(570000, 570064)`` (64 seeds)
  - ``delays``: ``(1, 2)``
  - ``orders``: ``(0, 1)``
  - ``goals``: ``(0, 1)``
  - ``variants``: ``("early", "late", "never")``

Returns a dict with:
  - ``obs``: ``float32[B, 9, 78]``
  - ``actions``: ``int32[B, 9]``
  - ``valid``: ``bool[B, 9]``
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

from experiments import feedback_batch, late_live
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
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

EXPERIMENT_ID: str = "J571-vector-batch"
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(570000, 570064))
DELAYS: Tuple[int, ...] = (1, 2)
MODE: str = "offline_complete"
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
T_MAX: int = 9
OBS_DIM: int = feedback_batch.PACK_DIM


def _build_episode(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    variant: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=MODE)
    env = MemoryEnv(world)
    encode_fn = late_live.make_episode_encoder(
        variant=variant,
        delay=delay,
        base_encode=feedback_batch.encode,
    )

    prefix = (INSPECT_0,) * (delay + 3)
    prefix_nodes = (
        START_ID,
        PREVIEW_0_ID,
        PREVIEW_1_ID,
        *NEUTRAL_IDS[:delay],
        FORK_ID,
    )
    side = 0 if (order == goal) else 1
    if variant == "never":
        script = prefix + (ABSTAIN,)
        expected_nodes = prefix_nodes
        expected_terminated_by = "ABSTAIN"
    else:
        fork_action = INSPECT_0 if side == 0 else INSPECT_1
        script = prefix + (fork_action, INSPECT_0, INSPECT_0, ANSWER)
        expected_nodes = prefix_nodes + (U_IDS[side], W_IDS[side], LEAF_IDS[side])
        expected_terminated_by = "ANSWER"

    obs_pad = np.zeros((T_MAX, OBS_DIM), dtype=np.float32)
    act_pad = np.zeros((T_MAX,), dtype=np.int32)
    val_pad = np.zeros((T_MAX,), dtype=bool)

    raw_obs = env.reset()
    prev_action: int | None = None
    done = False

    for t, action in enumerate(script):
        if env._cursor_node != expected_nodes[t]:
            raise RuntimeError(
                f"Node mismatch at t={t} for seed={seed} delay={delay} order={order} "
                f"goal={goal} variant={variant}: got {env._cursor_node}, "
                f"expected {expected_nodes[t]}"
            )
        if done:
            raise RuntimeError(
                f"Episode terminated early at t={t} for seed={seed} delay={delay} "
                f"order={order} goal={goal} variant={variant}"
            )

        obs_pad[t] = encode_fn(raw_obs, prev_action, late_live.ARM)
        act_pad[t] = int(action)
        val_pad[t] = True

        raw_obs, _outcome, done = env.step(int(action))
        prev_action = int(action)

    if not done or env._terminated_by != expected_terminated_by:
        raise RuntimeError(
            f"Terminal mismatch for seed={seed} delay={delay} order={order} "
            f"goal={goal} variant={variant}: done={done}, "
            f"terminated_by={env._terminated_by!r}, expected={expected_terminated_by!r}"
        )
    if variant != "never" and env._cursor_node != world.goal_leaf_id:
        raise RuntimeError(
            f"Goal leaf mismatch for seed={seed} delay={delay} order={order} "
            f"goal={goal} variant={variant}: got {env._cursor_node}, "
            f"expected {world.goal_leaf_id}"
        )
    if env.invalid != 0 or env.reads != 0 or env.scans != 0:
        raise RuntimeError(
            f"Unexpected invalid/read/scan counts for seed={seed} delay={delay} "
            f"order={order} goal={goal} variant={variant}: invalid={env.invalid}, "
            f"reads={env.reads}, scans={env.scans}"
        )

    return obs_pad, act_pad, val_pad


def build(seeds: Iterable[int] = DEFAULT_SEEDS) -> Dict[str, np.ndarray]:
    """Build the J571 multi-delay delayed-goal batch.

    Args:
        seeds: Iterable of integer seeds. Defaults to ``range(570000, 570064)``.

    Returns:
        Dict with keys ``obs`` (float32[B, 9, 78]), ``actions`` (int32[B, 9]),
        and ``valid`` (bool[B, 9]).
    """
    obs_list = []
    act_list = []
    val_list = []

    for seed in seeds:
        seed_int = int(seed)
        for delay in DELAYS:
            for order in ORDERS:
                for goal in GOALS:
                    for variant in VARIANTS:
                        obs_ep, act_ep, val_ep = _build_episode(
                            seed=seed_int,
                            delay=delay,
                            order=order,
                            goal=goal,
                            variant=variant,
                        )
                        obs_list.append(obs_ep)
                        act_list.append(act_ep)
                        val_list.append(val_ep)

    if not obs_list:
        raise ValueError("seeds must be non-empty")

    return {
        "obs": np.stack(obs_list, axis=0).astype(np.float32, copy=False),
        "actions": np.stack(act_list, axis=0).astype(np.int32, copy=False),
        "valid": np.stack(val_list, axis=0).astype(bool, copy=False),
    }
