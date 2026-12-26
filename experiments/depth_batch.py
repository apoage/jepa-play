"""J342-depth-batch: Mixed vs equal-budget timing training batches.

Builds two 3072-episode ``j264.TrainingBatch`` arms without modifying
historical modules:

- ``mixed``: 1536 J313 demos (seeds 342000..342015) + 1536 unchanged J339
  live two-update demos (seeds 342016..342027, ``live_policy.build_cases``
  order).
- ``timing``: same 1536 J313 demos + 1536 equal-budget timing demos where Q1
  and reply1 are replaced by two disjoint neutral random unit vectors (drawn
  independently per ``(seed, first)`` variant, independent of targets) and the
  controller executes ``INSPECT_0`` twice instead of ``READ`` then
  ``INSPECT_0``. Q2, delay, and outcome rule match J339 with the first
  reversal removed (matched ``first="keep"`` base world).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiments import control_traces as j264
from experiments import live_policy, live_updates, memory_fit, revision_fit
from experiments.branch_env import INSPECT_0, _unit_vec
from experiments.memory_world import MemoryWorld
from jepa_play import read_action
from jepa_play.vector_memory import VectorMemory

EXPERIMENT_ID: str = "J342-depth-batch"
ARMS: Tuple[str, ...] = ("mixed", "timing")
J313_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(342000, 342016))  # 16 -> 1536
LIVE_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(342016, 342028))  # 12 -> 1536
TRAIN_SEEDS: Tuple[int, ...] = J313_TRAIN_SEEDS + LIVE_TRAIN_SEEDS
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
MODE_NAMES: Dict[str, Tuple[str, ...]] = {
    "mixed": ("j313", "mixed"),
    "timing": ("j313", "timing"),
}
MAX_STEPS: int = 16
TOTAL_TRAIN_EPISODES: int = 3072
TIMING_R1_NODE_ID: int = 18


def _timing_neutral_draws(
    seed: int,
    first: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(n0, n1, q1_replacement)`` unit vectors keyed only on ``(seed, first)``."""
    first_idx = 0 if first == "keep" else 1
    rng_seed = np.int64(seed) * np.int64(1000033) + np.int64(342) + np.int64(first_idx)
    rng = np.random.default_rng(rng_seed)
    n0 = _unit_vec(rng)
    n1 = _unit_vec(rng)
    q1_repl = _unit_vec(rng)
    return n0, n1, q1_repl


def make_timing_world(
    seed: int,
    d1: int,
    goal: int,
    order: int,
    key_order: int,
    first: str,
    second: str,
) -> MemoryWorld:
    """Build a modified MemoryWorld for the equal-budget timing arm.

    Starts from the matched ``first="keep"`` J339 world so Q2, delay, and
    outcome parity match J339 with the first reversal removed. Removes/replaces
    Q1's key in memory and routes ``Q1_ID -> REPLY1_KEEP_ID -> Q2_ID`` through
    two disjoint neutral random vectors independent of targets.
    """
    base = live_updates.make_world(
        seed=seed,
        d1=d1,
        goal=goal,
        order=order,
        key_order=key_order,
        first="keep",
        second=second,
    )
    q1_key = base.node_vecs[live_updates.Q1_ID]
    n0, n1, q1_repl = _timing_neutral_draws(seed, first)

    node_vecs: Dict[int, np.ndarray] = {k: v.copy() for k, v in base.node_vecs.items()}
    node_vecs[live_updates.Q1_ID] = n0.copy()
    node_vecs[TIMING_R1_NODE_ID] = n1.copy()

    edges: Dict[Tuple[int, int], int] = dict(base.edges)
    edges[(live_updates.Q1_ID, 0)] = TIMING_R1_NODE_ID
    edges[(TIMING_R1_NODE_ID, 0)] = live_updates.Q2_ID

    keys = np.array(base.memory._keys, dtype=np.float32, copy=True)
    vals = np.array(base.memory._values, dtype=np.float32, copy=True)
    for row_idx in range(keys.shape[0]):
        if np.allclose(keys[row_idx], q1_key, atol=1e-5, rtol=1e-5):
            keys[row_idx] = q1_repl.copy()
    memory = VectorMemory(keys, vals)

    return MemoryWorld(
        seed=base.seed,
        delay=base.delay,
        order=base.order,
        goal=base.goal,
        mode=f"timing_{first}_{second}",
        root_id=base.root_id,
        fork_id=base.fork_id,
        goal_vec=base.goal_vec.copy(),
        goal_leaf_id=base.goal_leaf_id,
        node_vecs=node_vecs,
        edges=edges,
        w_vec_to_node=base.w_vec_to_node,
        memory=memory,
        budget=base.budget,
    )


def timing_demo_actions(
    d1: int,
    goal: int,
    order: int,
    first: str,
    second: str,
) -> Tuple[int, ...]:
    """Reference action sequence for the timing arm (matched ``first="keep"``)."""
    base = list(live_updates.demo_actions(d1, goal, order, "keep", second))
    # Replace the first READ (at Q1, index d1 + 3) with INSPECT_0.
    q1_idx = d1 + 3
    if base[q1_idx] != read_action.READ:
        raise RuntimeError(
            f"Expected READ at index {q1_idx} in base demo, got {base[q1_idx]}"
        )
    base[q1_idx] = INSPECT_0
    return tuple(base)


def _rollout_episode(
    arm: str,
    case: live_policy.CaseSpec,
) -> Tuple[List[np.ndarray], List[int]]:
    """Roll out one mixed or timing episode in LiveUpdatesEnv and verify invariants."""
    seed, d1, goal, order, key_order, first, second = case
    if arm == "mixed":
        world = live_updates.make_world(seed, d1, goal, order, key_order, first, second)
        demo = tuple(int(a) for a in live_updates.demo_actions(d1, goal, order, first, second))
        expected_reads = 1 if second == "clean" else 2
    elif arm == "timing":
        world = make_timing_world(seed, d1, goal, order, key_order, first, second)
        demo = tuple(int(a) for a in timing_demo_actions(d1, goal, order, first, second))
        expected_reads = 0 if second == "clean" else 1
    else:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    if len(demo) == 0 or len(demo) > MAX_STEPS:
        raise RuntimeError(f"Demo length {len(demo)} out of range 1..{MAX_STEPS} for {arm} {case}")

    env = live_updates.LiveUpdatesEnv(world)
    obs = env.reset()
    pre_obs: List[np.ndarray] = []
    actions: List[int] = []
    done = False

    for step_idx, action in enumerate(demo):
        if done:
            raise RuntimeError(f"Episode terminated early at step {step_idx} for {arm} {case}")
        if not (0 <= action < read_action.NUM_ACTIONS):
            raise RuntimeError(f"Illegal action {action} at step {step_idx} for {arm} {case}")
        pre_obs.append(np.asarray(obs, dtype=np.float32))
        actions.append(action)
        obs, _outcome, done = env.step(action)

    if not done:
        raise RuntimeError(f"Demo did not terminate after {len(demo)} steps for {arm} {case}")
    if env.invalid != 0:
        raise RuntimeError(f"Invalid op count {env.invalid} != 0 for {arm} {case}")
    if env.reads != expected_reads:
        raise RuntimeError(
            f"READ count {env.reads} != expected {expected_reads} for {arm} {case}"
        )

    expected_term = "ABSTAIN" if second == "absent" else "ANSWER"
    if env._terminated_by != expected_term:
        raise RuntimeError(
            f"Terminal {env._terminated_by!r} != {expected_term!r} for {arm} {case}"
        )
    if expected_term == "ANSWER" and not env.at_goal:
        raise RuntimeError(f"ANSWER did not land on goal leaf for {arm} {case}")
    if expected_reads == 0 and env.scans != 0:
        raise RuntimeError(f"Expected scans == 0, got {env.scans} for {arm} {case}")
    if expected_reads > 0 and env.scans < 1:
        raise RuntimeError(f"Expected scans >= 1, got {env.scans} for {arm} {case}")

    return pre_obs, actions


def _live_training_batch(
    arm: str,
    seeds: Sequence[int],
    *,
    group_offset: int = 0,
    d1_values: Sequence[int] = live_policy.D1_VALUES,
    goals: Sequence[int] = live_policy.GOALS,
    orders: Sequence[int] = live_policy.ORDERS,
    key_orders: Sequence[int] = live_policy.KEY_ORDERS,
    first_modes: Sequence[str] = live_policy.FIRST_MODES,
    second_modes: Sequence[str] = live_policy.SECOND_MODES,
) -> j264.TrainingBatch:
    cases = live_policy.build_cases(
        seeds=seeds,
        d1_values=d1_values,
        goals=goals,
        orders=orders,
        key_orders=key_orders,
        first_modes=first_modes,
        second_modes=second_modes,
    )
    n_episodes = len(cases)
    seed_to_group = {int(s): group_offset + idx for idx, s in enumerate(seeds)}

    observations = np.zeros((n_episodes, MAX_STEPS, read_action.OBS_DIM), dtype=np.float32)
    actions = np.zeros((n_episodes, MAX_STEPS), dtype=np.int32)
    valid = np.zeros((n_episodes, MAX_STEPS), dtype=bool)
    next_observations = np.zeros((n_episodes, MAX_STEPS, read_action.OBS_DIM), dtype=np.float32)
    predict = np.zeros((n_episodes, MAX_STEPS), dtype=bool)
    groups = np.zeros((n_episodes,), dtype=np.int32)

    for ep_idx, case in enumerate(cases):
        pre_obs, acts = _rollout_episode(arm, case)
        groups[ep_idx] = seed_to_group[case[0]]
        for t, (o, a) in enumerate(zip(pre_obs, acts)):
            observations[ep_idx, t] = o
            actions[ep_idx, t] = a
            valid[ep_idx, t] = True

    return j264.TrainingBatch(
        observations=observations,
        actions=actions,
        valid=valid,
        next_observations=next_observations,
        predict=predict,
        groups=groups,
    )


def training_batch(
    arm: str,
    *,
    j313_seeds: Sequence[int] = J313_TRAIN_SEEDS,
    live_seeds: Sequence[int] = LIVE_TRAIN_SEEDS,
    d1_values: Sequence[int] = live_policy.D1_VALUES,
    goals: Sequence[int] = live_policy.GOALS,
    orders: Sequence[int] = live_policy.ORDERS,
    key_orders: Sequence[int] = live_policy.KEY_ORDERS,
    first_modes: Sequence[str] = live_policy.FIRST_MODES,
    second_modes: Sequence[str] = live_policy.SECOND_MODES,
) -> j264.TrainingBatch:
    """Return the concatenated ``j264.TrainingBatch`` for ``arm`` (``'mixed'`` or ``'timing'``)."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    j313 = revision_fit.training_batch(seeds=j313_seeds)
    live = _live_training_batch(
        arm,
        seeds=live_seeds,
        group_offset=len(j313_seeds),
        d1_values=d1_values,
        goals=goals,
        orders=orders,
        key_orders=key_orders,
        first_modes=first_modes,
        second_modes=second_modes,
    )

    return j264.TrainingBatch(
        observations=np.concatenate([j313.observations, live.observations], axis=0),
        actions=np.concatenate([j313.actions, live.actions], axis=0),
        valid=np.concatenate([j313.valid, live.valid], axis=0),
        next_observations=np.concatenate(
            [j313.next_observations, live.next_observations], axis=0
        ),
        predict=np.concatenate([j313.predict, live.predict], axis=0),
        groups=np.concatenate([j313.groups, live.groups], axis=0),
    )


def batch_hash(batch: j264.TrainingBatch) -> str:
    """Deterministic SHA-256 hash over a TrainingBatch."""
    return memory_fit.batch_hash(batch)
