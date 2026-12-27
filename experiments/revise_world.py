"""Paired revision worlds for Gate B recurrent control (J394).

Constructs matched ``(direct, switch, gap)`` triples for both tentative sides
``s in {0, 1}`` using lazy imports of sibling ``experiments.*`` modules so mock
testing works without top-level coupling.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Iterator, List, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, int]
TRAIN_SEED: int = 394000
TRAIN_N: int = 128
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
TRAIN_MAX_LEN: int = 9
PACK_DIM: int = 78

KIND_DIRECT: int = 0
KIND_SWITCH: int = 1
KIND_GAP: int = 2
KINDS: Tuple[int, ...] = (KIND_DIRECT, KIND_SWITCH, KIND_GAP)


def _preview_worlds_mod():
    from experiments import preview_worlds

    return preview_worlds


def _preview_gaps_mod():
    from experiments import preview_gaps

    return preview_gaps


def _branch_clock_mod():
    from experiments import branch_clock

    return branch_clock


def _branch_env_mod():
    from experiments import branch_env

    return branch_env


def budget_for_delay(delay: int) -> int:
    """Operation budget ``d + 7`` for a revision world of delay ``d``."""
    if not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay}")
    return delay + 7


def fork_node_for_delay(delay: int) -> int:
    """Fork node id ``d + 2`` for a revision world of delay ``d``."""
    if not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay}")
    return delay + 2


def expert_actions(d: int, s: int, kind: int) -> Tuple[int, ...]:
    """Expert script actions for one ``(d, s, kind)`` revision episode.

    - ``INSPECT_0`` ``d + 2`` times to reach the fork
    - ``SAVE`` at the fork landmark
    - ``INSPECT_0`` (``s == 0``) or ``INSPECT_1`` (``s == 1``)
    - If ``kind == 0`` (direct): ``ANSWER`` (total ``d + 5`` ops)
    - If ``kind == 1`` (switch): ``RETURN``, inspect opposite ``2 - s``, ``ANSWER`` (``d + 7``)
    - If ``kind == 2`` (gap): ``RETURN``, inspect opposite ``2 - s``, ``ABSTAIN`` (``d + 7``)
    """
    be = _branch_env_mod()
    if not isinstance(d, int) or d < 1:
        raise ValueError(f"d must be a positive integer, got {d}")
    if s not in (0, 1):
        raise ValueError(f"s must be 0 or 1, got {s}")
    if kind not in KINDS:
        raise ValueError(f"kind must be in {KINDS}, got {kind}")

    prefix = (be.INSPECT_0,) * (d + 2) + (be.SAVE, 1 + s)
    if kind == KIND_DIRECT:
        return prefix + (be.ANSWER,)
    opp = 2 - s
    if kind == KIND_SWITCH:
        return prefix + (be.RETURN, opp, be.ANSWER)
    return prefix + (be.RETURN, opp, be.ABSTAIN)


def _make_switch_world(base_world: object, d: int, s: int, world_id: str) -> object:
    """Swap only the two leaf vectors and update winning_side and goal_node_id."""
    fork_id = fork_node_for_delay(d)
    leaf_0 = fork_id + 1
    leaf_1 = fork_id + 2

    node_vecs = {nid: vec.copy() for nid, vec in base_world.node_vecs.items()}  # type: ignore[attr-defined]
    vec_0 = node_vecs[leaf_0].copy()
    vec_1 = node_vecs[leaf_1].copy()
    node_vecs[leaf_0] = vec_1
    node_vecs[leaf_1] = vec_0

    new_winning_side = 1 - s
    new_goal_node_id = leaf_0 if new_winning_side == 0 else leaf_1

    return dataclasses.replace(
        base_world,
        world_id=world_id,
        winning_side=new_winning_side,
        goal_node_id=new_goal_node_id,
        node_vecs=node_vecs,
        edges=dict(base_world.edges),  # type: ignore[attr-defined]
        goal_vec=base_world.goal_vec.copy(),  # type: ignore[attr-defined]
    )


def cases(
    seed: int,
    n: int,
    delays: Tuple[int, ...] = TRAIN_DELAYS,
) -> Iterator[Tuple[CaseKey, object]]:
    """Yield ``(key, world)`` in sorted ``key = (i, d, s, kind)`` order."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    pw = _preview_worlds_mod()
    pg = _preview_gaps_mod()

    q_by_d = {d: pw.preview_worlds(seed, n, d) for d in sorted_delays}

    for i in range(n):
        for d in sorted_delays:
            q = q_by_d[d][i]
            fork_id = fork_node_for_delay(d)
            for s in (0, 1):
                order = "AB" if s == 0 else "BA"
                base = pw._build_world(
                    world_id=f"j394_s{seed}_i{i}_d{d}_s{s}_k0",
                    delay=d,
                    order=order,
                    goal_label="A",
                    vec_a=q.vec_a,
                    vec_b=q.vec_b,
                    neutral_vecs=q.neutral_vecs,
                )
                switch = _make_switch_world(
                    base,
                    d=d,
                    s=s,
                    world_id=f"j394_s{seed}_i{i}_d{d}_s{s}_k1",
                )
                gap = pg.make_missing_twin(
                    switch,
                    fork_id,
                    f"j394_s{seed}_i{i}_d{d}_s{s}_k2",
                )
                yield (i, d, s, KIND_DIRECT), base
                yield (i, d, s, KIND_SWITCH), switch
                yield (i, d, s, KIND_GAP), gap


def expert_inputs(key: CaseKey, world: object) -> np.ndarray:
    """Execute expert actions on ``world`` and return FP32 packed inputs ``[T, 78]``."""
    be = _branch_env_mod()
    bc = _branch_clock_mod()

    _i, d, s, kind = key
    acts = expert_actions(d, s, kind)
    fork_id = fork_node_for_delay(d)
    env = be.BranchEnv(world, max_ops=budget_for_delay(d), extra_forks=frozenset({fork_id}))
    obs = env.reset()

    packed_steps: List[np.ndarray] = []
    for a in acts:
        packed_steps.append(np.asarray(bc.pack(obs), dtype=np.float32))
        obs, _out, _done = env.step(a)

    correct, premature = env.score()
    if not correct or premature or env._invalid_ops != 0:
        raise RuntimeError(
            f"Expert failed on key={key}: correct={correct} premature={premature} "
            f"invalid_ops={env._invalid_ops} terminated_by={env._terminated_by}"
        )

    return np.stack(packed_steps, axis=0).astype(np.float32, copy=False)


def training_batch(
    seed: int = TRAIN_SEED,
    n: int = TRAIN_N,
    delays: Tuple[int, ...] = TRAIN_DELAYS,
) -> Dict[str, np.ndarray]:
    """Build contiguous right-zero-padded numpy arrays for training.

    Returns dict matching ``chain_preview.training_batch`` schema:
    - ``obs``: float32 ``[N, 9, 78]``
    - ``actions``: int32 ``[N, 9]``
    - ``valid``: bool ``[N, 9]``
    - ``reset``: bool ``[N, 9]`` (all False)
    - ``keys``: int32 ``[N, 7]`` with synthetic compatibility key ``[i, d, 1, s, kind, 0, 0]``
    """
    all_cases = list(cases(seed=seed, n=n, delays=delays))
    count = len(all_cases)

    obs = np.zeros((count, TRAIN_MAX_LEN, PACK_DIM), dtype=np.float32)
    actions = np.zeros((count, TRAIN_MAX_LEN), dtype=np.int32)
    valid = np.zeros((count, TRAIN_MAX_LEN), dtype=bool)
    reset = np.zeros((count, TRAIN_MAX_LEN), dtype=bool)
    keys = np.zeros((count, 7), dtype=np.int32)

    for row, (key, world) in enumerate(all_cases):
        i, d, s, kind = key
        acts = expert_actions(d, s, kind)
        inputs = expert_inputs(key, world)
        length = len(acts)
        if length > TRAIN_MAX_LEN:
            raise ValueError(f"Trajectory length {length} exceeds {TRAIN_MAX_LEN} for key={key}")

        obs[row, :length] = inputs
        actions[row, :length] = np.asarray(acts, dtype=np.int32)
        valid[row, :length] = True
        keys[row] = np.asarray((i, d, 1, s, kind, 0, 0), dtype=np.int32)

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }
