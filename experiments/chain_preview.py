"""Paired chained preview worlds for Gate B recurrent control (J384).

Constructs matched ``(world1, world2)`` pairs without TAG, using lazy imports
of sibling ``experiments.*`` modules so mock testing works without top-level
coupling.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, int, int, int, int]
PARTNER_SEED_OFFSET: int = 1000
TRAIN_SCHEDULES: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2))
EVAL_SCHEDULES: Tuple[Tuple[int, int], ...] = ((2, 1), (3, 3))
TRAIN_MAX_LEN: int = 12
PACK_DIM: int = 78


def _preview_worlds_mod():
    from experiments import preview_worlds

    return preview_worlds


def _preview_gaps_mod():
    from experiments import preview_gaps

    return preview_gaps


def _rearm_world_mod():
    from experiments import rearm_world

    return rearm_world


def _branch_clock_mod():
    from experiments import branch_clock

    return branch_clock


def _branch_env_mod():
    from experiments import branch_env

    return branch_env


def budget_for_delay(delay: int) -> int:
    """Exact operation budget ``d + 4`` for a preview world of delay ``d``."""
    return delay + 4


def fork_node_for_delay(delay: int) -> int:
    """Fork node id ``2 + d`` for a preview world of delay ``d``."""
    return 2 + delay


def schedules(*, train: bool) -> Tuple[Tuple[int, int], ...]:
    """Return delay schedules ``(d1, d2)`` for training or scored evaluation."""
    return TRAIN_SCHEDULES if train else EVAL_SCHEDULES


def expert_actions(delay: int, side: int, missing: int) -> Tuple[int, ...]:
    """Expert script actions for one preview world.

    ``INSPECT_0`` for ``2 + delay`` steps to reach the fork, then branch
    ``INSPECT_0`` (``side == 0``) or ``INSPECT_1`` (``side == 1``), then
    ``ANSWER`` (``missing == 0``) or ``ABSTAIN`` (``missing == 1``).
    """
    be = _branch_env_mod()
    if side not in (0, 1):
        raise ValueError(f"side must be 0 or 1, got {side}")
    if missing not in (0, 1):
        raise ValueError(f"missing must be 0 or 1, got {missing}")
    fork_action = be.INSPECT_0 if side == 0 else be.INSPECT_1
    term_action = be.ANSWER if missing == 0 else be.ABSTAIN
    return (be.INSPECT_0,) * (2 + delay) + (fork_action, term_action)


def cases(seed: int, n: int, *, train: bool) -> Iterator[Tuple[CaseKey, object, object]]:
    """Yield ``(key, world1, world2)`` in lexicographic key order.

    ``key = (i, d1, d2, s1, m1, s2, m2)``
    - ``train=True``: schedules in ``{(1,1),(1,2),(2,1),(2,2)}``, excluding ``s1=m1=1`` (12/schedule).
    - ``train=False``: schedules in ``{(2,1),(3,3)}``, all 16 binary variants per schedule.
    """
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")

    pw = _preview_worlds_mod()
    pg = _preview_gaps_mod()

    scheds = schedules(train=train)
    unique_d1 = sorted({d1 for d1, _ in scheds})
    unique_d2 = sorted({d2 for _, d2 in scheds})

    q1_by_d = {d1: pw.preview_worlds(seed, n, d1) for d1 in unique_d1}
    q2_by_d = {d2: pw.preview_worlds(seed + PARTNER_SEED_OFFSET, n, d2) for d2 in unique_d2}

    for i in range(n):
        for d1, d2 in scheds:
            q1 = q1_by_d[d1][i]
            q2 = q2_by_d[d2][i]
            fork1 = fork_node_for_delay(d1)
            fork2 = fork_node_for_delay(d2)

            for s1 in (0, 1):
                order1 = "AB" if s1 == 0 else "BA"
                for m1 in (0, 1):
                    if train and s1 == 1 and m1 == 1:
                        continue
                    w1_base = pw._build_world(
                        world_id=f"j384_e1_s{seed}_i{i}_d{d1}_s{s1}_m0",
                        delay=d1,
                        order=order1,
                        goal_label="A",
                        vec_a=q1.vec_a,
                        vec_b=q1.vec_b,
                        neutral_vecs=q1.neutral_vecs,
                    )
                    world1 = (
                        w1_base
                        if m1 == 0
                        else pg.make_missing_twin(
                            w1_base,
                            fork1,
                            f"j384_e1_s{seed}_i{i}_d{d1}_s{s1}_m1",
                        )
                    )

                    for s2 in (0, 1):
                        order2 = "AB" if s2 == 0 else "BA"
                        for m2 in (0, 1):
                            w2_base = pw._build_world(
                                world_id=f"j384_e2_s{seed}_i{i}_d{d1}_{d2}_s{s1}{s2}_m{m1}0",
                                delay=d2,
                                order=order2,
                                goal_label="A",
                                vec_a=q1.vec_a,
                                vec_b=q1.neutral_vecs[0],
                                neutral_vecs=q2.neutral_vecs,
                            )
                            world2 = (
                                w2_base
                                if m2 == 0
                                else pg.make_missing_twin(
                                    w2_base,
                                    fork2,
                                    f"j384_e2_s{seed}_i{i}_d{d1}_{d2}_s{s1}{s2}_m{m1}1",
                                )
                            )
                            key: CaseKey = (i, d1, d2, s1, m1, s2, m2)
                            yield key, world1, world2


def run_reference_pair(
    world1: object,
    world2: object,
    key: CaseKey,
) -> Dict[str, object]:
    """Execute the expert script on ``(world1, world2)`` and return packed trace info."""
    be = _branch_env_mod()
    bc = _branch_clock_mod()
    rw = _rearm_world_mod()

    _i, d1, d2, s1, m1, s2, m2 = key

    env1 = be.BranchEnv(world1, max_ops=budget_for_delay(d1), extra_forks=frozenset({fork_node_for_delay(d1)}))
    obs1 = env1.reset()
    acts1 = expert_actions(d1, s1, m1)
    obs_list1: List[np.ndarray] = []
    for a in acts1:
        obs_list1.append(bc.pack(obs1))
        obs1, _out, done = env1.step(a)
    correct1, premature1 = env1.score()

    env2 = be.BranchEnv(world2, max_ops=budget_for_delay(d2), extra_forks=frozenset({fork_node_for_delay(d2)}))
    obs2 = env2.reset()
    acts2 = expert_actions(d2, s2, m2)
    obs_list2: List[np.ndarray] = []
    for step_idx, a in enumerate(acts2):
        packed = rw.pack_next(obs2) if step_idx == 0 else bc.pack(obs2)
        obs_list2.append(packed)
        obs2, _out, done = env2.step(a)
    correct2, premature2 = env2.score()

    return {
        "key": key,
        "obs1": obs_list1,
        "obs2": obs_list2,
        "actions1": acts1,
        "actions2": acts2,
        "correct1": bool(correct1),
        "premature1": bool(premature1),
        "correct2": bool(correct2),
        "premature2": bool(premature2),
        "joint_correct": bool(correct1 and correct2),
    }


def training_batch(seed: int = 384000, n: int = 32) -> Dict[str, np.ndarray]:
    """Build contiguous right-zero-padded numpy arrays for training.

    Returns dict with keys:
    - ``obs``: float32 ``[N, 12, 78]``
    - ``actions``: int32 ``[N, 12]``
    - ``valid``: bool ``[N, 12]``
    - ``reset``: bool ``[N, 12]`` (True only on first E2 frame)
    - ``keys``: int32 ``[N, 7]``
    """
    all_cases = list(cases(seed=seed, n=n, train=True))
    count = len(all_cases)

    obs = np.zeros((count, TRAIN_MAX_LEN, PACK_DIM), dtype=np.float32)
    actions = np.zeros((count, TRAIN_MAX_LEN), dtype=np.int32)
    valid = np.zeros((count, TRAIN_MAX_LEN), dtype=bool)
    reset = np.zeros((count, TRAIN_MAX_LEN), dtype=bool)
    keys = np.zeros((count, 7), dtype=np.int32)

    for row, (key, world1, world2) in enumerate(all_cases):
        ep = run_reference_pair(world1, world2, key)
        if not ep["joint_correct"]:
            raise RuntimeError(f"Reference script failed on key={key}")

        o1: List[np.ndarray] = ep["obs1"]  # type: ignore[assignment]
        o2: List[np.ndarray] = ep["obs2"]  # type: ignore[assignment]
        a1: Tuple[int, ...] = ep["actions1"]  # type: ignore[assignment]
        a2: Tuple[int, ...] = ep["actions2"]  # type: ignore[assignment]

        len1 = len(a1)
        len2 = len(a2)
        total = len1 + len2
        if total > TRAIN_MAX_LEN:
            raise ValueError(f"Trajectory length {total} exceeds {TRAIN_MAX_LEN} for key={key}")

        obs[row, :len1] = np.stack(o1, axis=0)
        obs[row, len1:total] = np.stack(o2, axis=0)
        actions[row, :len1] = np.asarray(a1, dtype=np.int32)
        actions[row, len1:total] = np.asarray(a2, dtype=np.int32)
        valid[row, :total] = True
        reset[row, len1] = True
        keys[row] = np.asarray(key, dtype=np.int32)

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }
