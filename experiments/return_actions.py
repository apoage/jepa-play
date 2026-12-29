"""Action execution and verification for bookmark RETURN/ABSTAIN choice (J759).

Turns bookmark forecasts into executed ``RETURN=3`` / ``ABSTAIN=5`` decisions
on independent clones of ``experiments.memory_world.MemoryEnv`` without using
private environment internals.
"""

from __future__ import annotations

import copy
from typing import Dict, Sequence

import numpy as np

from experiments.branch_env import (
    ABSTAIN,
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

from experiments import return_world
VALID_DELAYS = return_world.VALID_DELAYS
VALID_DECISIONS = (RETURN, ABSTAIN)
LURE_SEED_OFFSET = 7590000


def _make_lure(seed: int) -> np.ndarray:
    """Return an unseen normalized independent Gaussian lure for ``seed``."""
    rng = np.random.default_rng(LURE_SEED_OFFSET + int(seed))
    vec = rng.standard_normal(VEC_DIM).astype(np.float64)
    vec /= np.linalg.norm(vec)
    return vec.astype(np.float32)


def _attach_queries_and_labels(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Add ``queries [N, 3, 32]`` and ``labels [N, 3]`` to a dataset dict."""
    n_total = int(data["x"].shape[0])
    queries = np.zeros((n_total, 3, VEC_DIM), dtype=np.float32)
    labels = np.zeros((n_total, 3), dtype=bool)
    lure_cache: Dict[int, np.ndarray] = {}

    for i in range(n_total):
        seed = int(data["seed"][i])
        if seed not in lure_cache:
            lure_cache[seed] = _make_lure(seed)
        preview0 = data["x"][i, 1]
        preview1 = data["x"][i, 3]
        lure = lure_cache[seed]
        saved = data["future"][i, 1]

        queries[i, 0] = preview0
        queries[i, 1] = preview1
        queries[i, 2] = lure

        labels[i, 0] = bool(np.array_equal(preview0, saved))
        labels[i, 1] = bool(np.array_equal(preview1, saved))
        labels[i, 2] = bool(np.array_equal(lure, saved))

    out = dict(data)
    out["queries"] = queries
    out["labels"] = labels
    return out


def _build_overwrite(seeds: Sequence[int], delays: Sequence[int]) -> Dict[str, np.ndarray]:
    """Build overwrite challenge where both preview commands are SAVE.

    Deduplicates identical histories by retaining only ``slot=1`` (latest),
    for both preview orderings.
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

    n_total = len(seeds_list) * len(delays_list) * 2
    max_t = 6 + max(delays_list)

    x = np.zeros((n_total, max_t, VEC_DIM), dtype=np.float32)
    actions = np.zeros((n_total, max_t), dtype=np.int32)
    mask = np.zeros((n_total, max_t), dtype=bool)
    current = np.zeros((n_total, VEC_DIM), dtype=np.float32)
    future = np.zeros((n_total, 2, VEC_DIM), dtype=np.float32)
    seed_arr = np.zeros((n_total,), dtype=np.int32)
    delay_arr = np.zeros((n_total,), dtype=np.int32)
    order_arr = np.zeros((n_total,), dtype=np.int32)
    slot_arr = np.ones((n_total,), dtype=np.int32)

    idx = 0
    for seed in seeds_list:
        for delay in delays_list:
            for order in (0, 1):
                world = make_world(
                    seed=seed,
                    delay=delay,
                    order=order,
                    goal=0,
                    mode="offline_complete",
                )
                env = MemoryEnv(world)
                observation = env.reset()

                cmds = [
                    INSPECT_0,
                    SAVE,
                    INSPECT_0,
                    SAVE,
                    *[INSPECT_0] * delay,
                    INSPECT_0,
                    INSPECT_0,
                ]
                for t, cmd in enumerate(cmds):
                    x[idx, t] = observation[:VEC_DIM]
                    actions[idx, t] = cmd
                    mask[idx, t] = True

                    observation, outcome, done = env.step(cmd)
                    if done:
                        raise RuntimeError(
                            f"Unexpected terminal at step {t} "
                            f"(seed={seed}, delay={delay}, order={order})"
                        )
                    if cmd == SAVE and outcome != OUTCOME_SAVED:
                        raise RuntimeError(f"Expected OUTCOME_SAVED, got {outcome}")
                    if cmd == INSPECT_0 and outcome != OUTCOME_MOVED:
                        raise RuntimeError(f"Expected OUTCOME_MOVED, got {outcome}")
                    if cmd == INSPECT_1 and outcome != OUTCOME_DEAD_EDGE:
                        raise RuntimeError(f"Expected OUTCOME_DEAD_EDGE, got {outcome}")
                    if outcome == OUTCOME_INVALID or env.invalid != 0:
                        raise RuntimeError(
                            f"Invalid step at t={t} cmd={cmd} outcome={outcome}"
                        )

                current[idx] = observation[:VEC_DIM]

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


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    *,
    overwrite: bool = False,
) -> Dict[str, np.ndarray]:
    """Build bookmark-return action dataset with queries and ground-truth labels.

    When ``overwrite=False``, calls ``return_world.build(seeds, delays)``.
    When ``overwrite=True``, both preview commands are ``SAVE`` and only
    ``slot=1`` (latest) rows are retained for both preview orderings.
    """
    base = (
        _build_overwrite(seeds, delays)
        if overwrite
        else return_world.build(seeds, delays)
    )
    return _attach_queries_and_labels(base)


def execute(data: Dict[str, np.ndarray], decisions: np.ndarray) -> np.ndarray:
    """Replay masked histories in ``MemoryEnv`` and verify executed policy decisions.

    Parameters
    ----------
    data:
        Dataset dictionary produced by ``build(...)``.
    decisions:
        Integer array of shape ``[N, 3]`` with values in ``{RETURN (3), ABSTAIN (5)}``.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``[N, 3]`` where each entry is ``True`` iff:
        - ``RETURN`` restored a vector equal to the query without error/termination.
        - ``ABSTAIN`` terminated the episode and the query was absent from the bookmark.
    """
    dec = np.asarray(decisions)
    n_total = int(data["x"].shape[0])
    if dec.shape != (n_total, 3):
        raise ValueError(f"decisions must have shape ({n_total}, 3), got {dec.shape}")
    if not np.issubdtype(dec.dtype, np.integer):
        raise ValueError(f"decisions must have integer dtype, got {dec.dtype}")
    if not np.all((dec == RETURN) | (dec == ABSTAIN)):
        bad = np.unique(dec[(dec != RETURN) & (dec != ABSTAIN)])
        raise ValueError(
            f"decisions must contain only RETURN ({RETURN}) or ABSTAIN ({ABSTAIN}), got {bad}"
        )

    results = np.zeros((n_total, 3), dtype=bool)
    x_all = np.asarray(data["x"], dtype=np.float32)
    act_all = np.asarray(data["actions"], dtype=np.int32)
    mask_all = np.asarray(data["mask"], dtype=bool)
    cur_all = np.asarray(data["current"], dtype=np.float32)
    queries_all = np.asarray(data["queries"], dtype=np.float32)

    for i in range(n_total):
        mask_i = mask_all[i]
        # Verify mask is a contiguous prefix of True values.
        seen_false = False
        for flag in mask_i:
            if not flag:
                seen_false = True
            elif seen_false:
                raise ValueError(f"Non-contiguous mask at row {i}")

        world = make_world(
            seed=int(data["seed"][i]),
            delay=int(data["delay"][i]),
            order=int(data["order"][i]),
            goal=0,
            mode="offline_complete",
        )
        env = MemoryEnv(world)
        obs = env.reset()

        for t in range(int(mask_i.shape[0])):
            if not mask_i[t]:
                break
            if not np.array_equal(obs[:VEC_DIM], x_all[i, t]):
                raise ValueError(f"Public cursor prefix mismatch at row {i}, step {t}")
            cmd = int(act_all[i, t])
            obs, outcome, done = env.step(cmd)
            if done or outcome == OUTCOME_INVALID or env.invalid != 0:
                raise ValueError(
                    f"Invalid history replay at row {i}, step {t}: "
                    f"done={done}, outcome={outcome}, invalid={env.invalid}"
                )

        if not np.array_equal(obs[:VEC_DIM], cur_all[i]):
            raise ValueError(f"Current vector mismatch at row {i}")

        for j in range(3):
            q = queries_all[i, j]
            cmd = int(dec[i, j])
            clone = copy.deepcopy(env)
            out_obs, out_outcome, out_done = clone.step(cmd)
            if cmd == RETURN:
                results[i, j] = bool(
                    (not out_done)
                    and out_outcome == OUTCOME_RESTORED
                    and clone.invalid == 0
                    and np.array_equal(out_obs[:VEC_DIM], q)
                )
            else:  # ABSTAIN
                probe = copy.deepcopy(env)
                probe_obs, probe_outcome, _ = probe.step(RETURN)
                absent = (probe_outcome != OUTCOME_RESTORED) or (
                    not np.array_equal(probe_obs[:VEC_DIM], q)
                )
                results[i, j] = bool(out_done and absent)

    return results
