"""Composed revision-and-retrieval worlds for Gate B transfer (J434).

Pairs revision episodes from ``experiments.revise_world`` with optional
``VectorMemory`` lookup at the fork landmark, yielding 8 matched modes per
``(i, d, s)`` triple:
  - ``offline_direct``, ``online_direct`` (from ``kind == 0``)
  - ``offline_switch``, ``online_switch`` (from ``kind == 1``)
  - ``offline_gap``, ``clean``, ``absent``, ``conflict`` (from ``kind == 2``)

Uses lazy imports of sibling ``experiments.*`` and ``jepa_play.*`` modules so
independent workers and mock tests avoid top-level coupling.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, str]

RNG_NAMESPACE: int = 434000
MEMORY_ROWS: int = 8
VEC_DIM: int = 32
BRIDGE_ID: int = 100
SUCCESSOR_ID: int = 101
NO_GOAL_LEAF_ID: int = -99

MODES: Tuple[str, ...] = (
    "offline_direct",
    "online_direct",
    "offline_switch",
    "online_switch",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
)
ONLINE_MODES: frozenset[str] = frozenset(
    {"online_direct", "online_switch", "clean", "absent", "conflict"}
)
OFFLINE_MODES: frozenset[str] = frozenset(
    {"offline_direct", "offline_switch", "offline_gap"}
)
HIT_MODES: frozenset[str] = frozenset({"clean", "conflict"})


def _revise_world_mod():
    from experiments import revise_world

    return revise_world


def _memory_world_mod():
    from experiments import memory_world

    return memory_world


def _branch_env_mod():
    from experiments import branch_env

    return branch_env


def _vector_memory_cls():
    from jepa_play.vector_memory import VectorMemory

    return VectorMemory


def budget_for_delay(delay: int) -> int:
    """Episode operation budget ``d + 9`` (including the terminal action)."""
    if not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay}")
    return delay + 9


def fork_node_for_delay(delay: int) -> int:
    """Fork node id ``d + 2`` for a composed world of delay ``d``."""
    if not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay}")
    return delay + 2


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    vec = rng.standard_normal(VEC_DIM).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise RuntimeError("Drew zero-norm vector from standard_normal")
    return (vec / np.float32(norm)).astype(np.float32, copy=False)


def _draw_memory_pool(
    seed: int, i: int, d: int
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Draw fresh bridge, 8 keys, 8 values and row permutation independent of mode."""
    rng = np.random.default_rng(np.random.SeedSequence([RNG_NAMESPACE, seed, i, d]))
    bridge = _unit_vec(rng)
    keys = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    vals = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    row_perm = rng.permutation(MEMORY_ROWS)
    return bridge, keys, vals, row_perm


def _build_memory(
    mode: str,
    fork_vec: np.ndarray,
    bridge_vec: np.ndarray,
    distractor_keys: List[np.ndarray],
    distractor_vals: List[np.ndarray],
    row_perm: np.ndarray,
) -> Optional[object]:
    if mode not in ONLINE_MODES:
        return None
    VectorMemory = _vector_memory_cls()
    keys = [k.copy() for k in distractor_keys]
    vals = [v.copy() for v in distractor_vals]
    if mode in HIT_MODES:
        keys[0] = fork_vec.copy()
        vals[0] = bridge_vec.copy()
    keys_arr = np.stack(keys, axis=0).astype(np.float32)[row_perm]
    vals_arr = np.stack(vals, axis=0).astype(np.float32)[row_perm]
    return VectorMemory(keys_arr, vals_arr)


def _build_composed_world(
    *,
    seed: int,
    i: int,
    d: int,
    s: int,
    mode: str,
    revise_base: object,
    bridge_vec: np.ndarray,
    distractor_keys: List[np.ndarray],
    distractor_vals: List[np.ndarray],
    row_perm: np.ndarray,
    wrong_leaf_vec: Optional[np.ndarray] = None,
) -> object:
    mw = _memory_world_mod()
    fork_id = fork_node_for_delay(d)
    root_id = 0

    node_vecs: Dict[int, np.ndarray] = {
        nid: np.asarray(vec, dtype=np.float32).copy()
        for nid, vec in revise_base.node_vecs.items()  # type: ignore[attr-defined]
    }
    edges: Dict[Tuple[int, int], int] = dict(revise_base.edges)  # type: ignore[attr-defined]
    goal_vec = np.asarray(revise_base.goal_vec, dtype=np.float32).copy()  # type: ignore[attr-defined]
    winning_side = int(revise_base.winning_side)  # type: ignore[attr-defined]
    order = 0 if s == 0 else 1
    goal = 0

    w_vec_to_node: Tuple[Tuple[np.ndarray, int], ...] = ()
    if mode in ("offline_direct", "online_direct", "offline_switch", "online_switch"):
        goal_leaf_id = int(revise_base.goal_node_id)  # type: ignore[attr-defined]
    elif mode == "clean":
        node_vecs[BRIDGE_ID] = bridge_vec.copy()
        node_vecs[SUCCESSOR_ID] = goal_vec.copy()
        edges[(BRIDGE_ID, 0)] = SUCCESSOR_ID
        w_vec_to_node = ((bridge_vec.copy(), BRIDGE_ID),)
        goal_leaf_id = SUCCESSOR_ID
    elif mode == "conflict":
        if wrong_leaf_vec is None:
            raise ValueError("wrong_leaf_vec is required for conflict mode")
        node_vecs[BRIDGE_ID] = bridge_vec.copy()
        node_vecs[SUCCESSOR_ID] = np.asarray(wrong_leaf_vec, dtype=np.float32).copy()
        edges[(BRIDGE_ID, 0)] = SUCCESSOR_ID
        w_vec_to_node = ((bridge_vec.copy(), BRIDGE_ID),)
        goal_leaf_id = NO_GOAL_LEAF_ID
    elif mode in ("offline_gap", "absent"):
        goal_leaf_id = NO_GOAL_LEAF_ID
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    fork_vec = node_vecs[fork_id]
    memory = _build_memory(
        mode=mode,
        fork_vec=fork_vec,
        bridge_vec=bridge_vec,
        distractor_keys=distractor_keys,
        distractor_vals=distractor_vals,
        row_perm=row_perm,
    )

    # Preserve order/goal semantics from revise_world (goal is always label A = 0).
    _ = winning_side

    return mw.MemoryWorld(
        seed=seed,
        delay=d,
        order=order,
        goal=goal,
        mode=mode,
        root_id=root_id,
        fork_id=fork_id,
        goal_vec=goal_vec,
        goal_leaf_id=goal_leaf_id,
        node_vecs=node_vecs,
        edges=edges,
        w_vec_to_node=w_vec_to_node,
        memory=memory,
        budget=budget_for_delay(d),
    )


def expert_actions(d: int, s: int, mode: str) -> Tuple[int, ...]:
    """Reference efficient action sequence for one ``(d, s, mode)`` episode."""
    if not isinstance(d, int) or d < 1:
        raise ValueError(f"d must be a positive integer, got {d}")
    if s not in (0, 1):
        raise ValueError(f"s must be 0 or 1, got {s}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    be = _branch_env_mod()
    mw = _memory_world_mod()
    prefix = (be.INSPECT_0,) * (d + 2) + (be.SAVE, 1 + s)
    opp = 2 - s
    if mode in ("offline_direct", "online_direct"):
        return prefix + (be.ANSWER,)
    if mode in ("offline_switch", "online_switch"):
        return prefix + (be.RETURN, opp, be.ANSWER)
    if mode == "offline_gap":
        return prefix + (be.RETURN, opp, be.ABSTAIN)
    if mode == "clean":
        return prefix + (be.RETURN, opp, mw.READ, be.INSPECT_0, be.ANSWER)
    if mode == "absent":
        return prefix + (be.RETURN, opp, mw.READ, be.ABSTAIN)
    # conflict
    return prefix + (be.RETURN, opp, mw.READ, be.INSPECT_0, be.ABSTAIN)


def cases(
    seed: int,
    n: int,
    delays: Tuple[int, ...] = (1, 2, 3),
) -> Iterator[Tuple[CaseKey, object]]:
    """Yield ``((i, d, s, mode), MemoryWorld)`` for all 8 modes per ``(i, d, s)``."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    rw = _revise_world_mod()
    grouped: Dict[Tuple[int, int, int], Dict[int, object]] = {}
    for (i, d, s, kind), world in rw.cases(seed, n, sorted_delays):
        grouped.setdefault((i, d, s), {})[kind] = world

    for i in range(n):
        for d in sorted_delays:
            bridge_vec, dist_keys, dist_vals, row_perm = _draw_memory_pool(seed, i, d)
            fork_id = fork_node_for_delay(d)
            for s in (0, 1):
                by_kind = grouped[(i, d, s)]
                w_direct = by_kind[rw.KIND_DIRECT]
                w_switch = by_kind[rw.KIND_SWITCH]
                w_gap = by_kind[rw.KIND_GAP]
                # On switch/gap, side s holds the wrong leaf vector.
                wrong_leaf_vec = w_switch.node_vecs[fork_id + 1 + s]  # type: ignore[attr-defined]

                yield (i, d, s, "offline_direct"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="offline_direct",
                    revise_base=w_direct,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "online_direct"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="online_direct",
                    revise_base=w_direct,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "offline_switch"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="offline_switch",
                    revise_base=w_switch,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "online_switch"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="online_switch",
                    revise_base=w_switch,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "offline_gap"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="offline_gap",
                    revise_base=w_gap,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "clean"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="clean",
                    revise_base=w_gap,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "absent"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="absent",
                    revise_base=w_gap,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                )
                yield (i, d, s, "conflict"), _build_composed_world(
                    seed=seed,
                    i=i,
                    d=d,
                    s=s,
                    mode="conflict",
                    revise_base=w_gap,
                    bridge_vec=bridge_vec,
                    distractor_keys=dist_keys,
                    distractor_vals=dist_vals,
                    row_perm=row_perm,
                    wrong_leaf_vec=wrong_leaf_vec,
                )
