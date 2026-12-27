"""Hidden-tail continuation worlds for active investigation (J452).

Extends ``experiments.composed_world.cases`` ``clean`` (as ``immediate``) and
``conflict`` (as ``shallow_hit``, ``shallow_miss``, ``deep_hit``, ``deep_miss``)
with fixed budget ``d + 13`` and no hint of mode or horizon.

Uses lazy imports of sibling ``experiments.*`` modules so independent workers
and mock tests avoid top-level coupling.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterator, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, str]

RNG_NAMESPACE: int = 452
VEC_DIM: int = 32
SUCCESSOR_ID: int = 101
TAIL_1_ID: int = 102
TAIL_2_ID: int = 103
NO_GOAL_LEAF_ID: int = -99

MODES: Tuple[str, ...] = (
    "immediate",
    "shallow_hit",
    "shallow_miss",
    "deep_hit",
    "deep_miss",
)


def _composed_world_mod():
    from experiments import composed_world

    return composed_world


def budget_for_delay(delay: int) -> int:
    """Episode operation budget ``d + 13`` (including the terminal action)."""
    if not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay}")
    return delay + 13


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    vec = rng.standard_normal(VEC_DIM).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise RuntimeError("Drew zero-norm vector from standard_normal")
    return (vec / np.float32(norm)).astype(np.float32, copy=False)


def _distractor_vec(seed: int, i: int, d: int, s: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([RNG_NAMESPACE, seed, i, d, s]))
    return _unit_vec(rng)


def _copy_world(
    base: object,
    *,
    mode: str,
    delay: int,
    goal_leaf_id: int,
    extra_node_vecs: Dict[int, np.ndarray] | None = None,
    extra_edges: Dict[Tuple[int, int], int] | None = None,
) -> object:
    node_vecs: Dict[int, np.ndarray] = {
        nid: np.asarray(vec, dtype=np.float32).copy()
        for nid, vec in base.node_vecs.items()  # type: ignore[attr-defined]
    }
    edges: Dict[Tuple[int, int], int] = dict(base.edges)  # type: ignore[attr-defined]
    if extra_node_vecs:
        for nid, vec in extra_node_vecs.items():
            node_vecs[nid] = np.asarray(vec, dtype=np.float32).copy()
    if extra_edges:
        edges.update(extra_edges)

    goal_vec = np.asarray(base.goal_vec, dtype=np.float32).copy()  # type: ignore[attr-defined]
    w_vec_to_node = tuple(
        (np.asarray(vec, dtype=np.float32).copy(), int(nid))
        for vec, nid in base.w_vec_to_node  # type: ignore[attr-defined]
    )

    return replace(
        base,  # type: ignore[arg-type]
        mode=mode,
        goal_leaf_id=goal_leaf_id,
        node_vecs=node_vecs,
        edges=edges,
        goal_vec=goal_vec,
        w_vec_to_node=w_vec_to_node,
        memory=base.memory,  # type: ignore[attr-defined]
        budget=budget_for_delay(delay),
    )


def cases(
    seed: int,
    n: int,
    delays: Tuple[int, ...] = (1, 2, 3),
) -> Iterator[Tuple[CaseKey, object]]:
    """Yield ``((i, d, s, mode), MemoryWorld)`` for all 5 hidden-tail modes."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    cw = _composed_world_mod()
    for (i, d, s, mode), world in cw.cases(seed, n, sorted_delays):
        if mode == "clean":
            yield (i, d, s, "immediate"), _copy_world(
                world,
                mode="immediate",
                delay=d,
                goal_leaf_id=int(world.goal_leaf_id),  # type: ignore[attr-defined]
            )
        elif mode == "conflict":
            goal_vec = np.asarray(world.goal_vec, dtype=np.float32)  # type: ignore[attr-defined]
            distractor = _distractor_vec(seed, i, d, s)

            # shallow_hit: (101, 0) -> 102 (goal)
            yield (i, d, s, "shallow_hit"), _copy_world(
                world,
                mode="shallow_hit",
                delay=d,
                goal_leaf_id=TAIL_1_ID,
                extra_node_vecs={TAIL_1_ID: goal_vec},
                extra_edges={(SUCCESSOR_ID, 0): TAIL_1_ID},
            )
            # shallow_miss: (101, 0) absent, unreachable
            yield (i, d, s, "shallow_miss"), _copy_world(
                world,
                mode="shallow_miss",
                delay=d,
                goal_leaf_id=NO_GOAL_LEAF_ID,
            )
            # deep_hit: (101, 0) -> 102 (distractor), (102, 0) -> 103 (goal)
            yield (i, d, s, "deep_hit"), _copy_world(
                world,
                mode="deep_hit",
                delay=d,
                goal_leaf_id=TAIL_2_ID,
                extra_node_vecs={TAIL_1_ID: distractor, TAIL_2_ID: goal_vec},
                extra_edges={
                    (SUCCESSOR_ID, 0): TAIL_1_ID,
                    (TAIL_1_ID, 0): TAIL_2_ID,
                },
            )
            # deep_miss: (101, 0) -> 102 (distractor), (102, 0) absent, unreachable
            yield (i, d, s, "deep_miss"), _copy_world(
                world,
                mode="deep_miss",
                delay=d,
                goal_leaf_id=NO_GOAL_LEAF_ID,
                extra_node_vecs={TAIL_1_ID: distractor},
                extra_edges={(SUCCESSOR_ID, 0): TAIL_1_ID},
            )
