"""Revisit-world continuation benchmark (J475).

Builds 4 matched modes per ``(i, d, s)`` triple:
  - ``branch_hit``: copy of ``branch_miss`` with edge ``0`` from the first
    leaf (fork edge ``1 + s``) to new node ``104`` carrying ``goal_vec``,
    ``goal_leaf_id = 104``, and opposite fork edge ``(fork_id, 2 - s)`` removed.
  - ``branch_miss``: ``composed_world`` ``online_switch`` copied via
    ``hidden_tail._copy_world`` (budget ``d + 13``).
  - ``bridge_hit``: ``hidden_tail`` ``shallow_hit`` renamed to ``bridge_hit``.
  - ``bridge_miss``: ``hidden_tail`` ``shallow_miss`` renamed to ``bridge_miss``.

Uses lazy imports of sibling ``experiments.*`` modules so independent workers
and mock tests avoid top-level coupling.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterator, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, str]

BRANCH_TAIL_ID: int = 104
MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)


def _composed_world_mod():
    from experiments import composed_world

    return composed_world


def _hidden_tail_mod():
    from experiments import hidden_tail

    return hidden_tail


def budget_for_delay(delay: int) -> int:
    """Episode operation budget ``d + 13`` (including the terminal action)."""
    return _hidden_tail_mod().budget_for_delay(delay)


def _make_branch_hit(branch_miss: object, s: int) -> object:
    ht = _hidden_tail_mod()
    fork_id = int(branch_miss.fork_id)  # type: ignore[attr-defined]
    first_edge = (fork_id, s)
    opp_edge = (fork_id, 1 - s)
    first_leaf_id = int(branch_miss.edges[first_edge])  # type: ignore[attr-defined]
    goal_vec = np.asarray(branch_miss.goal_vec, dtype=np.float32).copy()  # type: ignore[attr-defined]

    world = ht._copy_world(
        branch_miss,
        mode="branch_hit",
        delay=int(branch_miss.delay),  # type: ignore[attr-defined]
        goal_leaf_id=BRANCH_TAIL_ID,
        extra_node_vecs={BRANCH_TAIL_ID: goal_vec},
        extra_edges={(first_leaf_id, 0): BRANCH_TAIL_ID},
    )
    world.edges.pop(opp_edge, None)  # type: ignore[attr-defined]
    return world


def cases(
    seed: int,
    n: int,
    delays: Tuple[int, ...] = (1, 3, 6),
) -> Iterator[Tuple[CaseKey, object]]:
    """Yield ``((i, d, s, mode), MemoryWorld)`` for all 4 revisit modes."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    cw = _composed_world_mod()
    ht = _hidden_tail_mod()

    branch_worlds: Dict[Tuple[int, int, int], Dict[str, object]] = {}
    for (i, d, s, mode), world in cw.cases(seed, n, sorted_delays):
        if mode == "online_switch":
            branch_miss = ht._copy_world(
                world,
                mode="branch_miss",
                delay=d,
                goal_leaf_id=int(world.goal_leaf_id),  # type: ignore[attr-defined]
            )
            branch_hit = _make_branch_hit(branch_miss, s)
            branch_worlds[(i, d, s)] = {
                "branch_hit": branch_hit,
                "branch_miss": branch_miss,
            }

    bridge_worlds: Dict[Tuple[int, int, int], Dict[str, object]] = {}
    for (i, d, s, mode), world in ht.cases(seed, n, sorted_delays):
        if mode == "shallow_hit":
            bridge_worlds.setdefault((i, d, s), {})["bridge_hit"] = replace(
                world, mode="bridge_hit"
            )
        elif mode == "shallow_miss":
            bridge_worlds.setdefault((i, d, s), {})["bridge_miss"] = replace(
                world, mode="bridge_miss"
            )

    for i in range(n):
        for d in sorted_delays:
            for s in (0, 1):
                group_key = (i, d, s)
                bw = branch_worlds[group_key]
                gw = bridge_worlds[group_key]
                yield (i, d, s, "branch_hit"), bw["branch_hit"]
                yield (i, d, s, "branch_miss"), bw["branch_miss"]
                yield (i, d, s, "bridge_hit"), gw["bridge_hit"]
                yield (i, d, s, "bridge_miss"), gw["bridge_miss"]
