"""Matched-wait intervention benchmark (J482).

Builds matched short (``delay=1``, ``budget=14``) and long (``delay=6``,
``budget=19``) worlds from ``revisit_world.cases(seed, n, (6,))`` only:
  - ``d == 6, repeat=False`` (natural long): unchanged copy of base world.
  - ``d == 6, repeat=True`` (repeat long): replaces the 5 subsequent neutral
    nodes' vectors with copies of the first neutral node's vector.
  - ``d == 1`` (short, identical for both ``repeat=False`` and ``repeat=True``):
    bypasses the last 5 neutral nodes by routing the first neutral node's
    ``INSPECT_0`` (edge ``0``) directly to the original ``fork_id``, with
    ``delay=1`` and ``budget=14``.

Uses lazy imports of sibling ``experiments.*`` modules so independent workers
and mock tests avoid top-level coupling.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterator, List, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, str]

BASE_DELAY: int = 6
ALLOWED_DELAYS: Tuple[int, ...] = (1, 6)
INSPECT_0_ACTION: int = 0


def _revisit_world_mod():
    from experiments import revisit_world

    return revisit_world


def _hidden_tail_mod():
    from experiments import hidden_tail

    return hidden_tail


def budget_for_delay(delay: int) -> int:
    """Episode operation budget ``d + 13`` (including the terminal action)."""
    return _hidden_tail_mod().budget_for_delay(delay)


def _trace_neutral_chain(world: object) -> List[int]:
    """Trace ``root_id -> cue -> n0 -> n1 -> n2 -> n3 -> n4 -> n5 -> fork_id``."""
    root_id = int(world.root_id)  # type: ignore[attr-defined]
    fork_id = int(world.fork_id)  # type: ignore[attr-defined]
    edges = world.edges  # type: ignore[attr-defined]

    chain: List[int] = [root_id]
    cur = root_id
    while cur != fork_id:
        key = (cur, INSPECT_0_ACTION)
        if key not in edges:
            raise ValueError(
                f"Broken INSPECT_0 chain at node {cur} before fork {fork_id}"
            )
        nxt = int(edges[key])
        if nxt in chain:
            raise ValueError(f"Cycle detected in INSPECT_0 chain at node {nxt}")
        chain.append(nxt)
        cur = nxt

    expected_len = BASE_DELAY + 3  # root + cue + 6 neutrals + fork
    if len(chain) != expected_len:
        raise ValueError(
            f"Expected chain length {expected_len} for base delay {BASE_DELAY}, "
            f"got {len(chain)}: {chain}"
        )
    return chain


def _make_short(base: object, neutral_ids: List[int]) -> object:
    ht = _hidden_tail_mod()
    first_neutral = neutral_ids[0]
    fork_id = int(base.fork_id)  # type: ignore[attr-defined]
    copied = ht._copy_world(
        base,
        mode=str(base.mode),  # type: ignore[attr-defined]
        delay=1,
        goal_leaf_id=int(base.goal_leaf_id),  # type: ignore[attr-defined]
        extra_edges={(first_neutral, INSPECT_0_ACTION): fork_id},
    )
    return replace(copied, delay=1)  # type: ignore[arg-type]


def _make_long(base: object, neutral_ids: List[int], *, repeat: bool) -> object:
    ht = _hidden_tail_mod()
    extra_node_vecs: Dict[int, np.ndarray] | None = None
    if repeat:
        first_vec = np.asarray(
            base.node_vecs[neutral_ids[0]],  # type: ignore[attr-defined]
            dtype=np.float32,
        )
        extra_node_vecs = {
            nid: first_vec.copy() for nid in neutral_ids[1:]
        }
    return ht._copy_world(
        base,
        mode=str(base.mode),  # type: ignore[attr-defined]
        delay=BASE_DELAY,
        goal_leaf_id=int(base.goal_leaf_id),  # type: ignore[attr-defined]
        extra_node_vecs=extra_node_vecs,
    )


def cases(
    seed: int,
    n: int,
    delays: Tuple[int, ...] = (1, 6),
    *,
    repeat: bool = False,
) -> Iterator[Tuple[CaseKey, object]]:
    """Yield ``((i, d, s, mode), MemoryWorld)`` for matched-wait evaluation."""
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    if not delays:
        raise ValueError("delays must be non-empty")
    for d in delays:
        if d not in ALLOWED_DELAYS:
            raise ValueError(
                f"delays must be a subset of {ALLOWED_DELAYS}, got {delays}"
            )
    sorted_delays = tuple(sorted(set(delays)))

    rw = _revisit_world_mod()
    base_by_key: Dict[Tuple[int, int, str], object] = {}
    for (i, d, s, mode), world in rw.cases(seed, n, (BASE_DELAY,)):
        if d != BASE_DELAY:
            raise ValueError(f"Expected base delay {BASE_DELAY}, got {d}")
        base_by_key[(i, s, mode)] = world

    for i in range(n):
        for d in sorted_delays:
            for s in (0, 1):
                for mode in rw.MODES:
                    base = base_by_key[(i, s, mode)]
                    chain = _trace_neutral_chain(base)
                    neutral_ids = chain[2:-1]
                    if d == 1:
                        out = _make_short(base, neutral_ids)
                    else:
                        out = _make_long(base, neutral_ids, repeat=repeat)
                    yield (i, d, s, mode), out
