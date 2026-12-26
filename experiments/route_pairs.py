"""DEV paired intervention fixtures for route consistency diagnostics (J300).

Constructs matched (clean, conflict) MemoryWorld pairs for two distinct
causes of inconsistent evidence:
- kind="intention": conflict has reversed preview order and swapped W addresses
  with the clean memory table. Holding the executed fork side equal to clean's
  winning side makes it the wrong branch in conflict while READ maps both
  branches to the swapped semantic continuation.
- kind="execution": conflict has the same preview order, swapped U
  addresses, and the clean memory table. Flipping the executed
  fork side externally makes observations byte-for-byte identical throughout
  while READ maps both branches to the swapped semantic continuation.

No existing memory environment files are modified. No truth bits are exposed
to any policy. Callers control whether to intervene on the executed action.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

import numpy as np

from experiments.memory_world import (
    U_IDS,
    W_IDS,
    MemoryWorld,
    make_world,
)

KINDS: Tuple[str, ...] = ("intention", "execution")


def _swap_node_vecs(
    node_vecs: Dict[int, np.ndarray],
    ids: Tuple[int, int],
) -> Dict[int, np.ndarray]:
    """Return a copy of node_vecs with the vectors for ids[0] and ids[1] swapped."""
    updated = {k: v.copy() for k, v in node_vecs.items()}
    a, b = ids
    updated[a] = node_vecs[b].copy()
    updated[b] = node_vecs[a].copy()
    return updated


def make_pair(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    kind: str,
) -> Tuple[MemoryWorld, MemoryWorld]:
    """Return (clean, conflict) MemoryWorld pair with the same goal.

    In both constructions, READ implements the identity semantic map in clean
    and the swapped semantic map (branch 0 -> W_1, branch 1 -> W_0) in conflict.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")

    clean = make_world(seed, delay, order, goal, "clean")

    if kind == "intention":
        base = make_world(seed, delay, 1 - order, goal, "conflict")
        new_node_vecs = _swap_node_vecs(base.node_vecs, W_IDS)
        new_w_vec_to_node = (
            (new_node_vecs[W_IDS[0]].copy(), W_IDS[0]),
            (new_node_vecs[W_IDS[1]].copy(), W_IDS[1]),
        )
        # Clean table avoids double-swapping (W swap alone already swaps semantics).
        conflict = replace(
            base,
            node_vecs=new_node_vecs,
            w_vec_to_node=new_w_vec_to_node,
            memory=clean.memory,
        )
    else:
        base = make_world(seed, delay, order, goal, "conflict")
        new_node_vecs = _swap_node_vecs(base.node_vecs, U_IDS)
        # Swap U only with clean.memory: u_other -> w_other matches clean's
        # READ vector byte-for-byte while mapping U_i -> W_other semantically.
        conflict = replace(
            base,
            node_vecs=new_node_vecs,
            memory=clean.memory,
        )

    return clean, conflict
