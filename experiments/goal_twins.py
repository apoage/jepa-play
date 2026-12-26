"""J266-goal-twins: Counterfactual goal-reversal fixtures on shared depth-4 graphs.

Grouping unit:
    One group is a ``(left_goal_pair, right_goal_pair)`` tuple of two J257
    ``MatchedPair`` objects sharing the exact same underlying raw graph and
    independent unit node vectors (4 episodes total per group: left complete,
    left missing, right complete, right missing).

Each shared graph has:
    - Root node ``0``
    - Left branch (side ``0``): ``(0, 0) -> 1 -> 2 -> 3 -> 4`` (4 edges, interior label ``0``)
    - Right branch (side ``1``): ``(0, 1) -> 5 -> 6 -> 7 -> 8`` (4 edges, interior label ``0``)

Both complete worlds are identical in raw graph structure and node vectors; only
``goal_vec`` and scorer metadata (``world_id``, ``winning_side``, ``goal_node_id``)
change. Each missing world deletes exactly its own terminal edge (``(3, 0)`` for
left, ``(7, 0)`` for right).

Development seed ``1401`` with ``n=16`` only. No evaluation seeds, fitting,
neural inputs beyond ``pack``, or neural scoring.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from experiments.branch_env import (
    FORBIDDEN_PILOT_SEEDS,
    BranchWorld,
    MatchedPair,
    _unit_vec,
)

DEV_SEED: int = 1401
DEFAULT_N: int = 16
BRANCH_DEPTH: int = 4
STRATUM: str = "goal_twins_depth4"

GoalTwinGroup = Tuple[MatchedPair, MatchedPair]


def _build_shared_graph(
    rng: np.random.Generator,
    depth: int = BRANCH_DEPTH,
) -> Tuple[
    int,
    Dict[int, np.ndarray],
    Dict[Tuple[int, int], int],
    Tuple[int, Tuple[int, int]],
    Tuple[int, Tuple[int, int]],
]:
    """Build one shared graph with two root branches of exact length ``depth``.

    Returns (root_id, node_vecs, edges, (left_leaf, left_last_edge), (right_leaf, right_last_edge)).
    """
    root_id = 0
    next_id = 1
    node_vecs: Dict[int, np.ndarray] = {root_id: _unit_vec(rng)}
    edges: Dict[Tuple[int, int], int] = {}

    endpoints: List[Tuple[int, Tuple[int, int]]] = []
    for side in (0, 1):
        curr = root_id
        last_edge: Tuple[int, int] | None = None
        for d in range(depth):
            child = next_id
            next_id += 1
            node_vecs[child] = _unit_vec(rng)
            label = side if d == 0 else 0
            edges[(curr, label)] = child
            last_edge = (curr, label)
            curr = child
        assert last_edge is not None
        endpoints.append((curr, last_edge))

    return root_id, node_vecs, edges, endpoints[0], endpoints[1]


def _make_pair(
    pair_id: str,
    winning_side: int,
    present_first: str,
    root_id: int,
    node_vecs: Dict[int, np.ndarray],
    edges: Dict[Tuple[int, int], int],
    goal_node_id: int,
    terminal_edge: Tuple[int, int],
) -> MatchedPair:
    """Create a complete/missing MatchedPair on a copy of the shared graph."""
    goal_vec = node_vecs[goal_node_id].copy()
    missing_edges = dict(edges)
    del missing_edges[terminal_edge]

    complete_world = BranchWorld(
        world_id=f"{pair_id}_complete",
        stratum=STRATUM,
        is_complete=True,
        winning_side=winning_side,
        root_id=root_id,
        goal_vec=goal_vec.copy(),
        goal_node_id=goal_node_id,
        node_vecs={k: v.copy() for k, v in node_vecs.items()},
        edges=dict(edges),
        hidden_edge=None,
    )
    missing_world = BranchWorld(
        world_id=f"{pair_id}_missing",
        stratum=STRATUM,
        is_complete=False,
        winning_side=winning_side,
        root_id=root_id,
        goal_vec=goal_vec.copy(),
        goal_node_id=None,
        node_vecs={k: v.copy() for k, v in node_vecs.items()},
        edges=missing_edges,
        hidden_edge=terminal_edge,
    )
    return MatchedPair(
        pair_id=pair_id,
        stratum=STRATUM,
        winning_side=winning_side,
        present_first=present_first,
        complete=complete_world,
        missing=missing_world,
    )


def goal_twins(seed: int = DEV_SEED, n: int = DEFAULT_N) -> List[GoalTwinGroup]:
    """Return ``n`` counterfactual ``(left_goal_pair, right_goal_pair)`` groups.

    Each group shares one raw depth-4 graph with independent J257 unit vectors.
    Rejects reserved pilot seeds (1101-1103) and requires positive even ``n``
    for balanced presentation order.
    """
    if seed in FORBIDDEN_PILOT_SEEDS:
        raise ValueError(f"Seed {seed} is a reserved pilot seed and must not be generated.")
    if not isinstance(n, int) or n <= 0 or n % 2 != 0:
        raise ValueError(f"n must be a positive even integer for balancing, got {n}")

    rng = np.random.default_rng(seed)
    half = n // 2

    left_order = np.array(["complete"] * half + ["missing"] * half)
    right_order = np.array(["complete"] * half + ["missing"] * half)
    rng.shuffle(left_order)
    rng.shuffle(right_order)

    groups: List[GoalTwinGroup] = []
    for idx in range(n):
        root_id, node_vecs, edges, (left_leaf, left_edge), (right_leaf, right_edge) = (
            _build_shared_graph(rng, depth=BRANCH_DEPTH)
        )
        left_pair = _make_pair(
            pair_id=f"goal_twin_{seed}_{idx:02d}_left",
            winning_side=0,
            present_first=str(left_order[idx]),
            root_id=root_id,
            node_vecs=node_vecs,
            edges=edges,
            goal_node_id=left_leaf,
            terminal_edge=left_edge,
        )
        right_pair = _make_pair(
            pair_id=f"goal_twin_{seed}_{idx:02d}_right",
            winning_side=1,
            present_first=str(right_order[idx]),
            root_id=root_id,
            node_vecs=node_vecs,
            edges=edges,
            goal_node_id=right_leaf,
            terminal_edge=right_edge,
        )
        groups.append((left_pair, right_pair))

    return groups
