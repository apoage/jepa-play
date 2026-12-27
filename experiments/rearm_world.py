"""Paired rearm worlds for Gate B recurrent branch-controller evaluation (J378).

Constructs matched (world1, world2) pairs where:
- world1 comes from generate_dev_pairs(seed, pairs_per_stratum=n)['return_challenge'][i]
- world2 comes from generate_dev_pairs(seed + 1000, pairs_per_stratum=n)[stratum2][i]
  for stratum2 in ("direct", "deep", "return_challenge").
- Both pairs are independently normalized to winning side w1, w2 via mirror_pair.
- Crossed over w1 in (0, 1), w2 in (0, 1), m1 in (0, 1), m2 in (0, 1) -> 48 cases/group.
- In world2, goal_vec and the goal node vector (from the complete member, so also
  for the inaccessible node in missing) are replaced with world1's goal_vec, and
  world2's root vector is replaced with world1's root label-0 child vector.
- pack_next(obs) masks the second reset observation by replacing OUTCOME_INITIAL
  with OUTCOME_MOVED and packing via branch_clock.pack.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np

from experiments.branch_clock import mirror_pair, pack
from experiments.branch_env import (
    NUM_OUTCOMES,
    OUTCOME_INITIAL,
    OUTCOME_MOVED,
    STRATA,
    BranchWorld,
    MatchedPair,
    Observation,
    generate_dev_pairs,
)

CaseKey = Tuple[int, str, int, int, int, int]
PARTNER_SEED_OFFSET: int = 1000


def _normalize_pair(pair: MatchedPair, target_side: int) -> MatchedPair:
    if pair.winning_side == target_side:
        return pair
    return mirror_pair(pair)


def _rewrite_second_world(
    world: BranchWorld,
    goal_node_id: int,
    new_goal_vec: np.ndarray,
    new_root_vec: np.ndarray,
) -> BranchWorld:
    """Copy world with goal_vec, goal node vector, and root vector replaced."""
    node_vecs = {k: v.copy() for k, v in world.node_vecs.items()}
    if goal_node_id not in node_vecs:
        raise ValueError(f"goal_node_id {goal_node_id} missing from {world.world_id}")
    node_vecs[goal_node_id] = new_goal_vec.copy()
    node_vecs[world.root_id] = new_root_vec.copy()
    return BranchWorld(
        world_id=world.world_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=world.winning_side,
        root_id=world.root_id,
        goal_vec=new_goal_vec.copy(),
        goal_node_id=world.goal_node_id,
        node_vecs=node_vecs,
        edges=dict(world.edges),
        hidden_edge=world.hidden_edge,
    )


def _copy_world(world: BranchWorld) -> BranchWorld:
    """Return an isolated deep copy of world."""
    return BranchWorld(
        world_id=world.world_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=world.winning_side,
        root_id=world.root_id,
        goal_vec=world.goal_vec.copy(),
        goal_node_id=world.goal_node_id,
        node_vecs={k: v.copy() for k, v in world.node_vecs.items()},
        edges=dict(world.edges),
        hidden_edge=world.hidden_edge,
    )


def pack_next(obs: Observation) -> np.ndarray:
    """Pack a masked second-reset observation (INITIAL -> MOVED) via branch_clock.pack."""
    if obs.last_outcome[OUTCOME_INITIAL] <= 0.5:
        raise ValueError("pack_next expects an initial reset observation (OUTCOME_INITIAL)")
    masked_outcome = np.zeros(NUM_OUTCOMES, dtype=np.float32)
    masked_outcome[OUTCOME_MOVED] = np.float32(1.0)
    masked = Observation(
        current_vec=obs.current_vec.copy(),
        goal_vec=obs.goal_vec.copy(),
        last_action=obs.last_action.copy(),
        last_outcome=masked_outcome,
        remaining_frac=np.float32(obs.remaining_frac),
    )
    return pack(masked)


def cases(seed: int, n: int) -> Iterator[Tuple[CaseKey, BranchWorld, BranchWorld]]:
    """Yield (key, world1, world2) for i in 0..n-1.

    key = (i, stratum2, w1, w2, m1, m2)
    - n must be even and positive.
    - partner seed is seed + 1000.
    - 3 strata * 2 w1 * 2 w2 * 2 m1 * 2 m2 = 48 cases per group i.
    """
    if n <= 0 or n % 2 != 0:
        raise ValueError(f"n must be positive and even, got {n}")

    first_pairs = generate_dev_pairs(seed=seed, pairs_per_stratum=n)["return_challenge"]
    second_by_stratum = generate_dev_pairs(
        seed=seed + PARTNER_SEED_OFFSET, pairs_per_stratum=n
    )

    for i in range(n):
        p1_base = first_pairs[i]
        for stratum2 in STRATA:
            p2_base = second_by_stratum[stratum2][i]
            p2_goal_node_id = p2_base.complete.goal_node_id
            if p2_goal_node_id is None:
                raise ValueError(f"Complete pair {p2_base.pair_id} missing goal_node_id")

            for w1 in (0, 1):
                p1 = _normalize_pair(p1_base, w1)
                for w2 in (0, 1):
                    p2 = _normalize_pair(p2_base, w2)
                    for m1 in (0, 1):
                        raw1 = p1.complete if m1 == 0 else p1.missing
                        child0_id = raw1.edges.get((raw1.root_id, 0))
                        if child0_id is None:
                            raise ValueError(
                                f"World {raw1.world_id} missing root label-0 child"
                            )
                        child0_vec = raw1.node_vecs[child0_id]
                        goal1_vec = raw1.goal_vec
                        world1 = _copy_world(raw1)

                        for m2 in (0, 1):
                            raw2 = p2.complete if m2 == 0 else p2.missing
                            world2 = _rewrite_second_world(
                                raw2,
                                goal_node_id=p2_goal_node_id,
                                new_goal_vec=goal1_vec,
                                new_root_vec=child0_vec,
                            )
                            key: CaseKey = (i, stratum2, w1, w2, m1, m2)
                            yield key, world1, world2
