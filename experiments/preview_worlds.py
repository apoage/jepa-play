"""J279-preview-worlds: Gate B DEV fixtures separating contingent choice from fixed order.

Reusable pure-Python/NumPy fixture generator and demonstration policy built on
J257 ``BranchWorld`` / ``BranchEnv`` and J260 ``pack`` unchanged.

Attribution and budget:
    - Each group samples fresh independent isotropic FP32 unit vectors ``A``,
      ``B``, and ``delay`` neutral vectors. The fork landmark ``FORK_VEC`` is
      the shared fixed unit vector ``e0 = [1, 0, ..., 0]`` across all groups
      and delays so the fork vector never encodes the route.
    - A quartet crosses orders ``("AB", "BA")`` with goals ``("A", "B")``.
      Presentation order of the 4 worlds within each quartet is randomized
      with the seeded RNG.
    - Graph topology (all prefix edges labeled ``0``):
          0 (preview 0) -> 1 (preview 1) -> 2 .. 1+delay (neutral)
          -> 2+delay (fork, e0) --0--> leaf_0 (repeats preview 0)
                                --1--> leaf_1 (repeats preview 1)
    - Optimal path takes ``2 + delay`` ``INSPECT_0`` steps to reach the fork,
      1 branch ``INSPECT_0`` / ``INSPECT_1`` step to the matching leaf, and
      1 ``ANSWER`` step at the leaf: ``delay + 4`` ops total.
    - Budget ``budget_for_delay(delay) == delay + 4`` leaves zero slack for
      extra waits or backtracking.
    - A fixed branch choice (always 0 or always 1 at fork) wins exactly half
      of the episodes and zero same-goal order twin pairs.

Development seed ``1402`` with ``n=4`` only. No fitting, held-out sets, or
custom scorer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from experiments.branch_clock import pack
from experiments.branch_env import (
    ANSWER,
    FORBIDDEN_PILOT_SEEDS,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_INITIAL,
    VEC_DIM,
    BranchEnv,
    BranchWorld,
    EpisodeResult,
    Observation,
    _unit_vec,
    run_episode,
)

DEV_SEED: int = 1402
DEFAULT_N: int = 4
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2, 3)
STRATUM_PREFIX: str = "preview_worlds"

# Shared fixed fork landmark e0 across all groups and delays.
FORK_VEC: np.ndarray = np.zeros(VEC_DIM, dtype=np.float32)
FORK_VEC[0] = np.float32(1.0)
FORK_VEC.setflags(write=False)

# Indices inside J260 pack() output (width 78).
_CUR_SLICE = slice(0, VEC_DIM)
_GOAL_SLICE = slice(VEC_DIM, 2 * VEC_DIM)
_OUTCOME_START = 2 * VEC_DIM + 6  # after current_vec (32), goal_vec (32), last_action (6)
_INITIAL_IDX = _OUTCOME_START + OUTCOME_INITIAL


def budget_for_delay(delay: int) -> int:
    """Exact optimal operation budget for a given delay (zero slack)."""
    if not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay}")
    return delay + 4


@dataclass(frozen=True)
class PreviewQuartet:
    """Four worlds crossing orders AB/BA with goals A/B on shared delay vectors."""

    group_id: str
    delay: int
    budget: int
    vec_a: np.ndarray
    vec_b: np.ndarray
    neutral_vecs: Tuple[np.ndarray, ...]
    fork_vec: np.ndarray
    worlds: Dict[Tuple[str, str], BranchWorld]  # (order, goal_label) -> BranchWorld
    presentation_order: Tuple[Tuple[str, str], ...]

    def ordered_worlds(self) -> Tuple[BranchWorld, ...]:
        """Return the 4 worlds in their seeded presentation order."""
        return tuple(self.worlds[key] for key in self.presentation_order)

    def same_goal_twins(self, goal_label: str) -> Tuple[BranchWorld, BranchWorld]:
        """Return (AB, BA) worlds sharing ``goal_label``."""
        return (self.worlds[("AB", goal_label)], self.worlds[("BA", goal_label)])

    def same_order_twins(self, order: str) -> Tuple[BranchWorld, BranchWorld]:
        """Return (goal=A, goal=B) worlds sharing ``order``."""
        return (self.worlds[(order, "A")], self.worlds[(order, "B")])


def _build_world(
    world_id: str,
    delay: int,
    order: str,
    goal_label: str,
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    neutral_vecs: Tuple[np.ndarray, ...],
) -> BranchWorld:
    """Build one BranchWorld for a single (order, goal_label) member."""
    first_label, second_label = order[0], order[1]
    label_to_vec = {"A": vec_a, "B": vec_b}
    first_vec = label_to_vec[first_label]
    second_vec = label_to_vec[second_label]
    goal_vec = label_to_vec[goal_label]
    winning_side = 0 if goal_label == first_label else 1

    node_vecs: Dict[int, np.ndarray] = {
        0: first_vec.copy(),
        1: second_vec.copy(),
    }
    edges: Dict[Tuple[int, int], int] = {
        (0, 0): 1,
    }

    curr = 1
    for i, nvec in enumerate(neutral_vecs):
        nid = 2 + i
        node_vecs[nid] = nvec.copy()
        edges[(curr, 0)] = nid
        curr = nid

    fork_id = 2 + delay
    node_vecs[fork_id] = FORK_VEC.copy()
    edges[(curr, 0)] = fork_id

    leaf_0 = fork_id + 1
    leaf_1 = fork_id + 2
    node_vecs[leaf_0] = first_vec.copy()
    node_vecs[leaf_1] = second_vec.copy()
    edges[(fork_id, 0)] = leaf_0
    edges[(fork_id, 1)] = leaf_1

    goal_node_id = leaf_0 if winning_side == 0 else leaf_1
    return BranchWorld(
        world_id=world_id,
        stratum=f"{STRATUM_PREFIX}_d{delay}",
        is_complete=True,
        winning_side=winning_side,
        root_id=0,
        goal_vec=goal_vec.copy(),
        goal_node_id=goal_node_id,
        node_vecs=node_vecs,
        edges=edges,
        hidden_edge=None,
    )


def preview_worlds(
    seed: int = DEV_SEED,
    n: int = DEFAULT_N,
    delay: int = 1,
) -> List[PreviewQuartet]:
    """Generate ``n`` DEV quartets for a fixed ``delay``.

    Rejects reserved pilot seeds (1101-1103) and non-positive ``n`` or ``delay``.
    """
    if seed in FORBIDDEN_PILOT_SEEDS:
        raise ValueError(f"Seed {seed} is a reserved pilot seed and must not be generated.")
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    budget = budget_for_delay(delay)

    rng = np.random.default_rng([seed, delay])
    quartets: List[PreviewQuartet] = []
    base_keys = [("AB", "A"), ("AB", "B"), ("BA", "A"), ("BA", "B")]

    for idx in range(n):
        vec_a = _unit_vec(rng)
        vec_b = _unit_vec(rng)
        neutral_vecs = tuple(_unit_vec(rng) for _ in range(delay))
        group_id = f"preview_s{seed}_d{delay}_g{idx:02d}"

        worlds: Dict[Tuple[str, str], BranchWorld] = {}
        for order, goal_label in base_keys:
            wid = rng.bytes(16).hex()
            worlds[(order, goal_label)] = _build_world(
                world_id=wid,
                delay=delay,
                order=order,
                goal_label=goal_label,
                vec_a=vec_a,
                vec_b=vec_b,
                neutral_vecs=neutral_vecs,
            )

        perm = rng.permutation(len(base_keys))
        pres = tuple(base_keys[int(i)] for i in perm)
        quartets.append(
            PreviewQuartet(
                group_id=group_id,
                delay=delay,
                budget=budget,
                vec_a=vec_a,
                vec_b=vec_b,
                neutral_vecs=neutral_vecs,
                fork_vec=FORK_VEC.copy(),
                worlds=worlds,
                presentation_order=pres,
            )
        )

    return quartets


def _is_vec_equal(a: np.ndarray, b: np.ndarray, atol: float = 1e-6) -> bool:
    return bool(np.allclose(a, b, atol=atol, rtol=0.0))


class PreviewDemoPolicy:
    """Demonstration policy observing J260 ``pack(obs)`` one step at a time.

    Knows the convention (first node is preview 0, ``FORK_VEC`` ``e0`` marks the
    fork) but does NOT read delay metadata. Keeps one bit (whether preview 0
    matched the goal) plus a phase flag for having moved past the fork.
    """

    def __init__(self, reset_at_fork: bool = False, fixed_side: Optional[int] = None) -> None:
        self.reset_at_fork = reset_at_fork
        self.fixed_side = fixed_side

    def init_state(self) -> Dict[str, Any]:
        return {"first_matched": False, "at_leaf": False}

    def step(self, obs: Observation, state: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        packed = pack(obs)
        cur = packed[_CUR_SLICE]
        goal = packed[_GOAL_SLICE]
        is_initial = float(packed[_INITIAL_IDX]) > 0.5

        if state["at_leaf"]:
            return ANSWER, {"first_matched": state["first_matched"], "at_leaf": True}

        if is_initial:
            matched = _is_vec_equal(cur, goal)
            return INSPECT_0, {"first_matched": matched, "at_leaf": False}

        if _is_vec_equal(cur, FORK_VEC):
            if self.reset_at_fork:
                state = self.init_state()
            if self.fixed_side is not None:
                action = INSPECT_0 if self.fixed_side == 0 else INSPECT_1
            else:
                action = INSPECT_0 if state["first_matched"] else INSPECT_1
            return action, {"first_matched": state["first_matched"], "at_leaf": True}

        return INSPECT_0, {"first_matched": state["first_matched"], "at_leaf": False}


def run_preview_episode(
    world: BranchWorld,
    policy: Any,
    delay: int,
    pair_id: str = "",
) -> EpisodeResult:
    """Run one episode using J257 ``BranchEnv`` / ``run_episode`` with exact budget."""
    return run_episode(
        world=world,
        policy=policy,
        pair_id=pair_id,
        max_ops=budget_for_delay(delay),
    )


def collect_packed_trajectory(
    world: BranchWorld,
    actions: Tuple[int, ...],
    delay: int,
) -> List[np.ndarray]:
    """Execute ``actions`` in ``BranchEnv`` and return restricted ``pack(obs)`` list."""
    env = BranchEnv(world, max_ops=budget_for_delay(delay))
    obs = env.reset()
    packed = [pack(obs)]
    for action in actions:
        obs, _out, done = env.step(action)
        packed.append(pack(obs))
        if done:
            break
    return packed
