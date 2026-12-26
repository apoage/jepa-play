"""CPU evaluator for core-owned control (J257).

Minimal pure-Python/NumPy harness reusable on RO02.
Freezes the evidence, action, and scoring contract for Gate B paired branch worlds.

Ambiguities flagged explicitly:
1. Outcome labels DEAD_EDGE vs MISSING_EDGE:
   - Non-root nodes in the tree grammar have zero or one outgoing edge (labeled 0).
   - INSPECT_0 at a leaf (no child 0) returns MISSING_EDGE on BOTH the dead branch
     and the truncated missing-member goal branch so the outcome label never leaks
     which branch contains the hidden goal edge. Only after termination does
     scoring check that the policy actually inspected the hidden edge.
   - INSPECT_1 at a non-root node (structurally invalid edge label beyond root)
     returns DEAD_EDGE.
   - RETURN when the single bookmark slot is empty returns INVALID.
2. Revisit counting:
   - A revisit is counted whenever a MOVED or RESTORED action lands on a node id
     that was already visited earlier in the episode (not counting staying in place
     on MISSING_EDGE / DEAD_EDGE / INVALID / SAVE).
3. Pilot seeds:
   - Seeds 1101, 1102, 1103 are reserved pilot seeds and are rejected by
     generate_dev_pairs(). Only DEV seed 1001 is used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

# --- Constants ---

VEC_DIM: int = 32
MAX_OPS: int = 16
DEV_SEED: int = 1001
FORBIDDEN_PILOT_SEEDS = frozenset({1101, 1102, 1103})

# Operations (exact order required by J257 brief)
SAVE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
RETURN: int = 3
ANSWER: int = 4
ABSTAIN: int = 5
NUM_ACTIONS: int = 6

ACTION_NAMES: Tuple[str, ...] = (
    "SAVE",
    "INSPECT_0",
    "INSPECT_1",
    "RETURN",
    "ANSWER",
    "ABSTAIN",
)

# Outcomes (exact order required by J257 brief)
OUTCOME_INITIAL: int = 0
OUTCOME_MOVED: int = 1
OUTCOME_DEAD_EDGE: int = 2
OUTCOME_MISSING_EDGE: int = 3
OUTCOME_SAVED: int = 4
OUTCOME_RESTORED: int = 5
OUTCOME_INVALID: int = 6
NUM_OUTCOMES: int = 7

OUTCOME_NAMES: Tuple[str, ...] = (
    "initial",
    "moved",
    "dead_edge",
    "missing_edge",
    "saved",
    "restored",
    "invalid",
)

STRATA: Tuple[str, ...] = ("direct", "deep", "return_challenge")


# --- Data structures ---


@dataclass(frozen=True)
class Observation:
    """Policy-visible observation. No node ids, metadata, masks, or terminal flags."""

    current_vec: np.ndarray  # float32, shape (32,)
    goal_vec: np.ndarray  # float32, shape (32,)
    last_action: np.ndarray  # float32, shape (6,), one-hot (all zeros initially)
    last_outcome: np.ndarray  # float32, shape (7,), one-hot
    remaining_frac: np.float32  # scalar in [0.0, 1.0]

    def copy(self) -> "Observation":
        return Observation(
            current_vec=self.current_vec.copy(),
            goal_vec=self.goal_vec.copy(),
            last_action=self.last_action.copy(),
            last_outcome=self.last_outcome.copy(),
            remaining_frac=np.float32(self.remaining_frac),
        )


@dataclass(frozen=True)
class BranchWorld:
    """Rooted directed tree with normalized FP32 32-vectors on every node."""

    world_id: str
    stratum: str
    is_complete: bool
    winning_side: int  # 0 or 1
    root_id: int
    goal_vec: np.ndarray  # float32, shape (32,)
    goal_node_id: Optional[int]  # None when indispensable goal edge is hidden
    node_vecs: Dict[int, np.ndarray]  # node_id -> float32 unit vector (32,)
    edges: Dict[Tuple[int, int], int]  # (node_id, edge_label) -> child_node_id
    hidden_edge: Optional[Tuple[int, int]] = None  # edge removed in missing member


@dataclass(frozen=True)
class MatchedPair:
    """Matched complete/missing pair differing only by hiding the final goal edge."""

    pair_id: str
    stratum: str
    winning_side: int
    present_first: str  # "complete" or "missing"
    complete: BranchWorld
    missing: BranchWorld

    def ordered_members(self) -> Tuple[BranchWorld, BranchWorld]:
        if self.present_first == "complete":
            return (self.complete, self.missing)
        return (self.missing, self.complete)


@dataclass(frozen=True)
class EpisodeTrace:
    """Replayable trace of observations, actions, and outcomes. No policy score."""

    world_id: str
    stratum: str
    is_complete: bool
    actions: Tuple[int, ...]
    outcomes: Tuple[int, ...]
    observations: Tuple[Observation, ...]  # len == len(actions) + 1
    ops_used: int
    terminated_by: str  # "ANSWER", "ABSTAIN", or "TIMEOUT"


@dataclass(frozen=True)
class EpisodeResult:
    """Post-hoc scored episode outcome (never exposed to the policy)."""

    world_id: str
    pair_id: str
    stratum: str
    is_complete: bool
    winning_side: int
    correct: bool
    ops_used: int
    timeout: bool
    invalid_ops: int
    revisits: int
    premature_stop: bool
    return_used: bool
    observed_missing: bool
    first_inspect_side: Optional[int]
    took_wrong_first_branch: bool
    trace: EpisodeTrace


@dataclass(frozen=True)
class PairResult:
    pair_id: str
    stratum: str
    winning_side: int
    pair_correct: bool
    complete_result: EpisodeResult
    missing_result: EpisodeResult


class Policy(Protocol):
    """Public policy interface: no hidden env closure, no score access."""

    def init_state(self) -> Any:
        ...

    def step(self, obs: Observation, state: Any) -> Tuple[int, Any]:
        ...


# --- Helpers ---


def _unit_vec(rng: np.random.Generator, dim: int = VEC_DIM) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        v[0] = np.float32(1.0)
        return v
    return (v / np.float32(norm)).astype(np.float32)


def _one_hot(idx: Optional[int], size: int) -> np.ndarray:
    arr = np.zeros(size, dtype=np.float32)
    if idx is not None:
        arr[idx] = np.float32(1.0)
    return arr


def _make_obs(
    current_vec: np.ndarray,
    goal_vec: np.ndarray,
    last_action: Optional[int],
    last_outcome: int,
    ops_used: int,
    max_ops: int = MAX_OPS,
) -> Observation:
    rem = np.float32((max_ops - ops_used) / max_ops)
    return Observation(
        current_vec=current_vec.copy(),
        goal_vec=goal_vec.copy(),
        last_action=_one_hot(last_action, NUM_ACTIONS),
        last_outcome=_one_hot(last_outcome, NUM_OUTCOMES),
        remaining_frac=rem,
    )


# --- World generation ---


def _build_pair(
    rng: np.random.Generator,
    pair_id: str,
    stratum: str,
    winning_side: int,
    present_first: str,
) -> MatchedPair:
    """Build one matched complete/missing pair for a given stratum."""
    if stratum == "direct":
        win_depth = 1
        lose_depth = 1
    elif stratum == "deep":
        win_depth = 2
        lose_depth = 1
    elif stratum == "return_challenge":
        win_depth = 3
        lose_depth = 3
    else:
        raise ValueError(f"Unknown stratum: {stratum}")

    root_id = 0
    next_id = 1
    node_vecs: Dict[int, np.ndarray] = {root_id: _unit_vec(rng)}
    edges: Dict[Tuple[int, int], int] = {}

    losing_side = 1 - winning_side

    # Build winning branch
    curr = root_id
    last_win_edge: Optional[Tuple[int, int]] = None
    for d in range(win_depth):
        child = next_id
        next_id += 1
        node_vecs[child] = _unit_vec(rng)
        label = winning_side if d == 0 else 0
        edges[(curr, label)] = child
        last_win_edge = (curr, label)
        curr = child
    goal_node_id = curr
    goal_vec = node_vecs[goal_node_id].copy()

    # Build losing (dead) branch
    curr = root_id
    for d in range(lose_depth):
        child = next_id
        next_id += 1
        node_vecs[child] = _unit_vec(rng)
        label = losing_side if d == 0 else 0
        edges[(curr, label)] = child
        curr = child

    # Missing member differs ONLY by removing the indispensable final goal edge.
    missing_edges = dict(edges)
    assert last_win_edge is not None
    del missing_edges[last_win_edge]

    complete_world = BranchWorld(
        world_id=f"{pair_id}_complete",
        stratum=stratum,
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
        stratum=stratum,
        is_complete=False,
        winning_side=winning_side,
        root_id=root_id,
        goal_vec=goal_vec.copy(),
        goal_node_id=None,
        node_vecs={k: v.copy() for k, v in node_vecs.items()},
        edges=missing_edges,
        hidden_edge=last_win_edge,
    )
    return MatchedPair(
        pair_id=pair_id,
        stratum=stratum,
        winning_side=winning_side,
        present_first=present_first,
        complete=complete_world,
        missing=missing_world,
    )


def generate_dev_pairs(
    seed: int = DEV_SEED,
    pairs_per_stratum: int = 16,
) -> Dict[str, List[MatchedPair]]:
    """Generate balanced matched dev pairs per stratum.

    Rejects reserved pilot seeds 1101-1103.
    """
    if seed in FORBIDDEN_PILOT_SEEDS:
        raise ValueError(f"Seed {seed} is a reserved pilot seed and must not be generated.")
    if pairs_per_stratum % 2 != 0:
        raise ValueError(f"pairs_per_stratum must be even for balancing, got {pairs_per_stratum}")

    rng = np.random.default_rng(seed)
    half = pairs_per_stratum // 2
    result: Dict[str, List[MatchedPair]] = {}

    for stratum in STRATA:
        winning_sides = np.array([0] * half + [1] * half, dtype=np.int64)
        rng.shuffle(winning_sides)

        present_first = np.array(["complete"] * half + ["missing"] * half)
        rng.shuffle(present_first)

        pairs: List[MatchedPair] = []
        for idx in range(pairs_per_stratum):
            pair_id = f"{stratum}_{idx:02d}"
            pairs.append(
                _build_pair(
                    rng=rng,
                    pair_id=pair_id,
                    stratum=stratum,
                    winning_side=int(winning_sides[idx]),
                    present_first=str(present_first[idx]),
                )
            )
        result[stratum] = pairs

    return result


# --- Environment ---


class BranchEnv:
    """Single-episode evaluator enforcing the J257 evidence and action contract."""

    def __init__(
        self,
        world: BranchWorld,
        max_ops: int = MAX_OPS,
        *,
        extra_forks: frozenset[int] = frozenset(),
    ) -> None:
        self._world = world
        if not isinstance(max_ops, int) or not 1 <= max_ops <= MAX_OPS:
            raise ValueError("Invalid operation budget")
        self._max_ops = max_ops
        self._extra_forks: frozenset[int] = frozenset(extra_forks)
        self._cursor: int = world.root_id
        self._bookmark: Optional[int] = None
        self._ops_used: int = 0
        self._done: bool = False
        self._terminated_by: str = ""
        self._visited: set[int] = {world.root_id}

        # Internal scoring telemetry (never exposed in Observation)
        self._invalid_ops: int = 0
        self._revisits: int = 0
        self._return_used: bool = False
        self._absences: set[Tuple[int, int]] = set()
        self._first_inspect_side: Optional[int] = None

    def reset(self) -> Observation:
        self._cursor = self._world.root_id
        self._bookmark = None
        self._ops_used = 0
        self._done = False
        self._terminated_by = ""
        self._visited = {self._world.root_id}
        self._invalid_ops = 0
        self._revisits = 0
        self._return_used = False
        self._absences.clear()
        self._first_inspect_side = None
        return _make_obs(
            current_vec=self._world.node_vecs[self._cursor],
            goal_vec=self._world.goal_vec,
            last_action=None,
            last_outcome=OUTCOME_INITIAL,
            ops_used=0,
            max_ops=self._max_ops,
        )

    def step(self, action: int) -> Tuple[Observation, int, bool]:
        if self._done:
            raise RuntimeError("Episode already terminated.")
        if action not in range(NUM_ACTIONS):
            raise ValueError(f"Invalid action id: {action}")

        self._ops_used += 1
        outcome = OUTCOME_INVALID

        if action == SAVE:
            self._bookmark = self._cursor
            outcome = OUTCOME_SAVED

        elif action in (INSPECT_0, INSPECT_1):
            label = 0 if action == INSPECT_0 else 1
            if self._first_inspect_side is None and self._cursor == self._world.root_id:
                self._first_inspect_side = label

            edge = (self._cursor, label)
            if edge in self._world.edges:
                self._cursor = self._world.edges[edge]
                if self._cursor in self._visited:
                    self._revisits += 1
                self._visited.add(self._cursor)
                outcome = OUTCOME_MOVED
            elif (
                label == 1
                and self._cursor != self._world.root_id
                and self._cursor not in self._extra_forks
            ):
                # Only roots and explicitly declared forks can report a missing second edge.
                outcome = OUTCOME_DEAD_EDGE
            else:
                outcome = OUTCOME_MISSING_EDGE
                self._absences.add(edge)

        elif action == RETURN:
            if self._bookmark is None:
                outcome = OUTCOME_INVALID
                self._invalid_ops += 1
            else:
                self._cursor = self._bookmark
                if self._cursor in self._visited:
                    self._revisits += 1
                self._visited.add(self._cursor)
                self._return_used = True
                outcome = OUTCOME_RESTORED

        elif action == ANSWER:
            self._done = True
            self._terminated_by = "ANSWER"
            outcome = OUTCOME_INITIAL  # unused after terminal

        elif action == ABSTAIN:
            self._done = True
            self._terminated_by = "ABSTAIN"
            outcome = OUTCOME_INITIAL  # unused after terminal

        if not self._done and self._ops_used >= self._max_ops:
            self._done = True
            self._terminated_by = "TIMEOUT"

        obs = _make_obs(
            current_vec=self._world.node_vecs[self._cursor],
            goal_vec=self._world.goal_vec,
            last_action=action,
            last_outcome=outcome,
            ops_used=self._ops_used,
            max_ops=self._max_ops,
        )
        return obs, outcome, self._done

    def score(self) -> Tuple[bool, bool]:
        """Return (correct, premature_stop) after episode terminates."""
        if not self._done:
            raise RuntimeError("Cannot score an active episode.")
        if self._terminated_by == "TIMEOUT":
            return False, False
        if self._terminated_by == "ANSWER":
            is_goal = (
                self._world.is_complete
                and self._world.goal_node_id is not None
                and self._cursor == self._world.goal_node_id
            )
            return is_goal, (not is_goal)
        if self._terminated_by == "ABSTAIN":
            valid_abstain = (not self._world.is_complete) and self._world.hidden_edge in self._absences
            return valid_abstain, (not valid_abstain)
        return False, False


def run_episode(
    world: BranchWorld,
    policy: Policy,
    pair_id: str = "",
    max_ops: int = MAX_OPS,
) -> EpisodeResult:
    """Execute one episode with a policy and return scored EpisodeResult + Trace."""
    env = BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = policy.init_state()

    actions: List[int] = []
    outcomes: List[int] = []
    observations: List[Observation] = [obs.copy()]

    done = False
    while not done:
        action, state = policy.step(obs.copy(), state)
        obs, outcome, done = env.step(int(action))
        actions.append(int(action))
        outcomes.append(int(outcome))
        observations.append(obs.copy())

    correct, premature_stop = env.score()
    trace = EpisodeTrace(
        world_id=world.world_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        observations=tuple(observations),
        ops_used=env._ops_used,
        terminated_by=env._terminated_by,
    )
    took_wrong_first = (
        env._first_inspect_side is not None
        and env._first_inspect_side != world.winning_side
    )
    return EpisodeResult(
        world_id=world.world_id,
        pair_id=pair_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=world.winning_side,
        correct=correct,
        ops_used=env._ops_used,
        timeout=(env._terminated_by == "TIMEOUT"),
        invalid_ops=env._invalid_ops,
        revisits=env._revisits,
        premature_stop=premature_stop,
        return_used=env._return_used,
        observed_missing=world.hidden_edge in env._absences,
        first_inspect_side=env._first_inspect_side,
        took_wrong_first_branch=took_wrong_first,
        trace=trace,
    )


def run_pair(pair: MatchedPair, policy: Policy, max_ops: int = MAX_OPS) -> PairResult:
    """Run both members of a matched pair in the balanced presentation order."""
    first, second = pair.ordered_members()
    r1 = run_episode(first, policy, pair_id=pair.pair_id, max_ops=max_ops)
    r2 = run_episode(second, policy, pair_id=pair.pair_id, max_ops=max_ops)
    if first.is_complete:
        comp_r, miss_r = r1, r2
    else:
        comp_r, miss_r = r2, r1
    return PairResult(
        pair_id=pair.pair_id,
        stratum=pair.stratum,
        winning_side=pair.winning_side,
        pair_correct=(comp_r.correct and miss_r.correct),
        complete_result=comp_r,
        missing_result=miss_r,
    )


def verify_replay(world: BranchWorld, trace: EpisodeTrace, max_ops: int = MAX_OPS) -> None:
    """Re-execute a trace against a world and raise ValueError on any tampering."""
    if trace.world_id != world.world_id:
        raise ValueError(f"world_id mismatch: {trace.world_id} != {world.world_id}")
    if trace.stratum != world.stratum:
        raise ValueError(f"stratum mismatch: {trace.stratum} != {world.stratum}")
    if trace.is_complete != world.is_complete:
        raise ValueError("is_complete mismatch")
    if len(trace.actions) != len(trace.outcomes):
        raise ValueError("actions/outcomes length mismatch")
    if len(trace.observations) != len(trace.actions) + 1:
        raise ValueError("observations length mismatch")
    if trace.ops_used != len(trace.actions):
        raise ValueError("ops_used mismatch")
    if trace.ops_used > max_ops:
        raise ValueError(f"ops_used {trace.ops_used} exceeds max_ops {max_ops}")

    def _check_obs(idx: int, expected: Observation, actual: Observation) -> None:
        if not np.array_equal(expected.current_vec, actual.current_vec):
            raise ValueError(f"obs[{idx}].current_vec tampered")
        if not np.array_equal(expected.goal_vec, actual.goal_vec):
            raise ValueError(f"obs[{idx}].goal_vec tampered")
        if not np.array_equal(expected.last_action, actual.last_action):
            raise ValueError(f"obs[{idx}].last_action tampered")
        if not np.array_equal(expected.last_outcome, actual.last_outcome):
            raise ValueError(f"obs[{idx}].last_outcome tampered")
        if np.float32(expected.remaining_frac) != np.float32(actual.remaining_frac):
            raise ValueError(f"obs[{idx}].remaining_frac tampered")

    env = BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    _check_obs(0, obs, trace.observations[0])

    done = False
    for i, action in enumerate(trace.actions):
        if done:
            raise ValueError(f"trace continues past termination at step {i}")
        obs, outcome, done = env.step(action)
        if outcome != trace.outcomes[i]:
            raise ValueError(f"outcome[{i}] tampered: expected {outcome}, got {trace.outcomes[i]}")
        _check_obs(i + 1, obs, trace.observations[i + 1])

    if not done:
        raise ValueError("trace did not terminate")
    if env._terminated_by != trace.terminated_by:
        raise ValueError(
            f"terminated_by tampered: expected {env._terminated_by}, got {trace.terminated_by}"
        )


def _is_goal_match(obs: Observation, atol: float = 1e-6) -> bool:
    return bool(np.allclose(obs.current_vec, obs.goal_vec, atol=atol, rtol=0.0))


# --- Reference controls (same public interface and budget) ---


class FixedSidePolicy:
    """Explicitly engineered fixed-first-only control (no backtracking/RETURN).

    Goes down one fixed side (0 = left, 1 = right), then follows edge 0 until
    either matching the goal (ANSWER) or hitting a missing edge (ABSTAIN).
    """

    def __init__(self, first_side: int) -> None:
        if first_side not in (0, 1):
            raise ValueError(f"first_side must be 0 or 1, got {first_side}")
        self.first_side = first_side

    def init_state(self) -> str:
        return "start"

    def step(self, obs: Observation, state: str) -> Tuple[int, str]:
        if _is_goal_match(obs):
            return ANSWER, "done"
        if obs.last_outcome[OUTCOME_MISSING_EDGE] > 0.5:
            return ABSTAIN, "done"
        if state == "start":
            action = INSPECT_0 if self.first_side == 0 else INSPECT_1
            return action, "descending"
        return INSPECT_0, "descending"


class FixedLeftPolicy(FixedSidePolicy):
    """Primary fixed-first control (unconditional left = side 0)."""

    def __init__(self) -> None:
        super().__init__(first_side=0)


class FixedRightPolicy(FixedSidePolicy):
    """Mirror fixed-first control (unconditional right = side 1)."""

    def __init__(self) -> None:
        super().__init__(first_side=1)


class ScriptedBacktrackPolicy:
    """Explicitly engineered exhaustive backtracking reference.

    SAVE at root, explore side 0 to leaf; if goal -> ANSWER; if missing -> RETURN,
    explore side 1 to leaf; if goal -> ANSWER; else ABSTAIN.
    """

    def __init__(self, first_side: int = 0) -> None:
        if first_side not in (0, 1):
            raise ValueError(f"first_side must be 0 or 1, got {first_side}")
        self.first_side = first_side
        self.second_side = 1 - first_side

    def init_state(self) -> str:
        return "save"

    def step(self, obs: Observation, state: str) -> Tuple[int, str]:
        if _is_goal_match(obs):
            return ANSWER, "done"

        if state == "save":
            return SAVE, "enter_first"
        if state == "enter_first":
            return (INSPECT_0 if self.first_side == 0 else INSPECT_1), "walk_first"
        if state == "walk_first":
            if obs.last_outcome[OUTCOME_MISSING_EDGE] > 0.5:
                return RETURN, "enter_second"
            return INSPECT_0, "walk_first"
        if state == "enter_second":
            return (INSPECT_0 if self.second_side == 0 else INSPECT_1), "walk_second"
        if state == "walk_second":
            if obs.last_outcome[OUTCOME_MISSING_EDGE] > 0.5:
                return ABSTAIN, "done"
            return INSPECT_0, "walk_second"
        return ABSTAIN, "done"
