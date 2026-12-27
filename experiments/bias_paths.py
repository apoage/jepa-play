"""J505-bias-paths: Reference observation/target trajectory generator for bias-path diagnostics.

Generates encoded FP32 ``(T, 78)`` observation sequences and integer ``(T,)``
target action sequences across four task families using only observation-only
scripted controllers on their own trajectories:

- ``"old"``: ``revise_world.cases`` in ``BranchEnv`` with ``reverse`` script.
- ``"offline"``: ``revisit_world.cases`` with ``memory=None`` in ``MemoryEnv``
  with ``reverse`` script.
- ``"connected"``: ``revisit_world.cases`` in ``MemoryEnv`` with
  ``ExploreScriptController``.
- ``"memory"``: ``memory_world.make_world`` in ``MemoryEnv`` with selective
  ``MemoryScript``.

Each step encodes the packed observation and immediately previous executed
reference action via ``feedback_batch.encode(..., "feedback")``. No logits,
no fitting, no model state, and no mutation of existing modules.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

from jepa_play.read_action import READ

EXPERIMENT_ID: str = "J505-bias-paths"
DEFAULT_SEED: int = 504000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)
DEFAULT_MEMORY_SEEDS: Tuple[int, ...] = tuple(range(505000, 505016))
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)
MEMORY_ORDERS: Tuple[int, ...] = (0, 1)
MEMORY_GOALS: Tuple[int, ...] = (0, 1)

OLD_MODES: Tuple[str, ...] = ("direct", "switch", "gap")
NEW_MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)
BRIDGE_MODES = frozenset({"bridge_hit", "bridge_miss"})
FAMILIES: Tuple[str, ...] = ("old", "offline", "connected", "memory")

PACK_DIM: int = 78


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_branch_clock():
    from experiments import branch_clock

    return branch_clock


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_memory_script():
    from experiments import memory_script

    return memory_script


def _get_memory_eval():
    from experiments import memory_eval

    return memory_eval


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_reverse_route():
    from experiments import reverse_route

    return reverse_route


def _get_revisit_run():
    from experiments import revisit_run

    return revisit_run


def _run_old_episode(
    key: Tuple[int, int, int, int],
    world: Any,
    *,
    be: Any,
    bc: Any,
    rw: Any,
    fb: Any,
    rr: Any,
) -> Tuple[Tuple[int, int, int, str], np.ndarray, np.ndarray]:
    i, d, s, kind = key
    mode = OLD_MODES[int(kind)]
    fork_id = rw.fork_node_for_delay(d)
    max_ops = rw.budget_for_delay(d)
    env = be.BranchEnv(world, max_ops=max_ops, extra_forks=frozenset({fork_id}))
    ctrl = rr.make_policy("reverse")

    obs = env.reset()
    prev_action: Optional[int] = None
    obs_rows: List[np.ndarray] = []
    actions: List[int] = []
    done = False

    while not done:
        packed = np.asarray(bc.pack(obs), dtype=np.float32)
        obs78 = np.asarray(fb.encode(packed, prev_action, "feedback"), dtype=np.float32)
        action = int(ctrl.act(obs78))
        obs_rows.append(obs78)
        actions.append(action)
        obs, _out, done = env.step(action)
        prev_action = action
        if len(actions) > max_ops:
            raise ValueError(f"Old episode {key} exceeded budget {max_ops}")

    correct, premature = env.score()
    invalid_ops = int(env._invalid_ops)
    term_by = str(env._terminated_by).lower()
    last_action = actions[-1] if actions else None
    reads = sum(1 for a in actions if a == READ)
    expected_term = be.ABSTAIN if mode == "gap" else be.ANSWER

    if (
        not bool(correct)
        or bool(premature)
        or invalid_ops != 0
        or term_by not in ("answer", "abstain")
        or reads != 0
        or last_action != expected_term
    ):
        raise ValueError(
            f"Invalid old terminal outcome for key={key} mode={mode}: "
            f"correct={correct} premature={premature} invalid={invalid_ops} "
            f"term_by={term_by!r} reads={reads} last_action={last_action}"
        )

    out_key = (int(i), int(d), int(s), mode)
    return out_key, np.stack(obs_rows, axis=0).astype(np.float32, copy=False), np.asarray(actions, dtype=np.int32)


def _run_revisit_episode(
    family: str,
    key: Tuple[int, int, int, str],
    world: Any,
    controller_factory: Callable[[], Any],
    *,
    be: Any,
    mw: Any,
    fb: Any,
) -> Tuple[Tuple[int, int, int, str], np.ndarray, np.ndarray]:
    i, d, s, mode = key
    env = mw.MemoryEnv(world)
    ctrl = controller_factory()

    obs = env.reset()
    prev_action: Optional[int] = None
    obs_rows: List[np.ndarray] = []
    actions: List[int] = []
    missing_edges: Set[Tuple[int, int]] = set()
    done = False

    while not done:
        obs78 = np.asarray(
            fb.encode(np.asarray(obs, dtype=np.float32), prev_action, "feedback"),
            dtype=np.float32,
        )
        action = int(ctrl.act(obs78))
        obs_rows.append(obs78)
        actions.append(action)
        source = env._cursor_node
        obs, out, done = env.step(action)
        if out == be.OUTCOME_MISSING_EDGE and action in (be.INSPECT_0, be.INSPECT_1):
            missing_edges.add((source, action - be.INSPECT_0))
        prev_action = action
        if len(actions) > int(world.budget):
            raise ValueError(f"{family} episode {key} exceeded budget {world.budget}")

    term_by = str(env._terminated_by).lower()
    invalid_ops = int(env.invalid)
    at_goal = bool(env.at_goal)
    reads = int(env.reads)
    last_action = actions[-1] if actions else None

    if invalid_ops != 0 or term_by not in ("answer", "abstain"):
        raise ValueError(
            f"Invalid {family} terminal outcome for key={key}: "
            f"invalid={invalid_ops} term_by={term_by!r} last_action={last_action}"
        )

    if family == "offline":
        expected_term = be.ABSTAIN if mode in BRIDGE_MODES else be.ANSWER
        fork = world.fork_id
        required = {(fork, 1 - int(s)), (world.edges[(fork, int(s))], 0)}
        premature = (
            last_action == be.ABSTAIN
            and (mode not in BRIDGE_MODES or not required.issubset(missing_edges))
        ) or (last_action == be.ANSWER and not at_goal)
        if (
            reads != 0
            or last_action != expected_term
            or (mode not in BRIDGE_MODES and not at_goal)
            or premature
        ):
            raise ValueError(
                f"Invalid offline terminal outcome for key={key}: "
                f"reads={reads} last_action={last_action} expected={expected_term} "
                f"at_goal={at_goal} premature={premature}"
            )
    else:
        # connected
        from experiments.revisit_score import expected_route
        if actions != list(expected_route(d, s, mode)):
            raise ValueError(f"Incorrect connected reference for {key}")
        if last_action == be.ANSWER and not at_goal:
            raise ValueError(
                f"Unsupported ANSWER in connected episode key={key}"
            )

    out_key = (int(i), int(d), int(s), str(mode))
    return out_key, np.stack(obs_rows, axis=0).astype(np.float32, copy=False), np.asarray(actions, dtype=np.int32)


def _run_memory_episode(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    mw: Any,
    ms: Any,
    me: Any,
    fb: Any,
) -> Tuple[Tuple[int, int, int, int, str], np.ndarray, np.ndarray]:
    world = mw.make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = mw.MemoryEnv(world)
    ctrl = ms.MemoryScript(strategy="selective")

    obs = env.reset()
    prev_action: Optional[int] = None
    obs_rows: List[np.ndarray] = []
    actions: List[int] = []
    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    done = False

    while not done:
        obs78 = np.asarray(
            fb.encode(np.asarray(obs, dtype=np.float32), prev_action, "feedback"),
            dtype=np.float32,
        )
        action = int(ctrl.act(obs78))
        obs_rows.append(obs78)
        actions.append(action)
        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[ms.MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))
        prev_action = action
        if len(actions) > int(world.budget):
            raise ValueError(
                f"Memory episode {(seed, delay, order, goal, mode)} exceeded budget {world.budget}"
            )

    term_by = str(env._terminated_by)
    success, unsupported_answer, error_reason = me._check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=term_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )
    if int(env.invalid) != 0 or not bool(success) or bool(unsupported_answer):
        raise ValueError(
            f"Invalid memory terminal outcome for {(seed, delay, order, goal, mode)}: "
            f"invalid={env.invalid} success={success} unsupported={unsupported_answer} "
            f"reason={error_reason!r}"
        )

    out_key = (int(seed), int(delay), int(order), int(goal), str(mode))
    return out_key, np.stack(obs_rows, axis=0).astype(np.float32, copy=False), np.asarray(actions, dtype=np.int32)


def paths(
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    memory_seeds: Tuple[int, ...] = DEFAULT_MEMORY_SEEDS,
) -> Iterator[Tuple[str, Tuple[Any, ...], np.ndarray, np.ndarray]]:
    """Yield ``(family, key, obs_encoded, target_actions)`` for all protocol episodes."""
    be = _get_branch_env()
    bc = _get_branch_clock()
    rw = _get_revise_world()
    rvw = _get_revisit_world()
    mw = _get_memory_world()
    ms = _get_memory_script()
    me = _get_memory_eval()
    fb = _get_feedback_batch()
    rr = _get_reverse_route()
    rvr = _get_revisit_run()

    seen: Dict[str, Set[Tuple[Any, ...]]] = {f: set() for f in FAMILIES}
    mem_modes = tuple(me.MODES)

    def _emit(
        family: str,
        key: Tuple[Any, ...],
        obs_arr: np.ndarray,
        act_arr: np.ndarray,
    ) -> Tuple[str, Tuple[Any, ...], np.ndarray, np.ndarray]:
        if key in seen[family]:
            raise ValueError(f"Duplicate key {key!r} in family {family!r}")
        if obs_arr.dtype != np.float32 or obs_arr.ndim != 2 or obs_arr.shape[1] != PACK_DIM:
            raise ValueError(f"Bad obs array shape/dtype for {family} {key}: {obs_arr.shape} {obs_arr.dtype}")
        if act_arr.ndim != 1 or act_arr.shape[0] != obs_arr.shape[0]:
            raise ValueError(f"Bad action array shape for {family} {key}: {act_arr.shape} vs {obs_arr.shape}")
        seen[family].add(key)
        return family, key, obs_arr, act_arr

    # 1. old revision family
    for key, world in rw.cases(int(seed), int(n), DEFAULT_DELAYS):
        out_key, obs_arr, act_arr = _run_old_episode(
            key, world, be=be, bc=bc, rw=rw, fb=fb, rr=rr
        )
        yield _emit("old", out_key, obs_arr, act_arr)

    # 2. offline and connected revisit families
    revisit_cases = list(rvw.cases(int(seed), int(n), DEFAULT_DELAYS))
    for key, world in revisit_cases:
        offline_world = replace(world, memory=None)
        out_key, obs_arr, act_arr = _run_revisit_episode(
            "offline",
            key,
            offline_world,
            lambda: rr.make_policy("reverse"),
            be=be,
            mw=mw,
            fb=fb,
        )
        yield _emit("offline", out_key, obs_arr, act_arr)

    for key, world in revisit_cases:
        out_key, obs_arr, act_arr = _run_revisit_episode(
            "connected",
            key,
            world,
            rvr.ExploreScriptController,
            be=be,
            mw=mw,
            fb=fb,
        )
        yield _emit("connected", out_key, obs_arr, act_arr)

    # 3. memory family
    for mseed in memory_seeds:
        for delay in MEMORY_DELAYS:
            for order in MEMORY_ORDERS:
                for goal in MEMORY_GOALS:
                    for mode in mem_modes:
                        out_key, obs_arr, act_arr = _run_memory_episode(
                            int(mseed),
                            int(delay),
                            int(order),
                            int(goal),
                            str(mode),
                            mw=mw,
                            ms=ms,
                            me=me,
                            fb=fb,
                        )
                        yield _emit("memory", out_key, obs_arr, act_arr)

    # Coverage check
    for fam in FAMILIES:
        if not seen[fam]:
            raise ValueError(f"Family {fam!r} produced zero episodes")
