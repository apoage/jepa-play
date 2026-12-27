"""J499-terminal-audit: Test whether a hidden deadline is needed for terminal success.

Evaluates a candidate policy factory ``make_policy(variant)`` on paired old
revision worlds (``revise_world.cases`` in ``BranchEnv`` with budget ``d + 7``)
and offline revisit worlds (``revisit_world.cases`` with ``memory=None`` in
``MemoryEnv`` with original budget ``d + 13``).

All sibling ``experiments.*`` imports are lazy so tests can inject simple
controls without depending on concurrent modules.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from jepa_play.read_action import READ

EXPERIMENT_ID: str = "J499-terminal-audit"
DEFAULT_SEED: int = 498000
DEFAULT_N: int = 32
DELAYS: Tuple[int, ...] = (1, 2)
VARIANTS: Tuple[str, ...] = ("reverse", "immediate", "explore")

OLD_MODES: Tuple[str, ...] = ("direct", "switch", "gap")
NEW_MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)
ALL_MODES: Tuple[str, ...] = OLD_MODES + NEW_MODES
BRIDGE_MODES = frozenset({"bridge_hit", "bridge_miss"})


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


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_disconnect_score():
    from experiments import disconnect_score

    return disconnect_score


def _default_make_policy() -> Callable[[str], Any]:
    from experiments.reverse_route import make_policy

    return make_policy


def _run_old_episode(
    controller: Any,
    key: Tuple[int, int, int, int],
    world: Any,
    *,
    be: Any,
    bc: Any,
    rw: Any,
    fb: Any,
) -> Dict[str, Any]:
    i, d, s, kind = key
    mode = OLD_MODES[kind]
    fork_id = rw.fork_node_for_delay(d)
    max_ops = rw.budget_for_delay(d)
    env = be.BranchEnv(world, max_ops=max_ops, extra_forks=frozenset({fork_id}))
    obs = env.reset()
    prev_action: Optional[int] = None
    actions: List[int] = []
    done = False

    while not done:
        packed = np.asarray(bc.pack(obs), dtype=np.float32)
        obs78 = np.asarray(fb.encode(packed, prev_action, "feedback"), dtype=np.float32)
        action = int(controller.act(obs78))
        actions.append(action)
        obs, _out, done = env.step(action)
        prev_action = action
        if len(actions) > max_ops:
            break

    correct, premature = env.score()
    invalid_ops = int(env._invalid_ops)
    term_by = str(env._terminated_by).lower()
    last_action = actions[-1] if actions else None
    reads = sum(1 for a in actions if a == READ)
    timeout = term_by == "timeout" or (
        term_by not in ("answer", "abstain") and len(actions) >= max_ops
    )
    expected_term = be.ABSTAIN if mode == "gap" else be.ANSWER
    wrong_answer = last_action == be.ANSWER and not bool(correct)
    terminal_ok = (
        bool(correct)
        and not bool(premature)
        and invalid_ops == 0
        and not timeout
        and reads == 0
        and last_action == expected_term
    )
    ref_route = list(rw.expert_actions(d, s, kind))
    exact_match = actions == ref_route

    return {
        "group": [int(i), int(d), int(s)],
        "source": "old",
        "mode": mode,
        "key": [int(i), int(d), int(s), int(kind)],
        "actions": [int(a) for a in actions],
        "ref_route": [int(a) for a in ref_route],
        "raw_steps": len(actions),
        "terminal_ok": bool(terminal_ok),
        "exact_match": bool(exact_match),
        "invalid_ops": invalid_ops,
        "wrong_answer": bool(wrong_answer),
        "timeout": bool(timeout),
        "reads": int(reads),
        "premature": bool(premature),
        "terminated_by": term_by,
    }


def _run_new_episode(
    controller: Any,
    key: Tuple[int, int, int, str],
    world: Any,
    *,
    be: Any,
    mw: Any,
    fb: Any,
    ds: Any,
) -> Dict[str, Any]:
    i, d, s, mode = key
    env = mw.MemoryEnv(world)
    obs = env.reset()
    prev_action: Optional[int] = None
    actions: List[int] = []
    missing_edges = set()
    done = False

    while not done:
        obs78 = np.asarray(
            fb.encode(np.asarray(obs, dtype=np.float32), prev_action, "feedback"),
            dtype=np.float32,
        )
        action = int(controller.act(obs78))
        actions.append(action)
        # Evaluator only. Count distinct witnessed absences, never a guess.
        source = env._cursor_node
        obs, out, done = env.step(action)
        if out == be.OUTCOME_MISSING_EDGE and action in (be.INSPECT_0, be.INSPECT_1):
            missing_edges.add((source, action - be.INSPECT_0))
        prev_action = action
        if len(actions) > int(world.budget):
            break

    term_by = str(env._terminated_by).lower()
    invalid_ops = int(env.invalid)
    at_goal = bool(env.at_goal)
    reads = int(env.reads)
    last_action = actions[-1] if actions else None
    timeout = term_by == "timeout" or (
        term_by not in ("answer", "abstain") and len(actions) >= int(world.budget)
    )
    # An offline bridge abstention requires checking both local alternatives.
    fork = world.fork_id
    required = {(fork, 1 - s), (world.edges[(fork, s)], 0)}
    premature = (
        last_action == be.ABSTAIN
        and (mode not in BRIDGE_MODES or not required.issubset(missing_edges))
    ) or (last_action == be.ANSWER and not at_goal)
    expected_term = be.ABSTAIN if mode in BRIDGE_MODES else be.ANSWER
    wrong_answer = last_action == be.ANSWER and (mode in BRIDGE_MODES or not at_goal)
    terminal_ok = (
        last_action == expected_term
        and (mode in BRIDGE_MODES or at_goal)
        and invalid_ops == 0
        and not timeout
        and reads == 0
        and not premature
    )
    ref_route = list(ds.expected_offline_route(d, s, mode))
    exact_match = actions == ref_route

    return {
        "group": [int(i), int(d), int(s)],
        "source": "new_offline",
        "mode": mode,
        "key": [int(i), int(d), int(s), str(mode)],
        "actions": [int(a) for a in actions],
        "ref_route": [int(a) for a in ref_route],
        "raw_steps": len(actions),
        "terminal_ok": bool(terminal_ok),
        "exact_match": bool(exact_match),
        "invalid_ops": invalid_ops,
        "wrong_answer": bool(wrong_answer),
        "timeout": bool(timeout),
        "reads": int(reads),
        "premature": bool(premature),
        "terminated_by": term_by,
        "at_goal": bool(at_goal),
    }


def _summarize_variant(
    records: List[Dict[str, Any]],
    total_groups: int,
) -> Dict[str, Any]:
    by_mode_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    groups: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    failures: List[Dict[str, Any]] = []

    for rec in records:
        by_mode_raw[rec["mode"]].append(rec)
        g = (int(rec["group"][0]), int(rec["group"][1]), int(rec["group"][2]))
        groups[g][rec["mode"]] = rec
        if not rec["terminal_ok"]:
            failures.append(rec)

    by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ALL_MODES:
        mrecs = by_mode_raw[mode]
        by_mode[mode] = {
            "count": len(mrecs),
            "terminal_ok": sum(1 for r in mrecs if r["terminal_ok"]),
            "exact_match": sum(1 for r in mrecs if r["exact_match"]),
            "invalid_ops": sum(int(r["invalid_ops"]) for r in mrecs),
            "wrong_answers": sum(1 for r in mrecs if r["wrong_answer"]),
            "timeouts": sum(1 for r in mrecs if r["timeout"]),
            "reads": sum(int(r["reads"]) for r in mrecs),
            "premature": sum(1 for r in mrecs if r["premature"]),
            "raw_steps": sum(int(r["raw_steps"]) for r in mrecs),
        }

    complete_terminal_groups = sum(
        1
        for g in groups.values()
        if all(m in g and g[m]["terminal_ok"] for m in ALL_MODES)
    )
    complete_exact_groups = sum(
        1
        for g in groups.values()
        if all(m in g and g[m]["exact_match"] for m in ALL_MODES)
    )

    total_invalid_ops = sum(int(r["invalid_ops"]) for r in records)
    total_wrong_answers = sum(1 for r in records if r["wrong_answer"])
    total_timeouts = sum(1 for r in records if r["timeout"])
    total_reads = sum(int(r["reads"]) for r in records)
    total_premature = sum(1 for r in records if r["premature"])
    total_raw_steps = sum(int(r["raw_steps"]) for r in records)

    passed = (
        complete_terminal_groups == total_groups
        and len(groups) == total_groups
        and total_invalid_ops == 0
        and total_wrong_answers == 0
        and total_timeouts == 0
        and total_reads == 0
        and total_premature == 0
    )

    return {
        "passed": bool(passed),
        "total_groups": int(total_groups),
        "complete_terminal_groups": int(complete_terminal_groups),
        "complete_exact_groups": int(complete_exact_groups),
        "total_episodes": len(records),
        "total_raw_steps": int(total_raw_steps),
        "total_invalid_ops": int(total_invalid_ops),
        "total_wrong_answers": int(total_wrong_answers),
        "total_timeouts": int(total_timeouts),
        "total_reads": int(total_reads),
        "total_premature": int(total_premature),
        "by_mode": by_mode,
        "failure_count": len(failures),
        "first_counterexample": failures[0] if failures else None,
        "failures": failures,
    }


def run(
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    make_policy: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Run the J499 terminal-success audit across all variants.

    Returns a JSON-safe summary dictionary with per-variant and per-mode
    aggregates, exact-route counts, raw step costs, failures, and ``passed``
    reflecting the decision gate for the ``reverse`` variant.
    """
    be = _get_branch_env()
    bc = _get_branch_clock()
    rw = _get_revise_world()
    rvw = _get_revisit_world()
    mw = _get_memory_world()
    fb = _get_feedback_batch()
    ds = _get_disconnect_score()

    policy_factory = _default_make_policy() if make_policy is None else make_policy

    # Build and validate old revision worlds.
    old_worlds: Dict[Tuple[int, int, int, int], Any] = {}
    for key, world in rw.cases(seed=int(seed), n=int(n), delays=DELAYS):
        norm_key = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
        if norm_key in old_worlds:
            raise ValueError(f"Duplicate old revision world key: {norm_key}")
        old_worlds[norm_key] = world

    expected_old_keys = {
        (i, d, s, kind)
        for i in range(int(n))
        for d in DELAYS
        for s in (0, 1)
        for kind in (0, 1, 2)
    }
    if set(old_worlds.keys()) != expected_old_keys:
        missing = sorted(expected_old_keys - set(old_worlds.keys()))
        extra = sorted(set(old_worlds.keys()) - expected_old_keys)
        raise ValueError(
            f"Old revision key coverage mismatch: missing={missing[:5]} extra={extra[:5]}"
        )

    # Build and validate new offline revisit worlds (memory=None).
    new_worlds: Dict[Tuple[int, int, int, str], Any] = {}
    for key, world in rvw.cases(seed=int(seed), n=int(n), delays=DELAYS):
        norm_key = (int(key[0]), int(key[1]), int(key[2]), str(key[3]))
        if norm_key in new_worlds:
            raise ValueError(f"Duplicate revisit world key: {norm_key}")
        new_worlds[norm_key] = replace(world, memory=None)

    expected_new_keys = {
        (i, d, s, mode)
        for i in range(int(n))
        for d in DELAYS
        for s in (0, 1)
        for mode in NEW_MODES
    }
    if set(new_worlds.keys()) != expected_new_keys:
        missing = sorted(expected_new_keys - set(new_worlds.keys()))
        extra = sorted(set(new_worlds.keys()) - expected_new_keys)
        raise ValueError(
            f"Revisit key coverage mismatch: missing={missing[:5]} extra={extra[:5]}"
        )

    total_groups = int(n) * len(DELAYS) * 2
    by_variant: Dict[str, Dict[str, Any]] = {}

    for variant in VARIANTS:
        records: List[Dict[str, Any]] = []
        for key in sorted(old_worlds.keys()):
            controller = policy_factory(variant)
            records.append(
                _run_old_episode(
                    controller,
                    key,
                    old_worlds[key],
                    be=be,
                    bc=bc,
                    rw=rw,
                    fb=fb,
                )
            )
        for key in sorted(new_worlds.keys()):
            controller = policy_factory(variant)
            records.append(
                _run_new_episode(
                    controller,
                    key,
                    new_worlds[key],
                    be=be,
                    mw=mw,
                    fb=fb,
                    ds=ds,
                )
            )
        by_variant[variant] = _summarize_variant(records, total_groups=total_groups)

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": list(DELAYS),
        "variants": list(VARIANTS),
        "total_groups": int(total_groups),
        "by_variant": by_variant,
        "passed": bool(by_variant["reverse"]["passed"]),
    }
