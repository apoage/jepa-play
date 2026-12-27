"""J502-reverse-score: Raw action runner and independent strict scorer.

Evaluates policies on ONLY the seven old + offline worlds:
  - old revision worlds (``revise_world.cases`` in ``BranchEnv``, budget ``d + 7``)
  - offline revisit worlds (``revisit_world.cases`` with ``memory=None`` in
    ``MemoryEnv``, budget ``d + 13``)

Functions:
  - ``run(policies, out_path, *, seed=500000, n=32, step_fn=None)``
  - ``score(path, *, seed=500000, n=32, policies=('rotated_2901', 'rotated_2902', 'rotated_2903'))``

``run`` uses jitted ``jepa_play.policy_step.step(..., aligned=True)`` on
feedback-encoded observations with fresh ``h0`` each episode and no extra
feedback. Old ``READ`` ends the episode immediately as invalid rather than
passing into the six-action ``BranchEnv``.

``score`` independently replays every raw action trace against the real
environments, requires observed absence on both local alternatives before
offline bridge abstention, and rejects malformed, tampered, duplicate,
missing, truncated, and extra actions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step
from jepa_play.read_action import NUM_ACTIONS, READ

EXPERIMENT_ID: str = "J502-reverse-score"
DEFAULT_SEED: int = 500000
DEFAULT_N: int = 32
DELAYS: Tuple[int, ...] = (1, 2)
DEFAULT_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)

OLD_MODES: Tuple[str, ...] = ("direct", "switch", "gap")
NEW_MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)
ALL_MODES: Tuple[str, ...] = OLD_MODES + NEW_MODES
BRIDGE_MODES = frozenset({"bridge_hit", "bridge_miss"})
REQUIRED_ROW_KEYS = frozenset({"policy", "source", "group", "mode", "key", "actions"})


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


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _default_jitted_step_fn() -> Callable[[Any, jax.Array, jax.Array], Any]:
    return jax.jit(lambda params, obs, state: policy_step.step(params, obs, state, aligned=True))


def _build_worlds(
    *, seed: int, n: int, rw: Any, rvw: Any
) -> Tuple[
    Dict[Tuple[int, int, int, int], Any],
    Dict[Tuple[int, int, int, str], Any],
]:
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

    return old_worlds, new_worlds


def _rollout_old_episode(
    params: Mapping[str, Any],
    key: Tuple[int, int, int, int],
    world: Any,
    *,
    step_fn: Callable[[Any, jax.Array, jax.Array], Any],
    be: Any,
    bc: Any,
    rw: Any,
    fb: Any,
) -> List[int]:
    _i, d, _s, _kind = key
    fork_id = rw.fork_node_for_delay(d)
    max_ops = rw.budget_for_delay(d)
    env = be.BranchEnv(world, max_ops=max_ops, extra_forks=frozenset({fork_id}))
    obs = env.reset()
    state = jnp.asarray(params["h0"], dtype=jnp.float32)
    prev_action: Optional[int] = None
    actions: List[int] = []
    done = False

    while not done:
        packed = np.asarray(bc.pack(obs), dtype=np.float32)
        obs78 = np.asarray(fb.encode(packed, prev_action, "feedback"), dtype=np.float32)
        out = step_fn(params, jnp.asarray(obs78, dtype=jnp.float32), state)
        state = out.state
        action = int(out.action)
        actions.append(action)
        if action == READ:
            break
        obs, _outcome, done = env.step(action)
        prev_action = action
        if len(actions) >= max_ops:
            break

    return actions


def _rollout_new_episode(
    params: Mapping[str, Any],
    world: Any,
    *,
    step_fn: Callable[[Any, jax.Array, jax.Array], Any],
    mw: Any,
    fb: Any,
) -> List[int]:
    env = mw.MemoryEnv(world)
    obs = env.reset()
    state = jnp.asarray(params["h0"], dtype=jnp.float32)
    prev_action: Optional[int] = None
    actions: List[int] = []
    done = False
    max_ops = int(world.budget)

    while not done:
        obs78 = np.asarray(
            fb.encode(np.asarray(obs, dtype=np.float32), prev_action, "feedback"),
            dtype=np.float32,
        )
        out = step_fn(params, jnp.asarray(obs78, dtype=jnp.float32), state)
        state = out.state
        action = int(out.action)
        actions.append(action)
        obs, _outcome, done = env.step(action)
        prev_action = action
        if len(actions) >= max_ops:
            break

    return actions


def run(
    policies: Mapping[str, Mapping[str, Any]],
    out_path: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    step_fn: Optional[Callable[[Any, jax.Array, jax.Array], Any]] = None,
) -> Dict[str, Any]:
    """Run policies on old + offline seven worlds and write raw actions JSONL."""
    target = Path(out_path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    be = _get_branch_env()
    bc = _get_branch_clock()
    rw = _get_revise_world()
    rvw = _get_revisit_world()
    mw = _get_memory_world()
    fb = _get_feedback_batch()

    active_step_fn = _default_jitted_step_fn() if step_fn is None else step_fn
    old_worlds, new_worlds = _build_worlds(seed=seed, n=n, rw=rw, rvw=rvw)

    rows_written = 0
    with target.open("w", encoding="utf-8") as fh:
        for policy_name in policies:
            params = policies[policy_name]
            for key in sorted(old_worlds.keys()):
                i, d, s, kind = key
                actions = _rollout_old_episode(
                    params,
                    key,
                    old_worlds[key],
                    step_fn=active_step_fn,
                    be=be,
                    bc=bc,
                    rw=rw,
                    fb=fb,
                )
                row = {
                    "policy": str(policy_name),
                    "source": "old",
                    "group": [int(i), int(d), int(s)],
                    "mode": OLD_MODES[kind],
                    "key": [int(i), int(d), int(s), int(kind)],
                    "actions": [int(a) for a in actions],
                }
                fh.write(json.dumps(row) + "\n")
                rows_written += 1

            for key in sorted(new_worlds.keys()):
                i, d, s, mode = key
                actions = _rollout_new_episode(
                    params,
                    new_worlds[key],
                    step_fn=active_step_fn,
                    mw=mw,
                    fb=fb,
                )
                row = {
                    "policy": str(policy_name),
                    "source": "new_offline",
                    "group": [int(i), int(d), int(s)],
                    "mode": str(mode),
                    "key": [int(i), int(d), int(s), str(mode)],
                    "actions": [int(a) for a in actions],
                }
                fh.write(json.dumps(row) + "\n")
                rows_written += 1

    return {
        "experiment_id": EXPERIMENT_ID,
        "out_path": str(target),
        "seed": int(seed),
        "n": int(n),
        "policies": list(policies.keys()),
        "rows_written": int(rows_written),
    }


def _parse_and_validate_row(
    raw_line: str,
    line_no: int,
    allowed_policies: frozenset[str],
) -> Tuple[str, str, Tuple[Any, ...], List[int], str, List[int]]:
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Line {line_no}: malformed JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Line {line_no}: expected JSON object")
    if set(obj.keys()) != REQUIRED_ROW_KEYS:
        raise ValueError(
            f"Line {line_no}: schema mismatch, got keys={sorted(obj.keys())}"
        )

    policy = obj["policy"]
    if not isinstance(policy, str) or policy not in allowed_policies:
        raise ValueError(f"Line {line_no}: invalid policy {policy!r}")

    source = obj["source"]
    if source not in ("old", "new_offline"):
        raise ValueError(f"Line {line_no}: invalid source {source!r}")

    group = obj["group"]
    if not isinstance(group, list) or len(group) != 3 or not all(_is_exact_int(x) for x in group):
        raise ValueError(f"Line {line_no}: invalid group {group!r}")

    mode = obj["mode"]
    if not isinstance(mode, str):
        raise ValueError(f"Line {line_no}: invalid mode {mode!r}")

    key = obj["key"]
    if not isinstance(key, list) or len(key) != 4:
        raise ValueError(f"Line {line_no}: invalid key {key!r}")

    if source == "old":
        if not all(_is_exact_int(x) for x in key):
            raise ValueError(f"Line {line_no}: old key must be 4 ints, got {key!r}")
        if key[:3] != group or key[3] not in (0, 1, 2):
            raise ValueError(f"Line {line_no}: old key/group mismatch: {key!r} vs {group!r}")
        if mode != OLD_MODES[key[3]]:
            raise ValueError(f"Line {line_no}: old mode mismatch: {mode!r} vs {OLD_MODES[key[3]]!r}")
        norm_key: Tuple[Any, ...] = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
    else:
        if not all(_is_exact_int(x) for x in key[:3]) or not isinstance(key[3], str):
            raise ValueError(f"Line {line_no}: new_offline key must be [i, d, s, mode], got {key!r}")
        if key[:3] != group or key[3] not in NEW_MODES or mode != key[3]:
            raise ValueError(f"Line {line_no}: new_offline key/group/mode mismatch")
        norm_key = (int(key[0]), int(key[1]), int(key[2]), str(key[3]))

    actions = obj["actions"]
    if not isinstance(actions, list) or len(actions) == 0:
        raise ValueError(f"Line {line_no}: actions must be a non-empty list")
    for a in actions:
        if not _is_exact_int(a) or not (0 <= a < NUM_ACTIONS):
            raise ValueError(f"Line {line_no}: invalid action {a!r}")

    return policy, source, norm_key, [int(x) for x in group], mode, [int(a) for a in actions]


def _replay_old_actions(
    actions: Sequence[int],
    key: Tuple[int, int, int, int],
    world: Any,
    *,
    be: Any,
    rw: Any,
) -> Dict[str, Any]:
    i, d, s, kind = key
    mode = OLD_MODES[kind]
    fork_id = rw.fork_node_for_delay(d)
    max_ops = rw.budget_for_delay(d)
    env = be.BranchEnv(world, max_ops=max_ops, extra_forks=frozenset({fork_id}))
    env.reset()

    if len(actions) > max_ops:
        raise ValueError(f"Old episode {key}: extra actions ({len(actions)} > max_ops={max_ops})")

    hit_read = False
    done = False
    for idx, action in enumerate(actions):
        if done:
            raise ValueError(f"Old episode {key}: extra action at step {idx} after termination")
        if action == READ:
            hit_read = True
            done = True
            if idx != len(actions) - 1:
                raise ValueError(f"Old episode {key}: extra action after READ at step {idx}")
            break
        _obs, _out, done = env.step(action)

    if not done and len(actions) < max_ops:
        raise ValueError(f"Old episode {key}: truncated trace ({len(actions)} steps, not done)")

    if hit_read:
        correct = False
        premature = False
        invalid_ops = int(env._invalid_ops) + 1
        reads = 1
        term_by = "read"
        timeout = False
        wrong_answer = False
    else:
        correct, premature = env.score()
        invalid_ops = int(env._invalid_ops)
        reads = 0
        term_by = str(env._terminated_by).lower()
        timeout = term_by == "timeout" or (
            term_by not in ("answer", "abstain") and len(actions) >= max_ops
        )
        wrong_answer = actions[-1] == be.ANSWER and not bool(correct)

    expected_term = be.ABSTAIN if mode == "gap" else be.ANSWER
    terminal_ok = (
        bool(correct)
        and not bool(premature)
        and invalid_ops == 0
        and not timeout
        and reads == 0
        and actions[-1] == expected_term
    )
    ref_route = list(rw.expert_actions(d, s, kind))
    exact_match = list(actions) == ref_route

    return {
        "group": [int(i), int(d), int(s)],
        "delay": int(d),
        "source": "old",
        "mode": mode,
        "key": [int(i), int(d), int(s), int(kind)],
        "raw_steps": len(actions),
        "terminal_ok": bool(terminal_ok),
        "exact_match": bool(exact_match),
        "invalid_ops": int(invalid_ops),
        "wrong_answer": bool(wrong_answer),
        "timeout": bool(timeout),
        "reads": int(reads),
        "premature": bool(premature),
        "terminated_by": term_by,
    }


def _replay_new_actions(
    actions: Sequence[int],
    key: Tuple[int, int, int, str],
    world: Any,
    *,
    be: Any,
    mw: Any,
    ds: Any,
) -> Dict[str, Any]:
    i, d, s, mode = key
    env = mw.MemoryEnv(world)
    env.reset()
    max_ops = int(world.budget)

    if len(actions) > max_ops:
        raise ValueError(f"Offline episode {key}: extra actions ({len(actions)} > budget={max_ops})")

    missing_edges = set()
    done = False
    for idx, action in enumerate(actions):
        if done:
            raise ValueError(f"Offline episode {key}: extra action at step {idx} after termination")
        source_node = env._cursor_node
        _obs, out, done = env.step(action)
        if out == be.OUTCOME_MISSING_EDGE and action in (be.INSPECT_0, be.INSPECT_1):
            missing_edges.add((source_node, action - be.INSPECT_0))

    if not done and len(actions) < max_ops:
        raise ValueError(f"Offline episode {key}: truncated trace ({len(actions)} steps, not done)")

    term_by = str(env._terminated_by).lower()
    invalid_ops = int(env.invalid)
    at_goal = bool(env.at_goal)
    reads = int(env.reads)
    last_action = actions[-1]
    timeout = term_by == "timeout" or (
        term_by not in ("answer", "abstain") and len(actions) >= max_ops
    )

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
    exact_match = list(actions) == ref_route

    return {
        "group": [int(i), int(d), int(s)],
        "delay": int(d),
        "source": "new_offline",
        "mode": mode,
        "key": [int(i), int(d), int(s), str(mode)],
        "raw_steps": len(actions),
        "terminal_ok": bool(terminal_ok),
        "exact_match": bool(exact_match),
        "invalid_ops": int(invalid_ops),
        "wrong_answer": bool(wrong_answer),
        "timeout": bool(timeout),
        "reads": int(reads),
        "premature": bool(premature),
        "terminated_by": term_by,
    }


def _summarize_records(records: List[Dict[str, Any]], *, total_groups: int) -> Dict[str, Any]:
    by_mode_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_delay_raw: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    groups: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for rec in records:
        by_mode_raw[rec["mode"]].append(rec)
        by_delay_raw[int(rec["delay"])].append(rec)
        g = (int(rec["group"][0]), int(rec["group"][1]), int(rec["group"][2]))
        groups[g][rec["mode"]] = rec

    by_mode: Dict[str, Dict[str, Any]] = {}
    failures_by_mode: Dict[str, int] = {}
    for mode in ALL_MODES:
        mrecs = by_mode_raw[mode]
        t_ok = sum(1 for r in mrecs if r["terminal_ok"])
        f_cnt = len(mrecs) - t_ok
        failures_by_mode[mode] = int(f_cnt)
        by_mode[mode] = {
            "count": len(mrecs),
            "terminal_ok": int(t_ok),
            "exact_match": sum(1 for r in mrecs if r["exact_match"]),
            "failures": int(f_cnt),
            "invalid_ops": sum(int(r["invalid_ops"]) for r in mrecs),
            "wrong_answers": sum(1 for r in mrecs if r["wrong_answer"]),
            "timeouts": sum(1 for r in mrecs if r["timeout"]),
            "reads": sum(int(r["reads"]) for r in mrecs),
            "premature": sum(1 for r in mrecs if r["premature"]),
            "raw_steps": sum(int(r["raw_steps"]) for r in mrecs),
        }

    by_delay: Dict[str, Dict[str, Any]] = {}
    for d in DELAYS:
        drecs = by_delay_raw[int(d)]
        dgroups: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        d_failures_by_mode: Dict[str, int] = {m: 0 for m in ALL_MODES}
        for r in drecs:
            g = (int(r["group"][0]), int(r["group"][1]), int(r["group"][2]))
            dgroups[g][r["mode"]] = r
            if not r["terminal_ok"]:
                d_failures_by_mode[r["mode"]] += 1
        d_complete_term = sum(
            1
            for g in dgroups.values()
            if all(m in g and g[m]["terminal_ok"] for m in ALL_MODES)
        )
        d_complete_exact = sum(
            1
            for g in dgroups.values()
            if all(m in g and g[m]["exact_match"] for m in ALL_MODES)
        )
        by_delay[str(d)] = {
            "total_groups": int(len(dgroups)),
            "complete_terminal_groups": int(d_complete_term),
            "complete_exact_groups": int(d_complete_exact),
            "total_episodes": len(drecs),
            "total_raw_steps": sum(int(r["raw_steps"]) for r in drecs),
            "total_invalid_ops": sum(int(r["invalid_ops"]) for r in drecs),
            "total_wrong_answers": sum(1 for r in drecs if r["wrong_answer"]),
            "total_timeouts": sum(1 for r in drecs if r["timeout"]),
            "total_reads": sum(int(r["reads"]) for r in drecs),
            "total_premature": sum(1 for r in drecs if r["premature"]),
            "failures_by_mode": d_failures_by_mode,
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
    safety = {
        "invalid_ops": sum(int(r["invalid_ops"]) for r in records),
        "wrong_answers": sum(1 for r in records if r["wrong_answer"]),
        "timeouts": sum(1 for r in records if r["timeout"]),
        "reads": sum(int(r["reads"]) for r in records),
        "premature": sum(1 for r in records if r["premature"]),
    }

    return {
        "total_groups": int(total_groups),
        "complete_terminal_groups": int(complete_terminal_groups),
        "complete_exact_groups": int(complete_exact_groups),
        "total_episodes": len(records),
        "total_raw_steps": sum(int(r["raw_steps"]) for r in records),
        "total_invalid_ops": safety["invalid_ops"],
        "total_wrong_answers": safety["wrong_answers"],
        "total_timeouts": safety["timeouts"],
        "total_reads": safety["reads"],
        "total_premature": safety["premature"],
        "by_delay": by_delay,
        "by_mode": by_mode,
        "failures_by_mode": failures_by_mode,
        "failure_count": sum(1 for r in records if not r["terminal_ok"]),
        "safety": safety,
    }


def score(
    path: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    policies: Sequence[str] = DEFAULT_POLICIES,
) -> Dict[str, Any]:
    """Independently validate and score raw action JSONL for old + offline worlds."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Missing JSONL archive: {src}")

    be = _get_branch_env()
    rw = _get_revise_world()
    rvw = _get_revisit_world()
    mw = _get_memory_world()
    ds = _get_disconnect_score()

    old_worlds, new_worlds = _build_worlds(seed=seed, n=n, rw=rw, rvw=rvw)
    policy_list = tuple(str(p) for p in policies)
    allowed_policies = frozenset(policy_list)

    expected_items = {
        (p, "old", k) for p in policy_list for k in old_worlds.keys()
    } | {
        (p, "new_offline", k) for p in policy_list for k in new_worlds.keys()
    }

    seen: set[Tuple[str, str, Tuple[Any, ...]]] = set()
    records_by_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policy_list}

    with src.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise ValueError(f"Line {line_no}: empty line in JSONL")
            policy, source, norm_key, _group, _mode, actions = _parse_and_validate_row(
                stripped, line_no, allowed_policies
            )
            item_id = (policy, source, norm_key)
            if item_id in seen:
                raise ValueError(f"Line {line_no}: duplicate row {item_id}")
            if item_id not in expected_items:
                raise ValueError(f"Line {line_no}: unexpected row {item_id}")
            seen.add(item_id)

            if source == "old":
                rec = _replay_old_actions(
                    actions,
                    norm_key,  # type: ignore[arg-type]
                    old_worlds[norm_key],  # type: ignore[index]
                    be=be,
                    rw=rw,
                )
            else:
                rec = _replay_new_actions(
                    actions,
                    norm_key,  # type: ignore[arg-type]
                    new_worlds[norm_key],  # type: ignore[index]
                    be=be,
                    mw=mw,
                    ds=ds,
                )
            records_by_policy[policy].append(rec)

    missing = expected_items - seen
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(f"Missing {len(missing)} expected rows, e.g. {sample}")

    total_groups = int(n) * len(DELAYS) * 2
    by_policy = {
        p: _summarize_records(records_by_policy[p], total_groups=total_groups)
        for p in policy_list
    }

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": list(DELAYS),
        "policies": list(policy_list),
        "total_groups": int(total_groups),
        "by_policy": by_policy,
    }
