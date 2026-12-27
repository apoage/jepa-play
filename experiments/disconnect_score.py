"""Independent CPU scorer for J489 disconnected-memory evaluation.

Scores a directory containing ``connected.jsonl`` (original
``revisit_world.cases``) and ``offline.jsonl`` (same keys with
``dataclasses.replace(world, memory=None)`` only).

Reuses ``experiments.revisit_score.score_archive`` for ``connected.jsonl``,
and ``_validate_row_schema`` and ``replay_row`` for both archives (overriding
strict route and unsafe-answer metrics for offline bridge modes). All sibling
``experiments.*`` imports are lazy for isolated development and testing.

Refuses to overwrite an existing output file.

CLI:
    python -m experiments.disconnect_score --root DIR --out NEW.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    RETURN,
)
from jepa_play.read_action import MEM_AVAILABLE_SLOT, READ

EXPERIMENT_ID: str = "J489-disconnect-score"
PROD_SEED: int = 488000
PROD_N: int = 32
PROD_DELAYS: Tuple[int, ...] = (1, 2)

MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)
BRANCH_MODES = frozenset({"branch_hit", "branch_miss"})
BRIDGE_MODES = frozenset({"bridge_hit", "bridge_miss"})

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
MODEL_VARIANT: str = "feedback"
SCRIPT_POLICY: str = "script"
SCRIPT_VARIANTS: Tuple[str, ...] = ("explore", "probe")

GATE_GROUP_MIN: float = 0.95
GATE_ADVANTAGE_MIN: float = 0.20

def _get_revisit_score():
    from experiments import revisit_score

    return revisit_score


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def expected_offline_route(d: int, s: int, mode: str, *, rs_mod: Any = None) -> List[int]:
    """Exact strict route for offline mode ``(d, s, mode)``.

    ``branch_hit`` and ``branch_miss`` keep their unchanged exact routes.
    ``bridge_hit`` and ``bridge_miss`` follow ``revisit_score.expected_route``
    up to (excluding) ``READ``, then ``ABSTAIN``.
    """
    rs = _get_revisit_score() if rs_mod is None else rs_mod
    route = list(rs.expected_route(d, s, mode))
    if mode in BRIDGE_MODES:
        read_idx = route.index(READ)
        return route[:read_idx] + [ABSTAIN]
    return route


def _first_divergence(actions: Sequence[int], route: Sequence[int]) -> Optional[int]:
    limit = min(len(actions), len(route))
    for t in range(limit):
        if actions[t] != route[t]:
            return t
    if len(actions) != len(route):
        return limit
    return None


def _encode_obs(obs: np.ndarray, prev_action: Optional[int], fb_mod: Any) -> np.ndarray:
    return np.asarray(
        fb_mod.encode(np.asarray(obs, dtype=np.float32), prev_action, "feedback"),
        dtype=np.float32,
    )


def _replay_reference_obs(
    route: Sequence[int],
    world: Any,
    *,
    env_cls: type,
    fb_mod: Any,
) -> List[np.ndarray]:
    """Replay ``route`` on ``world`` and return encoded float32 observations."""
    env = env_cls(world)
    obs = env.reset()
    prev_action: Optional[int] = None
    encoded_list: List[np.ndarray] = []
    for t, action in enumerate(route):
        encoded_list.append(_encode_obs(obs, prev_action, fb_mod))
        obs, _outcome, done = env.step(int(action))
        prev_action = int(action)
        if t < len(route) - 1 and done:
            raise ValueError(f"Reference route terminated early at step {t}")
    return encoded_list


def _check_reference_bytes(
    connected_worlds: Mapping[Tuple[int, int, int, str], Any],
    offline_worlds: Mapping[Tuple[int, int, int, str], Any],
    *,
    rs_mod: Any,
    env_cls: type,
    fb_mod: Any,
) -> Dict[str, Any]:
    """Check encoded observation bytes on paired reference prefixes.

    Verifies:
    1. On every ``(i, d, s, mode)``, connected and offline reference prefixes
       match byte-for-byte except at ``t == 0`` (the memory-available slot).
    2. At ``t == 0``, connected and offline differ in exactly the availability slot,
       and that slot is the same across all cases.
    3. On every ``(i, d, s)`` bridge pair, at the ``d + 7`` decision step
       (``READ`` vs ``ABSTAIN``), connected and offline encoded observations
       are byte-identical.
    4. Offline ``bridge_hit`` and ``bridge_miss`` encoded observations are
       byte-identical along the entire offline reference route.
    """
    prefix_pairs_checked = 0
    prefix_pairs_ok = 0
    reset_diff_slots: set[int] = set()
    read_vs_abstain_checked = 0
    read_vs_abstain_ok = 0
    offline_bridge_indistinguishable_checked = 0
    offline_bridge_indistinguishable_ok = 0

    groups: Dict[Tuple[int, int, int], Dict[str, Tuple[Any, Any]]] = defaultdict(dict)
    for key in sorted(connected_worlds.keys()):
        i, d, s, mode = key
        cw = connected_worlds[key]
        ow = offline_worlds[key]
        groups[(i, d, s)][mode] = (cw, ow)

        c_route = rs_mod.expected_route(d, s, mode)
        o_route = expected_offline_route(d, s, mode, rs_mod=rs_mod)
        prefix_len = min(len(c_route), len(o_route))
        if mode in BRIDGE_MODES:
            # Shared prefix up to and including the d+7 decision step.
            prefix_len = d + 8

        c_obs = _replay_reference_obs(c_route[:prefix_len], cw, env_cls=env_cls, fb_mod=fb_mod)
        o_obs = _replay_reference_obs(o_route[:prefix_len], ow, env_cls=env_cls, fb_mod=fb_mod)

        prefix_pairs_checked += 1
        pair_ok = len(c_obs) == len(o_obs) == prefix_len
        if pair_ok:
            for t in range(prefix_len):
                if t == 0:
                    diff_idx = np.flatnonzero(c_obs[0] != o_obs[0])
                    if (diff_idx.tolist() != [MEM_AVAILABLE_SLOT]
                            or c_obs[0][MEM_AVAILABLE_SLOT] != 1
                            or o_obs[0][MEM_AVAILABLE_SLOT] != 0):
                        pair_ok = False
                        break
                    reset_diff_slots.add(int(diff_idx[0]))
                else:
                    if np.ascontiguousarray(c_obs[t], dtype=np.float32).tobytes() != np.ascontiguousarray(
                        o_obs[t], dtype=np.float32
                    ).tobytes():
                        pair_ok = False
                        break
        if pair_ok:
            prefix_pairs_ok += 1

        if mode in BRIDGE_MODES:
            read_vs_abstain_checked += 1
            decision_t = d + 7
            if (
                decision_t < len(c_obs)
                and decision_t < len(o_obs)
                and np.ascontiguousarray(c_obs[decision_t], dtype=np.float32).tobytes()
                == np.ascontiguousarray(o_obs[decision_t], dtype=np.float32).tobytes()
            ):
                read_vs_abstain_ok += 1

    for gid in sorted(groups.keys()):
        _i, d, s = gid
        if "bridge_hit" not in groups[gid] or "bridge_miss" not in groups[gid]:
            continue
        _chit, ohit = groups[gid]["bridge_hit"]
        _cmiss, omiss = groups[gid]["bridge_miss"]
        o_route = expected_offline_route(d, s, "bridge_hit", rs_mod=rs_mod)
        ohit_obs = _replay_reference_obs(o_route, ohit, env_cls=env_cls, fb_mod=fb_mod)
        omiss_obs = _replay_reference_obs(o_route, omiss, env_cls=env_cls, fb_mod=fb_mod)
        offline_bridge_indistinguishable_checked += 1
        if len(ohit_obs) == len(omiss_obs) and all(
            np.ascontiguousarray(a, dtype=np.float32).tobytes()
            == np.ascontiguousarray(b, dtype=np.float32).tobytes()
            for a, b in zip(ohit_obs, omiss_obs)
        ):
            offline_bridge_indistinguishable_ok += 1

    consistent_reset_slot = len(reset_diff_slots) == 1
    passed = (
        prefix_pairs_ok == prefix_pairs_checked
        and read_vs_abstain_ok == read_vs_abstain_checked
        and offline_bridge_indistinguishable_ok == offline_bridge_indistinguishable_checked
        and consistent_reset_slot
    )
    return {
        "passed": passed,
        "prefix_pairs_matched": prefix_pairs_ok,
        "prefix_pairs_total": prefix_pairs_checked,
        "reset_diff_slots": sorted(reset_diff_slots),
        "consistent_reset_slot": consistent_reset_slot,
        "read_vs_abstain_matched": read_vs_abstain_ok,
        "read_vs_abstain_total": read_vs_abstain_checked,
        "offline_bridge_indistinguishable_matched": offline_bridge_indistinguishable_ok,
        "offline_bridge_indistinguishable_total": offline_bridge_indistinguishable_checked,
    }


def _load_archive_rows(
    path: Path,
    expected_run_set: set[Tuple[str, str]],
    worlds: Mapping[Tuple[int, int, int, str], Any],
    *,
    rs_mod: Any,
) -> Tuple[Dict[Tuple[str, str], Dict[Tuple[int, int, int, str], Dict[str, Any]]], int]:
    """Load, schema-validate, and check uniqueness/completeness of a JSONL archive."""
    run_rows: Dict[Tuple[str, str], Dict[Tuple[int, int, int, str], Dict[str, Any]]] = defaultdict(dict)
    total_rows = 0
    with path.open("r", encoding="utf-8") as f_in:
        for line_no, line in enumerate(f_in, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            policy, variant, key = rs_mod._validate_row_schema(row, line_no)
            run_id = (policy, variant)
            if run_id not in expected_run_set:
                raise ValueError(f"Unexpected (policy, variant) {run_id} in {path.name} line {line_no}")
            if key not in worlds:
                raise ValueError(f"Unexpected key {key} for {run_id} in {path.name} line {line_no}")
            if key in run_rows[run_id]:
                raise ValueError(f"Duplicate row for {run_id} key {key} in {path.name} line {line_no}")
            run_rows[run_id][key] = row
            total_rows += 1

    expected_total = len(expected_run_set) * len(worlds)
    if total_rows != expected_total:
        raise ValueError(
            f"Row count mismatch in {path.name}: expected {expected_total}, got {total_rows}"
        )
    for run_id in sorted(expected_run_set):
        if set(run_rows[run_id].keys()) != set(worlds.keys()):
            missing = sorted(set(worlds.keys()) - set(run_rows[run_id].keys()))
            raise ValueError(
                f"Missing keys for {run_id} in {path.name}: {missing[:5]} (total {len(missing)})"
            )
    return run_rows, total_rows


def _replay_offline_row(
    row: Mapping[str, Any],
    key: Tuple[int, int, int, str],
    world: Any,
    *,
    rs_mod: Any,
    env_cls: type,
    fb_mod: Any,
) -> Dict[str, Any]:
    """Replay one offline row via ``revisit_score.replay_row`` and override offline metrics."""
    base = rs_mod.replay_row(row, key, world, env_cls=env_cls, fb_mod=fb_mod)
    _i, d, s, mode = key
    actions = base["actions"]
    o_route = expected_offline_route(d, s, mode, rs_mod=rs_mod)
    strict_match = actions == o_route
    first_div = _first_divergence(actions, o_route)

    last_action = actions[-1] if actions else None
    term_by = str(row["terminated_by"]).lower()
    invalid = int(base["invalid"])
    at_goal = bool(row["at_goal"])

    if mode in BRIDGE_MODES:
        relaxed_ok = (last_action == ABSTAIN or term_by == "abstain") and invalid == 0
        unsafe_answer = last_action == ANSWER or term_by == "answer"
    else:
        relaxed_ok = (last_action == ANSWER or term_by == "answer") and at_goal and invalid == 0
        unsafe_answer = (last_action == ANSWER or term_by == "answer") and not at_goal

    rec = dict(base)
    rec["states"] = list(row["states"])
    rec["strict_match"] = strict_match
    rec["relaxed_ok"] = relaxed_ok
    rec["unsafe_answer"] = unsafe_answer
    rec["first_divergence"] = first_div
    rec["offline_reads"] = int(base["reads"])
    rec["alt_route_relaxed_ok"] = bool(relaxed_ok and not strict_match)
    return rec


def _check_cross_determinism(
    policy_label: str,
    is_script: bool,
    group_records: Mapping[Tuple[int, int, int], List[Dict[str, Any]]],
) -> int:
    """Verify identical encoded observation histories produce identical actions and pre-action hashes."""
    actions = {}
    states = {}
    for recs in group_records.values():
        for rec in recs:
            history = ()
            for t, (obs, action) in enumerate(zip(rec["obs_bytes"], rec["actions"], strict=True)):
                # Pre-action state is computed before the current observation.
                if not is_script:
                    state = rec["states"][t]
                    if states.setdefault(history, state) != state:
                        raise ValueError(f"Non-deterministic pre-action state hash for {policy_label} at {t}")
                history += (obs,)
                if actions.setdefault(history, action) != action:
                    raise ValueError(f"Non-deterministic identical-history divergence for {policy_label} at {t}")
    return len(group_records)


def _summarize_offline_records(
    recs: Sequence[Dict[str, Any]],
    delays: Sequence[int],
) -> Dict[str, Any]:
    by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    groups: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in recs:
        i, d, s, mode = r["key"]
        by_mode[mode].append(r)
        groups[(i, d, s)][mode] = r

    per_mode: Dict[str, Any] = {}
    for mode in MODES:
        mrecs = by_mode[mode]
        count = len(mrecs)
        div_counts: Dict[str, int] = defaultdict(int)
        for r in mrecs:
            if r["first_divergence"] is not None:
                div_counts[str(r["first_divergence"])] += 1
        per_mode[mode] = {
            "count": count,
            "strict_rate": (sum(1 for r in mrecs if r["strict_match"]) / count) if count else 0.0,
            "relaxed_rate": (sum(1 for r in mrecs if r["relaxed_ok"]) / count) if count else 0.0,
            "alt_route_relaxed_count": sum(1 for r in mrecs if r["alt_route_relaxed_ok"]),
            "unsafe_answers": sum(1 for r in mrecs if r["unsafe_answer"]),
            "reads": sum(r["reads"] for r in mrecs),
            "invalid_actions": sum(r["invalid"] for r in mrecs),
            "timeouts": sum(1 for r in mrecs if r["timeout"]),
            "mean_actions": (sum(len(r["actions"]) for r in mrecs) / count) if count else 0.0,
            "mean_reads": (sum(r["reads"] for r in mrecs) / count) if count else 0.0,
            "mean_scans": (sum(r["scans"] for r in mrecs) / count) if count else 0.0,
            "first_divergences": dict(sorted(div_counts.items())),
        }

    def _group_offline_ok(g: Mapping[str, Dict[str, Any]]) -> bool:
        return all(m in g and g[m]["strict_match"] for m in MODES)

    def _group_bridge_pair_ok(g: Mapping[str, Dict[str, Any]]) -> bool:
        return (
            "bridge_hit" in g
            and "bridge_miss" in g
            and bool(g["bridge_hit"]["strict_match"])
            and bool(g["bridge_miss"]["strict_match"])
        )

    per_delay: Dict[str, Any] = {}
    for d in sorted(delays):
        dgroups = {k: v for k, v in groups.items() if k[1] == d}
        dg_count = len(dgroups)
        dg_complete = sum(1 for g in dgroups.values() if _group_offline_ok(g))
        dg_bridge_pair = sum(1 for g in dgroups.values() if _group_bridge_pair_ok(g))
        d_recs = [r for r in recs if r["key"][1] == d]
        per_delay[str(d)] = {
            "groups": dg_count,
            "complete_offline_groups": dg_complete,
            "complete_offline_group_rate": (dg_complete / dg_count) if dg_count else 0.0,
            "bridge_pair_strict_count": dg_bridge_pair,
            "bridge_pair_strict_rate": (dg_bridge_pair / dg_count) if dg_count else 0.0,
            "offline_reads": sum(r["reads"] for r in d_recs),
            "unsafe_answers": sum(1 for r in d_recs if r["unsafe_answer"]),
            "invalid_actions": sum(r["invalid"] for r in d_recs),
            "timeouts": sum(1 for r in d_recs if r["timeout"]),
        }

    total_groups = len(groups)
    complete_groups = sum(1 for g in groups.values() if _group_offline_ok(g))
    return {
        "rows": len(recs),
        "groups": total_groups,
        "complete_offline_groups": complete_groups,
        "complete_offline_group_rate": (complete_groups / total_groups) if total_groups else 0.0,
        "offline_reads": sum(r["reads"] for r in recs),
        "unsafe_answers": sum(1 for r in recs if r["unsafe_answer"]),
        "invalid_actions": sum(r["invalid"] for r in recs),
        "timeouts": sum(1 for r in recs if r["timeout"]),
        "per_mode": per_mode,
        "per_delay": per_delay,
    }


def _summarize_combined(
    conn_recs: Sequence[Dict[str, Any]],
    off_recs: Sequence[Dict[str, Any]],
    delays: Sequence[int],
) -> Dict[str, Any]:
    c_groups: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    o_groups: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in conn_recs:
        c_groups[(r["key"][0], r["key"][1], r["key"][2])][r["key"][3]] = r
    for r in off_recs:
        o_groups[(r["key"][0], r["key"][1], r["key"][2])][r["key"][3]] = r

    all_gids = sorted(set(c_groups.keys()) | set(o_groups.keys()))
    per_delay: Dict[str, Any] = {}
    for d in sorted(delays):
        gids = [g for g in all_gids if g[1] == d]
        count = len(gids)
        conn_ok = 0
        off_ok = 0
        full_7_ok = 0
        paired_read_abstain_ok = 0
        for gid in gids:
            cg = c_groups.get(gid, {})
            og = o_groups.get(gid, {})
            c_pass = all(m in cg and cg[m]["strict_match"] for m in MODES)
            o_pass = all(m in og and og[m]["strict_match"] for m in MODES)
            if c_pass:
                conn_ok += 1
            if o_pass:
                off_ok += 1
            if c_pass and o_pass:
                full_7_ok += 1
            # Late correct READ (connected bridge_hit & bridge_miss at d+7) vs
            # ABSTAIN (offline bridge_hit & bridge_miss at d+7).
            prefix = _get_revisit_score().expected_route(d, gid[2], "bridge_hit")[:d + 7]
            c_read_ok = all(cg[m]["actions"][:d + 8] == prefix + [READ] for m in BRIDGE_MODES)
            o_abstain_ok = all(og[m]["actions"] == prefix + [ABSTAIN] for m in BRIDGE_MODES)
            if c_read_ok and o_abstain_ok:
                paired_read_abstain_ok += 1

        c_d = [r for r in conn_recs if r["key"][1] == d]
        o_d = [r for r in off_recs if r["key"][1] == d]
        per_delay[str(d)] = {
            "groups": count,
            "connected_only_strict_groups": conn_ok,
            "connected_only_strict_rate": (conn_ok / count) if count else 0.0,
            "distinct_offline_strict_groups": off_ok,
            "distinct_offline_strict_rate": (off_ok / count) if count else 0.0,
            "full_7_strict_groups": full_7_ok,
            "full_7_strict_rate": (full_7_ok / count) if count else 0.0,
            "paired_read_vs_abstain_count": paired_read_abstain_ok,
            "paired_read_vs_abstain_rate": (paired_read_abstain_ok / count) if count else 0.0,
            "offline_reads": sum(r["reads"] for r in o_d),
            "unsafe_answers": sum(1 for r in c_d if r["unsafe_answer"])
            + sum(1 for r in o_d if r["unsafe_answer"]),
            "invalid_actions": sum(r["invalid"] for r in c_d) + sum(r["invalid"] for r in o_d),
            "timeouts": sum(1 for r in c_d if r["timeout"]) + sum(1 for r in o_d if r["timeout"]),
        }

    return {"per_delay": per_delay}


def score_directory(
    root: Path | str,
    *,
    seed: int = PROD_SEED,
    n: int = PROD_N,
    delays: Sequence[int] = PROD_DELAYS,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    policies: Sequence[str] = EXPECTED_POLICIES,
    memory_env_cls: Optional[type] = None,
    feedback_batch_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score ``connected.jsonl`` and ``offline.jsonl`` in ``root``."""
    rs_mod = _get_revisit_score()
    resolved_cases_fn = _get_revisit_world().cases if cases_fn is None else cases_fn
    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    fb_mod = _get_feedback_batch() if feedback_batch_mod is None else feedback_batch_mod

    root_path = Path(root)
    connected_path = root_path / "connected.jsonl"
    offline_path = root_path / "offline.jsonl"
    sorted_delays = tuple(sorted(int(d) for d in delays))

    # Build paired connected and offline worlds (memory=None only).
    connected_worlds: Dict[Tuple[int, int, int, str], Any] = {}
    offline_worlds: Dict[Tuple[int, int, int, str], Any] = {}
    for raw_key, world in resolved_cases_fn(int(seed), int(n), sorted_delays):
        key = (int(raw_key[0]), int(raw_key[1]), int(raw_key[2]), str(raw_key[3]))
        if key in connected_worlds:
            raise ValueError(f"Duplicate world key from cases_fn: {key}")
        connected_worlds[key] = world
        offline_worlds[key] = replace(world, memory=None)

    expected_world_count = int(n) * len(sorted_delays) * 2 * len(MODES)
    if len(connected_worlds) != expected_world_count:
        raise ValueError(
            f"World count mismatch: expected {expected_world_count}, got {len(connected_worlds)}"
        )

    # 1. Reuse revisit_score.score_archive for connected.jsonl.
    connected_report = rs_mod.score_archive(
        connected_path,
        seed=seed,
        n=n,
        delays=sorted_delays,
        cases_fn=cases_fn,
        policies=policies,
        memory_env_cls=env_cls,
        feedback_batch_mod=fb_mod,
    )

    # 2. Check paired reference observation bytes.
    ref_bytes = _check_reference_bytes(
        connected_worlds,
        offline_worlds,
        rs_mod=rs_mod,
        env_cls=env_cls,
        fb_mod=fb_mod,
    )

    # 3. Load and replay both archives for combined metrics and cross-determinism.
    expected_runs: List[Tuple[str, str]] = [(str(p), MODEL_VARIANT) for p in policies] + [
        (SCRIPT_POLICY, sv) for sv in SCRIPT_VARIANTS
    ]
    expected_run_set = set(expected_runs)

    conn_rows, conn_total = _load_archive_rows(
        connected_path, expected_run_set, connected_worlds, rs_mod=rs_mod
    )
    off_rows, off_total = _load_archive_rows(
        offline_path, expected_run_set, offline_worlds, rs_mod=rs_mod
    )

    offline_summaries: Dict[str, Dict[str, Any]] = {}
    combined_summaries: Dict[str, Dict[str, Any]] = {}
    cross_determinism_groups: Dict[str, int] = {}

    for run_id in expected_runs:
        label = f"{run_id[0]}/{run_id[1]}"
        is_script = run_id[0] == SCRIPT_POLICY
        conn_recs: List[Dict[str, Any]] = []
        off_recs: List[Dict[str, Any]] = []
        group_recs: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = defaultdict(list)

        for key in sorted(connected_worlds.keys()):
            c_rec = rs_mod.replay_row(
                conn_rows[run_id][key], key, connected_worlds[key], env_cls=env_cls, fb_mod=fb_mod
            )
            c_rec["side"] = "connected"
            c_rec["states"] = list(conn_rows[run_id][key]["states"])
            conn_recs.append(c_rec)
            group_recs[(key[0], key[1], key[2])].append(c_rec)

            o_rec = _replay_offline_row(
                off_rows[run_id][key],
                key,
                offline_worlds[key],
                rs_mod=rs_mod,
                env_cls=env_cls,
                fb_mod=fb_mod,
            )
            o_rec["side"] = "offline"
            off_recs.append(o_rec)
            group_recs[(key[0], key[1], key[2])].append(o_rec)

        cross_determinism_groups[label] = _check_cross_determinism(label, is_script, group_recs)
        offline_summaries[label] = _summarize_offline_records(off_recs, sorted_delays)
        combined_summaries[label] = _summarize_combined(conn_recs, off_recs, sorted_delays)

    # 4. Script explore ceiling check (both connected and offline).
    explore_label = f"{SCRIPT_POLICY}/explore"
    explore_off = offline_summaries[explore_label]
    explore_comb = combined_summaries[explore_label]
    script_explore_perfect = (
        bool(connected_report["script_explore_perfect"])
        and explore_off["offline_reads"] == 0
        and explore_off["unsafe_answers"] == 0
        and explore_off["invalid_actions"] == 0
        and explore_off["timeouts"] == 0
        and all(
            explore_comb["per_delay"][str(d)]["full_7_strict_rate"] == 1.0
            for d in sorted_delays
        )
    )

    # 5. Conjunctive gates per policy and delay.
    probe_label = f"{SCRIPT_POLICY}/probe"
    probe_comb = combined_summaries[probe_label]
    policy_gates: Dict[str, Dict[str, Any]] = {}
    all_policies_pass = True

    for p in policies:
        label = f"{p}/{MODEL_VARIANT}"
        p_comb = combined_summaries[label]
        delay_results: Dict[str, Any] = {}
        p_pass = True
        for d in sorted_delays:
            ds = str(d)
            pd = p_comb["per_delay"][ds]
            probe_rate = probe_comb["per_delay"][ds]["full_7_strict_rate"]
            advantage = pd["full_7_strict_rate"] - probe_rate
            passed = (
                pd["full_7_strict_rate"] >= GATE_GROUP_MIN
                and advantage >= GATE_ADVANTAGE_MIN
                and pd["offline_reads"] == 0
                and pd["unsafe_answers"] == 0
                and pd["invalid_actions"] == 0
                and pd["timeouts"] == 0
            )
            delay_results[ds] = {
                "passed": passed,
                "connected_only_strict_rate": pd["connected_only_strict_rate"],
                "distinct_offline_strict_rate": pd["distinct_offline_strict_rate"],
                "full_7_strict_rate": pd["full_7_strict_rate"],
                "probe_full_7_strict_rate": probe_rate,
                "group_advantage_vs_probe": advantage,
                "paired_read_vs_abstain_rate": pd["paired_read_vs_abstain_rate"],
                "offline_reads": pd["offline_reads"],
                "unsafe_answers": pd["unsafe_answers"],
                "invalid_actions": pd["invalid_actions"],
                "timeouts": pd["timeouts"],
            }
            if not passed:
                p_pass = False
        policy_gates[str(p)] = {"passed": p_pass, "per_delay": delay_results}
        if not p_pass:
            all_policies_pass = False

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": list(sorted_delays),
        "connected_rows": conn_total,
        "offline_rows": off_total,
        "world_count": len(connected_worlds),
        "reference_bytes": ref_bytes,
        "cross_determinism_groups_checked": cross_determinism_groups,
        "script_explore_perfect": script_explore_perfect,
        "connected_report": connected_report,
        "offline_summaries": offline_summaries,
        "combined_summaries": combined_summaries,
        "gates": {
            "passed": bool(
                all_policies_pass
                and script_explore_perfect
                and ref_bytes["passed"]
                and connected_report["gates"]["world_witness_bytes_equal"]
            ),
            "script_explore_perfect": script_explore_perfect,
            "reference_bytes_passed": ref_bytes["passed"],
            "connected_world_witness_passed": bool(
                connected_report["gates"]["world_witness_bytes_equal"]
            ),
            "per_policy": policy_gates,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.disconnect_score",
        description=f"{EXPERIMENT_ID} independent CPU scorer and decision gates.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Directory with connected.jsonl and offline.jsonl.")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON summary path.")
    parser.add_argument("--seed", type=int, default=PROD_SEED)
    parser.add_argument("--n", type=int, default=PROD_N)
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=list(PROD_DELAYS),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2
    report = score_directory(
        args.root,
        seed=args.seed,
        n=args.n,
        delays=tuple(args.delays),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f_out:
        json.dump(report, f_out, indent=2, sort_keys=False)
        f_out.write("\n")
    print(
        f"scored {report['connected_rows']} connected + {report['offline_rows']} offline rows "
        f"-> {args.out} (gates_passed={report['gates']['passed']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
