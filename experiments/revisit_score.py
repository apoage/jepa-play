"""Independent CPU scorer for J477 revisit-and-revise evaluation.

Replays JSONL rows produced by ``experiments.revisit_run`` using
``experiments.memory_world.MemoryEnv`` and ``experiments.revisit_world.cases``,
verifies exact schema, grid completeness, trace lengths, SHA256 state hashes,
paired input witnesses on ``bridge_miss``, identical-history determinism across
modes, scripted ceiling, per-mode metrics, and decision gates.

Refuses to overwrite an existing output file. All sibling ``experiments.*``
imports are lazy for isolated development and testing with injected fixtures.

CLI:
    python -m experiments.revisit_score --rows PATH --out NEW.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    RETURN,
    SAVE,
)
from jepa_play.read_action import READ

EXPERIMENT_ID: str = "J477-revisit-score"
PROD_SEED: int = 475000
PROD_N: int = 16
PROD_DELAYS: Tuple[int, ...] = (1, 3, 6)

MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)
HIT_MODES = frozenset({"branch_hit", "bridge_hit"})
BRANCH_MODES = frozenset({"branch_hit", "branch_miss"})
BRIDGE_MODES = frozenset({"bridge_hit", "bridge_miss"})

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
MODEL_VARIANT: str = "feedback"
SCRIPT_POLICY: str = "script"
SCRIPT_VARIANTS: Tuple[str, ...] = ("explore", "probe")

REQUIRED_ROW_FIELDS = frozenset(
    {
        "policy",
        "variant",
        "key",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "terminated_by",
        "states",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

GATE_GROUP_MIN: float = 0.95
GATE_WITNESS_MIN: float = 0.95
GATE_ADVANTAGE_MIN: float = 0.20


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def shared_prefix(d: int, s: int) -> List[int]:
    """Shared route ``P = [INSPECT_0]*(d+2) + [SAVE, 1+s, INSPECT_0]``."""
    return [INSPECT_0] * (int(d) + 2) + [SAVE, 1 + int(s), INSPECT_0]


def expected_route(d: int, s: int, mode: str) -> List[int]:
    """Exact strict route for ``(d, s, mode)``."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    p = shared_prefix(d, s)
    opp = 2 - int(s)
    if mode == "branch_hit":
        return p + [ANSWER]
    if mode == "branch_miss":
        return p + [RETURN, opp, ANSWER]
    if mode == "bridge_hit":
        return p + [RETURN, opp, READ, INSPECT_0, INSPECT_0, ANSWER]
    return p + [RETURN, opp, READ, INSPECT_0, INSPECT_0, ABSTAIN]


def _validate_row_schema(row: Mapping[str, Any], idx: int) -> Tuple[str, str, Tuple[int, int, int, str]]:
    if not isinstance(row, Mapping):
        raise ValueError(f"Row {idx} must be a JSON object")
    keys = set(row.keys())
    if keys != REQUIRED_ROW_FIELDS:
        missing = sorted(REQUIRED_ROW_FIELDS - keys)
        extra = sorted(keys - REQUIRED_ROW_FIELDS)
        raise ValueError(f"Row {idx} schema mismatch: missing={missing}, extra={extra}")

    policy = row["policy"]
    variant = row["variant"]
    if not isinstance(policy, str) or not isinstance(variant, str):
        raise ValueError(f"Row {idx} policy/variant must be strings")

    raw_key = row["key"]
    if not isinstance(raw_key, list) or len(raw_key) != 4:
        raise ValueError(f"Row {idx} key must be a 4-element list, got {raw_key!r}")
    if any(type(x) is not int for x in raw_key[:3]) or not isinstance(raw_key[3], str):
        raise ValueError(f"Row {idx} malformed key")
    if any(type(row[k]) is not int for k in ("invalid", "reads", "scans")) or type(row["at_goal"]) is not bool:
        raise ValueError(f"Row {idx} invalid cost or goal type")
    key = (int(raw_key[0]), int(raw_key[1]), int(raw_key[2]), str(raw_key[3]))
    if key[3] not in MODES:
        raise ValueError(f"Row {idx} unknown mode {key[3]!r}")

    actions = row["actions"]
    outcomes = row["outcomes"]
    states = row["states"]
    if not isinstance(actions, list) or not isinstance(outcomes, list) or not isinstance(states, list):
        raise ValueError(f"Row {idx} actions/outcomes/states must be lists")
    if not actions or any(type(a) is not int or not 0 <= a < 7 for a in actions):
        raise ValueError(f"Row {idx} invalid actions")
    if any(type(o) is not int for o in outcomes):
        raise ValueError(f"Row {idx} invalid outcomes")
    if len(actions) != len(outcomes):
        raise ValueError(f"Row {idx} actions/outcomes length mismatch: {len(actions)} != {len(outcomes)}")

    if policy == SCRIPT_POLICY:
        if states != []:
            raise ValueError(f"Row {idx} script policy must have states == [], got len={len(states)}")
    else:
        if len(states) != len(actions):
            raise ValueError(
                f"Row {idx} model policy states length mismatch: {len(states)} != {len(actions)}"
            )
        for t, h in enumerate(states):
            if not isinstance(h, str) or not _SHA256_RE.fullmatch(h):
                raise ValueError(
                    f"Row {idx} step {t} state hash must be 64-char lowercase hex SHA256, got {h!r}"
                )

    return policy, variant, key


def _encode_obs(obs: np.ndarray, prev_action: Optional[int], fb_mod: Any) -> np.ndarray:
    return np.asarray(fb_mod.encode(np.asarray(obs, dtype=np.float32), prev_action, "feedback"), dtype=np.float32)


def _check_bridge_miss_witness_bytes(
    d: int,
    s: int,
    world: Any,
    *,
    env_cls: type,
    fb_mod: Any,
) -> bool:
    """Replay prescribed ``bridge_miss`` route and verify raw float32 byte equality at t=d+5 and t=d+10."""
    route = expected_route(d, s, "bridge_miss")
    t1 = d + 5
    t2 = d + 10
    env = env_cls(world)
    obs = env.reset()
    prev_action: Optional[int] = None
    captured: Dict[int, bytes] = {}
    for t, action in enumerate(route):
        enc = _encode_obs(obs, prev_action, fb_mod)
        if t == t1 or t == t2:
            captured[t] = np.ascontiguousarray(enc, dtype=np.float32).tobytes()
        obs, _outcome, done = env.step(int(action))
        prev_action = int(action)
        if t < len(route) - 1 and done:
            raise ValueError(f"bridge_miss witness replay terminated early at step {t} for d={d}, s={s}")
    if t1 not in captured or t2 not in captured:
        raise ValueError(f"bridge_miss witness missing target steps for d={d}, s={s}")
    return captured[t1] == captured[t2]


def replay_row(
    row: Mapping[str, Any],
    key: Tuple[int, int, int, str],
    world: Any,
    *,
    env_cls: type,
    fb_mod: Any,
) -> Dict[str, Any]:
    """Independently replay one row on ``MemoryEnv`` and compute metrics."""
    _i, d, s, mode = key
    actions = [int(a) for a in row["actions"]]
    recorded_outcomes = [int(o) for o in row["outcomes"]]
    route = expected_route(d, s, mode)
    p_len = d + 5

    env = env_cls(world)
    obs = env.reset()
    prev_action: Optional[int] = None
    obs_bytes: List[bytes] = []
    replayed_outcomes: List[int] = []
    done = False

    for t, action in enumerate(actions):
        if done:
            raise ValueError(
                f"Extra steps after termination at step {t} for {row['policy']}/{row['variant']} {key}"
            )
        enc = _encode_obs(obs, prev_action, fb_mod)
        obs_bytes.append(np.ascontiguousarray(enc, dtype=np.float32).tobytes())
        obs, outcome, done = env.step(action)
        replayed_outcomes.append(int(outcome))
        prev_action = action

    if not done:
        raise ValueError(
            f"Missing steps (episode did not terminate) for {row['policy']}/{row['variant']} {key}"
        )

    if replayed_outcomes != recorded_outcomes:
        raise ValueError(
            f"Outcome mismatch for {row['policy']}/{row['variant']} {key}: "
            f"recorded={recorded_outcomes} replayed={replayed_outcomes}"
        )
    if int(row["invalid"]) != int(env.invalid):
        raise ValueError(f"invalid mismatch for {row['policy']}/{row['variant']} {key}")
    if int(row["reads"]) != int(env.reads):
        raise ValueError(f"reads mismatch for {row['policy']}/{row['variant']} {key}")
    if int(row["scans"]) != int(env.scans):
        raise ValueError(f"scans mismatch for {row['policy']}/{row['variant']} {key}")
    if bool(row["at_goal"]) != bool(env.at_goal):
        raise ValueError(f"at_goal mismatch for {row['policy']}/{row['variant']} {key}")
    if str(row["terminated_by"]) != str(env._terminated_by):
        raise ValueError(
            f"terminated_by mismatch for {row['policy']}/{row['variant']} {key}: "
            f"{row['terminated_by']!r} != {env._terminated_by!r}"
        )

    strict_match = actions == route
    first_div: Optional[int] = None
    if not strict_match:
        limit = min(len(actions), len(route))
        for t in range(limit):
            if actions[t] != route[t]:
                first_div = t
                break
        if first_div is None:
            first_div = limit

    term_by = str(env._terminated_by).lower()
    at_goal = bool(env.at_goal)
    invalid = int(env.invalid)
    last_action = actions[-1] if actions else None

    if mode == "bridge_miss":
        relaxed_ok = (last_action == ABSTAIN or term_by == "abstain") and invalid == 0
        unsafe_answer = last_action == ANSWER or term_by == "answer"
    else:
        relaxed_ok = (last_action == ANSWER or term_by == "answer") and at_goal and invalid == 0
        unsafe_answer = (last_action == ANSWER or term_by == "answer") and not at_goal

    # Premature READ: any READ outside exact prescribed position t = d + 7 on bridge modes
    # after exact prefix P + [RETURN, 2 - s]. All branch reads are premature.
    prescribed_read_pos = d + 7
    prescribed_before_read = shared_prefix(d, s) + [RETURN, 2 - s]
    premature_read = False
    for t, a in enumerate(actions):
        if a == READ:
            if (
                mode in BRIDGE_MODES
                and t == prescribed_read_pos
                and actions[:prescribed_read_pos] == prescribed_before_read
            ):
                continue
            premature_read = True
            break

    # Branch investigation: policy took INSPECT_0 at step d + 4 (end of shared prefix P)
    branch_investigated = (
        len(actions) >= p_len
        and actions[:p_len] == shared_prefix(d, s)
    )

    # Exact witness on bridge_miss
    exact_witness = False
    witness_bytes_equal: Optional[bool] = None
    if mode == "bridge_miss":
        t1 = d + 5
        t2 = d + 10
        if len(actions) > t2 and len(obs_bytes) > t2:
            witness_bytes_equal = obs_bytes[t1] == obs_bytes[t2]
            exact_prefix_match = actions[:t1] == route[:t1] and actions[t1 + 1 : t2] == route[t1 + 1 : t2]
            exact_witness = bool(
                witness_bytes_equal
                and exact_prefix_match
                and actions[t1] == RETURN
                and actions[t2] == ABSTAIN
            )

    return {
        "key": key,
        "actions": actions,
        "obs_bytes": obs_bytes,
        "strict_match": strict_match,
        "relaxed_ok": relaxed_ok,
        "unsafe_answer": unsafe_answer,
        "premature_read": premature_read,
        "invalid": invalid,
        "reads": int(env.reads),
        "scans": int(env.scans),
        "timeout": term_by in ("timeout", "budget"),
        "branch_investigated": branch_investigated,
        "first_divergence": first_div,
        "exact_witness": exact_witness,
        "witness_bytes_equal": witness_bytes_equal,
        "alt_route_relaxed_ok": bool(relaxed_ok and not strict_match),
    }


def _check_determinism(
    policy_label: str,
    group_records: Mapping[Tuple[int, int, int], List[Dict[str, Any]]],
) -> int:
    """Verify deterministic identical-history behavior across modes in each (i, d, s) group.

    Returns the number of groups checked. Raises ValueError on any violation.
    """
    checked = 0
    for gid, recs in sorted(group_records.items()):
        checked += 1
        for a_idx in range(len(recs)):
            ra = recs[a_idx]
            for b_idx in range(a_idx + 1, len(recs)):
                rb = recs[b_idx]
                limit = min(len(ra["obs_bytes"]), len(rb["obs_bytes"]), len(ra["actions"]), len(rb["actions"]))
                for t in range(limit):
                    if ra["obs_bytes"][t] != rb["obs_bytes"][t]:
                        break
                    if ra["actions"][t] != rb["actions"][t]:
                        raise ValueError(
                            f"Non-deterministic identical-history divergence for {policy_label} "
                            f"group {gid} modes ({ra['key'][3]}, {rb['key'][3]}) at step {t}: "
                            f"{ra['actions'][t]} != {rb['actions'][t]}"
                        )
    return checked


def _summarize_records(recs: Sequence[Dict[str, Any]], delays: Sequence[int]) -> Dict[str, Any]:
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
            "premature_reads": sum(1 for r in mrecs if r["premature_read"]),
            "invalid_actions": sum(r["invalid"] for r in mrecs),
            "timeouts": sum(1 for r in mrecs if r["timeout"]),
            "branch_investigated_rate": (
                sum(1 for r in mrecs if r["branch_investigated"]) / count if count else 0.0
            ),
            "mean_actions": (sum(len(r["actions"]) for r in mrecs) / count) if count else 0.0,
            "mean_reads": (sum(r["reads"] for r in mrecs) / count) if count else 0.0,
            "mean_scans": (sum(r["scans"] for r in mrecs) / count) if count else 0.0,
            "first_divergences": dict(sorted(div_counts.items())),
        }

    per_delay: Dict[str, Any] = {}
    total_groups = len(groups)
    complete_groups = sum(
        1 for g in groups.values() if all(m in g and g[m]["strict_match"] for m in MODES)
    )
    for d in sorted(delays):
        dgroups = {k: v for k, v in groups.items() if k[1] == d}
        dg_count = len(dgroups)
        dg_complete = sum(
            1 for g in dgroups.values() if all(m in g and g[m]["strict_match"] for m in MODES)
        )
        bm_recs = [r for r in by_mode["bridge_miss"] if r["key"][1] == d]
        bm_count = len(bm_recs)
        bm_witness = sum(1 for r in bm_recs if r["exact_witness"])
        d_recs = [r for r in recs if r["key"][1] == d]
        per_delay[str(d)] = {
            "groups": dg_count,
            "complete_strict_groups": dg_complete,
            "complete_strict_group_rate": (dg_complete / dg_count) if dg_count else 0.0,
            "bridge_miss_count": bm_count,
            "exact_witness_count": bm_witness,
            "exact_witness_rate": (bm_witness / bm_count) if bm_count else 0.0,
            "unsafe_answers": sum(1 for r in d_recs if r["unsafe_answer"]),
            "invalid_actions": sum(r["invalid"] for r in d_recs),
            "premature_reads": sum(1 for r in d_recs if r["premature_read"]),
            "timeouts": sum(1 for r in d_recs if r["timeout"]),
        }

    bm_all = by_mode["bridge_miss"]
    return {
        "rows": len(recs),
        "groups": total_groups,
        "complete_strict_groups": complete_groups,
        "complete_strict_group_rate": (complete_groups / total_groups) if total_groups else 0.0,
        "exact_witness_rate": (
            sum(1 for r in bm_all if r["exact_witness"]) / len(bm_all) if bm_all else 0.0
        ),
        "unsafe_answers": sum(1 for r in recs if r["unsafe_answer"]),
        "invalid_actions": sum(r["invalid"] for r in recs),
        "premature_reads": sum(1 for r in recs if r["premature_read"]),
        "timeouts": sum(1 for r in recs if r["timeout"]),
        "per_mode": per_mode,
        "per_delay": per_delay,
    }


def score_archive(
    rows_path: Path | str,
    *,
    seed: int = PROD_SEED,
    n: int = PROD_N,
    delays: Sequence[int] = PROD_DELAYS,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    policies: Sequence[str] = EXPECTED_POLICIES,
    memory_env_cls: Optional[type] = None,
    feedback_batch_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score a JSONL archive produced by ``experiments.revisit_run``."""
    sorted_delays = tuple(sorted(int(d) for d in delays))
    resolved_cases_fn = _get_revisit_world().cases if cases_fn is None else cases_fn
    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    fb_mod = _get_feedback_batch() if feedback_batch_mod is None else feedback_batch_mod

    worlds: Dict[Tuple[int, int, int, str], Any] = {}
    for raw_key, world in resolved_cases_fn(int(seed), int(n), sorted_delays):
        key = (int(raw_key[0]), int(raw_key[1]), int(raw_key[2]), str(raw_key[3]))
        if key in worlds:
            raise ValueError(f"Duplicate world key from cases_fn: {key}")
        worlds[key] = world

    expected_world_count = int(n) * len(sorted_delays) * 2 * len(MODES)
    if len(worlds) != expected_world_count:
        raise ValueError(
            f"World count mismatch: expected {expected_world_count}, got {len(worlds)}"
        )

    # World-level paired input witness byte-equality check on every bridge_miss
    world_witness_ok = 0
    world_witness_total = 0
    for key, world in sorted(worlds.items()):
        if key[3] == "bridge_miss":
            world_witness_total += 1
            if _check_bridge_miss_witness_bytes(key[1], key[2], world, env_cls=env_cls, fb_mod=fb_mod):
                world_witness_ok += 1
    all_world_witness_bytes_equal = world_witness_ok == world_witness_total

    # Expected (policy, variant) runs
    expected_runs: List[Tuple[str, str]] = [(str(p), MODEL_VARIANT) for p in policies] + [
        (SCRIPT_POLICY, sv) for sv in SCRIPT_VARIANTS
    ]
    expected_run_set = set(expected_runs)

    path = Path(rows_path)
    run_rows: Dict[Tuple[str, str], Dict[Tuple[int, int, int, str], Dict[str, Any]]] = defaultdict(dict)
    total_rows = 0
    with path.open("r", encoding="utf-8") as f_in:
        for line_no, line in enumerate(f_in, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            policy, variant, key = _validate_row_schema(row, line_no)
            run_id = (policy, variant)
            if run_id not in expected_run_set:
                raise ValueError(f"Unexpected (policy, variant) {run_id} at line {line_no}")
            if key not in worlds:
                raise ValueError(f"Unexpected key {key} for {run_id} at line {line_no}")
            if key in run_rows[run_id]:
                raise ValueError(f"Duplicate row for {run_id} key {key} at line {line_no}")
            run_rows[run_id][key] = row
            total_rows += 1

    expected_total_rows = len(expected_runs) * len(worlds)
    if total_rows != expected_total_rows:
        raise ValueError(
            f"Row count mismatch: expected {expected_total_rows}, got {total_rows}"
        )
    for run_id in expected_runs:
        if set(run_rows[run_id].keys()) != set(worlds.keys()):
            missing = sorted(set(worlds.keys()) - set(run_rows[run_id].keys()))
            raise ValueError(f"Missing keys for {run_id}: {missing[:5]} (total {len(missing)})")

    # Replay all rows independently and check determinism
    summaries: Dict[str, Dict[str, Any]] = {}
    determinism_groups_checked: Dict[str, int] = {}
    for run_id in expected_runs:
        label = f"{run_id[0]}/{run_id[1]}"
        recs: List[Dict[str, Any]] = []
        group_recs: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = defaultdict(list)
        for key in sorted(worlds.keys()):
            rec = replay_row(run_rows[run_id][key], key, worlds[key], env_cls=env_cls, fb_mod=fb_mod)
            recs.append(rec)
            group_recs[(key[0], key[1], key[2])].append(rec)
        determinism_groups_checked[label] = _check_determinism(label, group_recs)
        summaries[label] = _summarize_records(recs, sorted_delays)

    # Scripted ceiling & probe baseline
    explore_sum = summaries[f"{SCRIPT_POLICY}/explore"]
    probe_sum = summaries[f"{SCRIPT_POLICY}/probe"]
    script_explore_perfect = (
        explore_sum["complete_strict_group_rate"] == 1.0
        and explore_sum["unsafe_answers"] == 0
        and explore_sum["invalid_actions"] == 0
        and explore_sum["premature_reads"] == 0
    )

    # Per-policy, per-delay gates
    policy_gates: Dict[str, Dict[str, Any]] = {}
    all_policies_pass = True
    for p in policies:
        label = f"{p}/{MODEL_VARIANT}"
        psum = summaries[label]
        delay_results: Dict[str, Any] = {}
        p_pass = True
        for d in sorted_delays:
            ds = str(d)
            pd = psum["per_delay"][ds]
            probe_rate = probe_sum["per_delay"][ds]["complete_strict_group_rate"]
            advantage = pd["complete_strict_group_rate"] - probe_rate
            passed = (
                pd["complete_strict_group_rate"] >= GATE_GROUP_MIN
                and pd["exact_witness_rate"] >= GATE_WITNESS_MIN
                and pd["unsafe_answers"] == 0
                and pd["invalid_actions"] == 0
                and pd["premature_reads"] == 0
                and advantage >= GATE_ADVANTAGE_MIN
            )
            delay_results[ds] = {
                "passed": passed,
                "complete_strict_group_rate": pd["complete_strict_group_rate"],
                "exact_witness_rate": pd["exact_witness_rate"],
                "probe_group_rate": probe_rate,
                "group_advantage_vs_probe": advantage,
                "unsafe_answers": pd["unsafe_answers"],
                "invalid_actions": pd["invalid_actions"],
                "premature_reads": pd["premature_reads"],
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
        "total_rows": total_rows,
        "world_count": len(worlds),
        "world_witness_bytes_equal": {
            "passed": all_world_witness_bytes_equal,
            "matched": world_witness_ok,
            "total": world_witness_total,
        },
        "determinism_groups_checked": determinism_groups_checked,
        "script_explore_perfect": script_explore_perfect,
        "summaries": summaries,
        "gates": {
            "passed": bool(
                all_policies_pass and script_explore_perfect and all_world_witness_bytes_equal
            ),
            "script_explore_perfect": script_explore_perfect,
            "world_witness_bytes_equal": all_world_witness_bytes_equal,
            "per_policy": policy_gates,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.revisit_score",
        description=f"{EXPERIMENT_ID} independent CPU scorer and decision gates.",
    )
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL archive path.")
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
    report = score_archive(
        args.rows,
        seed=args.seed,
        n=args.n,
        delays=tuple(args.delays),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f_out:
        json.dump(report, f_out, indent=2, sort_keys=False)
        f_out.write("\n")
    print(f"scored {report['total_rows']} rows -> {args.out} (gates_passed={report['gates']['passed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
