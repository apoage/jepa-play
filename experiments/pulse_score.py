"""Independent scorer for J692-pulse-score (#133).

Reads six JSONL files from ``root``:
  - ``pulse_retain.jsonl``, ``pulse_revise.jsonl``
  - ``sustained_retain.jsonl``, ``sustained_revise.jsonl``
  - ``erased_retain.jsonl``, ``erased_revise.jsonl``

Validates grid completeness, uniqueness, and exact environment replay via
``experiments.persistence_score.score_memory_rows`` per file. Verifies paired
action alignment rules, computes first-fork inspect accuracy via ``MemoryEnv``
replay separately from full episode success, and applies the per-policy/delay
decision gates.

Never alters inputs or overwrites existing outputs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments.branch_env import INSPECT_0, INSPECT_1
from experiments.memory_world import MemoryEnv, make_world
from experiments import persistence_score as ps

EXPERIMENT_ID: str = "J692-pulse-score"

CONDITIONS: Tuple[str, ...] = ("pulse", "sustained", "erased")
KINDS: Tuple[str, ...] = ("retain", "revise")
FILE_NAMES: Dict[str, str] = {
    f"{cond}_{kind}": f"{cond}_{kind}.jsonl"
    for cond in CONDITIONS
    for kind in KINDS
}

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(691000, 691032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("offline_complete",)
MEMORY_VARIANT: str = "feedback"

ALLOWED_CHANGE_TICKS: Tuple[int, ...] = (1, 2, 3)

PULSE_STRICT_MIN: int = 29
PULSE_MINUS_ERASED_MIN: int = 15
PULSE_BELOW_SUSTAINED_MAX: int = 1


def _validate_change_tick(change_tick: int) -> int:
    if isinstance(change_tick, bool) or not isinstance(change_tick, int) or change_tick not in ALLOWED_CHANGE_TICKS:
        raise ValueError(f"change_tick must be one of {ALLOWED_CHANGE_TICKS}, got {change_tick!r}")
    return change_tick


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _first_fork_info(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: Sequence[int],
    row: Mapping[str, Any],
) -> Tuple[Optional[int], Optional[int]]:
    """Replay in ``MemoryEnv`` and return ``(step_index, action)`` of first fork inspect.

    Returns ``(None, None)`` if the episode never inspects from ``FORK_ID``.
    """
    world = make_world(seed, int(delay), int(order), int(goal), str(mode))
    env = MemoryEnv(world)
    env.reset()
    first = (None, None)
    done = False
    for t, action in enumerate(actions):
        if done:
            raise ValueError(f"actions after termination in world {seed}")
        act = int(action)
        if first[0] is None and env._cursor_node == world.fork_id and act in (INSPECT_0, INSPECT_1):
            first = (t, act)
        _, outcome, done = env.step(act)
        if int(outcome) != row["outcomes"][t]:
            raise ValueError(f"seeded outcome mismatch in world {seed} at step {t}")
    if not done or env._terminated_by != row["terminated_by"]:
        raise ValueError(f"seeded termination mismatch in world {seed}")
    for field in ("at_goal", "invalid", "reads", "scans"):
        if getattr(env, field) != row[field]:
            raise ValueError(f"seeded {field} mismatch in world {seed}")
    return first


def _correct_fork_action(order: int, final_goal: int) -> int:
    """Return the winning fork inspect action (INSPECT_0 for side 0, INSPECT_1 for side 1)."""
    return INSPECT_0 if int(order) == int(final_goal) else INSPECT_1


def _row_key(row: Mapping[str, Any]) -> Tuple[str, int, int, int, int, str]:
    return (
        str(row["policy"]),
        int(row["seed"]),
        int(row["delay"]),
        int(row["order"]),
        int(row["goal"]),
        str(row["mode"]),
    )


def _index_rows(rows: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, int, int, int, int, str], Mapping[str, Any]]:
    indexed: Dict[Tuple[str, int, int, int, int, str], Mapping[str, Any]] = {}
    for row in rows:
        key = _row_key(row)
        if key in indexed:
            raise ValueError(f"duplicate key {key}")
        indexed[key] = row
    return indexed


def _check_paired_alignment(
    indexed: Mapping[str, Mapping[Tuple[str, int, int, int, int, str], Mapping[str, Any]]],
    *,
    expected_policies: Sequence[str],
    seeds: Sequence[int],
    delays: Sequence[int],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
    change_tick: int = 2,
) -> None:
    """Verify paired prefix (t<change_tick), erased identity, and pulse/sustained t<=change_tick agreement."""
    tick = _validate_change_tick(change_tick)
    through = tick + 1
    for policy in expected_policies:
        for seed in seeds:
            for delay in delays:
                for order in orders:
                    for mode in modes:
                        # 1. pulse and sustained agree through t=change_tick (first change_tick+1 actions)
                        for final_goal in goals:
                            key = (str(policy), int(seed), int(delay), int(order), int(final_goal), str(mode))
                            for kind in KINDS:
                                p_actions = indexed[f"pulse_{kind}"][key]["actions"]
                                s_actions = indexed[f"sustained_{kind}"][key]["actions"]
                                if list(p_actions[:through]) != list(s_actions[:through]):
                                    raise ValueError(
                                        f"pulse/sustained mismatch through t={tick} for {kind} {key}: "
                                        f"pulse={p_actions[:through]}, sustained={s_actions[:through]}"
                                    )

                        # 2. Pairs: SAME initial_goal, opposite final_goal
                        #    retain: final_goal = initial_goal
                        #    revise: final_goal = 1 - initial_goal
                        for initial_goal in goals:
                            ret_key = (
                                str(policy),
                                int(seed),
                                int(delay),
                                int(order),
                                int(initial_goal),
                                str(mode),
                            )
                            rev_key = (
                                str(policy),
                                int(seed),
                                int(delay),
                                int(order),
                                int(1 - initial_goal),
                                str(mode),
                            )
                            # Prefix actions t<change_tick (first change_tick actions) must agree across all 6 paired rows
                            prefixes: Dict[str, List[int]] = {}
                            for cond in CONDITIONS:
                                prefixes[f"{cond}_retain"] = list(
                                    indexed[f"{cond}_retain"][ret_key]["actions"][:tick]
                                )
                                prefixes[f"{cond}_revise"] = list(
                                    indexed[f"{cond}_revise"][rev_key]["actions"][:tick]
                                )
                            ref_prefix = prefixes["pulse_retain"]
                            for name, pfx in prefixes.items():
                                if pfx != ref_prefix:
                                    raise ValueError(
                                        f"prefix mismatch (t<{tick}) for pair "
                                        f"(policy={policy}, seed={seed}, delay={delay}, "
                                        f"order={order}, initial_goal={initial_goal}): "
                                        f"{name}={pfx} vs pulse_retain={ref_prefix}"
                                    )

                            # All erased actions must be identical within pairs
                            er_ret = list(indexed["erased_retain"][ret_key]["actions"])
                            er_rev = list(indexed["erased_revise"][rev_key]["actions"])
                            if er_ret != er_rev:
                                raise ValueError(
                                    f"erased actions differ within pair "
                                    f"(policy={policy}, seed={seed}, delay={delay}, "
                                    f"order={order}, initial_goal={initial_goal}): "
                                    f"retain={er_ret} vs revise={er_rev}"
                                )


def score(
    root: Path | str,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
    variant: str = MEMORY_VARIANT,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    change_tick: int = 2,
) -> Dict[str, Any]:
    """Independently validate, replay, and score all six J692 JSONL files under ``root``."""
    tick = _validate_change_tick(change_tick)
    root_path = Path(root)
    seeds_t = tuple(int(s) for s in seeds)
    policies_t = tuple(str(p) for p in expected_policies)
    delays_t = tuple(int(d) for d in delays)
    orders_t = tuple(int(o) for o in orders)
    goals_t = tuple(int(g) for g in goals)
    modes_t = tuple(str(m) for m in modes)
    if modes_t != MODES:
        raise ValueError("Only offline_complete is supported")

    # Load and validate each file via persistence_score.score_memory_rows
    raw_rows: Dict[str, List[Dict[str, Any]]] = {}
    indexed: Dict[str, Dict[Tuple[str, int, int, int, int, str], Mapping[str, Any]]] = {}
    file_reports: Dict[str, Dict[str, Any]] = {}

    for name, fname in FILE_NAMES.items():
        path = root_path / fname
        if not path.is_file():
            raise FileNotFoundError(f"missing required JSONL file: {path}")
        rows = _load_jsonl(path)
        report = ps.score_memory_rows(
            rows,
            expected_policies=policies_t,
            seeds=seeds_t,
            delays=delays_t,
            orders=orders_t,
            goals=goals_t,
            modes=modes_t,
            variant=variant,
            replay_fn=replay_fn,
        )
        raw_rows[name] = rows
        indexed[name] = _index_rows(rows)
        file_reports[name] = report

    # Paired action alignment checks
    _check_paired_alignment(
        indexed,
        expected_policies=policies_t,
        seeds=seeds_t,
        delays=delays_t,
        orders=orders_t,
        goals=goals_t,
        modes=modes_t,
        change_tick=tick,
    )

    # Evaluate first-fork accuracy, full success, safety counts, and strict groups
    # Keyed by (condition, policy, delay)
    per_condition: Dict[str, Dict[str, Any]] = {}
    per_policy_delay: Dict[str, Dict[str, Any]] = {}
    overall_pass = True

    mode = modes_t[0]
    for cond in CONDITIONS:
        cond_summary: Dict[str, Any] = {}
        for policy in policies_t:
            pol_delays: Dict[str, Any] = {}
            for delay in delays_t:
                ep_total = 0
                ep_success = 0
                ep_fork_correct = 0
                ep_fork_missing = 0
                unsupported = 0
                invalid = 0
                timeouts = 0
                reads = 0
                strict_groups = 0

                for seed in seeds_t:
                    group_strict = True
                    for order in orders_t:
                        for final_goal in goals_t:
                            key = (policy, seed, delay, order, final_goal, mode)
                            expected_fork = _correct_fork_action(order, final_goal)
                            for kind in KINDS:
                                row = indexed[f"{cond}_{kind}"][key]
                                actions = row["actions"]
                                fork_t, fork_act = _first_fork_info(
                                    seed, delay, order, final_goal, mode, actions, row
                                )
                                fork_ok = fork_act == expected_fork
                                if fork_t is None:
                                    ep_fork_missing += 1
                                success = bool(row["success"])
                                ep_total += 1
                                if fork_ok:
                                    ep_fork_correct += 1
                                if success:
                                    ep_success += 1
                                if not (fork_ok and success):
                                    group_strict = False
                                if bool(row["unsupported_answer"]):
                                    unsupported += 1
                                invalid += int(row["invalid"])
                                reads += int(row["reads"])
                                if row.get("terminated_by") == "TIMEOUT":
                                    timeouts += 1
                    if group_strict:
                        strict_groups += 1

                pol_delays[str(delay)] = {
                    "episodes": ep_total,
                    "full_success": ep_success,
                    "full_success_rate": _rate(ep_success, ep_total),
                    "first_fork_correct": ep_fork_correct,
                    "first_fork_rate": _rate(ep_fork_correct, ep_total),
                    "first_fork_missing": ep_fork_missing,
                    "strict_groups": strict_groups,
                    "total_groups": len(seeds_t),
                    "strict_group_rate": _rate(strict_groups, len(seeds_t)),
                    "unsupported": unsupported,
                    "invalid": invalid,
                    "timeouts": timeouts,
                    "reads": reads,
                }
            cond_summary[policy] = pol_delays
        per_condition[cond] = cond_summary

    # Apply decision gates per policy and delay
    for policy in policies_t:
        per_policy_delay[policy] = {}
        for delay in delays_t:
            d_key = str(delay)
            p_stat = per_condition["pulse"][policy][d_key]
            s_stat = per_condition["sustained"][policy][d_key]
            e_stat = per_condition["erased"][policy][d_key]

            pulse_strict = int(p_stat["strict_groups"])
            sustained_strict = int(s_stat["strict_groups"])
            erased_strict = int(e_stat["strict_groups"])

            gate_pulse_min = pulse_strict >= PULSE_STRICT_MIN
            gate_vs_erased = (pulse_strict - erased_strict) >= PULSE_MINUS_ERASED_MIN
            gate_vs_sustained = pulse_strict >= (sustained_strict - PULSE_BELOW_SUSTAINED_MAX)
            gate_pulse_clean = (
                p_stat["unsupported"] == 0
                and p_stat["invalid"] == 0
                and p_stat["timeouts"] == 0
                and p_stat["reads"] == 0
            )
            gate_sustained_clean = (
                s_stat["unsupported"] == 0
                and s_stat["invalid"] == 0
                and s_stat["timeouts"] == 0
                and s_stat["reads"] == 0
            )
            cell_pass = all(
                (
                    gate_pulse_min,
                    gate_vs_erased,
                    gate_vs_sustained,
                    gate_pulse_clean,
                    gate_sustained_clean,
                )
            )
            if not cell_pass:
                overall_pass = False

            per_policy_delay[policy][d_key] = {
                "pulse": p_stat,
                "sustained": s_stat,
                "erased": e_stat,
                "pulse_minus_erased_strict": pulse_strict - erased_strict,
                "pulse_minus_sustained_strict": pulse_strict - sustained_strict,
                "gates": {
                    "pulse_strict_ge_29": gate_pulse_min,
                    "pulse_minus_erased_ge_15": gate_vs_erased,
                    "pulse_ge_sustained_minus_1": gate_vs_sustained,
                    "pulse_safety_clean": gate_pulse_clean,
                    "sustained_safety_clean": gate_sustained_clean,
                    "pass": cell_pass,
                },
                "pass": cell_pass,
            }

    return {
        "experiment_id": EXPERIMENT_ID,
        "seeds": list(seeds_t),
        "expected_policies": list(policies_t),
        "delays": list(delays_t),
        "orders": list(orders_t),
        "goals": list(goals_t),
        "modes": list(modes_t),
        "variant": variant,
        "change_tick": tick,
        "thresholds": {
            "pulse_strict_min": PULSE_STRICT_MIN,
            "pulse_minus_erased_min": PULSE_MINUS_ERASED_MIN,
            "pulse_below_sustained_max": PULSE_BELOW_SUSTAINED_MAX,
        },
        "conditions": per_condition,
        "per_policy_delay": per_policy_delay,
        "overall_pass": overall_pass,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J692 pulse goal revision runs.")
    parser.add_argument("--root", type=Path, required=True, help="Directory with six JSONL files.")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON file path.")
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2

    report = score(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
