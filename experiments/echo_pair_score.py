"""Pure-Python/NumPy scorer for J359 paired echo-timing evaluation.

Validates exact coverage, schema, no duplicates, no truth columns, and
identical paired prefix actions before computing side-retention,
relative-timing, and seven-way action gates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ADVANCE = 0
INSPECT_0 = 1
INSPECT_1 = 2
NUM_ACTIONS = 7
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(356000, 356128))
TIMES: Tuple[int, ...] = (2, 3)
CONDITIONS: Tuple[str, ...] = ("echo", "new")
GROUP_THRESHOLD = 116
REQUIRED_KEYS = frozenset(
    {"policy", "seed", "order", "goal", "t", "condition", "logits", "prefix"}
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_unique_winner(logits: Sequence[float], action: int) -> bool:
    target = float(logits[action])
    for i, val in enumerate(logits):
        if i != action and not (target > float(val)):
            return False
    return True


def _validate_row(row: Mapping[str, Any], seed_set: set[int]) -> Dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError("each row must be a mapping")
    keys = set(row.keys())
    if keys != REQUIRED_KEYS:
        extra = sorted(keys - REQUIRED_KEYS)
        missing = sorted(REQUIRED_KEYS - keys)
        raise ValueError(f"invalid row keys: missing={missing} extra={extra}")

    policy = row["policy"]
    if not isinstance(policy, str) or not policy:
        raise ValueError(f"invalid policy: {policy!r}")

    seed = row["seed"]
    if not _is_strict_int(seed) or seed not in seed_set:
        raise ValueError(f"invalid or unexpected seed: {seed!r}")

    order = row["order"]
    if not _is_strict_int(order) or order not in (0, 1):
        raise ValueError(f"invalid order: {order!r}")

    goal = row["goal"]
    if not _is_strict_int(goal) or goal not in (0, 1):
        raise ValueError(f"invalid goal: {goal!r}")

    t = row["t"]
    if not _is_strict_int(t) or t not in TIMES:
        raise ValueError(f"invalid t: {t!r}")

    condition = row["condition"]
    if condition not in CONDITIONS:
        raise ValueError(f"invalid condition: {condition!r}")

    logits = row["logits"]
    if not isinstance(logits, list) or len(logits) != NUM_ACTIONS:
        raise ValueError(f"logits must be a list of {NUM_ACTIONS} finite floats")
    if not all(_is_finite_number(x) for x in logits):
        raise ValueError("logits must all be finite numbers")

    prefix = row["prefix"]
    if not isinstance(prefix, list) or len(prefix) != t:
        raise ValueError(f"prefix must be a list of length {t}")
    if not all(_is_strict_int(a) and 0 <= a < NUM_ACTIONS for a in prefix):
        raise ValueError("prefix entries must be integer actions in 0..6")

    return {
        "policy": policy,
        "seed": seed,
        "order": order,
        "goal": goal,
        "t": t,
        "condition": condition,
        "logits": [float(x) for x in logits],
        "prefix": list(prefix),
    }


def _rate_block(count: int, side_ok: int) -> Dict[str, Any]:
    return {
        "count": count,
        "side_ok": side_ok,
        "rate": (side_ok / count) if count > 0 else None,
    }


def _score_time(
    by_key: Dict[Tuple[int, int, int, int, str], Dict[str, Any]],
    seed_list: List[int],
    t: int,
    threshold: int,
) -> Dict[str, Any]:
    total_cases = len(seed_list) * 4
    side_cases = 0
    rel_timing_cases = 0
    action_cases = 0
    earlier_nonadvance_cases = 0

    side_groups = 0
    rel_timing_groups = 0
    action_groups = 0

    early_count = 0
    early_side_ok = 0
    reached_count = 0
    reached_side_ok = 0
    reached_adv_count = 0
    reached_adv_side_ok = 0

    for seed in seed_list:
        g_side = True
        g_rel = True
        g_act = True
        for order in (0, 1):
            for goal in (0, 1):
                echo_row = by_key[(seed, order, goal, t, "echo")]
                new_row = by_key[(seed, order, goal, t, "new")]

                target = 1 + (order ^ goal)
                other = 2 - (order ^ goal)

                e_logits = echo_row["logits"]
                n_logits = new_row["logits"]

                side_ok = e_logits[target] > e_logits[other]
                e_margin = max(e_logits[INSPECT_0], e_logits[INSPECT_1]) - e_logits[ADVANCE]
                n_margin = max(n_logits[INSPECT_0], n_logits[INSPECT_1]) - n_logits[ADVANCE]
                rel_ok = e_margin > n_margin
                act_ok = _is_unique_winner(e_logits, target) and _is_unique_winner(
                    n_logits, ADVANCE
                )

                if side_ok:
                    side_cases += 1
                if rel_ok:
                    rel_timing_cases += 1
                if act_ok:
                    action_cases += 1

                g_side = g_side and side_ok
                g_rel = g_rel and rel_ok
                g_act = g_act and act_ok

                if any(a != ADVANCE for a in echo_row["prefix"]):
                    earlier_nonadvance_cases += 1
                    early_count += 1
                    if side_ok:
                        early_side_ok += 1
                else:
                    reached_count += 1
                    if side_ok:
                        reached_side_ok += 1
                    if _is_unique_winner(e_logits, ADVANCE):
                        reached_adv_count += 1
                        if side_ok:
                            reached_adv_side_ok += 1

        if g_side:
            side_groups += 1
        if g_rel:
            rel_timing_groups += 1
        if g_act:
            action_groups += 1

    return {
        "n_groups": len(seed_list),
        "n_cases": total_cases,
        "threshold": threshold,
        "cases": {
            "side": side_cases,
            "relative_timing": rel_timing_cases,
            "action": action_cases,
            "earlier_nonadvance": earlier_nonadvance_cases,
        },
        "groups": {
            "side": side_groups,
            "relative_timing": rel_timing_groups,
            "action": action_groups,
        },
        "gates": {
            "side": side_groups >= threshold,
            "relative_timing": rel_timing_groups >= threshold,
            "action": action_groups >= threshold,
        },
        "conditional_side": {
            "earlier_exit": _rate_block(early_count, early_side_ok),
            "reached_echo": _rate_block(reached_count, reached_side_ok),
            "reached_echo_advance": _rate_block(reached_adv_count, reached_adv_side_ok),
        },
    }


def score(
    rows: Iterable[Mapping[str, Any]],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    threshold: int = GROUP_THRESHOLD,
) -> Dict[str, Any]:
    """Score paired echo-timing traces and return a JSON-serializable summary."""
    seed_list: List[int] = []
    seen_seeds: set[int] = set()
    for s in seeds:
        if not _is_strict_int(s):
            raise ValueError(f"seed must be int: {s!r}")
        if s in seen_seeds:
            raise ValueError(f"duplicate seed in seeds argument: {s}")
        seen_seeds.add(s)
        seed_list.append(s)

    if not seed_list:
        raise ValueError("seeds must be non-empty")

    by_policy: Dict[str, Dict[Tuple[int, int, int, int, str], Dict[str, Any]]] = {}
    for raw in rows:
        row = _validate_row(raw, seen_seeds)
        pol_map = by_policy.setdefault(row["policy"], {})
        key = (row["seed"], row["order"], row["goal"], row["t"], row["condition"])
        if key in pol_map:
            raise ValueError(f"duplicate row for policy={row['policy']} key={key}")
        pol_map[key] = row

    if not by_policy:
        raise ValueError("rows must be non-empty")

    expected_per_policy = len(seed_list) * 2 * 2 * len(TIMES) * len(CONDITIONS)
    expected_keys = {
        (s, o, g, t, c)
        for s in seed_list
        for o in (0, 1)
        for g in (0, 1)
        for t in TIMES
        for c in CONDITIONS
    }

    policies_out: Dict[str, Any] = {}
    for policy in sorted(by_policy):
        pol_map = by_policy[policy]
        actual_keys = set(pol_map.keys())
        if len(pol_map) != expected_per_policy or actual_keys != expected_keys:
            missing = len(expected_keys - actual_keys)
            extra = len(actual_keys - expected_keys)
            raise ValueError(
                f"coverage mismatch for policy={policy}: "
                f"expected={expected_per_policy} got={len(pol_map)} "
                f"missing={missing} extra={extra}"
            )

        for s in seed_list:
            for o in (0, 1):
                for g in (0, 1):
                    for t in TIMES:
                        echo_pref = pol_map[(s, o, g, t, "echo")]["prefix"]
                        new_pref = pol_map[(s, o, g, t, "new")]["prefix"]
                        if echo_pref != new_pref:
                            raise ValueError(
                                f"prefix mismatch for policy={policy} "
                                f"seed={s} order={o} goal={g} t={t}: "
                                f"echo={echo_pref} new={new_pref}"
                            )

        policies_out[policy] = {
            f"t{t}": _score_time(pol_map, seed_list, t, threshold) for t in TIMES
        }

    fit_names = [p for p in policies_out if p.startswith("fit-")]
    reset_names = [p for p in policies_out if p.startswith("reset-")]
    n_groups = len(seed_list)

    fit_gates = {
        "side": bool(fit_names) and all(policies_out[p]["t3"]["gates"]["side"] for p in fit_names),
        "relative_timing": bool(fit_names)
        and all(policies_out[p]["t3"]["gates"]["relative_timing"] for p in fit_names),
        "action": bool(fit_names)
        and all(policies_out[p]["t3"]["gates"]["action"] for p in fit_names),
    }

    controls: Dict[str, Optional[bool]] = {
        "script_perfect": None,
        "fixed_side_perfect_zero_timing_action": None,
        "reset_side_zero": None,
    }
    if "script" in policies_out:
        sc = policies_out["script"]
        controls["script_perfect"] = all(
            sc[f"t{t}"]["groups"]["side"] == n_groups
            and sc[f"t{t}"]["groups"]["relative_timing"] == n_groups
            and sc[f"t{t}"]["groups"]["action"] == n_groups
            for t in TIMES
        )
    if "fixed" in policies_out:
        fx = policies_out["fixed"]
        controls["fixed_side_perfect_zero_timing_action"] = all(
            fx[f"t{t}"]["groups"]["side"] == n_groups
            and fx[f"t{t}"]["groups"]["relative_timing"] == 0
            and fx[f"t{t}"]["groups"]["action"] == 0
            for t in TIMES
        )
    if reset_names:
        controls["reset_side_zero"] = all(
            policies_out[p][f"t{t}"]["groups"]["side"] == 0
            for p in reset_names
            for t in TIMES
        )

    return {
        "seeds": [seed_list[0], seed_list[-1]],
        "n_seeds": n_groups,
        "threshold": threshold,
        "policies": policies_out,
        "fit_t3_gates": fit_gates,
        "controls": controls,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J359 echo-pair traces.")
    parser.add_argument("out_dir", type=Path, help="Directory containing traces.jsonl")
    args = parser.parse_args(argv)

    traces_path = args.out_dir / "traces.jsonl"
    summary_path = args.out_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite existing {summary_path}")

    rows = _load_jsonl(traces_path)
    expected = {"script", "fixed"} | {
        f"{arm}-{seed}" for arm in ("fit", "reset") for seed in (2501, 2502, 2503)
    }
    if {r["policy"] for r in rows} != expected:
        raise ValueError("Incomplete or unexpected policy set")
    summary = score(rows, seeds=DEFAULT_SEEDS)
    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
