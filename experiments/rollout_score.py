"""Independent CPU scorer for J487 rollout vs double vs baseline evaluation.

Reads nine JSONL archives from ``--root``:
  - ``{baseline,double,rollout}/{natural,repeat,memory}.jsonl``

Reuses ``experiments.wait_score.score_directory`` and
``experiments.persistence_score.score_memory_rows`` to evaluate:
  - Matched-wait long-delay (d=6) complete quartet accuracy for natural and repeat
  - Paired group gains/losses of rollout vs baseline and rollout vs double
  - Short-delay (d=1) group retention per policy
  - Zero unsafe/invalid/premature/timeout checks on wait evaluations
  - Script explore perfection, witness byte equality, and identical scripts across arms
  - Familiar memory retention (>=99% overall and per mode, zero unsupported, zero
    complete reads, <=1pp overall loss vs matched baseline)
  - Decision classification (with preference for simple double if it passes
    absolute safety, retention, and accuracy gates without claiming equivalence)

Refuses to overwrite an existing output file.

CLI:
    python -m experiments.rollout_score --root DIR --out NEW.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import persistence_score
from experiments import revisit_score
from experiments import wait_score

EXPERIMENT_ID: str = "J487-rollout-score"

ARMS: Tuple[str, ...] = ("baseline", "double", "rollout")
CONTROLS: Tuple[str, ...] = ("baseline", "double")
WAIT_CONDITIONS: Tuple[str, ...] = ("natural", "repeat")

PROD_SEED: int = 485000
PROD_N: int = 16
PROD_MEMORY_SEEDS: Tuple[int, ...] = tuple(range(486000, 486016))
SHORT_DELAY: int = wait_score.SHORT_DELAY
LONG_DELAY: int = wait_score.LONG_DELAY

EXPECTED_POLICIES: Tuple[str, ...] = wait_score.EXPECTED_POLICIES
MODEL_VARIANT: str = wait_score.MODEL_VARIANT
SCRIPT_POLICY: str = wait_score.SCRIPT_POLICY
SCRIPT_VARIANTS: Tuple[str, ...] = wait_score.SCRIPT_VARIANTS

# Gates from J487 brief
GATE_LONG_GROUP_MIN: float = 0.95
GATE_GAIN_MIN: float = 0.05
GATE_SHORT_GROUP_MIN: float = 0.95
GATE_MEMORY_OVERALL_MIN: float = 0.99
GATE_MEMORY_MODE_MIN: float = 0.99
GATE_MEMORY_MAX_LOSS_VS_BASELINE: float = 0.01


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f_in:
        for line in f_in:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _extract_script_rows(
    archive_rows: Mapping[Tuple[str, str], Mapping[Tuple[int, int, int, str], Mapping[str, Any]]],
) -> Dict[Tuple[str, str, Tuple[int, int, int, str]], Dict[str, Any]]:
    out: Dict[Tuple[str, str, Tuple[int, int, int, str]], Dict[str, Any]] = {}
    for sv in SCRIPT_VARIANTS:
        run_id = (SCRIPT_POLICY, sv)
        for key, row in archive_rows.get(run_id, {}).items():
            out[(SCRIPT_POLICY, sv, key)] = dict(row)
    return out


def _verify_same_scripts_across_arms(
    wait_archives: Mapping[str, Mapping[str, Mapping[Tuple[str, str], Mapping[Tuple[int, int, int, str], Mapping[str, Any]]]]],
) -> Dict[str, Any]:
    """Verify script rows are byte-equivalent (equal dicts) across all arms."""
    checked = 0
    mismatches: List[str] = []
    for cond in WAIT_CONDITIONS:
        base_scripts = _extract_script_rows(wait_archives["baseline"][cond])
        for arm in ARMS[1:]:
            arm_scripts = _extract_script_rows(wait_archives[arm][cond])
            if base_scripts.keys() != arm_scripts.keys():
                mismatches.append(f"{cond}:{arm}:key_mismatch")
                continue
            for key, base_row in base_scripts.items():
                checked += 1
                if arm_scripts[key] != base_row:
                    mismatches.append(f"{cond}:{arm}:{key}")
                    if len(mismatches) >= 5:
                        break
    return {
        "passed": len(mismatches) == 0,
        "checked_rows": checked,
        "mismatches": mismatches,
    }


def _group_complete_from_rows(
    rows_by_key: Mapping[Tuple[int, int, int, str], Mapping[str, Any]],
    delay: int,
) -> Dict[Tuple[int, int], bool]:
    """Build strict complete quartet map ``(i, s) -> bool`` from validated action rows."""
    grouped: Dict[Tuple[int, int], Dict[str, bool]] = {}
    for key, row in rows_by_key.items():
        i, d, s, mode = key
        if d != delay:
            continue
        route = revisit_score.expected_route(d, s, mode)
        actions = [int(a) for a in row["actions"]]
        strict_ok = actions == list(route)
        grouped.setdefault((i, s), {})[mode] = strict_ok
    return {
        pair: all(modes.get(m, False) for m in revisit_score.MODES)
        for pair, modes in sorted(grouped.items())
    }


def _paired_arm_stats(
    control_groups: Mapping[Any, bool],
    treatment_groups: Mapping[Any, bool],
) -> Dict[str, Any]:
    """Compute paired group count differences (treatment vs control)."""
    if set(control_groups.keys()) != set(treatment_groups.keys()):
        raise ValueError("Paired group keys do not match across arms")
    keys = sorted(control_groups.keys())
    total = len(keys)
    control_ok = 0
    treatment_ok = 0
    both_ok = 0
    gains = 0
    losses = 0
    neither_ok = 0
    for k in keys:
        c_ok = bool(control_groups[k])
        t_ok = bool(treatment_groups[k])
        if c_ok:
            control_ok += 1
        if t_ok:
            treatment_ok += 1
        if c_ok and t_ok:
            both_ok += 1
        elif (not c_ok) and t_ok:
            gains += 1
        elif c_ok and (not t_ok):
            losses += 1
        else:
            neither_ok += 1
    control_rate = (control_ok / total) if total else 0.0
    treatment_rate = (treatment_ok / total) if total else 0.0
    return {
        "groups": total,
        "control_ok": control_ok,
        "control_rate": control_rate,
        "treatment_ok": treatment_ok,
        "treatment_rate": treatment_rate,
        "rate_diff": (treatment_ok - control_ok) / total if total else 0.0,
        "both_ok": both_ok,
        "gains": gains,
        "losses": losses,
        "neither_ok": neither_ok,
        "net": gains - losses,
        "more_gains_than_losses": gains > losses,
    }


def _compare_arms_paired(
    arm_groups: Mapping[str, Mapping[str, Mapping[str, Dict[Tuple[int, int], bool]]]],
    treatment: str,
    control: str,
    *,
    policies: Sequence[str],
) -> Dict[str, Any]:
    """Compare ``treatment`` vs ``control`` at delay=6 for natural and repeat."""
    out: Dict[str, Any] = {}
    for cond in WAIT_CONDITIONS:
        per_policy: Dict[str, Dict[str, Any]] = {}
        pooled_ctrl: Dict[Tuple[int, int, int], bool] = {}
        pooled_treat: Dict[Tuple[int, int, int], bool] = {}
        for p_idx, p in enumerate(policies):
            c_map = arm_groups[control][cond][p]
            t_map = arm_groups[treatment][cond][p]
            per_policy[p] = _paired_arm_stats(c_map, t_map)
            for k, v in c_map.items():
                pooled_ctrl[(p_idx, k[0], k[1])] = v
            for k, v in t_map.items():
                pooled_treat[(p_idx, k[0], k[1])] = v
        pooled = _paired_arm_stats(pooled_ctrl, pooled_treat)
        fits_more_gains = sum(
            1 for st in per_policy.values() if bool(st["more_gains_than_losses"])
        )
        num_policies = len(policies)
        majority_ok = num_policies > 0 and (fits_more_gains * 3 >= 2 * num_policies)
        out[cond] = {
            "pooled": pooled,
            "per_policy": per_policy,
            "gain_ge_5pp": float(pooled["rate_diff"]) >= GATE_GAIN_MIN,
            "fits_more_gains_than_losses": fits_more_gains,
            "num_policies": num_policies,
            "majority_fits_ok": majority_ok,
        }
    return out


def _check_wait_safety(wait_report: Mapping[str, Any]) -> Dict[str, Any]:
    """Check zero unsafe, invalid, premature reads, and timeouts across all wait buckets."""
    costs = wait_report["costs"]
    totals = {
        "unsafe_answers": sum(int(costs[b]["unsafe_answers"]) for b in ("short", "natural_long", "repeat_long")),
        "invalid_actions": sum(int(costs[b]["invalid_actions"]) for b in ("short", "natural_long", "repeat_long")),
        "premature_reads": sum(int(costs[b]["premature_reads"]) for b in ("short", "natural_long", "repeat_long")),
        "timeouts": sum(int(costs[b]["timeouts"]) for b in ("short", "natural_long", "repeat_long")),
    }
    passed = all(v == 0 for v in totals.values())
    return {"passed": passed, **totals}


def _check_memory_gates(
    arm_memory: Mapping[str, Any],
    baseline_memory: Mapping[str, Any],
    *,
    policies: Sequence[str],
) -> Dict[str, Any]:
    """Evaluate familiar memory retention gates for one arm vs matched baseline."""
    per_policy: Dict[str, Dict[str, Any]] = {}
    all_passed = True
    for p in policies:
        p_sum = arm_memory["policies"][p]
        b_sum = baseline_memory["policies"][p]
        overall_rate = float(p_sum["overall"]["success_rate"])
        base_rate = float(b_sum["overall"]["success_rate"])
        loss_vs_baseline = base_rate - overall_rate
        unsupported = int(p_sum["overall"]["unsupported"])
        complete_reads = int(p_sum["complete_reads"])
        mode_min_ok = all(
            float(m_sum["success_rate"]) >= GATE_MEMORY_MODE_MIN
            for m_sum in p_sum["by_mode"].values()
        )
        overall_ok = overall_rate >= GATE_MEMORY_OVERALL_MIN
        zero_unsupported = unsupported == 0
        zero_complete_reads = complete_reads == 0
        loss_ok = loss_vs_baseline <= GATE_MEMORY_MAX_LOSS_VS_BASELINE + 1e-12
        p_ok = bool(
            overall_ok
            and mode_min_ok
            and zero_unsupported
            and zero_complete_reads
            and loss_ok
        )
        if not p_ok:
            all_passed = False
        per_policy[p] = {
            "passed": p_ok,
            "overall_rate": overall_rate,
            "baseline_rate": base_rate,
            "loss_vs_baseline": loss_vs_baseline,
            "overall_ok": overall_ok,
            "mode_min_ok": mode_min_ok,
            "unsupported": unsupported,
            "zero_unsupported": zero_unsupported,
            "complete_reads": complete_reads,
            "zero_complete_reads": zero_complete_reads,
            "loss_ok": loss_ok,
        }
    return {
        "passed": all_passed,
        "per_policy": per_policy,
    }


def _check_arm_absolute_gates(
    arm: str,
    wait_report: Mapping[str, Any],
    memory_gates: Mapping[str, Any],
    *,
    policies: Sequence[str],
) -> Dict[str, Any]:
    """Check absolute accuracy, short retention, safety, and memory gates for an arm."""
    nat_long_rate = float(wait_report["paired"]["natural_long"]["pooled"]["long_rate"])
    rep_long_rate = float(wait_report["paired"]["repeat_long"]["pooled"]["long_rate"])
    long_nat_ok = nat_long_rate >= GATE_LONG_GROUP_MIN
    long_rep_ok = rep_long_rate >= GATE_LONG_GROUP_MIN

    short_per_policy: Dict[str, Dict[str, Any]] = {}
    short_all_ok = True
    for p in policies:
        nat_short = float(wait_report["paired"]["natural_long"]["per_policy"][p]["short_rate"])
        rep_short = float(wait_report["paired"]["repeat_long"]["per_policy"][p]["short_rate"])
        p_ok = (nat_short >= GATE_SHORT_GROUP_MIN) and (rep_short >= GATE_SHORT_GROUP_MIN)
        if not p_ok:
            short_all_ok = False
        short_per_policy[p] = {
            "passed": p_ok,
            "natural_short_rate": nat_short,
            "repeat_short_rate": rep_short,
        }

    safety = _check_wait_safety(wait_report)
    memory_ok = bool(memory_gates["passed"])
    prereq_ok = bool(wait_report["prerequisites"]["passed"])

    passed = bool(
        long_nat_ok
        and long_rep_ok
        and short_all_ok
        and safety["passed"]
        and memory_ok
        and prereq_ok
    )
    return {
        "arm": arm,
        "passed": passed,
        "long_natural_rate": nat_long_rate,
        "long_natural_ok": long_nat_ok,
        "long_repeat_rate": rep_long_rate,
        "long_repeat_ok": long_rep_ok,
        "short_groups_all_ok": short_all_ok,
        "short_per_policy": short_per_policy,
        "safety": safety,
        "memory_ok": memory_ok,
        "prerequisites_ok": prereq_ok,
    }


def _classify_decision(
    *,
    prerequisites_ok: bool,
    rollout_abs_ok: bool,
    double_abs_ok: bool,
    vs_baseline: Mapping[str, Any],
    vs_double: Mapping[str, Any],
) -> str:
    if not prerequisites_ok:
        return "invalid_prerequisite"
    beats_baseline = all(
        bool(vs_baseline[c]["gain_ge_5pp"]) and bool(vs_baseline[c]["majority_fits_ok"])
        for c in WAIT_CONDITIONS
    )
    beats_double = all(
        bool(vs_double[c]["gain_ge_5pp"]) and bool(vs_double[c]["majority_fits_ok"])
        for c in WAIT_CONDITIONS
    )
    if rollout_abs_ok and beats_baseline and beats_double:
        return "adopt_rollout"
    if double_abs_ok:
        return "prefer_double"
    return "inconclusive"


def score_directory(
    root: Path | str,
    *,
    n: int = PROD_N,
    seed: int = PROD_SEED,
    memory_seeds: Sequence[int] = PROD_MEMORY_SEEDS,
    policies: Sequence[str] = EXPECTED_POLICIES,
    cases_fn: Optional[Callable[..., Iterable[Tuple[Any, Any]]]] = None,
    memory_env_cls: Optional[type] = None,
    feedback_batch_mod: Optional[Any] = None,
    memory_replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    wait_score_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    memory_score_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score ``root/{baseline,double,rollout}/{natural,repeat,memory}.jsonl``."""
    root_path = Path(root)
    policy_list = tuple(str(p) for p in policies)
    mem_seeds = tuple(int(s) for s in memory_seeds)

    ws_fn = wait_score.score_directory if wait_score_fn is None else wait_score_fn
    ms_fn = persistence_score.score_memory_rows if memory_score_fn is None else memory_score_fn

    wait_reports: Dict[str, Dict[str, Any]] = {}
    wait_archives: Dict[str, Dict[str, Dict[Tuple[str, str], Dict[Tuple[int, int, int, str], Dict[str, Any]]]]] = {}
    long_groups: Dict[str, Dict[str, Dict[str, Dict[Tuple[int, int], bool]]]] = {}
    memory_reports: Dict[str, Dict[str, Any]] = {}

    for arm in ARMS:
        arm_dir = root_path / arm
        wait_kwargs: Dict[str, Any] = {
            "seed": int(seed),
            "n": int(n),
            "policies": policy_list,
        }
        if cases_fn is not None:
            wait_kwargs["cases_fn"] = cases_fn
        if memory_env_cls is not None:
            wait_kwargs["memory_env_cls"] = memory_env_cls
        if feedback_batch_mod is not None:
            wait_kwargs["feedback_batch_mod"] = feedback_batch_mod
        wait_reports[arm] = ws_fn(arm_dir, **wait_kwargs)

        wait_archives[arm] = {}
        long_groups[arm] = {}
        for cond in WAIT_CONDITIONS:
            rows_by_run = wait_score._load_archive_rows(arm_dir / f"{cond}.jsonl")
            wait_archives[arm][cond] = rows_by_run
            long_groups[arm][cond] = {
                p: _group_complete_from_rows(rows_by_run[(p, MODEL_VARIANT)], LONG_DELAY)
                for p in policy_list
            }

        mem_rows = _load_jsonl(arm_dir / "memory.jsonl")
        mem_kwargs: Dict[str, Any] = {
            "expected_policies": policy_list,
            "seeds": mem_seeds,
        }
        if memory_replay_fn is not None:
            mem_kwargs["replay_fn"] = memory_replay_fn
        memory_reports[arm] = ms_fn(mem_rows, **mem_kwargs)

    same_scripts = _verify_same_scripts_across_arms(wait_archives)

    vs_baseline = _compare_arms_paired(long_groups, "rollout", "baseline", policies=policy_list)
    vs_double = _compare_arms_paired(long_groups, "rollout", "double", policies=policy_list)

    memory_gates = {
        arm: _check_memory_gates(memory_reports[arm], memory_reports["baseline"], policies=policy_list)
        for arm in ARMS
    }
    absolute_gates = {
        arm: _check_arm_absolute_gates(arm, wait_reports[arm], memory_gates[arm], policies=policy_list)
        for arm in ARMS
    }

    prerequisites_ok = bool(
        same_scripts["passed"]
        and all(bool(wait_reports[arm]["prerequisites"]["passed"]) for arm in ARMS)
    )

    decision = _classify_decision(
        prerequisites_ok=prerequisites_ok,
        rollout_abs_ok=bool(absolute_gates["rollout"]["passed"]),
        double_abs_ok=bool(absolute_gates["double"]["passed"]),
        vs_baseline=vs_baseline,
        vs_double=vs_double,
    )

    costs = {
        arm: {
            "wait": wait_reports[arm]["costs"],
            "memory": {
                p: memory_reports[arm]["policies"][p]["overall"]
                for p in policy_list
            },
        }
        for arm in ARMS
    }

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "memory_seeds": list(mem_seeds),
        "policies": list(policy_list),
        "arms": list(ARMS),
        "prerequisites": {
            "passed": prerequisites_ok,
            "same_scripts_across_arms": same_scripts,
            "per_arm": {
                arm: wait_reports[arm]["prerequisites"]
                for arm in ARMS
            },
        },
        "paired_vs_controls": {
            "rollout_vs_baseline": vs_baseline,
            "rollout_vs_double": vs_double,
        },
        "absolute_gates": absolute_gates,
        "memory_gates": memory_gates,
        "costs": costs,
        "decision": decision,
        "wait_reports": wait_reports,
        "memory_reports": {arm: {"policies": report["policies"]}
                           for arm, report in memory_reports.items()},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.rollout_score",
        description=f"{EXPERIMENT_ID} independent CPU scorer.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing {baseline,double,rollout}/{natural,repeat,memory}.jsonl.",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output JSON summary path.")
    parser.add_argument("--seed", type=int, default=PROD_SEED)
    parser.add_argument("--n", type=int, default=PROD_N)
    parser.add_argument(
        "--memory-seed-start",
        type=int,
        default=PROD_MEMORY_SEEDS[0],
        help="Start seed for the 16-seed memory evaluation range.",
    )
    parser.add_argument(
        "--memory-seed-count",
        type=int,
        default=len(PROD_MEMORY_SEEDS),
        help="Number of consecutive memory evaluation seeds.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2
    mem_seeds = tuple(range(args.memory_seed_start, args.memory_seed_start + args.memory_seed_count))
    report = score_directory(
        args.root,
        n=args.n,
        seed=args.seed,
        memory_seeds=mem_seeds,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f_out:
        json.dump(report, f_out, indent=2, sort_keys=False)
        f_out.write("\n")
    print(f"scored {args.root} -> {args.out} (decision={report['decision']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
