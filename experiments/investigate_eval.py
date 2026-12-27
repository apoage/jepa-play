"""J481-investigate-eval: Paired evaluation and scoring for revisit acquisition.

Evaluates both arms on identical fresh inputs without resetting between
operations (resetting between episodes):
  - baseline: ``persistence_fit.load_all`` (J465)
  - trained:  ``investigate_fit.load_all``

Evaluation suites:
  - revisit: ``revisit_run.run_eval`` (seed=480000, n=16, delays=(1, 3, 6))
  - memory:  ``integrated_memory.run_eval`` aligned-only
             (seeds=481000..481015, delays=(1, 2, 3), all orders/goals/modes)

Scoring reuses ``revisit_score.score_archive`` and
``persistence_score.score_memory_rows`` without copying their implementations.

CLI:
    python -m experiments.investigate_eval run --baseline FIT --trained FIT --out NEW_DIR
    python -m experiments.investigate_eval score --root DIR --out NEW.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J481-investigate-eval"

REVISIT_SEED: int = 480000
REVISIT_N: int = 16
REVISIT_DELAYS: Tuple[int, ...] = (1, 3, 6)
UNSEEN_DELAYS: Tuple[int, ...] = (3, 6)

MEMORY_SEEDS: Tuple[int, ...] = tuple(range(481000, 481016))
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)
MEMORY_ORDERS: Tuple[int, ...] = (0, 1)
MEMORY_GOALS: Tuple[int, ...] = (0, 1)
MEMORY_MODES: Tuple[str, ...] = (
    "offline_complete",
    "online_complete",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
    "spoof",
)
COMPLETE_MODES: Tuple[str, ...] = ("offline_complete", "online_complete")
MEMORY_VARIANT: str = "aligned"
MODEL_VARIANT: str = "feedback"
SCRIPT_POLICY: str = "script"

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")

REVISIT_GROUP_GAIN_MIN: float = 0.20
MEMORY_OVERALL_MIN: float = 0.99
MEMORY_MODE_MIN: float = 0.99
MEMORY_MAX_LOSS_VS_BASELINE: float = 0.01

FILE_NAMES: Dict[str, str] = {
    "baseline_revisit": "baseline_revisit.jsonl",
    "trained_revisit": "trained_revisit.jsonl",
    "baseline_memory": "baseline_memory.jsonl",
    "trained_memory": "trained_memory.jsonl",
}


def _get_persistence_fit():
    from experiments import persistence_fit

    return persistence_fit


def _get_investigate_fit():
    from experiments import investigate_fit

    return investigate_fit


def _get_revisit_run():
    from experiments import revisit_run

    return revisit_run


def _get_revisit_score():
    from experiments import revisit_score

    return revisit_score


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_persistence_score():
    from experiments import persistence_score

    return persistence_score


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _extract_script_rows(path: Path) -> Dict[Tuple[str, Tuple[Any, ...]], Dict[str, Any]]:
    out: Dict[Tuple[str, Tuple[Any, ...]], Dict[str, Any]] = {}
    for row in _load_jsonl(path):
        if str(row.get("policy")) == SCRIPT_POLICY:
            key = (str(row["variant"]), tuple(row["key"]))
            if key in out:
                raise ValueError(f"Duplicate script row for {key} in {path}")
            out[key] = row
    return out


def check_script_rows_equal(baseline_path: Path, trained_path: Path) -> Dict[str, Any]:
    """Check exact equality of scripted control rows across both arms."""
    base_scripts = _extract_script_rows(baseline_path)
    trn_scripts = _extract_script_rows(trained_path)
    all_keys = sorted(set(base_scripts) | set(trn_scripts))
    mismatches: List[Dict[str, Any]] = []
    for k in all_keys:
        b = base_scripts.get(k)
        t = trn_scripts.get(k)
        if b != t:
            mismatches.append(
                {
                    "variant": k[0],
                    "key": list(k[1]),
                    "present_in_baseline": b is not None,
                    "present_in_trained": t is not None,
                }
            )
    return {
        "passed": len(mismatches) == 0 and len(base_scripts) > 0,
        "count_baseline": len(base_scripts),
        "count_trained": len(trn_scripts),
        "mismatches": mismatches,
    }


def _validate_policy_names(
    policies: Mapping[str, Any],
    expected_policies: Sequence[str],
    arm: str,
) -> None:
    expected_set = set(expected_policies)
    got_set = set(policies.keys())
    if got_set != expected_set:
        raise ValueError(
            f"{arm} policies mismatch: expected {sorted(expected_set)}, got {sorted(got_set)}"
        )


def run_all(
    baseline_fit: Path | str,
    trained_fit: Path | str,
    out_dir: Path | str,
    *,
    revisit_seed: int = REVISIT_SEED,
    revisit_n: int = REVISIT_N,
    revisit_delays: Sequence[int] = REVISIT_DELAYS,
    memory_seeds: Iterable[int] = MEMORY_SEEDS,
    memory_delays: Sequence[int] = MEMORY_DELAYS,
    memory_orders: Sequence[int] = MEMORY_ORDERS,
    memory_goals: Sequence[int] = MEMORY_GOALS,
    memory_modes: Sequence[str] = MEMORY_MODES,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    load_baseline_fn: Optional[Callable[[Path], Mapping[str, Any]]] = None,
    load_trained_fn: Optional[Callable[[Path], Mapping[str, Any]]] = None,
    revisit_run_fn: Optional[Callable[..., int]] = None,
    memory_run_fn: Optional[Callable[..., int]] = None,
) -> Dict[str, Any]:
    """Run baseline and trained evaluation arms into ``out_dir``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    base_loader = (
        _get_persistence_fit().load_all if load_baseline_fn is None else load_baseline_fn
    )
    trn_loader = (
        _get_investigate_fit().load_all if load_trained_fn is None else load_trained_fn
    )
    rev_runner = (
        _get_revisit_run().run_eval if revisit_run_fn is None else revisit_run_fn
    )
    mem_runner = (
        _get_integrated_memory().run_eval if memory_run_fn is None else memory_run_fn
    )

    baseline_policies = base_loader(Path(baseline_fit))
    trained_policies = trn_loader(Path(trained_fit))
    _validate_policy_names(baseline_policies, expected_policies, "baseline")
    _validate_policy_names(trained_policies, expected_policies, "trained")

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {k: out_path / name for k, name in FILE_NAMES.items()}

    resolved_mem_seeds = tuple(int(s) for s in memory_seeds)
    resolved_rev_delays = tuple(int(d) for d in revisit_delays)
    resolved_mem_delays = tuple(int(d) for d in memory_delays)

    counts = {
        "baseline_revisit": int(
            rev_runner(
                baseline_policies,
                paths["baseline_revisit"],
                seed=int(revisit_seed),
                n=int(revisit_n),
                delays=resolved_rev_delays,
            )
        ),
        "trained_revisit": int(
            rev_runner(
                trained_policies,
                paths["trained_revisit"],
                seed=int(revisit_seed),
                n=int(revisit_n),
                delays=resolved_rev_delays,
            )
        ),
        "baseline_memory": int(
            mem_runner(
                baseline_policies,
                out_path=paths["baseline_memory"],
                seeds=resolved_mem_seeds,
                delays=resolved_mem_delays,
                orders=tuple(int(o) for o in memory_orders),
                goals=tuple(int(g) for g in memory_goals),
                modes=tuple(str(m) for m in memory_modes),
                variants=(MEMORY_VARIANT,),
                expected_policies=tuple(expected_policies),
            )
        ),
        "trained_memory": int(
            mem_runner(
                trained_policies,
                out_path=paths["trained_memory"],
                seeds=resolved_mem_seeds,
                delays=resolved_mem_delays,
                orders=tuple(int(o) for o in memory_orders),
                goals=tuple(int(g) for g in memory_goals),
                modes=tuple(str(m) for m in memory_modes),
                variants=(MEMORY_VARIANT,),
                expected_policies=tuple(expected_policies),
            )
        ),
    }

    return {
        "experiment_id": EXPERIMENT_ID,
        "out_dir": str(out_path),
        "paths": {k: str(v) for k, v in paths.items()},
        "counts": counts,
    }


def _extract_memory_policy_summary(
    mem_report: Mapping[str, Any],
    policy: str,
) -> Mapping[str, Any]:
    return mem_report["policies"][policy]


def _extract_memory_overall_rate(pol_summary: Mapping[str, Any]) -> float:
    return float(pol_summary["overall"]["success_rate"])


def _pair_revisit(before, after):
    """Match replay outcomes within one policy and delay by world and side."""
    pair = _get_persistence_score()._paired_counts
    modes = _get_revisit_score().MODES

    def measures(records):
        episodes = {k: v["strict_match"] for k, v in records.items()}
        groups = {k[:-1] for k in records}
        return {
            "episodes": episodes,
            "groups": {g: all(episodes[g + (m,)] for m in modes) for g in groups},
            "witness": {k: v["exact_witness"] for k, v in records.items()
                        if k[-1] == "bridge_miss"},
            **{m: {k: v for k, v in episodes.items() if k[-1] == m} for m in modes},
        }

    a, b = measures(before), measures(after)
    return {name: pair(a[name], b[name]) for name in a}


def _revisit_outcomes(path, worlds):
    from experiments import memory_world, feedback_batch

    records = {}
    for row in _load_jsonl(path):
        if row["policy"] == SCRIPT_POLICY:
            continue
        key = tuple(row["key"])
        records.setdefault((row["policy"], key[1]), {})[key] = _get_revisit_score().replay_row(
            row, key, worlds[key], env_cls=memory_world.MemoryEnv, fb_mod=feedback_batch
        )
    return records


def score_directory(
    root: Path | str,
    *,
    revisit_seed: int = REVISIT_SEED,
    revisit_n: int = REVISIT_N,
    revisit_delays: Sequence[int] = REVISIT_DELAYS,
    memory_seeds: Sequence[int] = MEMORY_SEEDS,
    memory_delays: Sequence[int] = MEMORY_DELAYS,
    memory_orders: Sequence[int] = MEMORY_ORDERS,
    memory_goals: Sequence[int] = MEMORY_GOALS,
    memory_modes: Sequence[str] = MEMORY_MODES,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    revisit_score_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    memory_score_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    paired_counts_fn: Optional[
        Callable[[Mapping[Any, bool], Mapping[Any, bool]], Dict[str, int]]
    ] = None,
) -> Dict[str, Any]:
    """Score all four evaluation JSONL files in ``root`` and check gates."""
    root_path = Path(root)
    paths = {k: root_path / name for k, name in FILE_NAMES.items()}
    for key, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {key} file: {p}")

    rev_scorer = (
        _get_revisit_score().score_archive
        if revisit_score_fn is None
        else revisit_score_fn
    )
    mem_scorer = (
        _get_persistence_score().score_memory_rows
        if memory_score_fn is None
        else memory_score_fn
    )
    pair_fn = (
        _get_persistence_score()._paired_counts
        if paired_counts_fn is None
        else paired_counts_fn
    )

    sorted_delays = tuple(sorted(int(d) for d in revisit_delays))
    policies_list = [str(p) for p in expected_policies]

    script_check = check_script_rows_equal(
        paths["baseline_revisit"], paths["trained_revisit"]
    )

    base_rev = rev_scorer(
        paths["baseline_revisit"],
        seed=int(revisit_seed),
        n=int(revisit_n),
        delays=sorted_delays,
        policies=policies_list,
    )
    trn_rev = rev_scorer(
        paths["trained_revisit"],
        seed=int(revisit_seed),
        n=int(revisit_n),
        delays=sorted_delays,
        policies=policies_list,
    )

    base_mem = mem_scorer(
        _load_jsonl(paths["baseline_memory"]),
        expected_policies=policies_list,
        seeds=tuple(int(s) for s in memory_seeds),
        delays=tuple(int(d) for d in memory_delays),
        orders=tuple(int(o) for o in memory_orders),
        goals=tuple(int(g) for g in memory_goals),
        modes=tuple(str(m) for m in memory_modes),
        variant=MEMORY_VARIANT,
    )
    trn_mem = mem_scorer(
        _load_jsonl(paths["trained_memory"]),
        expected_policies=policies_list,
        seeds=tuple(int(s) for s in memory_seeds),
        delays=tuple(int(d) for d in memory_delays),
        orders=tuple(int(o) for o in memory_orders),
        goals=tuple(int(g) for g in memory_goals),
        modes=tuple(str(m) for m in memory_modes),
        variant=MEMORY_VARIANT,
    )

    from experiments import revisit_world

    worlds = dict(revisit_world.cases(revisit_seed, revisit_n, tuple(sorted_delays)))
    before = _revisit_outcomes(paths["baseline_revisit"], worlds)
    after = _revisit_outcomes(paths["trained_revisit"], worlds)
    paired_revisit = {
        p: {str(d): _pair_revisit(before.get((p, d), {}), after.get((p, d), {}))
            for d in sorted_delays}
        for p in policies_list
    }

    # Paired memory change counts (overall and per policy)
    paired_memory_overall = pair_fn(
        base_mem["episodes"], trn_mem["episodes"]
    )
    paired_memory_per_policy: Dict[str, Dict[str, int]] = {}
    for p in policies_list:
        b_pol = {k: v for k, v in base_mem["episodes"].items() if k[0] == p}
        t_pol = {k: v for k, v in trn_mem["episodes"].items() if k[0] == p}
        paired_memory_per_policy[p] = pair_fn(b_pol, t_pol)

    # Per-policy gates & revisit paired deltas
    revisit_gates: Dict[str, Any] = {}
    unseen_delay_report: Dict[str, Any] = {}
    memory_gates: Dict[str, Any] = {}
    all_policies_pass = True

    unseen_list = [d for d in sorted_delays if d in UNSEEN_DELAYS]

    for p in policies_list:
        label = f"{p}/{MODEL_VARIANT}"
        t_rev_gate = trn_rev["gates"]["per_policy"][p]
        b_rev_sum = base_rev["summaries"][label]
        t_rev_sum = trn_rev["summaries"][label]

        delay_gates: Dict[str, Any] = {}
        unseen_delays_p: Dict[str, Any] = {}
        p_rev_pass = bool(t_rev_gate["passed"])

        for d in sorted_delays:
            ds = str(d)
            base_rate = float(b_rev_sum["per_delay"][ds]["complete_strict_group_rate"])
            trn_rate = float(t_rev_sum["per_delay"][ds]["complete_strict_group_rate"])
            delta = trn_rate - base_rate
            gain_ok = delta >= REVISIT_GROUP_GAIN_MIN
            d_gate = dict(t_rev_gate["per_delay"][ds])
            d_gate["baseline_complete_strict_group_rate"] = base_rate
            d_gate["delta_vs_baseline"] = delta
            d_gate["gain_vs_baseline_passed"] = gain_ok
            d_gate["passed"] = bool(d_gate["passed"] and gain_ok)
            delay_gates[ds] = d_gate
            if not d_gate["passed"]:
                p_rev_pass = False
            if d in unseen_list:
                unseen_delays_p[ds] = d_gate

        revisit_gates[p] = {
            "passed": p_rev_pass,
            "per_delay": delay_gates,
        }
        unseen_delay_report[p] = unseen_delays_p

        # Memory gates
        b_mem_p = _extract_memory_policy_summary(base_mem, p)
        t_mem_p = _extract_memory_policy_summary(trn_mem, p)
        b_overall = _extract_memory_overall_rate(b_mem_p)
        t_overall = _extract_memory_overall_rate(t_mem_p)
        loss_vs_base = b_overall - t_overall

        t_modes = t_mem_p["by_mode"]
        mode_min_ok = all(
            float(t_modes[m]["success_rate"]) >= MEMORY_MODE_MIN for m in memory_modes
        )
        unsupported = int(t_mem_p["overall"]["unsupported"])
        complete_reads = sum(
            int(t_modes[m]["reads"]) for m in COMPLETE_MODES if m in t_modes
        )
        overall_ok = t_overall >= MEMORY_OVERALL_MIN
        loss_ok = loss_vs_base <= MEMORY_MAX_LOSS_VS_BASELINE
        p_mem_pass = bool(
            overall_ok
            and mode_min_ok
            and unsupported == 0
            and complete_reads == 0
            and loss_ok
        )
        memory_gates[p] = {
            "passed": p_mem_pass,
            "overall_success_rate": t_overall,
            "baseline_overall_success_rate": b_overall,
            "loss_vs_baseline": loss_vs_base,
            "overall_passed": overall_ok,
            "all_modes_ge_99_passed": mode_min_ok,
            "unsupported": unsupported,
            "complete_mode_reads": complete_reads,
            "loss_vs_baseline_passed": loss_ok,
        }

        if not (p_rev_pass and p_mem_pass):
            all_policies_pass = False

    overall_passed = bool(
        all_policies_pass
        and script_check["passed"]
        and trn_rev["gates"]["script_explore_perfect"]
        and trn_rev["gates"]["world_witness_bytes_equal"]
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "root": str(root_path),
        "script_rows_equal": script_check,
        "revisit": {
            "baseline": base_rev,
            "trained": trn_rev,
            "paired": paired_revisit,
        },
        "memory": {
            "baseline": {k: v for k, v in base_mem.items() if k != "episodes"},
            "trained": {k: v for k, v in trn_mem.items() if k != "episodes"},
            "paired_overall": paired_memory_overall,
            "paired_per_policy": paired_memory_per_policy,
        },
        "unseen_delays": unseen_delay_report,
        "gates": {
            "passed": overall_passed,
            "script_rows_equal": script_check["passed"],
            "script_explore_perfect": bool(trn_rev["gates"]["script_explore_perfect"]),
            "world_witness_bytes_equal": bool(
                trn_rev["gates"]["world_witness_bytes_equal"]
            ),
            "revisit_per_policy": revisit_gates,
            "memory_per_policy": memory_gates,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.investigate_eval",
        description=f"{EXPERIMENT_ID} paired evaluation and scoring.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run baseline and trained evaluation arms.")
    p_run.add_argument("--baseline", type=Path, required=True, help="Baseline J465 fit dir.")
    p_run.add_argument("--trained", type=Path, required=True, help="Trained investigate fit dir.")
    p_run.add_argument("--out", type=Path, required=True, help="New output directory.")

    p_score = sub.add_parser("score", help="Score evaluation JSONL directory.")
    p_score.add_argument("--root", type=Path, required=True, help="Directory with 4 JSONL files.")
    p_score.add_argument("--out", type=Path, required=True, help="New output JSON path.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        result = run_all(args.baseline, args.trained, args.out)
        print(f"wrote evaluation arms to {result['out_dir']} ({result['counts']})")
        return 0

    if args.command == "score":
        if args.out.exists():
            print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
            return 2
        report = score_directory(args.root)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f_out:
            json.dump(report, f_out, indent=2, sort_keys=False)
            f_out.write("\n")
        print(f"scored {args.root} -> {args.out} (gates_passed={report['gates']['passed']})")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
