"""J445-combination-eval: Evaluation and paired archive scorer for combination transfer.

Two CLI modes (mutually exclusive, both require ``--held-out`` and refuse overwrite):
  1. Evaluate one arm:
     ``python -m experiments.combination_eval --root DIR --arm mixed|separate --out NEW.jsonl --held-out``
     Loads ``combination_fit.load_all(root, arm)`` and runs ``feedback_transfer.run_eval``
     with ``arms=("feedback",)``, scripts ``("selective", "never", "eager")``,
     fresh ``composed_world.cases(445000, 32, (1, 2, 3))``, fixed ``d + 9`` budget,
     and all 8 modes.

  2. Score paired archives:
     ``python -m experiments.combination_eval --mixed PATH --separate PATH --report NEW.json --held-out``
     Strictly validates both ``feedback`` + scripts archives on the exact grid,
     checks script equality between archives, remaps mixed ``feedback`` -> ``aligned``
     and separate ``feedback`` -> ``control``, calls ``composed_score.score_rows(held_out=True)``,
     verifies the selective ceiling, and evaluates per-seed combination transfer gates.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import composed_score

EXPERIMENT_ID: str = "J445-combination-eval"
HELD_OUT_SEED: int = 445000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

ARMS: Tuple[str, ...] = ("mixed", "separate")
MODEL_ARM: str = "feedback"
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
SCRIPT_POLICY: str = "script"
SCRIPT_VARIANTS: Tuple[str, ...] = ("selective", "never", "eager")
MODES: Tuple[str, ...] = composed_score.MODES

SCRIPT_COMPARE_FIELDS: Tuple[str, ...] = (
    "actions",
    "outcomes",
    "terminated_by",
    "reads",
    "scans",
    "invalid",
    "at_goal",
)


def _get_combination_fit():
    from experiments import combination_fit

    return combination_fit


def _get_feedback_transfer():
    from experiments import feedback_transfer

    return feedback_transfer


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_eval_arm(
    *,
    root: Path | str,
    arm: str,
    out_path: Path | str,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    load_all_fn: Optional[Callable[[Path, str], Mapping[str, Any]]] = None,
    run_eval_fn: Optional[Callable[..., int]] = None,
) -> int:
    """Load one arm's checkpoints and run feedback-transfer evaluation on the held-out grid."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")
    out_file = Path(out_path)
    _refuse_overwrite(out_file)

    loader = _get_combination_fit().load_all if load_all_fn is None else load_all_fn
    runner = _get_feedback_transfer().run_eval if run_eval_fn is None else run_eval_fn

    policies = loader(Path(root), arm)
    return int(
        runner(
            policies,
            out_path=out_file,
            seed=int(seed),
            n=int(n),
            delays=tuple(int(d) for d in delays),
            arms=(MODEL_ARM,),
            script_variants=SCRIPT_VARIANTS,
            expected_policies=EXPECTED_POLICIES,
        )
    )


def _row_ident(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    key = row["key"]
    return (row["policy"], row["variant"], key[0], key[1], key[2], key[3])


def _split_and_validate_archive(
    rows: Iterable[Mapping[str, Any]],
    *,
    label: str,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    script_variants: Sequence[str] = SCRIPT_VARIANTS,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[Any, ...], Dict[str, Any]]]:
    """Validate that an archive contains exactly ``feedback`` model rows and script rows."""
    expected_model: set[Tuple[Any, ...]] = {
        (p, MODEL_ARM, i, d, s, m)
        for p in expected_policies
        for i in range(n)
        for d in delays
        for s in (0, 1)
        for m in MODES
    }
    expected_script: set[Tuple[Any, ...]] = {
        (SCRIPT_POLICY, sv, i, d, s, m)
        for sv in script_variants
        for i in range(n)
        for d in delays
        for s in (0, 1)
        for m in MODES
    }

    model_rows: List[Dict[str, Any]] = []
    script_by_id: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for row in rows:
        ident = _row_ident(row)
        key = row["key"]
        if any(type(x) is not int for x in key[:3]):
            raise ValueError(f"{label}: non-int key component in {ident}")
        if ident in expected_model:
            expected_model.remove(ident)
            model_rows.append(dict(row))
        elif ident in expected_script:
            expected_script.remove(ident)
            script_by_id[ident] = dict(row)
        else:
            raise ValueError(f"{label}: duplicate or unexpected row {ident}")

    if expected_model:
        raise ValueError(f"{label}: missing {len(expected_model)} model rows")
    if expected_script:
        raise ValueError(f"{label}: missing {len(expected_script)} script rows")

    return model_rows, script_by_id


def _verify_script_equality(
    mixed_scripts: Mapping[Tuple[Any, ...], Mapping[str, Any]],
    separate_scripts: Mapping[Tuple[Any, ...], Mapping[str, Any]],
) -> None:
    if set(mixed_scripts.keys()) != set(separate_scripts.keys()):
        raise ValueError("Script key sets differ between mixed and separate archives")
    for ident, m_row in mixed_scripts.items():
        s_row = separate_scripts[ident]
        for field in SCRIPT_COMPARE_FIELDS:
            mv = m_row.get(field)
            sv = s_row.get(field)
            if type(mv) is not type(sv) or mv != sv:
                raise ValueError(
                    f"Script mismatch for {ident} field {field!r}: {mv!r} != {sv!r}"
                )


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def _compute_per_delay_by_mode(
    rows: Iterable[Mapping[str, Any]],
) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    """Compute n, exact, prefix, and missed_reads counts per label -> delay -> mode."""
    buckets: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        label = f"{row['policy']}:{row['variant']}"
        sim = composed_score.simulate_case(row["key"], row["actions"])
        buckets[label][str(sim["d"])][sim["mode"]].append(sim)

    result: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for label in sorted(buckets.keys()):
        result[label] = {}
        for d_str in sorted(buckets[label].keys()):
            result[label][d_str] = {}
            for m in MODES:
                items = buckets[label][d_str].get(m, [])
                if not items:
                    continue
                n = len(items)
                exact = sum(1 for x in items if x["efficient"])
                prefix = sum(1 for x in items if x["has_prefix"])
                missed = sum(1 for x in items if x["missed_read"])
                result[label][d_str][m] = {
                    "n": n,
                    "exact": exact,
                    "exact_rate": _rate(exact, n),
                    "prefix": prefix,
                    "prefix_rate": _rate(prefix, n),
                    "missed_reads": missed,
                }
    return result


def score_archives(
    mixed_rows: Iterable[Mapping[str, Any]],
    separate_rows: Iterable[Mapping[str, Any]],
    *,
    held_out: bool = True,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
) -> Dict[str, Any]:
    """Validate paired mixed/separate archives, remap variants, score, and apply gates."""
    mixed_model, mixed_scripts = _split_and_validate_archive(
        mixed_rows, label="mixed", n=n, delays=delays
    )
    separate_model, separate_scripts = _split_and_validate_archive(
        separate_rows, label="separate", n=n, delays=delays
    )
    _verify_script_equality(mixed_scripts, separate_scripts)

    combined: List[Dict[str, Any]] = []
    for row in mixed_model:
        remapped = dict(row)
        remapped["variant"] = "aligned"
        combined.append(remapped)
    for row in separate_model:
        remapped = dict(row)
        remapped["variant"] = "control"
        combined.append(remapped)
    for ident in sorted(mixed_scripts.keys()):
        combined.append(dict(mixed_scripts[ident]))

    base_report = composed_score.score_rows(combined, held_out=held_out)
    if not base_report["selective_ceiling_ok"]:
        raise ValueError("Selective script failed the ceiling check")
    # The archived gate concerns a different comparison. Only reuse its metrics.
    base_report.pop("gates", None)
    base_report["variant_mapping"] = {"aligned": "mixed", "control": "separate"}
    per_delay_by_mode = _compute_per_delay_by_mode(combined)

    combination_gates: Dict[str, Any] = {}
    for policy in EXPECTED_POLICIES:
        mixed_label = f"{policy}:aligned"
        sep_label = f"{policy}:control"
        mixed_info = base_report["labels"][mixed_label]
        sep_info = base_report["labels"][sep_label]

        conflict_by_delay: Dict[str, float] = {}
        for d in sorted(delays):
            d_str = str(d)
            conflict_by_delay[d_str] = per_delay_by_mode[mixed_label][d_str]["conflict"][
                "exact_rate"
            ]
        conflict_each_delay_ok = bool(conflict_by_delay) and all(
            rate >= 0.90 for rate in conflict_by_delay.values()
        )

        mixed_conflict_exact = mixed_info["by_mode"]["conflict"]["efficient_rate"]
        sep_conflict_exact = sep_info["by_mode"]["conflict"]["efficient_rate"]
        conflict_gain = mixed_conflict_exact - sep_conflict_exact
        conflict_gain_ok = conflict_gain >= 0.20

        delay_complete_ok = bool(mixed_info["complete_groups_by_delay"]) and all(
            g["rate"] >= 0.95 for g in mixed_info["complete_groups_by_delay"].values()
        )
        offline_ok = mixed_info["offline"]["efficient_rate"] >= 0.99
        unsupported_ok = mixed_info["overall"]["unsupported"] == 0

        passed = (
            conflict_each_delay_ok
            and conflict_gain_ok
            and delay_complete_ok
            and offline_ok
            and unsupported_ok
        )

        if passed:
            diagnosis = "pass"
        else:
            clean_exact = mixed_info["by_mode"]["clean"]["efficient_rate"]
            absent_exact = mixed_info["by_mode"]["absent"]["efficient_rate"]
            if (
                not delay_complete_ok
                and clean_exact >= 0.95
                and absent_exact >= 0.95
                and mixed_conflict_exact < 0.50
            ):
                diagnosis = "evidence_verification"
            else:
                diagnosis = "localize_first_divergence"

        combination_gates[policy] = {
            "conflict_exact_by_delay": conflict_by_delay,
            "conflict_exact_ge_90_each_delay": conflict_each_delay_ok,
            "mixed_conflict_exact_pooled": mixed_conflict_exact,
            "separate_conflict_exact_pooled": sep_conflict_exact,
            "conflict_gain_vs_separate": conflict_gain,
            "conflict_gain_ge_20pp": conflict_gain_ok,
            "delay_complete_ge_95": delay_complete_ok,
            "offline_efficient_ge_99": offline_ok,
            "zero_unsupported": unsupported_ok,
            "pass": passed,
            "diagnosis": diagnosis,
        }

    selective_ok = base_report.get("selective_ceiling_ok")
    all_seeds_pass = bool(combination_gates) and all(
        g["pass"] for g in combination_gates.values()
    )

    return {
        "experiment": EXPERIMENT_ID,
        "held_out": held_out,
        "selective_ceiling_ok": selective_ok,
        "all_seeds_pass": all_seeds_pass,
        "combination_gates": combination_gates,
        "per_delay_by_mode": per_delay_by_mode,
        "composed_score": base_report,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.combination_eval",
        description=f"{EXPERIMENT_ID} evaluation and paired archive scorer.",
    )
    parser.add_argument("--root", type=Path, help="Fit directory for eval mode.")
    parser.add_argument("--arm", choices=ARMS, help="Arm to evaluate (mixed or separate).")
    parser.add_argument("--out", type=Path, help="New output JSONL file path for eval mode.")
    parser.add_argument("--mixed", type=Path, help="Mixed archive JSONL path for score mode.")
    parser.add_argument(
        "--separate", type=Path, help="Separate archive JSONL path for score mode."
    )
    parser.add_argument(
        "--report", type=Path, help="New output JSON report path for score mode."
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation/scoring on composed seed 445000, n=32, delays=(1,2,3).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    eval_mode = any(x is not None for x in (args.root, args.arm, args.out))
    score_mode = any(x is not None for x in (args.mixed, args.separate, args.report))
    if eval_mode == score_mode:
        parser.error("Specify either (--root, --arm, --out) or (--mixed, --separate, --report)")

    if eval_mode:
        if not (args.root and args.arm and args.out):
            parser.error("Eval mode requires --root, --arm, and --out")
        count = run_eval_arm(root=args.root, arm=args.arm, out_path=args.out)
        print(f"wrote {count} combination-eval ({args.arm}) rows to {args.out}")
        return 0

    if not (args.mixed and args.separate and args.report):
        parser.error("Score mode requires --mixed, --separate, and --report")
    _refuse_overwrite(args.report)
    mixed_rows = _load_jsonl(args.mixed)
    separate_rows = _load_jsonl(args.separate)
    report = score_archives(mixed_rows, separate_rows, held_out=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"wrote combination-eval report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
