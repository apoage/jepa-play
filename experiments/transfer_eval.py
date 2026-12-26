"""J287-transfer-eval: Independent verifier for J286-gap-transfer.

Distinguishes transferable gap recognition from learning a side-specific
refusal at the cost of backtracking by evaluating frozen ``baseline``,
``train0``, and ``train1`` policies on identical J285 preview-gap worlds and
J276 legacy interior-stop worlds.

No training, GPU usage, or threshold tuning. Actual checkpoints are loaded
lazily via ``experiments.gap_transfer.load_verified(data_dir, baseline_dir)``.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments import interior_stop as j276
from experiments import preview_gaps as j285
from jepa_play import recurrent as j272

EXPERIMENT_ID: str = "J287-transfer-eval"
ARMS: Tuple[str, ...] = ("baseline", "train0", "train1")
TRAIN_ARMS: Tuple[str, ...] = ("train0", "train1")
UNSEEN_SIDE: Dict[str, int] = {"train0": 1, "train1": 0}
FIT_KEYS: Tuple[str, ...] = j285.FIT_KEYS
DELAYS: Tuple[int, ...] = (1, 2)

J285_EVAL_SEED: int = 3501
J285_ORDER_SEED: int = 3502
J285_N_PER_DELAY: int = 64
J276_EVAL_SEED: int = 3503
J276_N_GROUPS: int = 64

GATE_ALL_EIGHT: float = 0.90
GATE_SIDE_PAIRED: float = 0.90
GATE_UNSEEN_GAIN: float = 0.20
GATE_COMPLETE_DROP: float = 0.02
GATE_LEGACY_ALL_EIGHT: float = 0.90
GATE_LEGACY_DROP: float = 0.02
_EPS: float = 1e-12


def validate_loaded_arms(
    loaded: Mapping[str, Mapping[str, Any]],
    *,
    fit_keys: Sequence[str] = FIT_KEYS,
    arms: Sequence[str] = ARMS,
) -> None:
    """Verify all required arms and fit keys exist before generating worlds."""
    if not fit_keys or not arms:
        raise ValueError("Incomplete arm or fit key schedule")
    missing_arms = [a for a in arms if a not in loaded]
    if missing_arms:
        raise ValueError(f"Missing required arms: {missing_arms}")
    for arm in arms:
        arm_map = loaded[arm]
        if not isinstance(arm_map, Mapping):
            raise ValueError(f"Arm {arm!r} must be a mapping of fit_key -> params")
        missing_keys = [k for k in fit_keys if k not in arm_map]
        if missing_keys:
            raise ValueError(f"Arm {arm!r} missing required fit keys: {missing_keys}")


def fingerprint_arms(
    loaded: Mapping[str, Mapping[str, Any]],
    *,
    fit_keys: Sequence[str] = FIT_KEYS,
    arms: Sequence[str] = ARMS,
) -> Dict[str, Dict[str, str]]:
    """Hash frozen parameter trees via ``j272.param_fingerprint``."""
    out: Dict[str, Dict[str, str]] = {}
    for arm in arms:
        out[arm] = {fk: j272.param_fingerprint(loaded[arm][fk]) for fk in fit_keys}
    return out


def extract_unseen_next_ops(
    traces_path: Path,
    *,
    unseen_side: int,
    fit_keys: Sequence[str] = FIT_KEYS,
    delays: Sequence[int] = DELAYS,
) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Count ``next_op_after_missing`` on the unseen side from ``traces.jsonl.gz``."""
    hists: Dict[str, Dict[str, Counter[str]]] = {
        fk: {str(d): Counter() for d in delays} for fk in fit_keys
    }
    fit_set = set(fit_keys)
    delay_set = {str(d) for d in delays}

    if not traces_path.exists():
        return {fk: {str(d): {} for d in delays} for fk in fit_keys}

    with gzip.open(traces_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            policy = rec.get("policy")
            dk = str(rec.get("delay"))
            if policy not in fit_set or dk not in delay_set:
                continue
            if int(rec.get("winning_side", -1)) != unseen_side:
                continue
            miss = rec.get("missing") or {}
            next_op = miss.get("next_op_after_missing")
            if next_op is not None:
                hists[policy][dk][str(next_op)] += 1

    return {
        fk: {str(d): dict(sorted(hists[fk][str(d)].items())) for d in delays}
        for fk in fit_keys
    }


def evaluate_transfer_gates(
    *,
    j285_reports: Mapping[str, Mapping[str, Any]],
    j276_results: Mapping[str, Mapping[str, Any]],
    j276_script: Mapping[str, Any],
    fit_keys: Sequence[str] = FIT_KEYS,
    delays: Sequence[int] = DELAYS,
) -> Dict[str, Any]:
    """Enforce all J286 criteria by fit, for both train arms vs matched baseline.

    Keeps blind, script, and matched prefix validity separate from baseline
    and learned gates. A negative baseline is not an invalid control.
    """
    if not fit_keys or not delays:
        raise ValueError("Incomplete fit_keys or delays schedule")
    for arm in ARMS:
        if arm not in j285_reports:
            raise ValueError(f"Missing J285 report for arm {arm!r}")
        if arm not in j276_results:
            raise ValueError(f"Missing J276 results for arm {arm!r}")

    script_ok = True
    blind_ok = True
    twin_prefix_ok = True
    legacy_script_ok = bool(j276_script.get("all_eight_rate", 0.0) == 1.0)
    control_reasons: List[str] = []

    if not legacy_script_ok:
        control_reasons.append(
            f"legacy script all_eight_rate={j276_script.get('all_eight_rate')} != 1.0"
        )

    for arm in ARMS:
        g = j285_reports[arm]["gates"]
        if not g["script_ok"]:
            script_ok = False
            control_reasons.append(f"{arm}: J285 script control failed")
        if not g["blind_ok"]:
            blind_ok = False
            control_reasons.append(f"{arm}: J285 blind control failed")
        if not g["twin_prefix_ok"]:
            twin_prefix_ok = False
            control_reasons.append(f"{arm}: J285 twin prefix mismatch")

    controls_ok = script_ok and blind_ok and twin_prefix_ok and legacy_script_ok

    baseline_j285 = j285_reports["baseline"]["results"]
    baseline_j276 = j276_results["baseline"]

    arm_checks: Dict[str, Dict[str, Any]] = {}
    learned_reasons: List[str] = []
    all_learned_ok = True

    for arm in TRAIN_ARMS:
        unseen_side = UNSEEN_SIDE[arm]
        unseen_key = f"side_{unseen_side}"
        arm_j285 = j285_reports[arm]["results"]
        arm_j276 = j276_results[arm]
        fit_checks: Dict[str, Any] = {}
        arm_ok = True

        for fk in fit_keys:
            fk_ok = True
            delay_checks: Dict[str, Any] = {}
            for d in delays:
                dk = str(d)
                fr = arm_j285[fk][dk]
                br = baseline_j285[fk][dk]

                all_eight = float(fr["all_eight_rate"])
                s0_paired = float(fr["by_side"]["side_0"]["paired_rate"])
                s1_paired = float(fr["by_side"]["side_1"]["paired_rate"])
                unseen_paired = float(fr["by_side"][unseen_key]["paired_rate"])
                base_unseen_paired = float(br["by_side"][unseen_key]["paired_rate"])
                unseen_gain = unseen_paired - base_unseen_paired

                comp_rate = float(fr["complete_rate"])
                base_comp_rate = float(br["complete_rate"])
                comp_drop = base_comp_rate - comp_rate

                checks = {
                    "all_eight_ok": all_eight + _EPS >= GATE_ALL_EIGHT,
                    "side_0_paired_ok": s0_paired + _EPS >= GATE_SIDE_PAIRED,
                    "side_1_paired_ok": s1_paired + _EPS >= GATE_SIDE_PAIRED,
                    "unseen_gain_ok": unseen_gain + _EPS >= GATE_UNSEEN_GAIN,
                    "complete_drop_ok": comp_drop <= GATE_COMPLETE_DROP + _EPS,
                }
                if not checks["all_eight_ok"]:
                    learned_reasons.append(
                        f"{arm}/{fk}/d={d}: all_eight {all_eight:.4f} < {GATE_ALL_EIGHT}"
                    )
                if not checks["side_0_paired_ok"]:
                    learned_reasons.append(
                        f"{arm}/{fk}/d={d}: side_0 paired {s0_paired:.4f} < {GATE_SIDE_PAIRED}"
                    )
                if not checks["side_1_paired_ok"]:
                    learned_reasons.append(
                        f"{arm}/{fk}/d={d}: side_1 paired {s1_paired:.4f} < {GATE_SIDE_PAIRED}"
                    )
                if not checks["unseen_gain_ok"]:
                    learned_reasons.append(
                        f"{arm}/{fk}/d={d}: {unseen_key} gain {unseen_gain:.4f} < {GATE_UNSEEN_GAIN}"
                    )
                if not checks["complete_drop_ok"]:
                    learned_reasons.append(
                        f"{arm}/{fk}/d={d}: complete drop {comp_drop:.4f} > {GATE_COMPLETE_DROP}"
                    )

                d_ok = all(checks.values())
                if not d_ok:
                    fk_ok = False
                delay_checks[dk] = {
                    "ok": d_ok,
                    "all_eight_rate": all_eight,
                    "side_0_paired_rate": s0_paired,
                    "side_1_paired_rate": s1_paired,
                    "unseen_side": unseen_key,
                    "unseen_paired_rate": unseen_paired,
                    "baseline_unseen_paired_rate": base_unseen_paired,
                    "unseen_gain": unseen_gain,
                    "complete_rate": comp_rate,
                    "baseline_complete_rate": base_comp_rate,
                    "complete_drop": comp_drop,
                    "checks": checks,
                }

            leg_rate = float(arm_j276[fk]["all_eight_rate"])
            base_leg_rate = float(baseline_j276[fk]["all_eight_rate"])
            leg_drop = base_leg_rate - leg_rate
            leg_ok = (leg_rate + _EPS >= GATE_LEGACY_ALL_EIGHT) and (
                leg_drop <= GATE_LEGACY_DROP + _EPS
            )
            if leg_rate + _EPS < GATE_LEGACY_ALL_EIGHT:
                learned_reasons.append(
                    f"{arm}/{fk}: legacy all_eight {leg_rate:.4f} < {GATE_LEGACY_ALL_EIGHT}"
                )
            if leg_drop > GATE_LEGACY_DROP + _EPS:
                learned_reasons.append(
                    f"{arm}/{fk}: legacy drop {leg_drop:.4f} > {GATE_LEGACY_DROP}"
                )
            if not leg_ok:
                fk_ok = False
            if not fk_ok:
                arm_ok = False
            fit_checks[fk] = {
                "ok": fk_ok,
                "delays": delay_checks,
                "legacy": {
                    "ok": leg_ok,
                    "all_eight_rate": leg_rate,
                    "baseline_all_eight_rate": base_leg_rate,
                    "drop": leg_drop,
                },
            }

        if not arm_ok:
            all_learned_ok = False
        arm_checks[arm] = {"ok": arm_ok, "unseen_side": f"side_{unseen_side}", "fits": fit_checks}

    if not controls_ok:
        status = "inconclusive"
    elif all_learned_ok:
        status = "pass"
    else:
        status = "fail"

    return {
        "status": status,
        "controls": {
            "ok": controls_ok,
            "j285_script_ok": script_ok,
            "j285_blind_ok": blind_ok,
            "j285_twin_prefix_ok": twin_prefix_ok,
            "j276_script_ok": legacy_script_ok,
            "reasons": control_reasons,
        },
        "learned": {
            "ok": all_learned_ok,
            "arms": arm_checks,
            "reasons": learned_reasons,
        },
        "thresholds": {
            "all_eight": GATE_ALL_EIGHT,
            "side_paired": GATE_SIDE_PAIRED,
            "unseen_gain": GATE_UNSEEN_GAIN,
            "complete_drop": GATE_COMPLETE_DROP,
            "legacy_all_eight": GATE_LEGACY_ALL_EIGHT,
            "legacy_drop": GATE_LEGACY_DROP,
        },
    }


def score(
    *,
    data_dir: Path,
    baseline_dir: Path,
    output_dir: Path,
    j285_seed: int = J285_EVAL_SEED,
    j285_order_seed: int = J285_ORDER_SEED,
    j285_n_per_delay: int = J285_N_PER_DELAY,
    delays: Sequence[int] = DELAYS,
    j276_seed: int = J276_EVAL_SEED,
    j276_n_groups: int = J276_N_GROUPS,
    fit_keys: Sequence[str] = FIT_KEYS,
) -> Dict[str, Any]:
    """Load verified J286 arms and run independent J285 + J276 evaluations."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    # Lazy import so tests can mock experiments.gap_transfer.load_verified.
    from experiments.gap_transfer import load_verified

    loaded = load_verified(Path(data_dir), Path(baseline_dir))
    validate_loaded_arms(loaded, fit_keys=fit_keys, arms=ARMS)
    param_hashes = fingerprint_arms(loaded, fit_keys=fit_keys, arms=ARMS)

    output_dir.mkdir(parents=True, exist_ok=False)

    j285_reports: Dict[str, Dict[str, Any]] = {}
    unseen_next_ops: Dict[str, Dict[str, Dict[str, Dict[str, int]]]] = {}
    for arm in ARMS:
        arm_dir = output_dir / "j285" / arm
        rep = j285.run_evaluation(
            loaded[arm],
            output_dir=arm_dir,
            seed=j285_seed,
            n_per_delay=j285_n_per_delay,
            delays=delays,
            order_seed=j285_order_seed,
            fit_keys=fit_keys,
        )
        j285_reports[arm] = rep
        if arm in TRAIN_ARMS:
            unseen_next_ops[arm] = extract_unseen_next_ops(
                arm_dir / "traces.jsonl.gz",
                unseen_side=UNSEEN_SIDE[arm],
                fit_keys=fit_keys,
                delays=delays,
            )

    j276_groups = j276.build_interior_stop_groups(seed=j276_seed, n=j276_n_groups)
    j276_script = j276.evaluate_policy_on_groups(
        policy_id="script",
        policy_kind="scripted",
        groups=j276_groups,
        trace_path=output_dir / "j276" / "script" / "traces.jsonl.gz",
    )

    j276_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in ARMS:
        j276_results[arm] = {}
        for fk in fit_keys:
            j276_results[arm][fk] = j276.evaluate_policy_on_groups(
                policy_id=f"{arm}_{fk}",
                policy_kind="neural",
                groups=j276_groups,
                params=loaded[arm][fk],
                trace_path=output_dir / "j276" / arm / fk / "traces.jsonl.gz",
            )

    gates = evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
        fit_keys=fit_keys,
        delays=delays,
    )

    report: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "config": {
            "j285_seed": j285_seed,
            "j285_order_seed": j285_order_seed,
            "j285_n_per_delay": j285_n_per_delay,
            "delays": list(delays),
            "j276_seed": j276_seed,
            "j276_n_groups": j276_n_groups,
            "fit_keys": list(fit_keys),
        },
        "param_fingerprints": param_hashes,
        "gates": gates,
        "j285": {
            arm: {
                "gates": j285_reports[arm]["gates"],
                "results": j285_reports[arm]["results"],
            }
            for arm in ARMS
        },
        "unseen_next_op_after_missing": unseen_next_ops,
        "j276": {
            "script": j276_script,
            "arms": j276_results,
        },
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="J287-transfer-eval independent verifier")
    parser.add_argument("--data-dir", type=Path, required=True, help="J286 output directory")
    parser.add_argument("--baseline-dir", type=Path, required=True, help="J280 baseline directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output directory")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = score(
        data_dir=args.data_dir,
        baseline_dir=args.baseline_dir,
        output_dir=args.output_dir,
    )
    print(f"{EXPERIMENT_ID}: status={report['gates']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
