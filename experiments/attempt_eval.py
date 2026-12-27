"""J405-attempt-eval: Closed-loop evaluator for Gate B attempt representation.

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules, including J403-J405) so tests can substitute mocks cleanly:
  - ``experiments.attempt_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.evidence_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.evidence_eval``: ``evaluate(...)``

Reuses ``evidence_eval.evaluate`` twice through explicit adapters:
  1. Attempt archive (``out/attempt``): ``compose=identity``, ``covered=count``
  2. Baseline archive (``out/baseline``): ``compose=J401 compose``,
     ``covered=J401 covered`` (descriptive comparison)

CLI:
  python -m experiments.attempt_eval --root FIT_DIR --baseline J401_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from jepa_play import read_action

EXPERIMENT_ID: str = "J405-attempt-eval"

REAL_ARMS: Tuple[str, ...] = ("identity", "count")
BASELINE_ARMS: Tuple[str, ...] = ("compose", "covered")
REAL_TO_EVIDENCE_ALIAS: Dict[str, str] = {"identity": "compose", "count": "covered"}
EVIDENCE_ALIAS_TO_REAL: Dict[str, str] = {"compose": "identity", "covered": "count"}
# Underlying J396/J398/J399 alias inside evidence_eval: plain=compose, stable=covered
EVIDENCE_TO_RAW_ALIAS: Dict[str, str] = {"compose": "plain", "covered": "stable"}
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)

HELD_OUT_SEED: int = 405000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

MIN_IDENTITY_WITNESS_GAIN_PP: float = 10.0


def _load_attempt_fit() -> Any:
    return importlib.import_module("experiments.attempt_fit")


def _load_evidence_fit() -> Any:
    return importlib.import_module("experiments.evidence_fit")


def _load_evidence_eval() -> Any:
    return importlib.import_module("experiments.evidence_eval")


def _expected_keys(
    arms: Sequence[str],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in arms for seed in fit_seeds)


def _to_evidence_aliased_fits(
    fits: Mapping[str, Dict[str, Any]],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Dict[str, Any]]:
    expected = _expected_keys(REAL_ARMS, fit_seeds)
    if set(fits.keys()) != set(expected):
        raise ValueError(
            f"Expected attempt fit keys {expected}, got {tuple(sorted(fits.keys()))}"
        )
    aliased: Dict[str, Dict[str, Any]] = {}
    for real_arm in REAL_ARMS:
        ev_alias = REAL_TO_EVIDENCE_ALIAS[real_arm]
        for seed in fit_seeds:
            aliased[f"{ev_alias}_{int(seed)}"] = fits[f"{real_arm}_{int(seed)}"]
    return aliased


def _validate_baseline_fits(
    baseline_fits: Mapping[str, Dict[str, Any]],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Dict[str, Any]]:
    expected = _expected_keys(BASELINE_ARMS, fit_seeds)
    if set(baseline_fits.keys()) != set(expected):
        raise ValueError(
            f"Expected baseline fit keys {expected}, got {tuple(sorted(baseline_fits.keys()))}"
        )
    return dict(baseline_fits)


def _remap_gate_by_arm(
    gate_by_ev_arm: Mapping[str, Mapping[str, Any]],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Dict[str, Any]]:
    remapped: Dict[str, Dict[str, Any]] = {}
    for real_arm in REAL_ARMS:
        ev_arm = REAL_TO_EVIDENCE_ALIAS[real_arm]
        raw_gate = gate_by_ev_arm[ev_arm]
        remapped_fits: Dict[str, Any] = {}
        for seed in fit_seeds:
            ev_key = f"{ev_arm}_{int(seed)}"
            real_key = f"{real_arm}_{int(seed)}"
            remapped_fits[real_key] = dict(raw_gate["fits"][ev_key])
        entry = dict(raw_gate)
        entry["fits"] = remapped_fits
        remapped[real_arm] = entry
    return remapped


def _extract_witness_counts(score_summary, raw_policy_key):
    rows = score_summary["per_policy"][raw_policy_key]["per_delay"].values()
    hits = sum(row["witness_count"] for row in rows)
    total = sum(row["witness_total"] for row in rows)
    if not 0 <= hits <= total or total <= 0:
        raise ValueError("Invalid witness counts")
    return {"witnesses": hits, "witness_total": total, "witness_rate": hits / total}


def _extract_efficient_revision_total(rev_summary, raw_policy_key):
    rows = rev_summary["policies"][raw_policy_key]["by_delay"]
    if not rows:
        raise ValueError("Missing revision counts")
    return sum(row["efficient_success"] for row in rows.values())


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_decision(
    *,
    identity_passed: bool,
    count_passed: bool,
    witnesses: Mapping[str, Mapping[str, Any]],
    efficient_revision_totals: Mapping[str, Optional[int]],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    min_witness_gain_pp: float = MIN_IDENTITY_WITNESS_GAIN_PP,
) -> Dict[str, Any]:
    """Compute J405 decision and per-seed identity-specific benefit checks."""
    per_seed_checks: Dict[str, Any] = {}
    all_seeds_benefit = True

    for seed in fit_seeds:
        id_key = f"identity_{int(seed)}"
        ct_key = f"count_{int(seed)}"
        bl_key = f"baseline_compose_{int(seed)}"

        id_w = witnesses.get(id_key, {}).get("witness_rate")
        ct_w = witnesses.get(ct_key, {}).get("witness_rate")
        bl_w = witnesses.get(bl_key, {}).get("witness_rate")

        id_eff = efficient_revision_totals.get(id_key)
        ct_eff = efficient_revision_totals.get(ct_key)
        bl_eff = efficient_revision_totals.get(bl_key)

        gain_vs_count_pp = (
            100.0 * (float(id_w) - float(ct_w))
            if (id_w is not None and ct_w is not None)
            else None
        )
        gain_vs_baseline_pp = (
            100.0 * (float(id_w) - float(bl_w))
            if (id_w is not None and bl_w is not None)
            else None
        )
        eff_diff_vs_count = (
            int(id_eff) - int(ct_eff)
            if (id_eff is not None and ct_eff is not None)
            else None
        )
        eff_diff_vs_baseline = (
            int(id_eff) - int(bl_eff)
            if (id_eff is not None and bl_eff is not None)
            else None
        )

        reasons: List[str] = []
        if gain_vs_count_pp is None:
            reasons.append("missing_witness_vs_count")
        elif gain_vs_count_pp + 1e-12 < min_witness_gain_pp:
            reasons.append(f"witness_gain_vs_count_pp<{min_witness_gain_pp}")

        if gain_vs_baseline_pp is None:
            reasons.append("missing_witness_vs_baseline_compose")
        elif gain_vs_baseline_pp + 1e-12 < min_witness_gain_pp:
            reasons.append(f"witness_gain_vs_baseline_compose_pp<{min_witness_gain_pp}")

        if eff_diff_vs_count is None:
            reasons.append("missing_efficient_revision_vs_count")
        elif eff_diff_vs_count < 0:
            reasons.append("efficient_revision_drop_vs_count")

        if eff_diff_vs_baseline is None:
            reasons.append("missing_efficient_revision_vs_baseline_compose")
        elif eff_diff_vs_baseline < 0:
            reasons.append("efficient_revision_drop_vs_baseline_compose")

        seed_ok = len(reasons) == 0
        if not seed_ok:
            all_seeds_benefit = False

        per_seed_checks[str(int(seed))] = {
            "passed": seed_ok,
            "gain_vs_count_pp": gain_vs_count_pp,
            "gain_vs_baseline_compose_pp": gain_vs_baseline_pp,
            "eff_diff_vs_count": eff_diff_vs_count,
            "eff_diff_vs_baseline_compose": eff_diff_vs_baseline,
            "reasons": reasons,
        }

    identity_specific_benefit = bool(identity_passed and all_seeds_benefit)

    if identity_specific_benefit:
        recommendation = "identity_passed_with_specific_benefit"
    elif identity_passed and count_passed:
        recommendation = "both_passed_prefer_simpler_count"
    elif count_passed:
        recommendation = "count_only_passed_prefer_simpler"
    elif identity_passed:
        recommendation = "identity_passed_without_specific_benefit"
    else:
        recommendation = "both_failed_park_narrow_benchmark"

    return {
        "recommendation": recommendation,
        "identity_passed": bool(identity_passed),
        "count_passed": bool(count_passed),
        "identity_specific_benefit": identity_specific_benefit,
        "min_witness_gain_pp": float(min_witness_gain_pp),
        "per_seed": per_seed_checks,
    }


def evaluate(
    *,
    fits: Mapping[str, Dict[str, Any]],
    baseline_fits: Mapping[str, Dict[str, Any]],
    out_dir: Path,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    param_hashes: Optional[Mapping[str, str]] = None,
    baseline_param_hashes: Optional[Mapping[str, str]] = None,
    evidence_eval_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run evidence_eval twice (attempt and J401 baseline) and compute J405 decision."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {out_dir}")

    aliased_fits = _to_evidence_aliased_fits(fits, fit_seeds=fit_seeds)
    validated_baseline = _validate_baseline_fits(baseline_fits, fit_seeds=fit_seeds)

    hashes = (
        dict(param_hashes)
        if param_hashes is not None
        else {k: read_action.param_fingerprint(v) for k, v in fits.items()}
    )
    bl_hashes = (
        dict(baseline_param_hashes)
        if baseline_param_hashes is not None
        else {k: read_action.param_fingerprint(v) for k, v in validated_baseline.items()}
    )

    eval_fn = evidence_eval_fn if evidence_eval_fn is not None else _load_evidence_eval().evaluate

    out_dir.mkdir(parents=True, exist_ok=False)
    attempt_dir = out_dir / "attempt"
    baseline_dir = out_dir / "baseline"

    attempt_summary = eval_fn(
        fits=aliased_fits,
        out_dir=attempt_dir,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
        fit_seeds=tuple(int(s) for s in fit_seeds),
        param_hashes={
            f"{REAL_TO_EVIDENCE_ALIAS[arm]}_{int(s)}": hashes[f"{arm}_{int(s)}"]
            for arm in REAL_ARMS
            for s in fit_seeds
        },
    )
    baseline_summary = eval_fn(
        fits=validated_baseline,
        out_dir=baseline_dir,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
        fit_seeds=tuple(int(s) for s in fit_seeds),
        param_hashes=bl_hashes,
    )

    attempt_score = _read_json(attempt_dir / "score" / "summary.json")
    attempt_rev = _read_json(attempt_dir / "revision" / "summary.json")
    baseline_score = _read_json(baseline_dir / "score" / "summary.json")
    baseline_rev = _read_json(baseline_dir / "revision" / "summary.json")

    witnesses: Dict[str, Dict[str, Any]] = {}
    efficient_revision_totals: Dict[str, Optional[int]] = {}
    for seed_val in fit_seeds:
        s = int(seed_val)
        for real_arm in REAL_ARMS:
            ev_arm = REAL_TO_EVIDENCE_ALIAS[real_arm]
            raw_arm = EVIDENCE_TO_RAW_ALIAS[ev_arm]
            raw_key = f"{raw_arm}_{s}"
            out_key = f"{real_arm}_{s}"
            witnesses[out_key] = _extract_witness_counts(attempt_score, raw_key)
            efficient_revision_totals[out_key] = _extract_efficient_revision_total(
                attempt_rev, raw_key
            )
        for bl_arm in BASELINE_ARMS:
            raw_arm = EVIDENCE_TO_RAW_ALIAS[bl_arm]
            raw_key = f"{raw_arm}_{s}"
            out_key = f"baseline_{bl_arm}_{s}"
            witnesses[out_key] = _extract_witness_counts(baseline_score, raw_key)
            efficient_revision_totals[out_key] = _extract_efficient_revision_total(
                baseline_rev, raw_key
            )

    rev_gate = _remap_gate_by_arm(attempt_summary["revision_gate"], fit_seeds=fit_seeds)
    abs_gate = _remap_gate_by_arm(attempt_summary["absence_gate"], fit_seeds=fit_seeds)
    arm_passed = {
        real_arm: bool(
            rev_gate[real_arm]["passed"] and abs_gate[real_arm]["passed"]
        )
        for real_arm in REAL_ARMS
    }

    decision = compute_decision(
        identity_passed=arm_passed["identity"],
        count_passed=arm_passed["count"],
        witnesses=witnesses,
        efficient_revision_totals=efficient_revision_totals,
        fit_seeds=fit_seeds,
    )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(s) for s in fit_seeds],
        "arms": list(REAL_ARMS),
        "baseline_arms": list(BASELINE_ARMS),
        "alias_map": {
            "attempt": dict(EVIDENCE_ALIAS_TO_REAL),
            "baseline": {a: a for a in BASELINE_ARMS},
        },
        "revision_gate": rev_gate,
        "absence_gate": abs_gate,
        "arm_passed": arm_passed,
        "baseline_descriptive": {
            "revision_gate": baseline_summary.get("revision_gate"),
            "absence_gate": baseline_summary.get("absence_gate"),
            "arm_passed": baseline_summary.get("arm_passed"),
        },
        "witnesses": witnesses,
        "efficient_revision_totals": efficient_revision_totals,
        "decision": decision,
        "fingerprints": {
            "attempt_params": hashes,
            "baseline_params": bl_hashes,
        },
        "artifacts": {
            "attempt": str(attempt_dir),
            "baseline": str(baseline_dir),
        },
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with J404 fitted params")
    parser.add_argument("--baseline", type=Path, required=True, help="Directory with J401 baseline params")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {args.out}")

    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    fits = _load_attempt_fit().load_all(args.root)
    baseline_fits = _load_evidence_fit().load_all(args.baseline)
    hashes = {k: read_action.param_fingerprint(p) for k, p in fits.items()}
    bl_hashes = {k: read_action.param_fingerprint(p) for k, p in baseline_fits.items()}
    evaluate(
        fits=fits,
        baseline_fits=baseline_fits,
        out_dir=args.out,
        seed=HELD_OUT_SEED,
        n=HELD_OUT_N,
        delays=HELD_OUT_DELAYS,
        fit_seeds=DEFAULT_FIT_SEEDS,
        param_hashes=hashes,
        baseline_param_hashes=bl_hashes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
