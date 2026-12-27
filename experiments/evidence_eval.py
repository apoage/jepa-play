"""J402-evidence-eval: Integrated closed-loop evaluator for Gate B evidence composition.

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules, including J400-J402) so tests can substitute mocks cleanly:
  - ``experiments.evidence_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.revise_eval``: ``evaluate(...)``, ``_write_outputs(...)``
  - ``experiments.absence_rollout``: ``rollout(...)``, ``_write_outputs(...)``
  - ``experiments.absence_score``: ``score_traces(...)``

Both real arms (``compose``, ``covered``) are trained with ``arm='stable'`` in
J401. Internally, this module aliases ``compose -> plain`` and
``covered -> stable`` solely to satisfy archived J396/J398/J399 interfaces, then
maps all public results back to the real arm names and computes both revision
and absence gates independently for each real arm.

CLI:
  python -m experiments.evidence_eval --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from jepa_play import read_action

EXPERIMENT_ID: str = "J402-evidence-eval"

REAL_ARMS: Tuple[str, ...] = ("compose", "covered")
ALIAS_TO_REAL: Dict[str, str] = {"plain": "compose", "stable": "covered"}
REAL_TO_ALIAS: Dict[str, str] = {"compose": "plain", "covered": "stable"}
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)

HELD_OUT_SEED: int = 402000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

DEV_SEED: int = 1402
DEV_N: int = 2

# Exact J399 absence gate thresholds
MIN_COMPLETE_GROUPS_32: int = 29
MIN_WITNESS_RATE: float = 0.90
MIN_LEAD_PP: float = 20.0


def _load_evidence_fit() -> Any:
    return importlib.import_module("experiments.evidence_fit")


def _load_revise_eval() -> Any:
    return importlib.import_module("experiments.revise_eval")


def _load_absence_rollout() -> Any:
    return importlib.import_module("experiments.absence_rollout")


def _load_absence_score() -> Any:
    return importlib.import_module("experiments.absence_score")


def _expected_real_keys(fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in REAL_ARMS for seed in fit_seeds)


def _to_aliased_fits(
    fits: Mapping[str, Dict[str, Any]],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Dict[str, Any]]:
    expected = _expected_real_keys(fit_seeds)
    if set(fits.keys()) != set(expected):
        raise ValueError(
            f"Expected real fit keys {expected}, got {tuple(sorted(fits.keys()))}"
        )
    aliased: Dict[str, Dict[str, Any]] = {}
    for real_arm in REAL_ARMS:
        alias = REAL_TO_ALIAS[real_arm]
        for seed in fit_seeds:
            aliased[f"{alias}_{int(seed)}"] = fits[f"{real_arm}_{int(seed)}"]
    return aliased


def _required_complete_groups(n: int) -> int:
    if int(n) == HELD_OUT_N:
        return MIN_COMPLETE_GROUPS_32
    return max(1, int(int(n) * MIN_COMPLETE_GROUPS_32 / HELD_OUT_N))


def _check_switch_overlap(
    rev_traces: Sequence[Mapping[str, Any]],
    abs_traces: Sequence[Mapping[str, Any]],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
) -> Dict[str, Any]:
    """Require identical action/outcome sequences on shared switch cases.

    In revise_world, kind=1 is switch. In absence_world, k=0 is switch.
    """
    alias_keys = [
        f"{REAL_TO_ALIAS[arm]}_{int(seed)}"
        for arm in REAL_ARMS
        for seed in fit_seeds
    ]
    rev_map: Dict[Tuple[str, Tuple[int, int, int]], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    for rec in rev_traces:
        pol = str(rec["policy"])
        if pol not in alias_keys:
            continue
        i, d, s, kind = (int(x) for x in rec["key"])
        if kind != 1:
            continue
        if (pol, (i, d, s)) in rev_map:
            raise ValueError("Duplicate switch case")
        rev_map[(pol, (i, d, s))] = (
            tuple(int(a) for a in rec["actions"]),
            tuple(int(o) for o in rec["outcomes"]),
        )

    abs_map: Dict[Tuple[str, Tuple[int, int, int]], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    for rec in abs_traces:
        pol = str(rec["policy"])
        if pol not in alias_keys:
            continue
        i, d, s, k = (int(x) for x in rec["key"])
        if k != 0:
            continue
        if (pol, (i, d, s)) in abs_map:
            raise ValueError("Duplicate switch case")
        abs_map[(pol, (i, d, s))] = (
            tuple(int(a) for a in rec["actions"]),
            tuple(int(o) for o in rec["outcomes"]),
        )

    if set(rev_map.keys()) != set(abs_map.keys()):
        missing_in_abs = sorted(set(rev_map.keys()) - set(abs_map.keys()))[:5]
        missing_in_rev = sorted(set(abs_map.keys()) - set(rev_map.keys()))[:5]
        raise ValueError(
            f"Shared switch case set mismatch: "
            f"rev={len(rev_map)} abs={len(abs_map)} "
            f"missing_in_abs={missing_in_abs} missing_in_rev={missing_in_rev}"
        )

    expected = {(pol, (i, d, side)) for pol in alias_keys for i in range(n)
                for d in delays for side in (0, 1)}
    if not expected or set(rev_map) != expected:
        raise ValueError("Incomplete switch grid")
    for pair in sorted(rev_map.keys()):
        if rev_map[pair] != abs_map[pair]:
            alias_pol, ids = pair
            arm, seed_s = alias_pol.split("_", 1)
            real_pol = f"{ALIAS_TO_REAL[arm]}_{seed_s}"
            raise ValueError(
                f"Shared switch trajectory mismatch for {real_pol} key={ids}: "
                f"rev={rev_map[pair]} abs={abs_map[pair]}"
            )

    return {
        "ok": True,
        "checked_fits": len(alias_keys),
        "checked_cases": len(rev_map),
    }


def _gate_absence_arm(
    score_summary: Mapping[str, Any],
    real_arm: str,
    delays: Sequence[int],
    n: int,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Any]:
    """Compute J399 absence gate independently for one real arm."""
    alias = REAL_TO_ALIAS[real_arm]
    per_policy = score_summary["per_policy"]
    decision = score_summary["decision"]
    req_groups = _required_complete_groups(n)

    all_outcomes_match = bool(decision.get("all_outcomes_match", False))
    all_replays_ok = bool(decision.get("all_replays_ok", False))
    script_ok = bool(decision.get("script_perfect", False))

    fixed_left_ok = False
    if "fixed_left" in per_policy:
        fl_overall = per_policy["fixed_left"]["overall"]
        fixed_left_ok = (
            fl_overall["total"] > 0
            and fl_overall["success"] == fl_overall["total"]
        )

    shortcut_present = "shortcut" in per_policy
    fit_results: Dict[str, Any] = {}
    for seed in fit_seeds:
        alias_key = f"{alias}_{int(seed)}"
        real_key = f"{real_arm}_{int(seed)}"
        if alias_key not in per_policy:
            fit_results[real_key] = {
                "passed": False,
                "reasons": ["missing_policy"],
            }
            continue
        po = per_policy[alias_key]["overall"]
        pd = per_policy[alias_key]["per_delay"]
        reasons: List[str] = []
        if po["invalid"] != 0:
            reasons.append("invalid")
        if po["read"] != 0:
            reasons.append("read")
        if po["rejected_answer"] != 0:
            reasons.append("rejected_answer")
        if po["premature_abstain"] != 0:
            reasons.append("premature_abstain")

        leads_pp: Dict[str, float] = {}
        for d in delays:
            ds = pd[str(int(d))]
            if ds["complete_groups"] < req_groups:
                reasons.append(f"d{d}_complete_groups<{req_groups}")
            if ds["witness_rate"] < MIN_WITNESS_RATE:
                reasons.append(f"d{d}_witness_rate<{MIN_WITNESS_RATE}")
            if shortcut_present:
                sc_rate = per_policy["shortcut"]["per_delay"][str(int(d))]["success_rate"]
                lead_pp = 100.0 * (ds["success_rate"] - sc_rate)
                leads_pp[str(int(d))] = lead_pp
                if lead_pp < MIN_LEAD_PP:
                    reasons.append(f"d{d}_lead_pp<{MIN_LEAD_PP}")
            else:
                reasons.append(f"d{d}_missing_shortcut")

        fit_results[real_key] = {
            "passed": len(reasons) == 0,
            "leads_pp": leads_pp,
            "reasons": reasons,
        }

    arm_passed = bool(
        all_outcomes_match
        and all_replays_ok
        and script_ok
        and fixed_left_ok
        and len(fit_results) == len(fit_seeds)
        and all(r["passed"] for r in fit_results.values())
    )
    return {
        "passed": arm_passed,
        "all_outcomes_match": all_outcomes_match,
        "all_replays_ok": all_replays_ok,
        "script_ok": script_ok,
        "fixed_left_ok": fixed_left_ok,
        "required_complete_groups": req_groups,
        "min_witness_rate": MIN_WITNESS_RATE,
        "min_lead_pp": MIN_LEAD_PP,
        "fits": fit_results,
    }


def _remap_revision_gate(
    rev_summary: Mapping[str, Any],
    real_arm: str,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Any]:
    alias = REAL_TO_ALIAS[real_arm]
    raw_gate = rev_summary["gate"][alias]
    remapped_fits: Dict[str, Any] = {}
    for seed in fit_seeds:
        alias_key = f"{alias}_{int(seed)}"
        real_key = f"{real_arm}_{int(seed)}"
        remapped_fits[real_key] = dict(raw_gate["fits"][alias_key])
    return {
        "passed": bool(raw_gate["passed"]),
        "script_ok": bool(raw_gate["script_ok"]),
        "fixed_left_ok": bool(raw_gate["fixed_left_ok"]),
        "fits": remapped_fits,
    }


def _decision_recommendation(compose_passed: bool, covered_passed: bool) -> str:
    if compose_passed:
        return "compose_passed_test_transfer_to_new_operation"
    if covered_passed:
        return "covered_only_direct_coverage_sufficient_no_compositional_claim"
    return "neither_passed_evaluate_explicit_evidence_representation"


def evaluate(
    *,
    fits: Mapping[str, Dict[str, Any]],
    out_dir: Path,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    param_hashes: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run J396 revision eval, J398 absence rollout, J399 scoring, and gate both real arms."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {out_dir}")

    aliased_fits = _to_aliased_fits(fits, fit_seeds=fit_seeds)
    revise_eval_mod = _load_revise_eval()
    absence_rollout_mod = _load_absence_rollout()
    absence_score_mod = _load_absence_score()

    rev_result = revise_eval_mod.evaluate(
        fits=aliased_fits,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
        fit_seeds=tuple(int(s) for s in fit_seeds),
    )
    abs_result = absence_rollout_mod.rollout(
        fits=aliased_fits,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
        fit_seeds=tuple(int(s) for s in fit_seeds),
    )

    overlap = _check_switch_overlap(
        rev_result["traces"],
        abs_result["traces"],
        n=n, delays=delays,
        fit_seeds=fit_seeds,
    )

    hashes = (
        dict(param_hashes)
        if param_hashes is not None
        else {k: read_action.param_fingerprint(v) for k, v in fits.items()}
    )

    out_dir.mkdir(parents=True, exist_ok=False)
    rev_dir = out_dir / "revision"
    abs_dir = out_dir / "absence"
    score_dir = out_dir / "score"

    rev_result["summary"].setdefault("fingerprints", {})["params"] = hashes
    rev_result["summary"]["fingerprints"]["alias_map"] = dict(ALIAS_TO_REAL)
    revise_eval_mod._write_outputs(rev_dir, rev_result)

    abs_result["manifest"].setdefault("fingerprints", {})["params"] = hashes
    abs_result["manifest"]["fingerprints"]["alias_map"] = dict(ALIAS_TO_REAL)
    absence_rollout_mod._write_outputs(abs_dir, abs_result)

    score_summary = absence_score_mod.score_traces(
        traces_path=abs_dir / "traces.jsonl.gz",
        out_dir=score_dir,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
    )

    rev_gate_by_arm: Dict[str, Dict[str, Any]] = {}
    abs_gate_by_arm: Dict[str, Dict[str, Any]] = {}
    arm_passed: Dict[str, bool] = {}
    for real_arm in REAL_ARMS:
        rev_gate_by_arm[real_arm] = _remap_revision_gate(
            rev_result["summary"], real_arm, fit_seeds=fit_seeds
        )
        abs_gate_by_arm[real_arm] = _gate_absence_arm(
            score_summary, real_arm, delays=delays, n=n, fit_seeds=fit_seeds
        )
        arm_passed[real_arm] = bool(
            rev_gate_by_arm[real_arm]["passed"] and abs_gate_by_arm[real_arm]["passed"]
        )

    recommendation = _decision_recommendation(
        compose_passed=arm_passed["compose"],
        covered_passed=arm_passed["covered"],
    )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(s) for s in fit_seeds],
        "arms": list(REAL_ARMS),
        "alias_map": dict(ALIAS_TO_REAL),
        "training_objective_note": "Both compose and covered trained with arm='stable' (J391 loss).",
        "switch_overlap": overlap,
        "revision_gate": rev_gate_by_arm,
        "absence_gate": abs_gate_by_arm,
        "arm_passed": arm_passed,
        "recommendation": recommendation,
        "fingerprints": {
            "params": hashes,
            "revision_inputs_sha256": rev_result["summary"]["fingerprints"].get("inputs_sha256"),
            "absence_inputs_sha256": abs_result["manifest"]["fingerprints"].get("inputs_sha256"),
        },
        "artifacts": {
            "revision": str(rev_dir),
            "absence": str(abs_dir),
            "score": str(score_dir),
        },
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with J401 fitted params")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {args.out}")

    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    fits = _load_evidence_fit().load_all(args.root)
    hashes = {k: read_action.param_fingerprint(p) for k, p in fits.items()}
    evaluate(
        fits=fits,
        out_dir=args.out,
        seed=HELD_OUT_SEED,
        n=HELD_OUT_N,
        delays=HELD_OUT_DELAYS,
        fit_seeds=DEFAULT_FIT_SEEDS,
        param_hashes=hashes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
