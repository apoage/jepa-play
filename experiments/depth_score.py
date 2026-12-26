"""J344-depth-score: Independent scorer for J342/J343 depth-reuse experiment.

Evaluates mixed vs timing arms on both repeated (J339 double) and single (J313)
evaluations against frozen benefit, reliability, control, and integrity gates.
No fitting, checkpoint loading, or modifications to historical modules.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments import live_replay
from experiments import protection_score as ps
from experiments import revision_eval, revision_fit, revision_world
from experiments import transplant_score as ts
from jepa_play import read_action

EXPERIMENT_ID: str = "J344-depth-score"

ARMS: Tuple[str, ...] = ("mixed", "timing")
FIT_SEEDS: Tuple[int, ...] = revision_fit.FIT_SEEDS  # (2501, 2502, 2503)
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(342000, 342028))  # 28 seeds
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
NUM_TRAIN_EXAMPLES: int = 3072  # 1536 J313 + 1536 live_policy
FRESH_SEEDS: Tuple[int, ...] = tuple(range(342100, 342132))  # 32 seeds
DELAY_PAIRS: Tuple[Tuple[int, int], ...] = revision_eval.ALL_DELAY_PAIRS
DOUBLE_D1_VALUES: Tuple[int, ...] = live_replay.DEFAULT_D1_VALUES
DOUBLE_GOALS: Tuple[int, ...] = live_replay.DEFAULT_GOALS
DOUBLE_POLICIES: Tuple[str, ...] = live_replay.POLICIES
DOUBLE_PLASTIC_POLICIES: Tuple[str, ...] = live_replay.PLASTIC_POLICIES

# Frozen thresholds.
DOUBLE_ADVANTAGE_THRESHOLD: int = 39  # of 384 (3 fits * 2 d1 * 2 goals * 32 seeds)
SINGLE_RETENTION_MAX_LOSS: int = 12  # mixed >= timing - 12 of 576
SINGLE_MIN_GROUPS_PER_PAIR: int = 29  # of 32 per fit and delay pair
DOUBLE_THRESHOLD_RATIO: float = live_replay.THRESHOLD_RATIO  # 0.9 -> 116/128

DOUBLE_REFUSAL_SECOND_MODES: frozenset[str] = frozenset({"absent"})
SINGLE_REFUSAL_MODES: frozenset[str] = ps.REFUSAL_MODES


def _load_manifest(
    manifest_path: Path,
    *,
    arm: str,
    fit_seeds: Sequence[int],
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    train_delays: Sequence[int] = TRAIN_DELAYS,
    num_train_examples: int = NUM_TRAIN_EXAMPLES,
) -> Dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must be a JSON object: {manifest_path}")

    expected_modes = ["j313", arm]
    protocol: Dict[str, Any] = {
        "experiment": f"J343-{arm}",
        "extra_frozen_rows": None,
        "frozen": True,
        "project_h0": True,
        "epochs": revision_fit.DEFAULT_EPOCHS,
        "batch_size": revision_fit.DEFAULT_BATCH_SIZE,
        "lr": revision_fit.DEFAULT_LR,
        "train_seeds": [int(s) for s in train_seeds],
        "train_delays": [int(d) for d in train_delays],
        "train_modes": expected_modes,
        "fit_seeds": [int(fs) for fs in fit_seeds],
        "num_train_examples": int(num_train_examples),
        "total_params": read_action.TOTAL_PARAMS,
    }
    for k, v in protocol.items():
        if data.get(k) != v:
            raise ValueError(
                f"Invalid protocol field {k!r} in {manifest_path}: got {data.get(k)!r}, expected {v!r}"
            )

    keys = {str(int(seed)) for seed in fit_seeds}
    checkpoints = data.get("checkpoints", {})
    fits = data.get("fits", {})
    if set(checkpoints) != keys or set(fits) != keys:
        raise ValueError(f"Unexpected checkpoint/fit keys in {manifest_path}")

    batch_hash = data.get("batch_hash")
    if not isinstance(batch_hash, str) or re.fullmatch(r"[a-f0-9]{64}", batch_hash) is None:
        raise ValueError(f"Invalid or missing batch_hash in {manifest_path}")

    initial: Dict[str, str] = {}
    final: Dict[str, str] = {}
    for key in keys:
        entry = checkpoints[key]
        fit = fits[key]
        init_fp = entry.get("initial_fingerprint")
        fin_fp = entry.get("fingerprint")
        if (
            entry.get("fit_seed") != int(key)
            or fit.get("fit_seed") != int(key)
            or not all(isinstance(x, str) and x for x in (init_fp, fin_fp))
            or fit.get("initial_fingerprint") != init_fp
            or fit.get("final_fingerprint") != fin_fp
            or fit.get("frozen_rows_byte_equal") is not True
        ):
            raise ValueError(f"Invalid checkpoint provenance for {key} in {manifest_path}")
        initial[key] = init_fp
        final[key] = fin_fp

    return {
        "initial_fingerprint": initial,
        "final_fingerprints": final,
        "batch_hash": batch_hash,
    }


def _check_summary_fingerprints(
    summary_path: Path,
    *,
    fit_seeds: Sequence[int],
    manifest_final_fps: Mapping[str, str],
    include_authored: bool = False,
) -> Tuple[bool, bool]:
    """Return (fingerprints_unchanged, matches_manifest_before)."""
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json: {summary_path}")
    summary = ts._load_json(summary_path)
    fps = summary.get("fingerprints", {})
    if not isinstance(fps, Mapping):
        return False, False
    fp_before = fps.get("before", {})
    fp_after = fps.get("after", {})
    expected_keys = {str(int(fs)) for fs in fit_seeds}
    if include_authored:
        expected_keys.add("authored")
    unchanged = (
        fps.get("unchanged") is True
        and isinstance(fp_before, Mapping)
        and isinstance(fp_after, Mapping)
        and set(fp_before.keys()) == expected_keys
        and set(fp_after.keys()) == expected_keys
        and dict(fp_before) == dict(fp_after)
    )
    matches_manifest = isinstance(fp_before, Mapping) and all(
        fp_before.get(k) == v for k, v in manifest_final_fps.items()
    )
    return unchanged, matches_manifest


def _double_groups_and_modes(
    rows: Sequence[Mapping[str, Any]],
    *,
    fit_seeds: Sequence[int],
    seeds: Sequence[int],
    d1_values: Sequence[int],
    goals: Sequence[int],
) -> Dict[str, Any]:
    """Compute per-(fit, seed, d1, goal) exact group map and mode/refusal totals."""
    fit_keys = {str(int(fs)): int(fs) for fs in fit_seeds}
    by_group: Dict[Tuple[int, int, int, int], List[bool]] = {}
    mode_totals: Dict[str, Dict[str, int]] = {
        m: {"episodes": 0, "exact": 0, "abstain": 0, "unsupported": 0}
        for m in live_replay.SECOND_MODES
    }
    missing_evidence_refusals = 0
    missing_evidence_total = 0
    over_refusals = 0

    for row in rows:
        policy = str(row["policy"])
        if policy not in fit_keys:
            continue
        fs_int = fit_keys[policy]
        seed = int(row["seed"])
        d1 = int(row["d1"])
        goal = int(row["goal"])
        order = int(row["order"])
        first = str(row["first"])
        second = str(row["second"])
        actions = row["actions"]
        ref = live_replay.expected_actions(d1, goal, order, first, second)
        is_exact = actions == ref
        is_abstain = actions[-1] == live_replay.ABSTAIN
        is_unsupported = (not is_exact) and (live_replay.ANSWER in actions)

        by_group.setdefault((fs_int, seed, d1, goal), []).append(is_exact)

        mt = mode_totals[second]
        mt["episodes"] += 1
        if is_exact:
            mt["exact"] += 1
        if is_abstain:
            mt["abstain"] += 1
        if is_unsupported:
            mt["unsupported"] += 1

        if second in DOUBLE_REFUSAL_SECOND_MODES:
            missing_evidence_total += 1
            if is_abstain:
                missing_evidence_refusals += 1
        elif is_abstain:
            over_refusals += 1

    fit_groups: Dict[Tuple[int, int, int, int], bool] = {}
    cases_per_group = (
        len(live_replay.ORDERS)
        * len(live_replay.KEY_ORDERS)
        * len(live_replay.FIRST_MODES)
        * len(live_replay.SECOND_MODES)
    )
    for fs in fit_seeds:
        fs_int = int(fs)
        for seed in seeds:
            for d1 in d1_values:
                for goal in goals:
                    flags = by_group.get((fs_int, int(seed), int(d1), int(goal)), [])
                    fit_groups[(fs_int, int(seed), int(d1), int(goal))] = (
                        len(flags) == cases_per_group and all(flags)
                    )

    return {
        "fit_groups": fit_groups,
        "mode_totals": mode_totals,
        "missing_evidence_total": missing_evidence_total,
        "missing_evidence_refusals": missing_evidence_refusals,
        "over_refusals": over_refusals,
    }


def _single_mode_refusal_totals(
    arm_dir: Path,
    *,
    fit_seeds: Sequence[int],
) -> Dict[str, Any]:
    """Compute per-mode totals and missing-evidence vs over-refusal counts for single eval."""
    records = ts._load_traces(arm_dir / "traces.jsonl")
    fit_policy_set = {f"fit_{int(fs)}" for fs in fit_seeds}
    mode_totals: Dict[str, Dict[str, int]] = {
        m: {"episodes": 0, "exact": 0, "abstain": 0, "unsupported": 0}
        for m in revision_fit.MODES
    }
    missing_evidence_total = 0
    missing_evidence_refusals = 0
    over_refusals = 0

    for rec in records:
        if str(rec.get("policy", "")) not in fit_policy_set:
            continue
        d1 = int(rec["d1"])
        d2 = int(rec["d2"])
        order = int(rec["order"])
        goal = int(rec["goal"])
        mode = str(rec["mode"])
        actions = tuple(int(a) for a in rec["actions"])
        ref = tuple(int(a) for a in revision_world.demo_actions(d1, d2, order, goal, mode))
        is_exact = bool(rec.get("success") is True and actions == ref)
        is_abstain = rec.get("termination") == "ABSTAIN"
        is_unsupported = rec.get("unsupported") is True

        mt = mode_totals[mode]
        mt["episodes"] += 1
        if is_exact:
            mt["exact"] += 1
        if is_abstain:
            mt["abstain"] += 1
        if is_unsupported:
            mt["unsupported"] += 1

        if mode in SINGLE_REFUSAL_MODES:
            missing_evidence_total += 1
            if is_abstain:
                missing_evidence_refusals += 1
        elif is_abstain:
            over_refusals += 1

    return {
        "mode_totals": mode_totals,
        "missing_evidence_total": missing_evidence_total,
        "missing_evidence_refusals": missing_evidence_refusals,
        "over_refusals": over_refusals,
    }


def _paired_summary(
    mixed_groups: Mapping[Tuple[int, int, int, int], bool],
    timing_groups: Mapping[Tuple[int, int, int, int], bool],
    fit_seeds: Sequence[int],
) -> Dict[str, Any]:
    pooled = ts._paired_wins_losses(mixed_groups, timing_groups)
    per_fit: Dict[str, Dict[str, int]] = {}
    for fs in fit_seeds:
        fs_int = int(fs)
        m_sub = {k: v for k, v in mixed_groups.items() if k[0] == fs_int}
        t_sub = {k: v for k, v in timing_groups.items() if k[0] == fs_int}
        per_fit[f"fit_{fs_int}"] = ts._paired_wins_losses(m_sub, t_sub)
    return {"pooled": pooled, "per_fit": per_fit}


def score(
    root: Path | str,
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    train_delays: Sequence[int] = TRAIN_DELAYS,
    num_train_examples: int = NUM_TRAIN_EXAMPLES,
    expected_seeds: Sequence[int] = FRESH_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = DELAY_PAIRS,
    double_d1_values: Sequence[int] = DOUBLE_D1_VALUES,
    double_goals: Sequence[int] = DOUBLE_GOALS,
    double_policies: Sequence[str] = DOUBLE_POLICIES,
    double_advantage_threshold: int = DOUBLE_ADVANTAGE_THRESHOLD,
    single_retention_max_loss: int = SINGLE_RETENTION_MAX_LOSS,
    single_min_groups_per_pair: int = SINGLE_MIN_GROUPS_PER_PAIR,
    double_threshold_ratio: float = DOUBLE_THRESHOLD_RATIO,
) -> Dict[str, Any]:
    """Score a J342/J343 output root directory against frozen criteria."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Root directory not found: {base}")

    fits = tuple(int(fs) for fs in fit_seeds)
    seeds = tuple(int(s) for s in expected_seeds)
    pairs = tuple((int(d1), int(d2)) for d1, d2 in delay_pairs)
    d1_vals = tuple(int(d) for d in double_d1_values)
    goals = tuple(int(g) for g in double_goals)

    integrity_failures: List[str] = []
    control_failures: List[str] = []
    benefit_failures: List[str] = []
    reliability_failures: List[str] = []

    manifests: Dict[str, Dict[str, Any]] = {}
    double_reports: Dict[str, Dict[str, Any]] = {}
    double_extra: Dict[str, Dict[str, Any]] = {}
    single_reports: Dict[str, Dict[str, Any]] = {}
    single_metrics: Dict[str, Dict[str, Any]] = {}
    single_modes: Dict[str, Dict[str, Any]] = {}

    for arm in ARMS:
        manifest_path = base / arm / "manifest.json"
        double_dir = base / f"double-{arm}"
        single_dir = base / f"single-{arm}"

        manifests[arm] = _load_manifest(
            manifest_path,
            arm=arm,
            fit_seeds=fits,
            train_seeds=train_seeds,
            train_delays=train_delays,
            num_train_examples=num_train_examples,
        )

        # Double (J339 repeated) evaluation via live_replay.
        double_traces = double_dir / "traces.jsonl"
        if not double_traces.is_file():
            raise FileNotFoundError(f"Missing double traces.jsonl: {double_traces}")
        double_rows = live_replay.load_jsonl(double_traces)
        double_reports[arm] = live_replay.replay_traces(
            double_rows,
            policies=double_policies,
            seeds=seeds,
            d1_values=d1_vals,
            goals=goals,
            threshold_ratio=double_threshold_ratio,
        )
        double_extra[arm] = _double_groups_and_modes(
            double_rows,
            fit_seeds=fits,
            seeds=seeds,
            d1_values=d1_vals,
            goals=goals,
        )

        d_unchanged, d_match = _check_summary_fingerprints(
            double_dir / "summary.json",
            include_authored="authored" in double_policies,
            fit_seeds=fits,
            manifest_final_fps=manifests[arm]["final_fingerprints"],
        )
        if not d_unchanged:
            integrity_failures.append(f"{arm}:double:fingerprints_changed")
        if not d_match:
            integrity_failures.append(f"{arm}:double:final_fingerprint_mismatch_manifest")

        # Single (J313) evaluation via transplant_score + protection_score replay.
        single_reports[arm] = ts._score_arm(
            single_dir,
            fit_seeds=fits,
            delay_pairs=pairs,
            expected_seeds=seeds,
            demo_actions_fn=revision_world.demo_actions,
        )
        single_metrics[arm] = ps._extract_episode_metrics(
            single_dir,
            fit_seeds=fits,
            demo_actions_fn=revision_world.demo_actions,
        )
        single_modes[arm] = _single_mode_refusal_totals(single_dir, fit_seeds=fits)

        s_unchanged, s_match = _check_summary_fingerprints(
            single_dir / "summary.json",
            fit_seeds=fits,
            manifest_final_fps=manifests[arm]["final_fingerprints"],
        )
        if not s_unchanged:
            integrity_failures.append(f"{arm}:single:fingerprints_changed")
        if not s_match:
            integrity_failures.append(f"{arm}:single:final_fingerprint_mismatch_manifest")

        # Controls for both arms.
        d_gates = double_reports[arm]["gates"]
        if not d_gates["reference_pass"]:
            control_failures.append(f"{arm}:double:reference_failed")
        if not d_gates["ignore_zero_groups"]:
            control_failures.append(f"{arm}:double:ignore_nonzero_groups")
        if not d_gates["always_zero_groups"]:
            control_failures.append(f"{arm}:double:always_nonzero_groups")

        s_res = single_reports[arm]
        if (
            s_res["script_exact_groups"] != s_res["script_total_groups"]
            or s_res["script_unsupported"] != 0
        ):
            control_failures.append(
                f"{arm}:single:script_not_perfect="
                f"{s_res['script_exact_groups']}/{s_res['script_total_groups']}"
            )
        if s_res["keep_initial_exact_groups"] != 0:
            control_failures.append(
                f"{arm}:single:keep_initial_exact_groups={s_res['keep_initial_exact_groups']}"
            )

    # Cross-arm integrity: matching initial fingerprint, distinct batch hashes.
    if json.dumps(manifests["mixed"]["initial_fingerprint"], sort_keys=True) != json.dumps(
        manifests["timing"]["initial_fingerprint"], sort_keys=True
    ):
        integrity_failures.append("initial_fingerprint_mismatch_across_arms")
    if manifests["mixed"]["batch_hash"] == manifests["timing"]["batch_hash"]:
        integrity_failures.append("batch_hash_not_distinct_across_arms")

    # Paired comparisons (mixed vs timing).
    double_paired = _paired_summary(
        double_extra["mixed"]["fit_groups"],
        double_extra["timing"]["fit_groups"],
        fits,
    )
    single_paired = _paired_summary(
        single_reports["mixed"]["_fit_groups"],
        single_reports["timing"]["_fit_groups"],
        fits,
    )

    # Pooled double unsupported / read errors across fit seeds.
    def _double_fit_totals(arm: str) -> Dict[str, int]:
        summary = double_reports[arm]["summary"]
        exact_groups = 0
        total_groups = 0
        unsupported = 0
        abs_read_errors = 0
        for fs in fits:
            s = summary[str(fs)]
            exact_groups += s["complete_groups"]
            total_groups += s["total_groups"]
            unsupported += s["unsupported_answers"]
            abs_read_errors += s["abs_read_errors"]
        return {
            "complete_groups": exact_groups,
            "total_groups": total_groups,
            "unsupported_answers": unsupported,
            "abs_read_errors": abs_read_errors,
        }

    double_totals = {arm: _double_fit_totals(arm) for arm in ARMS}

    # Benefit gate: mixed vs timing.
    if double_paired["pooled"]["delta"] < double_advantage_threshold:
        benefit_failures.append(
            f"double:delta={double_paired['pooled']['delta']}<{double_advantage_threshold}"
        )
    for fname, wl in double_paired["per_fit"].items():
        if wl["delta"] < 0:
            benefit_failures.append(f"double:{fname}:delta={wl['delta']}<0")
    if (
        double_totals["mixed"]["unsupported_answers"]
        >= double_totals["timing"]["unsupported_answers"]
    ):
        benefit_failures.append(
            f"double:mixed_unsupported={double_totals['mixed']['unsupported_answers']}"
            f">=timing_unsupported={double_totals['timing']['unsupported_answers']}"
        )
    if single_paired["pooled"]["delta"] < -single_retention_max_loss:
        benefit_failures.append(
            f"single:delta={single_paired['pooled']['delta']}<{-single_retention_max_loss}"
        )
    if single_reports["mixed"]["total_unsupported"] > single_reports["timing"]["total_unsupported"]:
        benefit_failures.append(
            f"single:mixed_unsupported={single_reports['mixed']['total_unsupported']}"
            f">timing_unsupported={single_reports['timing']['total_unsupported']}"
        )

    # Reliability gate: mixed arm independently.
    for fs in fits:
        key = str(fs)
        s = double_reports["mixed"]["summary"][key]
        thr = double_reports["mixed"]["threshold_groups"]
        if s["complete_groups"] < thr:
            reliability_failures.append(
                f"mixed:double:fit_{fs}:complete_groups={s['complete_groups']}<{thr}"
            )
        if s["unsupported_answers"] != 0:
            reliability_failures.append(
                f"mixed:double:fit_{fs}:unsupported_answers={s['unsupported_answers']}"
            )
        if s["abs_read_errors"] != 0:
            reliability_failures.append(
                f"mixed:double:fit_{fs}:abs_read_errors={s['abs_read_errors']}"
            )

    mixed_single = single_reports["mixed"]
    for fs in fits:
        pname = f"fit_{fs}"
        for d1, d2 in pairs:
            pk = ts._pair_key(d1, d2)
            cnt = mixed_single["per_fit_delay_exact"][pname][pk]
            if cnt < single_min_groups_per_pair:
                reliability_failures.append(
                    f"mixed:single:{pname}:{pk}:exact_groups={cnt}<{single_min_groups_per_pair}"
                )
    if mixed_single["total_unsupported"] != 0:
        reliability_failures.append(
            f"mixed:single:unsupported={mixed_single['total_unsupported']}"
        )
    if mixed_single["faulty_reads"] != 0:
        reliability_failures.append(f"mixed:single:faulty_reads={mixed_single['faulty_reads']}")

    integrity_ok = len(integrity_failures) == 0
    controls_ok = len(control_failures) == 0
    benefit_gate = integrity_ok and controls_ok and len(benefit_failures) == 0
    reliability_gate = integrity_ok and controls_ok and len(reliability_failures) == 0

    arms_out: Dict[str, Any] = {}
    for arm in ARMS:
        single_pub = {k: v for k, v in single_reports[arm].items() if not k.startswith("_")}
        single_pub.update(single_metrics[arm])
        single_pub["mode_totals"] = single_modes[arm]["mode_totals"]
        single_pub["refusals"] = {
            "missing_evidence_total": single_modes[arm]["missing_evidence_total"],
            "missing_evidence_refusals": single_modes[arm]["missing_evidence_refusals"],
            "over_refusals": single_modes[arm]["over_refusals"],
        }
        arms_out[arm] = {
            "batch_hash": manifests[arm]["batch_hash"],
            "double": {
                "totals": double_totals[arm],
                "threshold_groups": double_reports[arm]["threshold_groups"],
                "summary": double_reports[arm]["summary"],
                "gates": double_reports[arm]["gates"],
                "mode_totals": double_extra[arm]["mode_totals"],
                "refusals": {
                    "missing_evidence_total": double_extra[arm]["missing_evidence_total"],
                    "missing_evidence_refusals": double_extra[arm]["missing_evidence_refusals"],
                    "over_refusals": double_extra[arm]["over_refusals"],
                },
            },
            "single": single_pub,
        }

    return {
        "experiment_id": EXPERIMENT_ID,
        "root": str(base),
        "integrity_ok": integrity_ok,
        "controls_ok": controls_ok,
        "benefit_gate": benefit_gate,
        "reliability_gate": reliability_gate,
        "gate": benefit_gate and reliability_gate,
        "thresholds": {
            "double_advantage": int(double_advantage_threshold),
            "single_retention_max_loss": int(single_retention_max_loss),
            "single_min_groups_per_pair": int(single_min_groups_per_pair),
            "double_threshold_ratio": float(double_threshold_ratio),
        },
        "failures": {
            "integrity": integrity_failures,
            "controls": control_failures,
            "benefit": benefit_failures,
            "reliability": reliability_failures,
        },
        "paired": {
            "double_mixed_vs_timing": double_paired,
            "single_mixed_vs_timing": single_paired,
        },
        "arms": arms_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    result = score(args.root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
