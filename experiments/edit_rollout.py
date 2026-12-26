"""J305-edit-rollout: Independently measure fixed-size action edits in closed-loop rollout.

Evaluates calibrated rank-one action-row edits (from ``experiments.route_edit.calibrate``)
on frozen J295 models using ``memory_eval._run_episode`` (variant ``"main"``) and
``memory_integration.legacy``.

CLI:
    python -m experiments.edit_rollout --data-dir .data/j295/first --output .data/j304/first
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from jepa_play import read_action
from experiments import branch_env
from experiments import memory_eval
from experiments import memory_fit
from experiments import memory_integration
from experiments import memory_world

ARMS: Tuple[str, ...] = ("original", "linear", "constant", "reverse")
EVAL_SEEDS: Tuple[int, ...] = tuple(range(305000, 305032))  # 32 vector seeds
EVAL_DELAYS: Tuple[int, ...] = (1, 2, 3)
LEGACY_SEED: int = 305100
LEGACY_COUNT: int = 32
DECLARED_KEYS: frozenset[str] = frozenset({"wa", "ba"})
DECLARED_ROWS: Tuple[int, ...] = (branch_env.INSPECT_0, branch_env.INSPECT_1)

GATE_MIN_GROUPS_PER_FIT: int = 29
GATE_MIN_LEGACY_PER_FIT: int = 29
GATE_MIN_DELAY3_GAIN_VS_ORIG_PP: float = 10.0
GATE_MIN_DELAY3_GAIN_VS_CTRL_PP: float = 5.0
POOLED_DELAY3_DENOM: int = 96  # 3 fits * 32 groups


def param_fingerprint(params: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint over all parameter names, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for name in sorted(params.keys()):
        arr = np.asarray(params[name])
        h.update(name.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def verify_arm_edits(
    base_params: Mapping[str, Any],
    arms: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Verify original arm is unchanged and only declared rows of (wa, ba) differ."""
    missing = [a for a in ARMS if a not in arms]
    if missing:
        raise ValueError(f"Calibrated arms dict missing keys: {missing}")

    base_fp = param_fingerprint(base_params)
    orig_fp = param_fingerprint(arms["original"])
    if orig_fp != base_fp:
        raise ValueError(
            f"Original arm fingerprint mismatch: base={base_fp} vs original={orig_fp}"
        )

    base_keys = set(base_params.keys())
    arm_fingerprints: Dict[str, str] = {}
    changed_info: Dict[str, Dict[str, Any]] = {}

    for arm in ARMS:
        arm_params = arms[arm]
        if set(arm_params.keys()) != base_keys:
            raise ValueError(
                f"Arm {arm!r} parameter keys differ from base: "
                f"{sorted(set(arm_params.keys()) ^ base_keys)}"
            )
        arm_fp = param_fingerprint(arm_params)
        arm_fingerprints[arm] = arm_fp

        changed_keys: List[str] = []
        row_l2_diffs: Dict[str, float] = {}
        for k in sorted(base_keys):
            b = np.asarray(base_params[k])
            a = np.asarray(arm_params[k])
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(
                    f"Arm {arm!r} key {k!r} shape/dtype mismatch: "
                    f"{a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
                )
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Arm {arm!r} key {k!r} contains non-finite values")

            diff = a - b
            if np.any(diff != 0):
                if k not in DECLARED_KEYS:
                    raise ValueError(
                        f"Arm {arm!r} mutated undeclared parameter {k!r}"
                    )
                # READ has its own read_w/read_b, separate from the six legacy rows.
                if b.shape != read_action.PARAM_SHAPES[k]:
                    raise ValueError(f"Unexpected {k} shape {b.shape} in arm {arm!r}")
                allowed = np.zeros(b.shape, dtype=bool)
                allowed[list(DECLARED_ROWS)] = True
                if np.any(diff[~allowed] != 0):
                    raise ValueError(
                        f"Arm {arm!r} mutated undeclared entries in {k!r}"
                    )
                changed_keys.append(k)
                row_l2_diffs[k] = float(np.linalg.norm(diff.astype(np.float64)))

        changed_info[arm] = {
            "changed_keys": changed_keys,
            "diff_l2": row_l2_diffs,
        }

    return {
        "pre_fingerprint": base_fp,
        "arm_fingerprints": arm_fingerprints,
        "changed_info": changed_info,
    }


def _default_calibrator(params: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Lazy import of J304 route_edit.calibrate."""
    from experiments.route_edit import calibrate  # type: ignore[import-not-found]

    return calibrate(params)


def _summarize_group_results(
    episodes: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[int, int], bool]:
    """Map (seed, delay) -> True iff all 28 cases in that group succeeded."""
    by_group: Dict[Tuple[int, int], List[bool]] = {}
    for ep in episodes:
        key = (int(ep["seed"]), int(ep["delay"]))
        by_group.setdefault(key, []).append(bool(ep["success"]))
    out: Dict[Tuple[int, int], bool] = {}
    for key, flags in by_group.items():
        if len(flags) != memory_eval.CASES_PER_GROUP:
            raise ValueError(
                f"Group {key} has {len(flags)} cases, expected {memory_eval.CASES_PER_GROUP}"
            )
        out[key] = all(flags)
    return out


def _paired_gains_losses(
    orig_groups: Mapping[Tuple[int, int], bool],
    arm_groups: Mapping[Tuple[int, int], bool],
    delay: int,
) -> Dict[str, int]:
    """Compute paired gains/losses of arm vs original at a given delay."""
    gained = 0
    lost = 0
    both_pass = 0
    both_fail = 0
    for (seed, d), o_ok in orig_groups.items():
        if d != delay:
            continue
        a_ok = bool(arm_groups[(seed, d)])
        if a_ok and not o_ok:
            gained += 1
        elif o_ok and not a_ok:
            lost += 1
        elif a_ok and o_ok:
            both_pass += 1
        else:
            both_fail += 1
    return {
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "both_pass": both_pass,
        "both_fail": both_fail,
    }


def evaluate_gates(
    per_fit: Mapping[str, Mapping[str, Any]],
    *,
    num_seeds: int = len(EVAL_SEEDS),
) -> Dict[str, Any]:
    """Evaluate all J304/J305 gates analytically.

    Returns dict with ``passed`` (bool), ``failed_conditions`` (list[str]),
    and pooled delay-3 rates and differences.
    """
    failed: List[str] = []
    fit_ids = sorted(per_fit.keys())
    pooled_denom = len(fit_ids) * num_seeds

    for fit_id in fit_ids:
        fit_data = per_fit[fit_id]
        lin_totals = fit_data["totals"]["linear"]
        orig_totals = fit_data["totals"]["original"]
        lin_legacy = int(fit_data["legacy"]["linear"]["all_eight"])
        orig_legacy = int(fit_data["legacy"]["original"]["all_eight"])

        for d in EVAL_DELAYS:
            d_key = str(d)
            lin_g = int(lin_totals[d_key]["groups_passed"])
            if lin_g < GATE_MIN_GROUPS_PER_FIT:
                failed.append(
                    f"fit {fit_id} linear delay{d} groups {lin_g}/{num_seeds} < {GATE_MIN_GROUPS_PER_FIT}/{num_seeds}"
                )
            lin_unsup = int(lin_totals[d_key]["unsupported_answer"])
            if lin_unsup != 0:
                failed.append(
                    f"fit {fit_id} linear delay{d} unsupported_answer {lin_unsup} != 0"
                )
            if d in (1, 2):
                orig_g = int(orig_totals[d_key]["groups_passed"])
                if lin_g < orig_g:
                    failed.append(
                        f"fit {fit_id} linear delay{d} loss vs original ({lin_g} < {orig_g})"
                    )

        if lin_legacy < GATE_MIN_LEGACY_PER_FIT:
            failed.append(
                f"fit {fit_id} linear legacy {lin_legacy}/{LEGACY_COUNT} < {GATE_MIN_LEGACY_PER_FIT}/{LEGACY_COUNT}"
            )
        if lin_legacy < orig_legacy:
            failed.append(
                f"fit {fit_id} linear legacy loss vs original ({lin_legacy} < {orig_legacy})"
            )

    pooled_d3_groups: Dict[str, int] = {}
    pooled_d3_rates_pp: Dict[str, float] = {}
    for arm in ARMS:
        total = sum(int(per_fit[fid]["totals"][arm]["3"]["groups_passed"]) for fid in fit_ids)
        pooled_d3_groups[arm] = total
        pooled_d3_rates_pp[arm] = (100.0 * total / pooled_denom) if pooled_denom > 0 else 0.0

    diff_vs_orig_pp = pooled_d3_rates_pp["linear"] - pooled_d3_rates_pp["original"]
    diff_vs_const_pp = pooled_d3_rates_pp["linear"] - pooled_d3_rates_pp["constant"]
    diff_vs_rev_pp = pooled_d3_rates_pp["linear"] - pooled_d3_rates_pp["reverse"]

    if diff_vs_orig_pp < GATE_MIN_DELAY3_GAIN_VS_ORIG_PP:
        failed.append(
            f"pooled delay3 linear - original = {diff_vs_orig_pp:.4f}pp < {GATE_MIN_DELAY3_GAIN_VS_ORIG_PP:.1f}pp "
            f"({pooled_d3_groups['linear']}/{pooled_denom} vs {pooled_d3_groups['original']}/{pooled_denom})"
        )
    if diff_vs_const_pp < GATE_MIN_DELAY3_GAIN_VS_CTRL_PP:
        failed.append(
            f"pooled delay3 linear - constant = {diff_vs_const_pp:.4f}pp < {GATE_MIN_DELAY3_GAIN_VS_CTRL_PP:.1f}pp "
            f"({pooled_d3_groups['linear']}/{pooled_denom} vs {pooled_d3_groups['constant']}/{pooled_denom})"
        )
    if diff_vs_rev_pp < GATE_MIN_DELAY3_GAIN_VS_CTRL_PP:
        failed.append(
            f"pooled delay3 linear - reverse = {diff_vs_rev_pp:.4f}pp < {GATE_MIN_DELAY3_GAIN_VS_CTRL_PP:.1f}pp "
            f"({pooled_d3_groups['linear']}/{pooled_denom} vs {pooled_d3_groups['reverse']}/{pooled_denom})"
        )

    return {
        "passed": len(failed) == 0,
        "failed_conditions": failed,
        "pooled_delay3_denom": pooled_denom,
        "pooled_delay3_groups": pooled_d3_groups,
        "pooled_delay3_rates_pp": pooled_d3_rates_pp,
        "pooled_delay3_diff_pp": {
            "linear_minus_original": diff_vs_orig_pp,
            "linear_minus_constant": diff_vs_const_pp,
            "linear_minus_reverse": diff_vs_rev_pp,
        },
    }


def run_evaluation(
    fits: Mapping[int, Mapping[str, Any]],
    output_dir: Path,
    *,
    calibrate_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]]] = None,
    seeds: Sequence[int] = EVAL_SEEDS,
    delays: Sequence[int] = EVAL_DELAYS,
    legacy_seed: int = LEGACY_SEED,
    legacy_count: int = LEGACY_COUNT,
    jitted_step: Any = None,
    legacy_fn: Optional[Callable[[Mapping[str, Any], int, int], Dict[str, Any]]] = None,
    run_episode_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run full J305 closed-loop rollout evaluation and write exclusive output dir."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    calibrator = calibrate_fn if calibrate_fn is not None else _default_calibrator
    step_fn = jitted_step if jitted_step is not None else memory_eval._make_jitted_step()
    leg_fn = legacy_fn if legacy_fn is not None else memory_integration.legacy
    ep_fn = run_episode_fn if run_episode_fn is not None else memory_eval._run_episode

    traces_path = output_dir / "traces.jsonl"
    per_fit: Dict[str, Any] = {}

    # Finish calibration for every fit before opening any test world.
    calibrated = {}
    for fit_seed, base_params in sorted(fits.items()):
        before = param_fingerprint(base_params)
        arms = calibrator(base_params)
        if param_fingerprint(base_params) != before:
            raise ValueError("Calibration mutated its input")
        calibrated[fit_seed] = arms, verify_arm_edits(base_params, arms)

    with traces_path.open("x", encoding="utf-8") as trace_file:
        for fit_seed, (arms, fp_info) in calibrated.items():
            fit_totals: Dict[str, Dict[str, Dict[str, int]]] = {}
            fit_groups: Dict[str, Dict[Tuple[int, int], bool]] = {}
            fit_legacy: Dict[str, Dict[str, Any]] = {}

            for arm in ARMS:
                arm_params = arms[arm]
                episodes: List[Dict[str, Any]] = []
                for delay in delays:
                    for seed in seeds:
                        for order in memory_eval.ORDERS:
                            for goal in memory_eval.GOALS:
                                for mode in memory_world.MODES:
                                    res = ep_fn(
                                        variant="main",
                                        seed=seed,
                                        delay=delay,
                                        order=order,
                                        goal=goal,
                                        mode=mode,
                                        params=arm_params,
                                        jitted_step=step_fn,
                                    )
                                    row = {
                                        "fit": int(fit_seed),
                                        "arm": arm,
                                        "seed": int(res["seed"]),
                                        "delay": int(res["delay"]),
                                        "order": int(res["order"]),
                                        "goal": int(res["goal"]),
                                        "mode": str(res["mode"]),
                                        "actions": list(res["actions"]),
                                        "outcomes": list(res["outcomes"]),
                                        "success": bool(res["success"]),
                                        "unsupported_answer": bool(res["unsupported_answer"]),
                                        "invalid": int(res["invalid"]),
                                        "reads": int(res["reads"]),
                                        "scans": int(res["scans"]),
                                        "at_goal": bool(res["at_goal"]),
                                    }
                                    trace_file.write(json.dumps(row) + "\n")
                                    episodes.append(row)

                group_map = _summarize_group_results(episodes)
                fit_groups[arm] = group_map

                arm_totals: Dict[str, Dict[str, int]] = {}
                for delay in delays:
                    d_eps = [e for e in episodes if e["delay"] == delay]
                    d_groups_passed = sum(
                        1 for (s, d), ok in group_map.items() if d == delay and ok
                    )
                    arm_totals[str(delay)] = {
                        "groups_passed": int(d_groups_passed),
                        "groups_total": len(seeds),
                        "episodes_passed": sum(1 for e in d_eps if e["success"]),
                        "episodes_total": len(d_eps),
                        "unsupported_answer": sum(
                            1 for e in d_eps if e["unsupported_answer"]
                        ),
                        "reads": sum(int(e["reads"]) for e in d_eps),
                    }
                fit_totals[arm] = arm_totals

                leg = leg_fn(arm_params, legacy_seed, legacy_count)
                fit_legacy[arm] = {
                    "all_eight": int(leg["all_eight"]),
                    "rows": leg["rows"],
                }

            paired: Dict[str, Dict[str, Dict[str, int]]] = {}
            for arm in ARMS:
                if arm == "original":
                    continue
                paired[arm] = {
                    str(delay): _paired_gains_losses(
                        fit_groups["original"], fit_groups[arm], delay
                    )
                    for delay in delays
                }

            if verify_arm_edits(fits[fit_seed], arms) != fp_info:
                raise ValueError("Parameters changed during scoring")
            per_fit[str(fit_seed)] = {
                "fingerprints": fp_info,
                "totals": fit_totals,
                "paired_vs_original": paired,
                "legacy": fit_legacy,
            }

    gate = evaluate_gates(per_fit, num_seeds=len(seeds))
    summary = {
        "experiment": "J305-edit-rollout",
        "arms": list(ARMS),
        "seeds": [int(seeds[0]), int(seeds[-1])] if seeds else [],
        "num_seeds": len(seeds),
        "delays": [int(d) for d in delays],
        "legacy_seed": int(legacy_seed),
        "legacy_count": int(legacy_count),
        "per_fit": per_fit,
        "gate": gate,
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J305 closed-loop edit rollout evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path(".data/j295/first"))
    parser.add_argument("--output", type=Path, default=Path(".data/j304/first"))
    args = parser.parse_args(argv)

    fits = memory_fit.load_frozen(args.data_dir)
    summary = run_evaluation(fits, args.output)
    gate = summary["gate"]
    print(f"J305 passed={gate['passed']} failed={len(gate['failed_conditions'])}")
    for cond in gate["failed_conditions"]:
        print(f"  FAIL: {cond}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
