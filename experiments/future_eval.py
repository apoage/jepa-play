"""J309-future-eval: Closed-loop control evaluation of J308 future-fit cores.

Evaluates frozen same-size recurrent cores (joint, direct, detached) from
``future_fit.load_frozen`` on fresh closed-loop decisions using
``memory_eval._run_episode`` (variant ``"main"``) and ``memory_integration.legacy``.

CLI:
    python -m experiments.future_eval --data-dir .data/j308/first --output .data/j308/eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import memory_eval
from experiments import memory_integration
from experiments import memory_world

ARMS: Tuple[str, ...] = ("joint", "direct", "detached")
EVAL_SEEDS: Tuple[int, ...] = tuple(range(309000, 309032))  # 32 vector seeds
EVAL_DELAYS: Tuple[int, ...] = (1, 2, 3)
LEGACY_SEED: int = 309100
LEGACY_COUNT: int = 32

GATE_MIN_GROUPS_PER_FIT: int = 29
GATE_MIN_LEGACY_PER_FIT: int = 29
GATE_MIN_DELAY3_GAIN_VS_DETACHED_PP: float = 10.0
GATE_MIN_DELAY3_GAIN_VS_DIRECT_PP: float = 5.0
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


def _validate_fits_input(fits: Mapping[int, Mapping[str, Mapping[str, Any]]]) -> None:
    """Validate structure and finiteness of frozen fits mapping."""
    if not fits:
        raise ValueError("fits mapping is empty")
    expected_arms = set(ARMS)
    for fit_seed, arm_map in fits.items():
        actual_arms = set(arm_map.keys())
        if actual_arms != expected_arms:
            raise ValueError(
                f"Fit {fit_seed} arms mismatch: expected {sorted(expected_arms)}, "
                f"got {sorted(actual_arms)}"
            )
        for arm in ARMS:
            params = arm_map[arm]
            if not params:
                raise ValueError(f"Fit {fit_seed} arm {arm!r} has empty params")
            for k, v in params.items():
                arr = np.asarray(v)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"Fit {fit_seed} arm {arm!r} param {k!r} contains non-finite values"
                    )


def _default_loader(data_dir: Path) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Lazy import of J308 future_fit.load_frozen."""
    from experiments.future_fit import load_frozen  # type: ignore[import-not-found]

    return load_frozen(data_dir)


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
    ref_groups: Mapping[Tuple[int, int], bool],
    arm_groups: Mapping[Tuple[int, int], bool],
    delay: int,
) -> Dict[str, int]:
    """Compute paired gains/losses of arm vs reference (detached) at a given delay."""
    gained = 0
    lost = 0
    both_pass = 0
    both_fail = 0
    for (seed, d), r_ok in ref_groups.items():
        if d != delay:
            continue
        a_ok = bool(arm_groups[(seed, d)])
        if a_ok and not r_ok:
            gained += 1
        elif r_ok and not a_ok:
            lost += 1
        elif a_ok and r_ok:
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
    """Evaluate all exact J308 gates analytically.

    Returns dict with ``passed`` (bool), ``failed_conditions`` (list[str]),
    and pooled delay-3 rates and differences.
    """
    failed: List[str] = []
    fit_ids = sorted(per_fit.keys())
    pooled_denom = len(fit_ids) * num_seeds

    for fit_id in fit_ids:
        fit_data = per_fit[fit_id]
        joint_totals = fit_data["totals"]["joint"]
        det_totals = fit_data["totals"]["detached"]
        joint_legacy = int(fit_data["legacy"]["joint"]["all_eight"])
        det_legacy = int(fit_data["legacy"]["detached"]["all_eight"])

        for d in EVAL_DELAYS:
            d_key = str(d)
            joint_g = int(joint_totals[d_key]["groups_passed"])
            if joint_g < GATE_MIN_GROUPS_PER_FIT:
                failed.append(
                    f"fit {fit_id} joint delay{d} groups {joint_g}/{num_seeds} < {GATE_MIN_GROUPS_PER_FIT}/{num_seeds}"
                )
            joint_unsup = int(joint_totals[d_key]["unsupported_answer"])
            if joint_unsup != 0:
                failed.append(
                    f"fit {fit_id} joint delay{d} unsupported_answer {joint_unsup} != 0"
                )
            if d in (1, 2):
                det_g = int(det_totals[d_key]["groups_passed"])
                lost = fit_data["paired_vs_detached"]["joint"][d_key]["lost"]
                if lost and joint_g >= det_g:
                    failed.append(f"fit {fit_id} joint delay{d} paired loss vs detached ({lost})")
                if joint_g < det_g:
                    failed.append(
                        f"fit {fit_id} joint delay{d} loss vs detached ({joint_g} < {det_g})"
                    )

        if joint_legacy < GATE_MIN_LEGACY_PER_FIT:
            failed.append(
                f"fit {fit_id} joint legacy {joint_legacy}/{LEGACY_COUNT} < {GATE_MIN_LEGACY_PER_FIT}/{LEGACY_COUNT}"
            )
        def legacy_passes(arm: str) -> set[int]:
            rows = fit_data["legacy"][arm]["rows"]
            passed = {i for i, row in enumerate(rows) if all(e["correct"] for e in row)}
            if any(len(row) != 8 for row in rows) or len(passed) != fit_data["legacy"][arm]["all_eight"]:
                raise ValueError(f"Inconsistent legacy groups for {fit_id}/{arm}")
            return passed

        lost_legacy = legacy_passes("detached") - legacy_passes("joint")
        if lost_legacy and joint_legacy >= det_legacy:
            failed.append(f"fit {fit_id} joint legacy paired loss vs detached ({len(lost_legacy)})")
        if joint_legacy < det_legacy:
            failed.append(
                f"fit {fit_id} joint legacy loss vs detached ({joint_legacy} < {det_legacy})"
            )

    pooled_d3_groups: Dict[str, int] = {}
    pooled_d3_rates_pp: Dict[str, float] = {}
    for arm in ARMS:
        total = sum(int(per_fit[fid]["totals"][arm]["3"]["groups_passed"]) for fid in fit_ids)
        pooled_d3_groups[arm] = total
        pooled_d3_rates_pp[arm] = (100.0 * total / pooled_denom) if pooled_denom > 0 else 0.0

    diff_vs_det_pp = pooled_d3_rates_pp["joint"] - pooled_d3_rates_pp["detached"]
    diff_vs_dir_pp = pooled_d3_rates_pp["joint"] - pooled_d3_rates_pp["direct"]

    if diff_vs_det_pp < GATE_MIN_DELAY3_GAIN_VS_DETACHED_PP:
        failed.append(
            f"pooled delay3 joint - detached = {diff_vs_det_pp:.4f}pp < {GATE_MIN_DELAY3_GAIN_VS_DETACHED_PP:.1f}pp "
            f"({pooled_d3_groups['joint']}/{pooled_denom} vs {pooled_d3_groups['detached']}/{pooled_denom})"
        )
    if diff_vs_dir_pp < GATE_MIN_DELAY3_GAIN_VS_DIRECT_PP:
        failed.append(
            f"pooled delay3 joint - direct = {diff_vs_dir_pp:.4f}pp < {GATE_MIN_DELAY3_GAIN_VS_DIRECT_PP:.1f}pp "
            f"({pooled_d3_groups['joint']}/{pooled_denom} vs {pooled_d3_groups['direct']}/{pooled_denom})"
        )

    return {
        "passed": len(failed) == 0,
        "failed_conditions": failed,
        "pooled_delay3_denom": pooled_denom,
        "pooled_delay3_groups": pooled_d3_groups,
        "pooled_delay3_rates_pp": pooled_d3_rates_pp,
        "pooled_delay3_diff_pp": {
            "joint_minus_detached": diff_vs_det_pp,
            "joint_minus_direct": diff_vs_dir_pp,
        },
    }


def run_evaluation(
    fits: Mapping[int, Mapping[str, Mapping[str, Any]]],
    output_dir: Path,
    *,
    seeds: Sequence[int] = EVAL_SEEDS,
    delays: Sequence[int] = EVAL_DELAYS,
    legacy_seed: int = LEGACY_SEED,
    legacy_count: int = LEGACY_COUNT,
    jitted_step: Any = None,
    legacy_fn: Optional[Callable[[Mapping[str, Any], int, int], Dict[str, Any]]] = None,
    run_episode_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run full J309 closed-loop rollout evaluation and write exclusive output dir."""
    _validate_fits_input(fits)

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    step_fn = jitted_step if jitted_step is not None else memory_eval._make_jitted_step()
    leg_fn = legacy_fn if legacy_fn is not None else memory_integration.legacy
    ep_fn = run_episode_fn if run_episode_fn is not None else memory_eval._run_episode

    traces_path = output_dir / "traces.jsonl"
    per_fit: Dict[str, Any] = {}
    seen_keys: set[Tuple[int, str, int, int, int, int, str]] = set()

    # Record before fingerprints for every fit and arm before scoring any world.
    before_fps: Dict[int, Dict[str, str]] = {}
    for fit_seed in sorted(fits.keys()):
        before_fps[fit_seed] = {
            arm: param_fingerprint(fits[fit_seed][arm]) for arm in ARMS
        }

    with traces_path.open("x", encoding="utf-8") as trace_file:
        for fit_seed in sorted(fits.keys()):
            arm_map = fits[fit_seed]
            fit_totals: Dict[str, Dict[str, Dict[str, int]]] = {}
            fit_groups: Dict[str, Dict[Tuple[int, int], bool]] = {}
            fit_legacy: Dict[str, Dict[str, Any]] = {}

            for arm in ARMS:
                arm_params = arm_map[arm]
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
                                    cart_key = (
                                        row["fit"],
                                        row["arm"],
                                        row["seed"],
                                        row["delay"],
                                        row["order"],
                                        row["goal"],
                                        row["mode"],
                                    )
                                    if cart_key in seen_keys:
                                        raise ValueError(f"Duplicate trace key: {cart_key}")
                                    seen_keys.add(cart_key)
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

            after_fps: Dict[str, str] = {}
            for arm in ARMS:
                after_fp = param_fingerprint(arm_map[arm])
                if after_fp != before_fps[fit_seed][arm]:
                    raise ValueError(
                        f"Parameters changed during scoring for fit {fit_seed} arm {arm!r}"
                    )
                after_fps[arm] = after_fp

            paired: Dict[str, Dict[str, Dict[str, int]]] = {}
            for arm in ARMS:
                if arm == "detached":
                    continue
                paired[arm] = {
                    str(delay): _paired_gains_losses(
                        fit_groups["detached"], fit_groups[arm], delay
                    )
                    for delay in delays
                }

            per_fit[str(fit_seed)] = {
                "fingerprints": {
                    "before": before_fps[fit_seed],
                    "after": after_fps,
                },
                "totals": fit_totals,
                "paired_vs_detached": paired,
                "legacy": fit_legacy,
            }

    gate = evaluate_gates(per_fit, num_seeds=len(seeds))
    summary = {
        "experiment": "J309-future-eval",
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
    parser = argparse.ArgumentParser(description="J309 closed-loop future-fit evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path(".data/j308/first"))
    parser.add_argument("--output", type=Path, default=Path(".data/j308/eval"))
    args = parser.parse_args(argv)

    fits = _default_loader(args.data_dir)
    summary = run_evaluation(fits, args.output)
    gate = summary["gate"]
    print(f"J309 passed={gate['passed']} failed={len(gate['failed_conditions'])}")
    for cond in gate["failed_conditions"]:
        print(f"  FAIL: {cond}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
