"""J283-bias-rollout: Test whether a calibrated two-entry bias edit improves actual decisions.

Applies a frozen FP32 two-entry output-bias shift (``ba[INSPECT_0] -= t/2``,
``ba[INSPECT_1] += t/2``) on a fresh copy of each verified J280 checkpoint and
evaluates actual policy rollouts from reset on fresh J279 preview worlds (seed
3201, n=64 quartets each delay 1,2,3) and fresh J276 interior-stop groups (seed
3202, n=64 groups). Reverse control uses ``-t``.

No extra inference parameters, no fork detector, no evaluator routing, no
weights persisted.

CLI:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.bias_rollout \\
        --data-dir .data/j280/first \\
        --midpoints .data/j282/midpoints.json \\
        --output-dir .data/j283/eval
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import branch_env as j257
from experiments import interior_stop as j276
from experiments import preview_worlds as j279
from experiments import route_eval as j281
from jepa_play import recurrent as j272

EXPERIMENT_ID: str = "J283-bias-rollout"
SCHEMA: str = "j283_bias_rollout_v1"

FIT_KEYS: Tuple[str, ...] = ("aligned_s2501", "aligned_s2502", "aligned_s2503")
PREVIEW_SEED: int = 3201
PREVIEW_DELAYS: Tuple[int, ...] = (1, 2, 3)
PREVIEW_N_QUARTETS: int = 64
LEGACY_SEED: int = 3202
LEGACY_N_GROUPS: int = 64
LONG_DELAY: int = 3
FAMILIAR_DELAYS: Tuple[int, ...] = (1, 2)

GATE_ALL_FOUR_RATE: float = 0.90
GATE_LEGACY_ALL_EIGHT_RATE: float = 0.90
GATE_MAX_FAMILIAR_DROP_PP: float = 0.02
GATE_MIN_LONG_DELAY_GAIN_PP: float = 0.05


def _validate_midpoint(key: str, value: Any) -> float:
    """Validate that a calibration midpoint is a finite float (reject bool/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Midpoint for {key!r} must be a finite float, got {value!r}")
    t = float(value)
    if not math.isfinite(t):
        raise ValueError(f"Midpoint for {key!r} must be finite, got {value!r}")
    return t


def load_midpoints(path: Path, expected_keys: Sequence[str] = FIT_KEYS) -> Dict[str, float]:
    """Load and validate calibration midpoints JSON mapping fit keys to finite floats."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Midpoints JSON must be an object mapping fit keys to floats")
    missing = [k for k in expected_keys if k not in raw]
    if missing:
        raise ValueError(f"Missing midpoint keys: {missing}")
    return {k: _validate_midpoint(k, raw[k]) for k in expected_keys}


def apply_bias_edit(
    params: Mapping[str, jax.Array],
    t: float,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    """Return a fresh copy of ``params`` with FP32 bias shift on ``ba[INSPECT_0/1]``.

    Applies:
        ba[INSPECT_0] -= t / 2
        ba[INSPECT_1] += t / 2

    Verifies fingerprints before/after, identical shapes/dtypes, exact deltas on
    the two edited entries, zero difference everywhere else, and immutability of
    the input ``params``.
    """
    t = _validate_midpoint("t", t)
    j272.validate_params(params)
    fp_before = j272.param_fingerprint(params)

    idx0 = int(j257.INSPECT_0)
    idx1 = int(j257.INSPECT_1)
    half_t = np.float32(t) / np.float32(2.0)

    edited: Dict[str, jax.Array] = {}
    for name, arr in params.items():
        if name == "ba":
            ba_np = np.array(arr, dtype=np.float32, copy=True)
            ba_np[idx0] = np.float32(ba_np[idx0] - half_t)
            ba_np[idx1] = np.float32(ba_np[idx1] + half_t)
            edited[name] = jnp.asarray(ba_np, dtype=jnp.float32)
        else:
            edited[name] = jnp.asarray(np.array(arr, dtype=np.float32, copy=True), dtype=jnp.float32)

    j272.validate_params(edited)
    fp_after = j272.param_fingerprint(edited)
    fp_source_after = j272.param_fingerprint(params)

    shapes_match = set(params.keys()) == set(edited.keys()) and all(
        tuple(params[k].shape) == tuple(edited[k].shape) and params[k].dtype == edited[k].dtype
        for k in params.keys()
    )

    max_other_diff = 0.0
    for k in params.keys():
        src = np.asarray(params[k], dtype=np.float32)
        dst = np.asarray(edited[k], dtype=np.float32)
        if k == "ba":
            diff = np.abs(dst - src)
            diff[idx0] = 0.0
            diff[idx1] = 0.0
            max_other_diff = max(max_other_diff, float(np.max(diff)) if diff.size else 0.0)
        else:
            diff = np.abs(dst - src)
            max_other_diff = max(max_other_diff, float(np.max(diff)) if diff.size else 0.0)

    ba_src = np.asarray(params["ba"], dtype=np.float32)
    ba_dst = np.asarray(edited["ba"], dtype=np.float32)
    delta_0 = float(ba_dst[idx0] - ba_src[idx0])
    delta_1 = float(ba_dst[idx1] - ba_src[idx1])
    expected_d0 = float(np.float32(ba_src[idx0] - half_t) - ba_src[idx0])
    expected_d1 = float(np.float32(ba_src[idx1] + half_t) - ba_src[idx1])

    source_unchanged = fp_source_after == fp_before
    exact_deltas = (delta_0 == expected_d0) and (delta_1 == expected_d1)
    isolated = bool(shapes_match and source_unchanged and max_other_diff == 0.0 and exact_deltas)

    meta = {
        "t": float(t),
        "half_t_fp32": float(half_t),
        "fp_before": fp_before,
        "fp_after": fp_after,
        "source_unchanged": source_unchanged,
        "shapes_match": shapes_match,
        "max_other_diff": max_other_diff,
        "delta_inspect_0": delta_0,
        "delta_inspect_1": delta_1,
        "expected_delta_inspect_0": expected_d0,
        "expected_delta_inspect_1": expected_d1,
        "exact_deltas": exact_deltas,
        "isolated": isolated,
    }
    return edited, meta


def _quartet_outcomes_from_trace(trace_path: Path) -> Dict[str, bool]:
    """Read a J281 gzip trace and return mapping ``group_id -> all_four_correct``."""
    by_group: Dict[str, List[bool]] = {}
    with gzip.open(trace_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            gid = str(rec["group_id"])
            by_group.setdefault(gid, []).append(bool(rec["correct"]))
    return {gid: all(flags) for gid, flags in by_group.items()}


def paired_quartet_diff(
    cand_outcomes: Mapping[str, bool],
    ref_outcomes: Mapping[str, bool],
) -> Dict[str, int]:
    """Compute paired gained/lost/both_pass/both_fail quartet counts."""
    keys = set(cand_outcomes.keys()) | set(ref_outcomes.keys())
    gained = sum(1 for k in keys if cand_outcomes.get(k, False) and not ref_outcomes.get(k, False))
    lost = sum(1 for k in keys if not cand_outcomes.get(k, False) and ref_outcomes.get(k, False))
    both_pass = sum(1 for k in keys if cand_outcomes.get(k, False) and ref_outcomes.get(k, False))
    both_fail = sum(1 for k in keys if not cand_outcomes.get(k, False) and not ref_outcomes.get(k, False))
    return {
        "n_quartets": len(keys),
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "both_pass": both_pass,
        "both_fail": both_fail,
    }


def evaluate_gates(
    *,
    controls: Mapping[str, Any],
    legacy_script: Mapping[str, Any],
    fits: Mapping[str, Any],
    delays: Sequence[int] = PREVIEW_DELAYS,
    familiar_delays: Sequence[int] = FAMILIAR_DELAYS,
    long_delay: int = LONG_DELAY,
) -> Dict[str, Any]:
    """Evaluate all J283 gates. Every check is required."""
    script_legacy_ok = legacy_script["all_eight_rate"] == 1.0
    delay_controls: Dict[str, Dict[str, bool]] = {}
    script_ok = script_legacy_ok

    for d in delays:
        dk = f"d{d}"
        sc = controls[dk]["script"]
        f0 = controls[dk]["fixed_0"]
        f1 = controls[dk]["fixed_1"]
        c_sc = sc["all_four_rate"] == 1.0
        c_f0 = f0["episode_accuracy"] == 0.5 and f0["order_pair_rate"] == 0.0
        c_f1 = f1["episode_accuracy"] == 0.5 and f1["order_pair_rate"] == 0.0
        delay_controls[dk] = {"script_ok": c_sc, "fixed_0_ok": c_f0, "fixed_1_ok": c_f1}
        script_ok = script_ok and c_sc

    edits_isolated = all(
        fit_data["edit_meta"]["edited"]["isolated"] and fit_data["edit_meta"]["reverse"]["isolated"]
        for fit_data in fits.values()
    )
    controls_ok = (
        script_ok
        and edits_isolated
        and all(all(v.values()) for v in delay_controls.values())
    )

    per_fit_checks: Dict[str, Dict[str, Any]] = {}
    pooled_base_d3: List[float] = []
    pooled_edit_d3: List[float] = []
    pooled_rev_d3: List[float] = []
    no_long_delay_regression = True

    for fit_key, fit_data in fits.items():
        preview = fit_data["preview_by_delay"]
        leg = fit_data["legacy"]

        all_four_ok = {
            f"d{d}": preview[f"d{d}"]["edited"]["all_four_rate"] >= GATE_ALL_FOUR_RATE
            for d in delays
        }
        legacy_ok = leg["edited"]["all_eight_rate"] >= GATE_LEGACY_ALL_EIGHT_RATE

        familiar_drops: Dict[str, float] = {}
        familiar_drop_ok: Dict[str, bool] = {}
        for d in familiar_delays:
            dk = f"d{d}"
            drop = preview[dk]["baseline"]["all_four_rate"] - preview[dk]["edited"]["all_four_rate"]
            familiar_drops[dk] = drop
            familiar_drop_ok[dk] = drop <= GATE_MAX_FAMILIAR_DROP_PP

        legacy_drop = leg["baseline"]["all_eight_rate"] - leg["edited"]["all_eight_rate"]
        legacy_drop_ok = legacy_drop <= GATE_MAX_FAMILIAR_DROP_PP

        ldk = f"d{long_delay}"
        b3 = preview[ldk]["baseline"]["all_four_rate"]
        e3 = preview[ldk]["edited"]["all_four_rate"]
        r3 = preview[ldk]["reverse"]["all_four_rate"]
        pooled_base_d3.append(b3)
        pooled_edit_d3.append(e3)
        pooled_rev_d3.append(r3)
        fit_no_reg = e3 >= b3
        no_long_delay_regression = no_long_delay_regression and fit_no_reg

        per_fit_checks[fit_key] = {
            "all_four_ok": all_four_ok,
            "legacy_ok": legacy_ok,
            "familiar_drops": familiar_drops,
            "familiar_drop_ok": familiar_drop_ok,
            "legacy_drop": legacy_drop,
            "legacy_drop_ok": legacy_drop_ok,
            "long_delay_no_regression": fit_no_reg,
            "long_delay_gain_vs_baseline": e3 - b3,
            "long_delay_gain_vs_reverse": e3 - r3,
        }

    mean_base_d3 = float(np.mean(pooled_base_d3)) if pooled_base_d3 else 0.0
    mean_edit_d3 = float(np.mean(pooled_edit_d3)) if pooled_edit_d3 else 0.0
    mean_rev_d3 = float(np.mean(pooled_rev_d3)) if pooled_rev_d3 else 0.0
    pooled_gain_vs_baseline = mean_edit_d3 - mean_base_d3
    pooled_gain_vs_reverse = mean_edit_d3 - mean_rev_d3
    pooled_gain_vs_baseline_ok = pooled_gain_vs_baseline >= GATE_MIN_LONG_DELAY_GAIN_PP
    pooled_gain_vs_reverse_ok = pooled_gain_vs_reverse >= GATE_MIN_LONG_DELAY_GAIN_PP

    model_ok = (
        pooled_gain_vs_baseline_ok
        and pooled_gain_vs_reverse_ok
        and no_long_delay_regression
        and all(
            all(c["all_four_ok"].values())
            and c["legacy_ok"]
            and all(c["familiar_drop_ok"].values())
            and c["legacy_drop_ok"]
            for c in per_fit_checks.values()
        )
    )

    status = "INCONCLUSIVE" if not controls_ok else ("PASS" if model_ok else "FAIL")
    return {
        "controls_ok": controls_ok,
        "legacy_script_ok": script_legacy_ok,
        "edits_isolated": edits_isolated,
        "delay_controls": delay_controls,
        "per_fit": per_fit_checks,
        "pooled_long_delay": {
            "mean_baseline": mean_base_d3,
            "mean_edited": mean_edit_d3,
            "mean_reverse": mean_rev_d3,
            "gain_vs_baseline": pooled_gain_vs_baseline,
            "gain_vs_reverse": pooled_gain_vs_reverse,
            "gain_vs_baseline_ok": pooled_gain_vs_baseline_ok,
            "gain_vs_reverse_ok": pooled_gain_vs_reverse_ok,
            "no_regression_any_fit": no_long_delay_regression,
        },
        "status": status,
    }


def score(
    data_dir: Path,
    midpoints_path: Path,
    output_dir: Path,
    *,
    fit_keys: Sequence[str] = FIT_KEYS,
    delays: Sequence[int] = PREVIEW_DELAYS,
    preview_seed: int = PREVIEW_SEED,
    n_quartets: int = PREVIEW_N_QUARTETS,
    legacy_seed: int = LEGACY_SEED,
    n_legacy_groups: int = LEGACY_N_GROUPS,
    load_frozen_fn: Optional[Callable[[Path], Mapping[str, Any]]] = None,
    tagged_fn: Optional[Callable[[j257.BranchWorld], j257.BranchWorld]] = None,
    tagged_policy_cls: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run J283 bias rollout evaluation. Imports ``experiments.joint_route`` lazily."""
    if load_frozen_fn is None or tagged_fn is None or tagged_policy_cls is None:
        from experiments import joint_route as j280

        if load_frozen_fn is None:
            load_frozen_fn = j280.load_frozen
        if tagged_fn is None:
            tagged_fn = j280.tagged
        if tagged_policy_cls is None:
            tagged_policy_cls = j280.TaggedPolicy

    # Load and verify frozen checkpoints and calibration midpoints BEFORE generating worlds.
    all_params = load_frozen_fn(Path(data_dir))
    midpoints = load_midpoints(Path(midpoints_path), expected_keys=fit_keys)

    out_dir = Path(output_dir)
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=False)

    # Generate shared evaluation worlds once for all fits.
    quartets_by_delay = {
        d: j279.preview_worlds(seed=preview_seed, n=n_quartets, delay=d)
        for d in delays
    }
    legacy_groups = j276.build_interior_stop_groups(seed=legacy_seed, n=n_legacy_groups)

    # Score script and fixed-side controls ONCE per delay, and script legacy ONCE.
    controls_by_delay: Dict[str, Dict[str, Any]] = {}
    for d in delays:
        dk = f"d{d}"
        quartets = quartets_by_delay[d]
        controls_by_delay[dk] = {
            "script": j281.evaluate_preview_quartets(
                policy_id="script",
                quartets=quartets,
                tagged_fn=tagged_fn,
                script_policy=tagged_policy_cls(fixed_side=None),
                trace_path=traces_dir / f"ctrl_{dk}_script.jsonl.gz",
            ),
            "fixed_0": j281.evaluate_preview_quartets(
                policy_id="fixed_0",
                quartets=quartets,
                tagged_fn=tagged_fn,
                script_policy=tagged_policy_cls(fixed_side=0),
                trace_path=traces_dir / f"ctrl_{dk}_fixed_0.jsonl.gz",
            ),
            "fixed_1": j281.evaluate_preview_quartets(
                policy_id="fixed_1",
                quartets=quartets,
                tagged_fn=tagged_fn,
                script_policy=tagged_policy_cls(fixed_side=1),
                trace_path=traces_dir / f"ctrl_{dk}_fixed_1.jsonl.gz",
            ),
        }

    legacy_script = j276.evaluate_policy_on_groups(
        policy_id="script",
        policy_kind="scripted",
        groups=legacy_groups,
        scripted_name="scripted",
        trace_path=traces_dir / "ctrl_legacy_script.jsonl.gz",
    )

    fits_out: Dict[str, Any] = {}
    for fit_key in fit_keys:
        base_params = all_params[fit_key]
        t = midpoints[fit_key]
        edited_params, edit_meta = apply_bias_edit(base_params, t)
        reverse_params, rev_meta = apply_bias_edit(base_params, -t)

        arms = {
            "baseline": base_params,
            "edited": edited_params,
            "reverse": reverse_params,
        }

        preview_by_delay: Dict[str, Dict[str, Any]] = {}
        d3_trace_paths: Dict[str, Path] = {}
        for d in delays:
            dk = f"d{d}"
            quartets = quartets_by_delay[d]
            delay_res: Dict[str, Any] = {}
            for arm_name, arm_params in arms.items():
                tp = traces_dir / f"{fit_key}_{dk}_{arm_name}.jsonl.gz"
                delay_res[arm_name] = j281.evaluate_preview_quartets(
                    policy_id=f"{fit_key}_{arm_name}",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    params=arm_params,
                    trace_path=tp,
                )
                if d == LONG_DELAY:
                    d3_trace_paths[arm_name] = tp
            preview_by_delay[dk] = delay_res

        legacy_res: Dict[str, Any] = {}
        for arm_name, arm_params in arms.items():
            legacy_res[arm_name] = j276.evaluate_policy_on_groups(
                policy_id=f"{fit_key}_{arm_name}",
                policy_kind="neural",
                groups=legacy_groups,
                params=arm_params,
                trace_path=traces_dir / f"{fit_key}_legacy_{arm_name}.jsonl.gz",
            )

        paired_d3: Dict[str, Any] = {}
        if len(d3_trace_paths) == 3:
            b_q = _quartet_outcomes_from_trace(d3_trace_paths["baseline"])
            e_q = _quartet_outcomes_from_trace(d3_trace_paths["edited"])
            r_q = _quartet_outcomes_from_trace(d3_trace_paths["reverse"])
            paired_d3 = {
                "edited_vs_baseline": paired_quartet_diff(e_q, b_q),
                "edited_vs_reverse": paired_quartet_diff(e_q, r_q),
            }

        fits_out[fit_key] = {
            "midpoint_t": t,
            "edit_meta": {
                "edited": edit_meta,
                "reverse": rev_meta,
            },
            "preview_by_delay": preview_by_delay,
            "legacy": legacy_res,
            "paired_long_delay": paired_d3,
        }

    gates = evaluate_gates(
        controls=controls_by_delay,
        legacy_script=legacy_script,
        fits=fits_out,
        delays=delays,
    )

    report = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT_ID,
        "preview_seed": preview_seed,
        "legacy_seed": legacy_seed,
        "delays": list(delays),
        "n_quartets": n_quartets,
        "n_legacy_groups": n_legacy_groups,
        "note": "Graded descriptive; shared graphs are not independent across fits.",
        "controls": {
            "preview_by_delay": controls_by_delay,
            "legacy_script": legacy_script,
        },
        "fits": fits_out,
        "gates": gates,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J283-bias-rollout evaluator")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--midpoints", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = score(args.data_dir, args.midpoints, args.output_dir)
    print(json.dumps({"status": report["gates"]["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
