"""J685-visible-eval: Evaluate visible-goal bridge arms (zero, state, prediction).

Tests whether a small learned 7x33 residual connection restores early decisions
on continuously visible goals while keeping the frozen J678 wide policy's other
skills intact.

Compares three arms across early, late, and never goal modes (9 JSONLs total):
  - ``zero_early.jsonl``, ``zero_late.jsonl``, ``zero_never.jsonl``
  - ``state_early.jsonl``, ``state_late.jsonl``, ``state_never.jsonl``
  - ``prediction_early.jsonl``, ``prediction_late.jsonl``, ``prediction_never.jsonl``

Reuses helpers from ``experiments.compact_live`` and
``experiments.joint_goal_score`` without copying historical scripts wholesale.
Imports ``experiments.visible_bridge`` and other sibling modules lazily so unit
tests can supply mocks.

CLI:
    python -m experiments.visible_eval \\
        --base J464 --predictive J598 --fit J621 --compact J674_OUT \\
        --trained J678_WIDE --bridge J684_OUT --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import compact_live as cl
from experiments.joint_goal_score import _strict_group_counts

EXPERIMENT_ID: str = "J685-visible-eval"
ARMS: Tuple[str, ...] = ("zero", "state", "prediction")
GOAL_VARIANTS: Tuple[str, ...] = ("early", "late", "never")
MEMORY_VARIANT: str = cl.MEMORY_VARIANT

EXPECTED_POLICIES: Tuple[str, ...] = cl.EXPECTED_POLICIES
EVAL_SEEDS: Tuple[int, ...] = tuple(range(686000, 686016))
DELAYS: Tuple[int, ...] = cl.DELAYS
ORDERS: Tuple[int, ...] = cl.ORDERS
GOALS: Tuple[int, ...] = cl.GOALS

SUCCESS_MIN: float = cl.SUCCESS_MIN
MIN_STRICT_GROUPS: int = cl.MIN_STRICT_GROUPS

BRIDGE_SHAPE: Tuple[int, int] = (7, 33)

SCHEDULE: Tuple[Tuple[str, str, str], ...] = tuple(
    (f"{arm}_{variant}", arm, variant)
    for arm in ARMS
    for variant in GOAL_VARIANTS
)
FILE_NAMES: Dict[str, str] = {key: f"{key}.jsonl" for key, *_ in SCHEDULE}
SCORES_FILE: str = cl.SCORES_FILE


def _get_visible_bridge() -> Any:
    """Lazy import of ``experiments.visible_bridge`` for mock testing."""
    from experiments import visible_bridge

    return visible_bridge


def _load_bridge_matrix(bridge_dir: Path | str, arm: str, name: str) -> np.ndarray:
    """Load the ``bridge`` [7, 33] FP32 array for a trained arm."""
    if arm == "zero":
        return np.zeros(BRIDGE_SHAPE, dtype=np.float32)
    path = Path(bridge_dir) / arm / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        if "bridge" not in data:
            raise KeyError(f"missing 'bridge' key in {path}")
        mat = np.asarray(data["bridge"], dtype=np.float32)
    if mat.shape != BRIDGE_SHAPE:
        raise ValueError(
            f"expected bridge shape {BRIDGE_SHAPE} in {path}, got {mat.shape}"
        )
    return mat


def _with_bridge(bundle: Dict[str, Any], bridge: np.ndarray) -> Dict[str, Any]:
    """Return a shallow copy of ``bundle`` with ``bridge`` set."""
    updated = dict(bundle)
    updated["bridge"] = bridge
    return updated


def _safety_clean(err: Dict[str, int]) -> bool:
    """True when invalid, timeouts, unsupported, and complete_reads are all 0."""
    return all(
        err[k] == 0 for k in ("invalid", "timeouts", "unsupported", "complete_reads")
    )


def score(
    root: Path | str,
    *,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    variant: str = MEMORY_VARIANT,
    success_min: float = SUCCESS_MIN,
    min_strict_groups: int = MIN_STRICT_GROUPS,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Independently replay and score all nine JSONL files under ``root``."""
    ps = cl._get_persistence_score()
    root_path = Path(root)
    mode_list = tuple(modes) if modes is not None else ps.MEMORY_MODES

    rows: Dict[str, List[Dict[str, Any]]] = {
        key: cl._load_jsonl(root_path / fname) for key, fname in FILE_NAMES.items()
    }

    replayed: Dict[str, Dict[str, Any]] = {}
    episodes: Dict[str, Dict[Tuple[Any, ...], bool]] = {}
    for key in FILE_NAMES:
        res = ps.score_memory_rows(
            rows[key],
            expected_policies=expected_policies,
            seeds=seeds,
            delays=delays,
            orders=orders,
            goals=goals,
            modes=mode_list,
            variant=variant,
            replay_fn=replay_fn,
        )
        replayed[key] = {"policies": res["policies"]}
        episodes[key] = res["episodes"]

    never_summaries = {
        arm: cl._summarize_never(rows[f"{arm}_never"], expected_policies)
        for arm in ARMS
    }

    early_errors: Dict[str, Dict[str, Dict[str, int]]] = {
        arm: {
            policy: cl._error_summary(replayed[f"{arm}_early"]["policies"][policy])
            for policy in sorted(expected_policies)
        }
        for arm in ARMS
    }
    late_errors: Dict[str, Dict[str, Dict[str, int]]] = {
        arm: {
            policy: cl._error_summary(replayed[f"{arm}_late"]["policies"][policy])
            for policy in sorted(expected_policies)
        }
        for arm in ARMS
    }

    policy_gates: Dict[str, Dict[str, Any]] = {}
    strict_groups_summary: Dict[str, Dict[str, int]] = {}
    failed_episodes: Dict[str, Dict[str, Any]] = {}

    total_early_fail = {arm: 0 for arm in ARMS}
    total_late_fail = {arm: 0 for arm in ARMS}

    all_no_early_increase = True
    all_no_late_regression = True
    all_treatments_ok = True

    for policy in sorted(expected_policies):
        g_counts: Dict[str, int] = {}
        for arm in ARMS:
            g_counts[arm] = _strict_group_counts(
                episodes[f"{arm}_late"],
                policy=policy,
                seeds=seeds,
                delays=delays,
                orders=orders,
                goals=goals,
                modes=("clean",),
            )["clean"]

        strict_groups_summary[policy] = {
            "zero_late": g_counts["zero"],
            "state_late": g_counts["state"],
            "prediction_late": g_counts["prediction"],
            "prediction_minus_zero": g_counts["prediction"] - g_counts["zero"],
            "prediction_minus_state": g_counts["prediction"] - g_counts["state"],
        }

        early_fail = {arm: early_errors[arm][policy]["failures"] for arm in ARMS}
        late_fail = {arm: late_errors[arm][policy]["failures"] for arm in ARMS}
        for arm in ARMS:
            total_early_fail[arm] += early_fail[arm]
            total_late_fail[arm] += late_fail[arm]

        no_early_increase_vs_zero = early_fail["prediction"] <= early_fail["zero"]
        no_early_increase_vs_state = early_fail["prediction"] <= early_fail["state"]
        no_early_increase = bool(
            no_early_increase_vs_zero and no_early_increase_vs_state
        )
        if not no_early_increase:
            all_no_early_increase = False

        no_late_safety_regression = all(
            late_errors["prediction"][policy][k] <= late_errors["zero"][policy][k]
            for k in ("invalid", "timeouts", "unsupported", "complete_reads")
        )
        no_late_regression = bool(
            late_fail["prediction"] <= late_fail["zero"]
            and g_counts["prediction"] >= g_counts["zero"]
            and no_late_safety_regression
        )
        if not no_late_regression:
            all_no_late_regression = False

        arm_checks: Dict[str, Dict[str, Any]] = {}
        policy_treatments_ok = True
        for arm in ARMS:
            early_gate = cl._timing_gate(
                replayed[f"{arm}_early"]["policies"][policy], mode_list, success_min
            )
            late_gate = cl._timing_gate(
                replayed[f"{arm}_late"]["policies"][policy], mode_list, success_min
            )
            never_ok = bool(never_summaries[arm]["policies"][policy]["all_safe"])
            early_safety_ok = _safety_clean(early_errors[arm][policy])
            late_safety_ok = _safety_clean(late_errors[arm][policy])
            strict_ok = bool(g_counts[arm] >= min_strict_groups)
            arm_ok = bool(
                strict_ok
                and early_gate["pass"]
                and late_gate["pass"]
                and early_safety_ok
                and late_safety_ok
                and never_ok
            )
            if not arm_ok:
                policy_treatments_ok = False
            arm_checks[arm] = {
                "strict_late_groups_ok": strict_ok,
                "early_ok": early_gate["pass"],
                "late_ok": late_gate["pass"],
                "early_safety_ok": early_safety_ok,
                "late_safety_ok": late_safety_ok,
                "never_all_safe": never_ok,
                "early_gate": early_gate,
                "late_gate": late_gate,
                "pass": arm_ok,
            }

        if not policy_treatments_ok:
            all_treatments_ok = False

        failed_episodes[policy] = {
            "early": {
                "zero": early_fail["zero"],
                "state": early_fail["state"],
                "prediction": early_fail["prediction"],
                "prediction_minus_zero": early_fail["prediction"] - early_fail["zero"],
                "prediction_minus_state": early_fail["prediction"] - early_fail["state"],
            },
            "late": {
                "zero": late_fail["zero"],
                "state": late_fail["state"],
                "prediction": late_fail["prediction"],
                "prediction_minus_zero": late_fail["prediction"] - late_fail["zero"],
                "prediction_minus_state": late_fail["prediction"] - late_fail["state"],
            },
        }

        policy_gates[policy] = {
            "arms": arm_checks,
            "no_early_increase_vs_zero": no_early_increase_vs_zero,
            "no_early_increase_vs_state": no_early_increase_vs_state,
            "no_early_increase": no_early_increase,
            "no_late_regression": no_late_regression,
            "treatments_ok": policy_treatments_ok,
            "pass": bool(
                policy_treatments_ok and no_early_increase and no_late_regression
            ),
        }

    fewer_early_than_zero = total_early_fail["prediction"] < total_early_fail["zero"]
    fewer_early_than_state = total_early_fail["prediction"] < total_early_fail["state"]
    erasing_loses_early_success = bool(fewer_early_than_zero)

    global_gates = {
        "fewer_early_than_zero": fewer_early_than_zero,
        "fewer_early_than_state": fewer_early_than_state,
        "erasing_loses_early_success": erasing_loses_early_success,
        "no_early_increase_per_fit": all_no_early_increase,
        "no_late_regression_per_fit": all_no_late_regression,
        "all_treatments_ok": all_treatments_ok,
        "total_early_failures": total_early_fail,
        "total_late_failures": total_late_fail,
    }
    overall_pass = bool(
        fewer_early_than_zero
        and fewer_early_than_state
        and erasing_loses_early_success
        and all_no_early_increase
        and all_no_late_regression
        and all_treatments_ok
    )

    counts = {key: len(rows[key]) for key in FILE_NAMES}

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": counts,
        "replayed": replayed,
        "never": never_summaries,
        "early_errors": early_errors,
        "late_errors": late_errors,
        "strict_groups": strict_groups_summary,
        "failed_episodes": failed_episodes,
        "policy_gates": policy_gates,
        "global_gates": global_gates,
        "overall_pass": overall_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    trained_dir: Path | str,
    bridge_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all nine visible-eval schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    cl._refuse_overwrite(out_path)

    vb = _get_visible_bridge()
    ll = cl._get_late_live()
    fe = cl._get_feedback_eval()
    if modes is None:
        modes = cl._get_memory_world().MODES

    step_fns = {
        arm: jax.jit(lambda b, obs, state, _arm=arm: vb.step(b, obs, state, arm=_arm))
        for arm in ARMS
    }

    bundles: Dict[str, Dict[str, Dict[str, Any]]] = {arm: {} for arm in ARMS}
    for name in expected_names:
        name_str = str(name)
        base_bundle = vb.load_bundle(
            base_dir, predictive_dir, fit_dir, compact_dir, trained_dir, name_str
        )
        for arm in ARMS:
            mat = _load_bridge_matrix(bridge_dir, arm, name_str)
            bundles[arm][name_str] = _with_bridge(base_bundle, mat)

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    with jax.default_matmul_precision("highest"):
        handles = {
            key: paths[key].open("x", encoding="utf-8") for key in FILE_NAMES
        }
        try:
            for name in expected_names:
                name_str = str(name)
                for seed in seed_list:
                    for delay in delays:
                        delay_i = int(delay)
                        for order in orders:
                            order_i = int(order)
                            for goal in goals:
                                goal_i = int(goal)
                                for mode in mode_list:
                                    for key, arm, goal_variant in SCHEDULE:
                                        encode_fn = ll.make_episode_encoder(
                                            goal_variant, delay_i
                                        )
                                        row = fe.run_memory_episode(
                                            policy_name=name_str,
                                            arm=MEMORY_VARIANT,
                                            seed=seed,
                                            delay=delay_i,
                                            order=order_i,
                                            goal=goal_i,
                                            mode=mode,
                                            params=bundles[arm][name_str],
                                            step_fn=step_fns[arm],
                                            encode_fn=encode_fn,
                                        )
                                        handles[key].write(json.dumps(row) + "\n")
                                        counts[key] += 1
        finally:
            for fh in handles.values():
                fh.close()

    scores = score(
        out_path,
        expected_policies=expected_names,
        seeds=seed_list,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
    )
    scores_path = out_path / SCORES_FILE
    scores_path.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": counts,
        "paths": {k: str(v) for k, v in paths.items()},
        "scores_path": str(scores_path),
        "scores": scores,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.visible_eval",
        description=f"{EXPERIMENT_ID} visible-goal bridge live evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cl._refuse_overwrite(args.out)
    result = run_eval(
        args.base,
        args.predictive,
        args.fit,
        args.compact,
        args.trained,
        args.bridge,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
