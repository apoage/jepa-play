"""J688-feedback-rollout: Evaluate predictive feedback bridge against cut and readout controls.

Compares three arms on the frozen J678 wide policy across early, late, and never
goal modes (9 JSONLs total):
  - ``cut``:      ``visible_bridge.step(..., arm="prediction")`` with the feedback bridge matrix.
  - ``readout``:  ``visible_bridge.step(..., arm="prediction")`` with the J684 prediction bridge matrix.
  - ``feedback``: ``feedback_bridge.step(...)`` with the feedback bridge matrix.

Reuses ``visible_eval.score`` with the explicit arm mapping:
  - ``zero``       -> ``cut``
  - ``state``      -> ``readout``
  - ``prediction`` -> ``feedback``

Reports absolute (treatment-only) and comparative gates separately, alongside
per-fit comparisons and paired later live action differences between ``feedback``
and ``cut``.

CLI:
    python -m experiments.feedback_rollout \\
        --base J464 --predictive J598 --fit J621 --compact J674_OUT \\
        --trained J678_WIDE --bridge J684_OUT --feedback J687_OUT --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import compact_live as cl
from experiments import visible_eval as ve

EXPERIMENT_ID: str = "J688-feedback-rollout"
ARMS: Tuple[str, ...] = ("cut", "readout", "feedback")
GOAL_VARIANTS: Tuple[str, ...] = ve.GOAL_VARIANTS
MEMORY_VARIANT: str = ve.MEMORY_VARIANT

ARM_MAPPING: Dict[str, str] = {
    "zero": "cut",
    "state": "readout",
    "prediction": "feedback",
}

EXPECTED_POLICIES: Tuple[str, ...] = ve.EXPECTED_POLICIES
EVAL_SEEDS: Tuple[int, ...] = tuple(range(688000, 688016))
DELAYS: Tuple[int, ...] = ve.DELAYS
ORDERS: Tuple[int, ...] = ve.ORDERS
GOALS: Tuple[int, ...] = ve.GOALS

SUCCESS_MIN: float = ve.SUCCESS_MIN
MIN_STRICT_GROUPS: int = ve.MIN_STRICT_GROUPS
BRIDGE_SHAPE: Tuple[int, int] = ve.BRIDGE_SHAPE

SCHEDULE: Tuple[Tuple[str, str, str], ...] = tuple(
    (f"{arm}_{variant}", arm, variant)
    for arm in ARMS
    for variant in GOAL_VARIANTS
)
FILE_NAMES: Dict[str, str] = {key: f"{key}.jsonl" for key, *_ in SCHEDULE}
SCORES_FILE: str = ve.SCORES_FILE


def _get_feedback_bridge() -> Any:
    """Lazy import of ``experiments.feedback_bridge`` for mock testing."""
    from experiments import feedback_bridge

    return feedback_bridge


def _get_visible_bridge() -> Any:
    """Lazy import of ``experiments.visible_bridge`` for mock testing."""
    from experiments import visible_bridge

    return visible_bridge


def _load_bridge_matrix(
    bridge_dir: Path | str, subdir: str, name: str
) -> np.ndarray:
    """Load the ``bridge`` [7, 33] FP32 array from ``<bridge_dir>/<subdir>/<name>.npz``."""
    path = Path(bridge_dir) / subdir / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        if "bridge" not in data:
            raise KeyError(f"missing 'bridge' key in {path}")
        mat = np.asarray(data["bridge"], dtype=np.float32)
    if mat.shape != BRIDGE_SHAPE:
        raise ValueError(
            f"expected bridge shape {BRIDGE_SHAPE} in {path}, got {mat.shape}"
        )
    return mat


def _episode_pair_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    """Key identifying a paired episode across arms."""
    return (
        row.get("policy"),
        row.get("seed"),
        row.get("delay"),
        row.get("order"),
        row.get("goal"),
        row.get("mode"),
    )


def _paired_later_action_diffs(
    feedback_rows: Sequence[Dict[str, Any]],
    cut_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Count paired later live action changes (index >= 1) between feedback and cut."""
    cut_by_key = {_episode_pair_key(r): r for r in cut_rows}
    total_pairs = 0
    episodes_with_change = 0
    total_later_changes = 0
    per_policy: Dict[str, Dict[str, int]] = {}

    for fb_row in feedback_rows:
        key = _episode_pair_key(fb_row)
        cut_row = cut_by_key.get(key)
        if cut_row is None:
            continue
        total_pairs += 1
        policy = str(fb_row.get("policy", ""))
        p_stats = per_policy.setdefault(
            policy,
            {"pairs": 0, "episodes_with_later_change": 0, "later_action_changes": 0},
        )
        p_stats["pairs"] += 1

        fb_actions = fb_row.get("actions") or []
        cut_actions = cut_row.get("actions") or []
        min_len = min(len(fb_actions), len(cut_actions))
        later_diffs = sum(
            1 for i in range(1, min_len) if fb_actions[i] != cut_actions[i]
        )
        if fb_actions[:1] != cut_actions[:1]:
            raise ValueError("Feedback changed the initial action before any carry")
        if len(fb_actions) != len(cut_actions) and not later_diffs:
            raise ValueError("Unequal trajectory lengths without a prior action change")

        if later_diffs > 0:
            episodes_with_change += 1
            total_later_changes += later_diffs
            p_stats["episodes_with_later_change"] += 1
            p_stats["later_action_changes"] += later_diffs

    return {
        "total_pairs": total_pairs,
        "episodes_with_later_change": episodes_with_change,
        "total_later_action_changes": total_later_changes,
        "per_policy": per_policy,
    }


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
    """Independently replay and score all nine JSONL files under ``root``.

    Reuses ``visible_eval.score`` via a temporary symlink directory with the
    explicit mapping ``zero=cut``, ``state=readout``, ``prediction=feedback``.
    """
    root_path = Path(root)
    rows: Dict[str, List[Dict[str, Any]]] = {
        key: cl._load_jsonl(root_path / fname) for key, fname in FILE_NAMES.items()
    }

    with tempfile.TemporaryDirectory(prefix="j688_score_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for ve_arm, fb_arm in ARM_MAPPING.items():
            for gv in GOAL_VARIANTS:
                src = (root_path / f"{fb_arm}_{gv}.jsonl").resolve()
                dst = tmp_path / f"{ve_arm}_{gv}.jsonl"
                dst.symlink_to(src)

        ve_scores = ve.score(
            tmp_path,
            expected_policies=expected_policies,
            seeds=seeds,
            delays=delays,
            orders=orders,
            goals=goals,
            modes=modes,
            variant=variant,
            success_min=success_min,
            min_strict_groups=min_strict_groups,
            replay_fn=replay_fn,
        )

    # Paired later live action differences vs cut
    later_action_diffs: Dict[str, Any] = {}
    total_later_changes = 0
    for gv in ("early", "late"):
        diff = _paired_later_action_diffs(
            rows[f"feedback_{gv}"], rows[f"cut_{gv}"]
        )
        later_action_diffs[gv] = diff
        total_later_changes += diff["total_later_action_changes"]

    # Separate absolute (treatment = feedback) and comparative gates
    abs_per_fit: Dict[str, Dict[str, Any]] = {}
    comp_per_fit: Dict[str, Dict[str, Any]] = {}
    all_feedback_abs_ok = True
    all_no_early_reg_cut = True
    all_no_early_reg_readout = True
    all_no_late_reg_cut = True
    all_no_late_reg_readout = True

    for policy in sorted(expected_policies):
        pg = ve_scores["policy_gates"][policy]
        fb_arm_gate = pg["arms"]["prediction"]
        abs_per_fit[policy] = fb_arm_gate
        if not fb_arm_gate["pass"]:
            all_feedback_abs_ok = False

        no_early_vs_cut = bool(pg["no_early_increase_vs_zero"])
        no_early_vs_readout = bool(pg["no_early_increase_vs_state"])
        no_late_vs_cut = bool(pg["no_late_regression"])

        fb_late_err = ve_scores["late_errors"]["prediction"][policy]
        ro_late_err = ve_scores["late_errors"]["state"][policy]
        sg = ve_scores["strict_groups"][policy]
        no_late_safety_vs_readout = all(
            fb_late_err[k] <= ro_late_err[k]
            for k in ("invalid", "timeouts", "unsupported", "complete_reads")
        )
        no_late_vs_readout = bool(
            fb_late_err["failures"] <= ro_late_err["failures"]
            and sg["prediction_late"] >= sg["state_late"]
            and no_late_safety_vs_readout
        )

        if not no_early_vs_cut:
            all_no_early_reg_cut = False
        if not no_early_vs_readout:
            all_no_early_reg_readout = False
        if not no_late_vs_cut:
            all_no_late_reg_cut = False
        if not no_late_vs_readout:
            all_no_late_reg_readout = False

        comp_per_fit[policy] = {
            "no_early_regression_vs_cut": no_early_vs_cut,
            "no_early_regression_vs_readout": no_early_vs_readout,
            "no_late_regression_vs_cut": no_late_vs_cut,
            "no_late_regression_vs_readout": no_late_vs_readout,
            "strict_groups": {
                "cut_late": sg["zero_late"],
                "readout_late": sg["state_late"],
                "feedback_late": sg["prediction_late"],
                "feedback_minus_cut": sg["prediction_minus_zero"],
                "feedback_minus_readout": sg["prediction_minus_state"],
            },
            "failed_episodes": {
                "early": {
                    "cut": ve_scores["failed_episodes"][policy]["early"]["zero"],
                    "readout": ve_scores["failed_episodes"][policy]["early"]["state"],
                    "feedback": ve_scores["failed_episodes"][policy]["early"]["prediction"],
                    "feedback_minus_cut": ve_scores["failed_episodes"][policy]["early"]["prediction_minus_zero"],
                    "feedback_minus_readout": ve_scores["failed_episodes"][policy]["early"]["prediction_minus_state"],
                },
                "late": {
                    "cut": ve_scores["failed_episodes"][policy]["late"]["zero"],
                    "readout": ve_scores["failed_episodes"][policy]["late"]["state"],
                    "feedback": ve_scores["failed_episodes"][policy]["late"]["prediction"],
                    "feedback_minus_cut": ve_scores["failed_episodes"][policy]["late"]["prediction_minus_zero"],
                    "feedback_minus_readout": ve_scores["failed_episodes"][policy]["late"]["prediction_minus_state"],
                },
            },
        }

    gg = ve_scores["global_gates"]
    fewer_early_than_cut = bool(gg["fewer_early_than_zero"])
    fewer_early_than_readout = bool(gg["fewer_early_than_state"])
    at_least_one_later_change = bool(total_later_changes >= 1)

    absolute_gates = {
        "per_fit": abs_per_fit,
        "all_feedback_fits_ok": all_feedback_abs_ok,
        "pass": all_feedback_abs_ok,
    }
    comparative_gates = {
        "fewer_early_than_cut": fewer_early_than_cut,
        "fewer_early_than_readout": fewer_early_than_readout,
        "no_early_regression_per_fit_vs_cut": all_no_early_reg_cut,
        "no_early_regression_per_fit_vs_readout": all_no_early_reg_readout,
        "no_late_regression_per_fit_vs_cut": all_no_late_reg_cut,
        "no_late_regression_per_fit_vs_readout": all_no_late_reg_readout,
        "at_least_one_later_action_change_vs_cut": at_least_one_later_change,
        "total_later_action_changes_vs_cut": total_later_changes,
        "total_early_failures": {
            "cut": gg["total_early_failures"]["zero"],
            "readout": gg["total_early_failures"]["state"],
            "feedback": gg["total_early_failures"]["prediction"],
        },
        "total_late_failures": {
            "cut": gg["total_late_failures"]["zero"],
            "readout": gg["total_late_failures"]["state"],
            "feedback": gg["total_late_failures"]["prediction"],
        },
        "per_fit": comp_per_fit,
        "pass": bool(
            fewer_early_than_cut
            and fewer_early_than_readout
            and all_no_early_reg_cut
            and all_no_early_reg_readout
            and all_no_late_reg_cut
            and all_no_late_reg_readout
            and at_least_one_later_change
        ),
    }

    overall_pass = bool(absolute_gates["pass"] and comparative_gates["pass"])
    counts = {key: len(rows[key]) for key in FILE_NAMES}

    return {
        "experiment_id": EXPERIMENT_ID,
        "arm_mapping": dict(ARM_MAPPING),
        "counts": counts,
        "later_action_diffs_vs_cut": later_action_diffs,
        "absolute_gates": absolute_gates,
        "comparative_gates": comparative_gates,
        "visible_eval_scores": ve_scores,
        "overall_pass": overall_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    trained_dir: Path | str,
    bridge_dir: Path | str,
    feedback_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all nine feedback-rollout schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    cl._refuse_overwrite(out_path)

    vb = _get_visible_bridge()
    fb = _get_feedback_bridge()
    ll = cl._get_late_live()
    fe = cl._get_feedback_eval()
    if modes is None:
        modes = cl._get_memory_world().MODES

    step_fns = {
        "cut": jax.jit(lambda b, obs, state: vb.step(b, obs, state, arm="prediction")),
        "readout": jax.jit(
            lambda b, obs, state: vb.step(b, obs, state, arm="prediction")
        ),
        "feedback": jax.jit(lambda b, obs, state: fb.step(b, obs, state)),
    }

    bundles: Dict[str, Dict[str, Dict[str, Any]]] = {arm: {} for arm in ARMS}
    for name in expected_names:
        name_str = str(name)
        base_bundle = vb.load_bundle(
            base_dir, predictive_dir, fit_dir, compact_dir, trained_dir, name_str
        )
        fb_mat = _load_bridge_matrix(feedback_dir, "feedback", name_str)
        ro_mat = _load_bridge_matrix(bridge_dir, "prediction", name_str)
        bundles["cut"][name_str] = ve._with_bridge(base_bundle, fb_mat)
        bundles["readout"][name_str] = ve._with_bridge(base_bundle, ro_mat)
        bundles["feedback"][name_str] = ve._with_bridge(base_bundle, fb_mat)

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
        prog="python -m experiments.feedback_rollout",
        description=f"{EXPERIMENT_ID} predictive feedback bridge live evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, required=True)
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
        args.feedback,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
