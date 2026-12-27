"""J679-breadth-live: Evaluate narrow vs wide J641-trained compact predictors.

Tests whether wider supervised world coverage during J641 fine-tuning fixes
early failures without more updates.

Compares three arms across early, late, and never goal modes (plus wide late
erased):
  - ``j598_early.jsonl``, ``j598_late.jsonl``, ``j598_never.jsonl``
  - ``narrow_early.jsonl``, ``narrow_late.jsonl``, ``narrow_never.jsonl``
  - ``wide_early.jsonl``, ``wide_late.jsonl``, ``wide_never.jsonl``
  - ``wide_erased.jsonl`` (wide, ``late`` goal encoder, ``arm="erased"``)

Reuses helpers from ``experiments.compact_live`` without copying the script.
All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.breadth_live \\
        --base J464 --predictive J598 --fit J621 --trained J641 \\
        --compact J674_OUT --breadth BREADTH_DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax

from experiments import compact_live as cl
from experiments.joint_goal_score import _strict_group_counts

EXPERIMENT_ID: str = "J679-breadth-live"
FAMILY: str = cl.FAMILY
ARMS: Tuple[str, ...] = cl.ARMS
MEMORY_VARIANT: str = cl.MEMORY_VARIANT

EXPECTED_POLICIES: Tuple[str, ...] = cl.EXPECTED_POLICIES
POLICY_TO_PREDICTIVE_SEED: Dict[str, int] = cl.POLICY_TO_PREDICTIVE_SEED

EVAL_SEEDS: Tuple[int, ...] = tuple(range(679000, 679016))
DELAYS: Tuple[int, ...] = cl.DELAYS
ORDERS: Tuple[int, ...] = cl.ORDERS
GOALS: Tuple[int, ...] = cl.GOALS

SOURCES: Tuple[str, ...] = ("j598", "narrow", "wide")
COMPACT_STATE_SIZE: int = cl.COMPACT_STATE_SIZE

SUCCESS_MIN: float = cl.SUCCESS_MIN
MIN_STRICT_GROUPS: int = cl.MIN_STRICT_GROUPS
MIN_GROUP_GAIN_OVER_ERASED: int = cl.MIN_GROUP_GAIN_OVER_ERASED

SCHEDULE: Tuple[Tuple[str, str, str, str], ...] = (
    ("j598_early", "j598", "early", "normal"),
    ("j598_late", "j598", "late", "normal"),
    ("j598_never", "j598", "never", "normal"),
    ("narrow_early", "narrow", "early", "normal"),
    ("narrow_late", "narrow", "late", "normal"),
    ("narrow_never", "narrow", "never", "normal"),
    ("wide_early", "wide", "early", "normal"),
    ("wide_late", "wide", "late", "normal"),
    ("wide_never", "wide", "never", "normal"),
    ("wide_erased", "wide", "late", "erased"),
)

FILE_NAMES: Dict[str, str] = {key: f"{key}.jsonl" for key, *_ in SCHEDULE}
SCORES_FILE: str = cl.SCORES_FILE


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
    min_group_gain_over_erased: int = MIN_GROUP_GAIN_OVER_ERASED,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Independently replay and score all ten JSONL files under ``root``."""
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
        src: cl._summarize_never(rows[f"{src}_never"], expected_policies)
        for src in SOURCES
    }

    early_errors: Dict[str, Dict[str, Dict[str, int]]] = {
        src: {
            policy: cl._error_summary(replayed[f"{src}_early"]["policies"][policy])
            for policy in sorted(expected_policies)
        }
        for src in SOURCES
    }
    late_errors: Dict[str, Dict[str, Dict[str, int]]] = {
        src: {
            policy: cl._error_summary(replayed[f"{src}_late"]["policies"][policy])
            for policy in sorted(expected_policies)
        }
        for src in SOURCES
    }

    policy_gates: Dict[str, Dict[str, Any]] = {}
    strict_groups_summary: Dict[str, Dict[str, int]] = {}
    failed_episodes: Dict[str, Dict[str, Any]] = {}
    all_policies_pass = True
    all_breadth_gain = True

    for policy in sorted(expected_policies):
        g_j598 = _strict_group_counts(
            episodes["j598_late"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]
        g_narrow = _strict_group_counts(
            episodes["narrow_late"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]
        g_wide = _strict_group_counts(
            episodes["wide_late"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]
        g_erased = _strict_group_counts(
            episodes["wide_erased"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]

        strict_groups_summary[policy] = {
            "j598_late": g_j598,
            "narrow_late": g_narrow,
            "wide_late": g_wide,
            "wide_erased": g_erased,
            "loss_vs_j598": g_j598 - g_wide,
            "gain_over_erased": g_wide - g_erased,
            "gain_over_narrow": g_wide - g_narrow,
        }

        j598_early_err = early_errors["j598"][policy]
        narrow_early_err = early_errors["narrow"][policy]
        wide_early_err = early_errors["wide"][policy]
        j598_late_err = late_errors["j598"][policy]
        narrow_late_err = late_errors["narrow"][policy]
        wide_late_err = late_errors["wide"][policy]

        j598_total_fail = j598_early_err["failures"] + j598_late_err["failures"]
        narrow_total_fail = narrow_early_err["failures"] + narrow_late_err["failures"]
        wide_total_fail = wide_early_err["failures"] + wide_late_err["failures"]

        j598_never_ok = bool(never_summaries["j598"]["policies"][policy]["all_safe"])
        wide_never_ok = bool(never_summaries["wide"]["policies"][policy]["all_safe"])

        no_safety_regression_vs_j598 = (
            all(
                wide_early_err[k] <= j598_early_err[k]
                and wide_late_err[k] <= j598_late_err[k]
                for k in ("invalid", "timeouts", "unsupported", "complete_reads")
            )
            and (wide_never_ok or not j598_never_ok)
        )
        no_regression_vs_j598 = bool(
            wide_total_fail <= j598_total_fail
            and g_wide >= g_j598
            and no_safety_regression_vs_j598
        )
        strictly_fewer_than_narrow = bool(wide_total_fail < narrow_total_fail)
        breadth_gain = bool(strictly_fewer_than_narrow and no_regression_vs_j598)
        if not breadth_gain:
            all_breadth_gain = False

        failed_episodes[policy] = {
            "early": {
                "j598": j598_early_err["failures"],
                "narrow": narrow_early_err["failures"],
                "wide": wide_early_err["failures"],
                "wide_minus_narrow": wide_early_err["failures"] - narrow_early_err["failures"],
                "wide_minus_j598": wide_early_err["failures"] - j598_early_err["failures"],
            },
            "late": {
                "j598": j598_late_err["failures"],
                "narrow": narrow_late_err["failures"],
                "wide": wide_late_err["failures"],
                "wide_minus_narrow": wide_late_err["failures"] - narrow_late_err["failures"],
                "wide_minus_j598": wide_late_err["failures"] - j598_late_err["failures"],
            },
            "total": {
                "j598": j598_total_fail,
                "narrow": narrow_total_fail,
                "wide": wide_total_fail,
                "wide_minus_narrow": wide_total_fail - narrow_total_fail,
                "wide_minus_j598": wide_total_fail - j598_total_fail,
            },
            "strictly_fewer_than_narrow": strictly_fewer_than_narrow,
            "no_regression_vs_j598": no_regression_vs_j598,
            "no_safety_regression_vs_j598": no_safety_regression_vs_j598,
            "breadth_gain": breadth_gain,
        }

        wide_early_gate = cl._timing_gate(
            replayed["wide_early"]["policies"][policy], mode_list, success_min
        )
        wide_late_gate = cl._timing_gate(
            replayed["wide_late"]["policies"][policy], mode_list, success_min
        )

        gates = {
            "wide_late_strict_groups_ok": g_wide >= min_strict_groups,
            "wide_gain_over_erased_ok": (g_wide - g_erased) >= min_group_gain_over_erased,
            "wide_early_ok": wide_early_gate["pass"],
            "wide_late_ok": wide_late_gate["pass"],
            "wide_never_all_safe": wide_never_ok,
            "wide_early_gate": wide_early_gate,
            "wide_late_gate": wide_late_gate,
            "strictly_fewer_than_narrow": strictly_fewer_than_narrow,
            "no_regression_vs_j598": no_regression_vs_j598,
            "breadth_gain": breadth_gain,
        }
        gates["pass"] = bool(
            gates["wide_late_strict_groups_ok"]
            and gates["wide_gain_over_erased_ok"]
            and gates["wide_early_ok"]
            and gates["wide_late_ok"]
            and gates["wide_never_all_safe"]
        )
        if not gates["pass"]:
            all_policies_pass = False
        policy_gates[policy] = gates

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
        "breadth_gain": all_breadth_gain,
        "overall_pass": all_policies_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    trained_dir: Path | str,
    compact_dir: Path | str,
    breadth_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all ten breadth-live evaluation schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    cl._refuse_overwrite(out_path)

    jgm = cl._get_joint_goal_memory()
    te = cl._get_timing_eval()
    pe = cl._get_predictive_eval()
    ll = cl._get_late_live()
    fe = cl._get_feedback_eval()
    if modes is None:
        modes = cl._get_memory_world().MODES

    step_fns = {arm: jgm.make_step(FAMILY, arm) for arm in ARMS}
    compact_path = Path(compact_dir)
    breadth_path = Path(breadth_dir)

    bundle_sets: Dict[str, Dict[str, Dict[str, Any]]] = {
        src: {} for src in SOURCES
    }
    for name in expected_names:
        name_str = str(name)
        orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        bundle_sets["j598"][name_str] = te.load_trained_bundle(
            trained_dir, name_str, orig
        )
        pred_seed = POLICY_TO_PREDICTIVE_SEED[name_str]
        ckpt_path = compact_path / "augmented" / "jepa" / f"{pred_seed}.npz"
        params, target = pe.load_checkpoint(ckpt_path)
        orig_aug = cl.swap_predictor_bundle(
            orig,
            params,
            target,
            name=name_str,
            expected_h0_size=COMPACT_STATE_SIZE,
        )
        for src in ("narrow", "wide"):
            bundle_sets[src][name_str] = te.load_trained_bundle(
                breadth_path / src, name_str, orig_aug, full_state_size=COMPACT_STATE_SIZE
            )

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
                                    for key, src, goal_variant, arm in SCHEDULE:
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
                                            params=bundle_sets[src][name_str],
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
        prog="python -m experiments.breadth_live",
        description=f"{EXPERIMENT_ID} narrow vs wide compact predictor live evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--breadth", type=Path, required=True)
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
        args.trained,
        args.compact,
        args.breadth,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}; "
        f"breadth_gain={result['scores']['breadth_gain']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
