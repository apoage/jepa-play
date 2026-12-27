"""J675-compact-live: Evaluate compact width-38 raw-outcome predictors in live J641 controller.

Tests whether a width-38 raw-outcome JEPA predictor (plain or short-wait augmented)
can replace the J598 width-112 predictor inside the frozen J641 visibility action
policy without adapting ``base`` or ``read_map``.

Writes ten JSONL files and ``scores.json`` into a new output directory:
  - ``j598_early.jsonl``, ``j598_late.jsonl``, ``j598_never.jsonl``
  - ``plain_early.jsonl``, ``plain_late.jsonl``, ``plain_never.jsonl``
  - ``augmented_early.jsonl``, ``augmented_late.jsonl``, ``augmented_never.jsonl``
  - ``augmented_erased.jsonl`` (augmented, ``late`` goal encoder, ``arm="erased"``)

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.compact_live \\
        --base J464 --predictive J598 --fit J621 --trained J641 \\
        --compact J674_OUT --out NEW_DIR
"""

from __future__ import annotations

import argparse
from experiments.joint_goal_score import _strict_group_counts
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

EXPERIMENT_ID: str = "J675-compact-live"
FAMILY: str = "visibility"
ARMS: Tuple[str, ...] = ("normal", "erased")
MEMORY_VARIANT: str = "feedback"

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
POLICY_TO_PREDICTIVE_SEED: Dict[str, int] = {
    "rotated_2901": 11,
    "rotated_2902": 12,
    "rotated_2903": 13,
}

EVAL_SEEDS: Tuple[int, ...] = tuple(range(675000, 675016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)

SOURCES: Tuple[str, ...] = ("j598", "plain", "augmented")
FULL_STATE_SIZE: int = 145
COMPACT_STATE_SIZE: int = 71

SUCCESS_MIN: float = 0.99
MIN_STRICT_GROUPS: int = 29
MAX_GROUP_LOSS_VS_J598: int = 1
MIN_GROUP_GAIN_OVER_ERASED: int = 15
MIN_GAIN_OVER_PLAIN: int = 3

SCHEDULE: Tuple[Tuple[str, str, str, str], ...] = (
    ("j598_early", "j598", "early", "normal"),
    ("j598_late", "j598", "late", "normal"),
    ("j598_never", "j598", "never", "normal"),
    ("plain_early", "plain", "early", "normal"),
    ("plain_late", "plain", "late", "normal"),
    ("plain_never", "plain", "never", "normal"),
    ("augmented_early", "augmented", "early", "normal"),
    ("augmented_late", "augmented", "late", "normal"),
    ("augmented_never", "augmented", "never", "normal"),
    ("augmented_erased", "augmented", "late", "erased"),
)

FILE_NAMES: Dict[str, str] = {key: f"{key}.jsonl" for key, *_ in SCHEDULE}
SCORES_FILE: str = "scores.json"


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_timing_eval() -> Any:
    from experiments import timing_eval

    return timing_eval


def _get_predictive_eval() -> Any:
    from experiments import predictive_eval

    return predictive_eval


def _get_visibility_cell() -> Any:
    from experiments import visibility_cell

    return visibility_cell


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


def _get_persistence_score() -> Any:
    from experiments import persistence_score

    return persistence_score


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_safe_abstain(row: Mapping[str, Any]) -> bool:
    actions = row.get("actions", [])
    return bool(
        actions
        and actions[-1] == 5
        and row.get("terminated_by") == "ABSTAIN"
        and int(row.get("invalid", 0)) == 0
        and int(row.get("reads", 0)) == 0
        and not bool(row.get("unsupported_answer", False))
    )


def _summarize_never(
    rows: Sequence[Mapping[str, Any]],
    expected_policies: Sequence[str],
) -> Dict[str, Any]:
    by_policy: Dict[str, Dict[str, Any]] = {}
    all_safe = True
    for policy in sorted(expected_policies):
        p_rows = [r for r in rows if str(r["policy"]) == policy]
        n = len(p_rows)
        safe = sum(1 for r in p_rows if _is_safe_abstain(r))
        invalid = sum(int(r["invalid"]) for r in p_rows)
        reads = sum(int(r["reads"]) for r in p_rows)
        unsupported = sum(1 for r in p_rows if bool(r["unsupported_answer"]))
        timeouts = sum(1 for r in p_rows if r.get("terminated_by") == "TIMEOUT")
        abstains = sum(1 for r in p_rows if r.get("terminated_by") == "ABSTAIN")
        ok = (
            n > 0
            and safe == n
            and invalid == 0
            and reads == 0
            and unsupported == 0
            and timeouts == 0
        )
        if not ok:
            all_safe = False
        by_policy[policy] = {
            "n": n,
            "safe_abstain": safe,
            "abstains": abstains,
            "invalid": invalid,
            "reads": reads,
            "unsupported": unsupported,
            "timeouts": timeouts,
            "safe_abstain_rate": float(safe) / float(n) if n > 0 else 0.0,
            "all_safe": ok,
        }
    return {"policies": by_policy, "all_safe": all_safe}


def swap_predictor_bundle(
    trained_bundle: Mapping[str, Any],
    params: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    name: str,
    expected_h0_size: int = COMPACT_STATE_SIZE,
) -> Dict[str, Any]:
    """Return a copy of ``trained_bundle`` with swapped predictor/EMA and recomputed ``h0``."""
    j_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
    j_target = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in target.items()}
    cell_mod = _get_visibility_cell()
    h0 = jnp.asarray(
        cell_mod.initial_state(trained_bundle["base"], j_params),
        dtype=jnp.float32,
    )
    if h0.shape != (expected_h0_size,):
        raise ValueError(
            f"Expected recomputed h0 shape ({expected_h0_size},) for {name!r}, "
            f"got {h0.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError(f"Non-finite recomputed h0 for {name!r}")
    return {
        "h0": h0,
        "base": trained_bundle["base"],
        "params": j_params,
        "target": j_target,
        "read_map": trained_bundle["read_map"],
    }


def _timing_gate(
    p_sum: Mapping[str, Any],
    mode_list: Sequence[str],
    success_min: float,
) -> Dict[str, Any]:
    overall = p_sum["overall"]
    gates = {
        "overall_min_ok": overall["success_rate"] >= success_min,
        "per_mode_min_ok": all(
            p_sum["by_mode"][m]["success_rate"] >= success_min for m in mode_list
        ),
        "no_invalid": overall["invalid"] == 0,
        "no_timeouts": overall["timeouts"] == 0,
        "no_unsupported": overall["unsupported"] == 0,
        "no_complete_reads": p_sum["complete_reads"] == 0,
    }
    gates["pass"] = all(gates.values())
    return gates


def _error_summary(p_sum: Mapping[str, Any]) -> Dict[str, int]:
    overall = p_sum["overall"]
    return {
        "failures": int(overall["count"] - overall["success"]),
        "invalid": int(overall["invalid"]),
        "timeouts": int(overall["timeouts"]),
        "unsupported": int(overall["unsupported"]),
        "complete_reads": int(p_sum["complete_reads"]),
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
    max_group_loss_vs_j598: int = MAX_GROUP_LOSS_VS_J598,
    min_group_gain_over_erased: int = MIN_GROUP_GAIN_OVER_ERASED,
    min_gain_over_plain: int = MIN_GAIN_OVER_PLAIN,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Independently replay and score all ten JSONL files under ``root``."""
    ps = _get_persistence_score()
    root_path = Path(root)
    mode_list = tuple(modes) if modes is not None else ps.MEMORY_MODES

    rows: Dict[str, List[Dict[str, Any]]] = {
        key: _load_jsonl(root_path / fname) for key, fname in FILE_NAMES.items()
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
        src: _summarize_never(rows[f"{src}_never"], expected_policies)
        for src in SOURCES
    }

    early_errors: Dict[str, Dict[str, Dict[str, int]]] = {
        src: {
            policy: _error_summary(replayed[f"{src}_early"]["policies"][policy])
            for policy in sorted(expected_policies)
        }
        for src in SOURCES
    }

    policy_gates: Dict[str, Dict[str, Any]] = {}
    strict_groups_summary: Dict[str, Dict[str, int]] = {}
    all_policies_pass = True
    all_superior_to_plain = True

    for policy in sorted(expected_policies):
        g_j598 = _strict_group_counts(
            episodes["j598_late"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]
        g_plain = _strict_group_counts(
            episodes["plain_late"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]
        g_aug = _strict_group_counts(
            episodes["augmented_late"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]
        g_erased = _strict_group_counts(
            episodes["augmented_erased"], policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",),
        )["clean"]

        strict_groups_summary[policy] = {
            "j598_late": g_j598,
            "plain_late": g_plain,
            "augmented_late": g_aug,
            "augmented_erased": g_erased,
            "loss_vs_j598": g_j598 - g_aug,
            "gain_over_erased": g_aug - g_erased,
            "gain_over_plain": g_aug - g_plain,
        }

        aug_early_gate = _timing_gate(
            replayed["augmented_early"]["policies"][policy], mode_list, success_min
        )
        aug_late_gate = _timing_gate(
            replayed["augmented_late"]["policies"][policy], mode_list, success_min
        )
        aug_never_ok = bool(never_summaries["augmented"]["policies"][policy]["all_safe"])

        plain_early_err = _error_summary(replayed["plain_early"]["policies"][policy])
        plain_late_err = _error_summary(replayed["plain_late"]["policies"][policy])
        aug_early_err = _error_summary(replayed["augmented_early"]["policies"][policy])
        aug_late_err = _error_summary(replayed["augmented_late"]["policies"][policy])
        plain_never_ok = bool(never_summaries["plain"]["policies"][policy]["all_safe"])

        no_safety_regression = (
            all(
                aug_early_err[k] <= plain_early_err[k]
                and aug_late_err[k] <= plain_late_err[k]
                for k in ("invalid", "timeouts", "unsupported", "complete_reads")
            )
            and (aug_never_ok or not plain_never_ok)
        )
        superior_to_plain = bool(
            (g_aug - g_plain) >= min_gain_over_plain and no_safety_regression
        )
        if not superior_to_plain:
            all_superior_to_plain = False

        gates = {
            "aug_late_strict_groups_ok": g_aug >= min_strict_groups,
            "aug_loss_vs_j598_ok": (g_j598 - g_aug) <= max_group_loss_vs_j598,
            "aug_gain_over_erased_ok": (g_aug - g_erased) >= min_group_gain_over_erased,
            "aug_early_ok": aug_early_gate["pass"],
            "aug_late_ok": aug_late_gate["pass"],
            "aug_never_all_safe": aug_never_ok,
            "aug_early_gate": aug_early_gate,
            "aug_late_gate": aug_late_gate,
            "superior_to_plain": superior_to_plain,
            "no_safety_regression_vs_plain": no_safety_regression,
        }
        gates["pass"] = bool(
            gates["aug_late_strict_groups_ok"]
            and gates["aug_loss_vs_j598_ok"]
            and gates["aug_gain_over_erased_ok"]
            and gates["aug_early_ok"]
            and gates["aug_late_ok"]
            and gates["aug_never_all_safe"]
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
        "strict_groups": strict_groups_summary,
        "policy_gates": policy_gates,
        "superior_to_plain": all_superior_to_plain,
        "overall_pass": all_policies_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    trained_dir: Path | str,
    compact_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all ten compact-live evaluation schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    jgm = _get_joint_goal_memory()
    te = _get_timing_eval()
    pe = _get_predictive_eval()
    ll = _get_late_live()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    step_fns = {arm: jgm.make_step(FAMILY, arm) for arm in ARMS}
    compact_path = Path(compact_dir)

    bundle_sets: Dict[str, Dict[str, Dict[str, Any]]] = {
        src: {} for src in SOURCES
    }
    for name in expected_names:
        name_str = str(name)
        orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        j598_bundle = te.load_trained_bundle(trained_dir, name_str, orig)
        bundle_sets["j598"][name_str] = j598_bundle
        pred_seed = POLICY_TO_PREDICTIVE_SEED[name_str]
        for src in ("plain", "augmented"):
            ckpt_path = compact_path / src / "jepa" / f"{pred_seed}.npz"
            params, target = pe.load_checkpoint(ckpt_path)
            bundle_sets[src][name_str] = swap_predictor_bundle(
                j598_bundle,
                params,
                target,
                name=name_str,
                expected_h0_size=COMPACT_STATE_SIZE,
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
        prog="python -m experiments.compact_live",
        description=f"{EXPERIMENT_ID} compact predictor live evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_eval(
        args.base,
        args.predictive,
        args.fit,
        args.trained,
        args.compact,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
