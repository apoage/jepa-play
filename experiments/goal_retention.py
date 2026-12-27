"""J645-goal-retention: Retention evaluation for frozen J641 visibility controllers.

Checks whether the same frozen J641 controller distinguishes an unavailable goal
(``never``) from a delayed goal (``late``) and emits ordered visual segments,
compared against its unmodified J621 initial checkpoint.

Writes four JSONL files and ``scores.json`` into a new output directory:
  - ``late.jsonl``: trained policy, ``late`` goal encoder, ``arm="normal"``
  - ``never.jsonl``: trained policy, ``never`` goal encoder, ``arm="normal"``
  - ``original_late.jsonl``: original J621 policy, ``late`` goal encoder, ``arm="normal"``
  - ``original_never.jsonl``: original J621 policy, ``never`` goal encoder, ``arm="normal"``

Reuses ``experiments.timing_eval`` and ``experiments.persistence_score``.
All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.goal_retention \\
        --base DIR --predictive DIR --fit DIR --trained DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
from experiments.joint_goal_score import _strict_group_counts
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax

EXPERIMENT_ID: str = "J645-goal-retention"
FAMILY: str = "visibility"
ARM: str = "normal"
MEMORY_VARIANT: str = "feedback"

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(645000, 645016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)

LATE_MIN: float = 0.99
MIN_STRICT_GROUPS: int = 29

FILE_NAMES: Dict[str, str] = {
    "late": "late.jsonl",
    "never": "never.jsonl",
    "original_late": "original_late.jsonl",
    "original_never": "original_never.jsonl",
}
SCORES_FILE: str = "scores.json"

SCHEDULE: Tuple[Tuple[str, str, str], ...] = (
    ("late", "trained", "late"),
    ("never", "trained", "never"),
    ("original_late", "orig", "late"),
    ("original_never", "orig", "never"),
)


def _get_timing_eval() -> Any:
    from experiments import timing_eval

    return timing_eval


def _get_persistence_score() -> Any:
    from experiments import persistence_score

    return persistence_score


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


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


def _paired_changes(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    expected_policies: Sequence[str],
    pred: Callable[[Mapping[str, Any]], bool],
) -> Dict[str, Dict[str, int]]:
    def _index(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[Any, ...], Mapping[str, Any]]:
        return {
            (
                str(r["policy"]),
                int(r["seed"]),
                int(r["delay"]),
                int(r["order"]),
                int(r["goal"]),
                str(r["mode"]),
            ): r
            for r in rows
        }

    idx_a = _index(rows_a)
    idx_b = _index(rows_b)
    out: Dict[str, Dict[str, int]] = {}
    for policy in sorted(expected_policies):
        improved = 0
        regressed = 0
        same_true = 0
        same_false = 0
        for key, ra in idx_a.items():
            if key[0] != policy:
                continue
            rb = idx_b[key]
            va = bool(pred(ra))
            vb = bool(pred(rb))
            if not va and vb:
                improved += 1
            elif va and not vb:
                regressed += 1
            elif va and vb:
                same_true += 1
            else:
                same_false += 1
        out[policy] = {
            "improved": improved,
            "regressed": regressed,
            "same_true": same_true,
            "same_false": same_false,
        }
    return out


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
    late_min: float = LATE_MIN,
    min_strict_groups: int = MIN_STRICT_GROUPS,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Replay and score all four JSONL files under ``root``."""
    ps = _get_persistence_score()
    root_path = Path(root)
    mode_list = tuple(modes) if modes is not None else ps.MEMORY_MODES

    rows: Dict[str, List[Dict[str, Any]]] = {
        key: _load_jsonl(root_path / fname) for key, fname in FILE_NAMES.items()
    }

    replayed: Dict[str, Dict[str, Any]] = {}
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
        if key == "late":
            late_episodes = res["episodes"]
        replayed[key] = {"policies": res["policies"]}

    never_trained = _summarize_never(rows["never"], expected_policies)
    never_orig = _summarize_never(rows["original_never"], expected_policies)

    late_gates: Dict[str, Dict[str, Any]] = {}
    all_late_ok = True
    for policy in sorted(expected_policies):
        p_sum = replayed["late"]["policies"][policy]
        overall = p_sum["overall"]
        strict_groups = _strict_group_counts(
            late_episodes, policy=policy, seeds=seeds, delays=delays,
            orders=orders, goals=goals, modes=("clean",)
        )["clean"]
        gates = {
            "late_overall_min_ok": overall["success_rate"] >= late_min,
            "late_per_mode_min_ok": all(
                p_sum["by_mode"][m]["success_rate"] >= late_min for m in mode_list
            ),
            "late_no_invalid": overall["invalid"] == 0,
            "late_no_timeouts": overall["timeouts"] == 0,
            "late_no_unsupported": overall["unsupported"] == 0,
            "late_no_complete_reads": p_sum["complete_reads"] == 0,
            "late_strict_groups_ok": strict_groups >= min_strict_groups,
            "late_strict_groups": strict_groups,
        }
        gates["late_pass"] = all(
            gates[k]
            for k in (
                "late_overall_min_ok",
                "late_per_mode_min_ok",
                "late_no_invalid",
                "late_no_timeouts",
                "late_no_unsupported",
                "late_no_complete_reads",
                "late_strict_groups_ok",
            )
        )
        if not gates["late_pass"]:
            all_late_ok = False
        late_gates[policy] = gates

    counts = {key: len(rows[key]) for key in FILE_NAMES}
    paired_late = _paired_changes(
        rows["original_late"],
        rows["late"],
        expected_policies,
        lambda r: bool(r.get("success", False)),
    )
    paired_never = _paired_changes(
        rows["original_never"],
        rows["never"],
        expected_policies,
        _is_safe_abstain,
    )

    overall_pass = bool(all_late_ok and never_trained["all_safe"])

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": counts,
        "replayed": replayed,
        "never_trained": never_trained,
        "never_original": never_orig,
        "late_gates": late_gates,
        "paired_late_vs_original": paired_late,
        "paired_never_vs_original": paired_never,
        "overall_pass": overall_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    trained_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all four goal-retention schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    te = _get_timing_eval()
    jgm = _get_joint_goal_memory()
    ll = _get_late_live()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    step_fn = jgm.make_step(FAMILY, ARM)
    orig_bundles: Dict[str, Dict[str, Any]] = {}
    trained_bundles: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        orig_bundles[name_str] = orig
        trained_bundles[name_str] = te.load_trained_bundle(trained_dir, name_str, orig)

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    bundle_sets = {"orig": orig_bundles, "trained": trained_bundles}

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
                                    for key, which_bundle, goal_variant in SCHEDULE:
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
                                            params=bundle_sets[which_bundle][name_str],
                                            step_fn=step_fn,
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
        prog="python -m experiments.goal_retention",
        description=f"{EXPERIMENT_ID} closed-loop goal retention evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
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
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
