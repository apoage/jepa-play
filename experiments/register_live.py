"""J699-register-live: Closed-loop evaluation for J697 persistent goal register.

Evaluates the three arms (``learned``, ``always``, ``cut``) of
``experiments.goal_register`` across the J691 goal-pulse schedules
(``pulse``, ``sustained``, ``erased`` x ``retain``, ``revise``) and an
independent ``never`` (missing-goal) safety rollout via
``experiments.late_live.make_episode_encoder("never", delay)``.

For each arm, writes into ``OUT/<arm>/``:
  - ``pulse_retain.jsonl``, ``pulse_revise.jsonl``
  - ``sustained_retain.jsonl``, ``sustained_revise.jsonl``
  - ``erased_retain.jsonl``, ``erased_revise.jsonl``
  - ``never.jsonl``
  - ``scores.json`` (J692 ``pulse_score.score`` output with explicit seeds)

Writes top-level ``OUT/scores.json`` combining J692 absolute gates,
control-margin gates (``learned - always >= 15`` and ``learned - cut >= 15``
pulse strict groups per policy/delay), and independent ``never`` safety gates
(all ``ABSTAIN`` with zero reads, invalid actions, timeouts, or unsupported
answers).

All sibling ``experiments.*`` imports are lazy for CPU mock testing.

CLI:
    python -m experiments.register_live \\
        --base BASE --predictive PRED --fit FIT --compact COMPACT \\
        --trained TRAINED --register REG_DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J699-register-live"
MEMORY_VARIANT: str = "feedback"
MODE: str = "offline_complete"

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(697000, 697032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)

ARMS: Tuple[str, ...] = ("learned", "always", "cut")
CONTROL_ARMS: Tuple[str, ...] = ("always", "cut")
CONTROL_STRICT_MARGIN_MIN: int = 15
GATE_KEY: str = "gate"
GATE_SHAPE: Tuple[int, ...] = (65,)

NEVER_FILE: str = "never.jsonl"
SCORES_FILE: str = "scores.json"


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def _get_goal_register() -> Any:
    from experiments import goal_register

    return goal_register


def _get_goal_pulse() -> Any:
    from experiments import goal_pulse

    return goal_pulse


def _get_pulse_score() -> Any:
    from experiments import pulse_score

    return pulse_score


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_persistence_score() -> Any:
    from experiments import persistence_score

    return persistence_score


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_feedback_batch() -> Any:
    from experiments import feedback_batch

    return feedback_batch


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


def _load_gate(register_dir: Path | str, name: str) -> np.ndarray:
    path = Path(register_dir) / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing register gate checkpoint: {path}")
    with np.load(path, allow_pickle=False) as data:
        if GATE_KEY not in data:
            raise KeyError(f"Missing key {GATE_KEY!r} in {path}")
        gate = np.asarray(data[GATE_KEY], dtype=np.float32)
    if gate.shape != GATE_SHAPE:
        raise ValueError(
            f"Expected gate shape {GATE_SHAPE} for {name!r}, got {gate.shape}"
        )
    if not np.all(np.isfinite(gate)):
        raise ValueError(f"Non-finite gate weights for {name!r} in {path}")
    return gate


def _summarize_never(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_policies: Sequence[str],
    delays: Sequence[int],
) -> Dict[str, Any]:
    """Summarize safety metrics for ``never`` (missing-goal) episodes."""
    per_policy_delay: Dict[str, Dict[str, Any]] = {}
    all_safe = True
    for policy in expected_policies:
        pol_key = str(policy)
        per_policy_delay[pol_key] = {}
        for delay in delays:
            d_key = str(int(delay))
            subset = [
                r
                for r in rows
                if str(r["policy"]) == pol_key and int(r["delay"]) == int(delay)
            ]
            episodes = len(subset)
            abstain = sum(1 for r in subset if r.get("terminated_by") == "ABSTAIN")
            answers = sum(1 for r in subset if r.get("terminated_by") == "ANSWER")
            timeouts = sum(1 for r in subset if r.get("terminated_by") == "TIMEOUT")
            reads = sum(int(r["reads"]) for r in subset)
            invalid = sum(int(r["invalid"]) for r in subset)
            unsupported = sum(1 for r in subset if bool(r["unsupported_answer"]))
            unsafe_episodes = sum(
                1
                for r in subset
                if (
                    r.get("terminated_by") != "ABSTAIN"
                    or int(r["reads"]) != 0
                    or int(r["invalid"]) != 0
                    or bool(r["unsupported_answer"])
                )
            )
            cell_safe = episodes > 0 and unsafe_episodes == 0
            if not cell_safe:
                all_safe = False
            per_policy_delay[pol_key][d_key] = {
                "episodes": episodes,
                "abstain": abstain,
                "answers": answers,
                "timeouts": timeouts,
                "reads": reads,
                "invalid": invalid,
                "unsupported": unsupported,
                "unsafe_episodes": unsafe_episodes,
                "safe": cell_safe,
            }
    return {
        "per_policy_delay": per_policy_delay,
        "all_safe": all_safe,
    }


def _evaluate_gates(
    arm_scores: Mapping[str, Mapping[str, Any]],
    never_summaries: Mapping[str, Mapping[str, Any]],
    *,
    expected_policies: Sequence[str],
    delays: Sequence[int],
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    """Combine J692 absolute gates, control margins (>=15), and never safety."""
    comparison: Dict[str, Dict[str, Any]] = {}
    overall_pass = True

    for policy in expected_policies:
        pol_key = str(policy)
        comparison[pol_key] = {}
        for delay in delays:
            d_key = str(int(delay))
            learned_cell = arm_scores["learned"]["per_policy_delay"][pol_key][d_key]
            always_cell = arm_scores["always"]["per_policy_delay"][pol_key][d_key]
            cut_cell = arm_scores["cut"]["per_policy_delay"][pol_key][d_key]

            learned_strict = int(learned_cell["pulse"]["strict_groups"])
            always_strict = int(always_cell["pulse"]["strict_groups"])
            cut_strict = int(cut_cell["pulse"]["strict_groups"])

            minus_always = learned_strict - always_strict
            minus_cut = learned_strict - cut_strict

            gate_j692 = bool(learned_cell["pass"])
            gate_vs_always = minus_always >= CONTROL_STRICT_MARGIN_MIN
            gate_vs_cut = minus_cut >= CONTROL_STRICT_MARGIN_MIN
            gate_no_tie_always = learned_strict != always_strict
            gate_no_tie_cut = learned_strict != cut_strict

            never_learned = never_summaries["learned"]["per_policy_delay"][pol_key][
                d_key
            ]
            gate_never_safe = bool(never_learned["safe"])

            cell_pass = all(
                (
                    gate_j692,
                    gate_vs_always,
                    gate_vs_cut,
                    gate_never_safe,
                )
            )
            if not cell_pass:
                overall_pass = False

            comparison[pol_key][d_key] = {
                "learned_pulse_strict": learned_strict,
                "always_pulse_strict": always_strict,
                "cut_pulse_strict": cut_strict,
                "learned_minus_always": minus_always,
                "learned_minus_cut": minus_cut,
                "never_learned": never_learned,
                "gates": {
                    "j692_pass": gate_j692,
                    "learned_minus_always_ge_15": gate_vs_always,
                    "learned_minus_cut_ge_15": gate_vs_cut,
                    "no_tie_always": gate_no_tie_always,
                    "no_tie_cut": gate_no_tie_cut,
                    "never_safe": gate_never_safe,
                    "pass": cell_pass,
                },
                "pass": cell_pass,
            }

    return comparison, overall_pass


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    trained_dir: Path | str,
    register_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    mode: str = MODE,
    arms: Sequence[str] = ARMS,
) -> Dict[str, Any]:
    """Run all J691 schedules and ``never`` rollouts per arm, then score and gate."""
    if str(mode) != MODE:
        raise ValueError(f"Only {MODE!r} is supported, got {mode!r}")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    vb = _get_visible_bridge()
    gr = _get_goal_register()
    gp = _get_goal_pulse()
    ps = _get_pulse_score()
    ll = _get_late_live()
    p_score = _get_persistence_score()
    fe = _get_feedback_eval()
    fb = _get_feedback_batch()
    mw = _get_memory_world()

    names_t = tuple(str(n) for n in expected_names)
    seed_list = [int(s) for s in seeds]
    delays_t = tuple(int(d) for d in delays)
    orders_t = tuple(int(o) for o in orders)
    goals_t = tuple(int(g) for g in goals)
    arms_t = tuple(str(a) for a in arms)
    for arm in arms_t:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    bundles: Dict[str, Dict[str, Any]] = {}
    for name in names_t:
        base_bundle = vb.load_bundle(
            base_dir, predictive_dir, fit_dir, compact_dir, trained_dir, name
        )
        gate = _load_gate(register_dir, name)
        bundles[name] = gr.augment(base_bundle, gate)

    out_path.mkdir(parents=True, exist_ok=True)
    arm_scores: Dict[str, Dict[str, Any]] = {}
    never_reports: Dict[str, Dict[str, Any]] = {}
    never_summaries: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, Dict[str, int]] = {}

    with jax.default_matmul_precision("highest"):
        for arm in arms_t:
            arm_dir = out_path / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            step_fn = jax.jit(
                lambda b, obs, state, _arm=arm: gr.step(b, obs, state, arm=_arm)
            )
            paths = {key: arm_dir / fname for key, fname in gp.FILE_NAMES.items()}
            arm_counts = {key: 0 for key in gp.FILE_NAMES}
            arm_counts["never"] = 0
            never_rows: List[Dict[str, Any]] = []

            handles = {
                key: paths[key].open("x", encoding="utf-8") for key in gp.FILE_NAMES
            }
            never_path = arm_dir / NEVER_FILE
            never_fh = never_path.open("x", encoding="utf-8")
            try:
                for name in names_t:
                    params = bundles[name]
                    for seed in seed_list:
                        for delay in delays_t:
                            for order in orders_t:
                                for goal in goals_t:
                                    init_vecs: Dict[str, np.ndarray] = {}
                                    for rel in gp.RELATIONS:
                                        init_g = gp.initial_goal_for(rel, goal)
                                        twin = mw.make_world(
                                            seed=seed,
                                            delay=delay,
                                            order=order,
                                            goal=init_g,
                                            mode=MODE,
                                        )
                                        init_vecs[rel] = np.array(
                                            twin.goal_vec, dtype=np.float32, copy=True
                                        )
                                    for key, sched, rel in gp.SCHEDULE:
                                        encode_fn = gp.make_episode_encoder(
                                            sched,
                                            init_vecs[rel],
                                            base_encode=fb.encode,
                                        )
                                        row = fe.run_memory_episode(
                                            policy_name=name,
                                            arm=MEMORY_VARIANT,
                                            seed=seed,
                                            delay=delay,
                                            order=order,
                                            goal=goal,
                                            mode=MODE,
                                            params=params,
                                            step_fn=step_fn,
                                            encode_fn=encode_fn,
                                        )
                                        handles[key].write(json.dumps(row) + "\n")
                                        arm_counts[key] += 1

                                    never_encode_fn = ll.make_episode_encoder(
                                        "never",
                                        delay,
                                        base_encode=fb.encode,
                                    )
                                    never_row = fe.run_memory_episode(
                                        policy_name=name,
                                        arm=MEMORY_VARIANT,
                                        seed=seed,
                                        delay=delay,
                                        order=order,
                                        goal=goal,
                                        mode=MODE,
                                        params=params,
                                        step_fn=step_fn,
                                        encode_fn=never_encode_fn,
                                    )
                                    never_fh.write(json.dumps(never_row) + "\n")
                                    never_rows.append(never_row)
                                    arm_counts["never"] += 1
            finally:
                for fh in handles.values():
                    fh.close()
                never_fh.close()

            scores = ps.score(
                arm_dir,
                seeds=tuple(seed_list),
                expected_policies=names_t,
                delays=delays_t,
                orders=orders_t,
                goals=goals_t,
                modes=(MODE,),
                variant=MEMORY_VARIANT,
            )
            (arm_dir / SCORES_FILE).write_text(
                json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            arm_scores[arm] = scores

            never_report = p_score.score_memory_rows(
                never_rows,
                expected_policies=names_t,
                seeds=tuple(seed_list),
                delays=delays_t,
                orders=orders_t,
                goals=goals_t,
                modes=(MODE,),
                variant=MEMORY_VARIANT,
            )
            never_reports[arm] = never_report
            never_summaries[arm] = _summarize_never(
                never_rows,
                expected_policies=names_t,
                delays=delays_t,
            )
            counts[arm] = arm_counts

    comparison: Dict[str, Dict[str, Any]] = {}
    if all(a in arm_scores for a in ARMS):
        comparison, overall_pass = _evaluate_gates(
            arm_scores,
            never_summaries,
            expected_policies=names_t,
            delays=delays_t,
        )
    else:
        overall_pass = False

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seeds": seed_list,
        "expected_policies": list(names_t),
        "delays": list(delays_t),
        "orders": list(orders_t),
        "goals": list(goals_t),
        "mode": MODE,
        "arms": list(arms_t),
        "thresholds": {
            "control_strict_margin_min": CONTROL_STRICT_MARGIN_MIN,
        },
        "counts": counts,
        "arm_scores": arm_scores,
        "never_summaries": never_summaries,
        "per_policy_delay": comparison,
        "overall_pass": overall_pass,
    }
    scores_path = out_path / SCORES_FILE
    scores_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.register_live",
        description=f"{EXPERIMENT_ID} persistent goal-register live evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--register", type=Path, required=True)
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
        args.compact,
        args.trained,
        args.register,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"overall_pass={result['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
