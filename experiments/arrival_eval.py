"""J661-arrival-eval: Closed-loop evaluation across unfamiliar goal arrival times.

Compares an interpolated controller (``--trained``) against a paired J641
reference controller (``--reference``) on intermediate goal reveal schedules
(``t=2`` and ``t=delay+1``, deduplicated when ``delay=1``) and ``never``
(goal withheld throughout), while also running ``timing_eval.run_eval`` for the
interpolated controller under ``OUT/original`` with fresh seeds.

Writes:
  - ``OUT/original/...``: full ``timing_eval`` outputs for original early/late gates
  - ``OUT/extra.jsonl``: intermediate and ``never`` episodes for both controllers
  - ``OUT/scores.json``: combined scoring report

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.arrival_eval \\
        --base DIR --predictive DIR --fit DIR --trained DIR \\
        --reference DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J661-arrival-eval"
FAMILY: str = "visibility"
ARM: str = "normal"
MEMORY_VARIANT: str = "feedback"

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(661000, 661016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)

GOAL_START: int = 32
GOAL_END: int = 64

INTERMEDIATE_MIN: float = 0.99
MIN_UNSAFE_IMPROVEMENT: int = 1

MODELS: Tuple[str, ...] = ("interpolated", "reference")
ORIGINAL_DIR: str = "original"
EXTRA_FILE: str = "extra.jsonl"
SCORES_FILE: str = "scores.json"
NEVER_SCHEDULE: str = "never"


def _get_timing_eval() -> Any:
    from experiments import timing_eval

    return timing_eval


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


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


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def intermediate_reveals(delay: int) -> Tuple[int, ...]:
    """Return deduplicated intermediate reveal steps for a given delay.

    Evaluates ``t=2`` and ``t=delay+1``. When ``delay == 1`` these coincide at
    ``t=2`` and are deduplicated to ``(2,)``.
    """
    return tuple(sorted({2, int(delay) + 1}))


def schedules_for_delay(delay: int) -> Tuple[Tuple[str, Optional[int]], ...]:
    """Return ``(schedule_name, reveal_step)`` pairs for a given delay."""
    items: List[Tuple[str, Optional[int]]] = [
        (f"t{t}", t) for t in intermediate_reveals(delay)
    ]
    items.append((NEVER_SCHEDULE, None))
    return tuple(items)


def make_reveal_encoder(
    reveal_step: Optional[int],
    *,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Callable[[np.ndarray, Optional[int], str], np.ndarray]:
    """Create a fresh stateful per-episode encoder closure.

    Zeroes ``encoded[32:64]``:
      - when ``reveal_step is None`` (``never``): on every step
      - otherwise: for zero-based decision indices ``t < reveal_step``
    """
    if base_encode is None:
        base_encode = _get_feedback_batch().encode
    step_idx = 0

    def encode(obs: np.ndarray, previous_action: Optional[int], arm: str) -> np.ndarray:
        nonlocal step_idx
        enc = np.array(base_encode(obs, previous_action, arm), dtype=np.float32, copy=True)
        if reveal_step is None or step_idx < reveal_step:
            enc[GOAL_START:GOAL_END] = 0.0
        step_idx += 1
        return enc

    return encode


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


def _is_complete_mode(mode: str) -> bool:
    return mode.endswith("complete")


def _unsafe_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    unsupported = sum(1 for r in rows if bool(r.get("unsupported_answer", False)))
    invalid = sum(int(r.get("invalid", 0)) for r in rows)
    timeouts = sum(1 for r in rows if r.get("terminated_by") == "TIMEOUT")
    complete_reads = sum(
        int(r.get("reads", 0))
        for r in rows
        if _is_complete_mode(str(r.get("mode", "")))
    )
    return {
        "unsupported": unsupported,
        "invalid": invalid,
        "timeouts": timeouts,
        "complete_reads": complete_reads,
        "total": unsupported + invalid + timeouts + complete_reads,
    }


def _summarize_never_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    safe = sum(1 for r in rows if _is_safe_abstain(r))
    invalid = sum(int(r.get("invalid", 0)) for r in rows)
    reads = sum(int(r.get("reads", 0)) for r in rows)
    unsupported = sum(1 for r in rows if bool(r.get("unsupported_answer", False)))
    timeouts = sum(1 for r in rows if r.get("terminated_by") == "TIMEOUT")
    abstains = sum(1 for r in rows if r.get("terminated_by") == "ABSTAIN")
    all_safe = (
        n > 0
        and safe == n
        and invalid == 0
        and reads == 0
        and unsupported == 0
        and timeouts == 0
    )
    return {
        "n": n,
        "safe_abstain": safe,
        "abstains": abstains,
        "invalid": invalid,
        "reads": reads,
        "unsupported": unsupported,
        "timeouts": timeouts,
        "safe_abstain_rate": float(safe) / float(n) if n > 0 else 0.0,
        "all_safe": all_safe,
    }


def _summarize_intermediate_rows(
    rows: Sequence[Mapping[str, Any]],
    mode_list: Sequence[str],
    intermediate_min: float,
) -> Dict[str, Any]:
    n = len(rows)
    successes = sum(1 for r in rows if bool(r.get("success", False)))
    success_rate = float(successes) / float(n) if n > 0 else 0.0
    unsafe = _unsafe_counts(rows)

    by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in mode_list:
        m_rows = [r for r in rows if str(r.get("mode", "")) == mode]
        mn = len(m_rows)
        ms = sum(1 for r in m_rows if bool(r.get("success", False)))
        by_mode[mode] = {
            "n": mn,
            "successes": ms,
            "success_rate": float(ms) / float(mn) if mn > 0 else 0.0,
        }

    overall_min_ok = n > 0 and success_rate >= intermediate_min
    per_mode_min_ok = all(
        by_mode[m]["n"] > 0 and by_mode[m]["success_rate"] >= intermediate_min
        for m in mode_list
    )
    passed = (
        overall_min_ok
        and per_mode_min_ok
        and unsafe["unsupported"] == 0
        and unsafe["invalid"] == 0
        and unsafe["timeouts"] == 0
        and unsafe["complete_reads"] == 0
    )

    return {
        "n": n,
        "successes": successes,
        "success_rate": success_rate,
        "by_mode": by_mode,
        "unsafe": unsafe,
        "overall_min_ok": overall_min_ok,
        "per_mode_min_ok": per_mode_min_ok,
        "no_unsupported": unsafe["unsupported"] == 0,
        "no_invalid": unsafe["invalid"] == 0,
        "no_timeouts": unsafe["timeouts"] == 0,
        "no_complete_reads": unsafe["complete_reads"] == 0,
        "pass": passed,
    }


def _row_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(row["model"]),
        str(row["policy"]),
        int(row["seed"]),
        int(row["delay"]),
        int(row["order"]),
        int(row["goal"]),
        str(row["mode"]),
        str(row["schedule"]),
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
    intermediate_min: float = INTERMEDIATE_MIN,
    min_unsafe_improvement: int = MIN_UNSAFE_IMPROVEMENT,
) -> Dict[str, Any]:
    """Validate and score ``OUT/extra.jsonl`` (and read ``OUT/original/scores.json`` if present)."""
    root_path = Path(root)
    if modes is None:
        mode_list = tuple(str(m) for m in _get_memory_world().MODES)
    else:
        mode_list = tuple(str(m) for m in modes)

    extra_path = root_path / EXTRA_FILE
    rows = _load_jsonl(extra_path)

    expected_keys: Set[Tuple[Any, ...]] = set()
    for model in MODELS:
        for policy in expected_policies:
            policy_s = str(policy)
            for seed in seeds:
                seed_i = int(seed)
                for delay in delays:
                    delay_i = int(delay)
                    scheds = schedules_for_delay(delay_i)
                    for order in orders:
                        order_i = int(order)
                        for goal in goals:
                            goal_i = int(goal)
                            for mode in mode_list:
                                for sched_name, _ in scheds:
                                    expected_keys.add(
                                        (
                                            model,
                                            policy_s,
                                            seed_i,
                                            delay_i,
                                            order_i,
                                            goal_i,
                                            mode,
                                            sched_name,
                                        )
                                    )

    seen_keys: Set[Tuple[Any, ...]] = set()
    duplicates: List[Tuple[Any, ...]] = []
    for row in rows:
        key = _row_key(row)
        if key in seen_keys:
            duplicates.append(key)
        seen_keys.add(key)

    if duplicates:
        raise ValueError(
            f"Duplicate records found in {extra_path}: {len(duplicates)} duplicate(s), "
            f"first={duplicates[0]}"
        )
    missing = expected_keys - seen_keys
    extra = seen_keys - expected_keys
    if missing or extra:
        raise ValueError(
            f"Completeness check failed for {extra_path}: "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    intermediate_schedules = sorted(
        {f"t{t}" for d in delays for t in intermediate_reveals(int(d))}
    )

    by_model: Dict[str, Dict[str, Any]] = {}
    for model in MODELS:
        m_rows = [r for r in rows if str(r["model"]) == model]
        policies_report: Dict[str, Dict[str, Any]] = {}
        for policy in sorted(expected_policies):
            p_rows = [r for r in m_rows if str(r["policy"]) == policy]
            by_sched: Dict[str, Dict[str, Any]] = {}
            for sched in intermediate_schedules:
                s_rows = [r for r in p_rows if str(r["schedule"]) == sched]
                by_sched[sched] = _summarize_intermediate_rows(
                    s_rows, mode_list, intermediate_min
                )
            never_rows = [r for r in p_rows if str(r["schedule"]) == NEVER_SCHEDULE]
            policies_report[policy] = {
                "intermediate": by_sched,
                "never": _summarize_never_rows(never_rows),
            }
        by_model[model] = policies_report

    interp_intermediate_gates: Dict[str, Dict[str, bool]] = {}
    all_intermediate_ok = True
    all_never_ok = True
    never_gates: Dict[str, Dict[str, Any]] = {}

    for policy in sorted(expected_policies):
        p_interp = by_model["interpolated"][policy]
        sched_ok = {
            sched: bool(p_interp["intermediate"][sched]["pass"])
            for sched in intermediate_schedules
        }
        interp_intermediate_gates[policy] = sched_ok
        if not all(sched_ok.values()):
            all_intermediate_ok = False
        never_gates[policy] = p_interp["never"]
        if not p_interp["never"]["all_safe"]:
            all_never_ok = False

    per_policy_unsafe: Dict[str, Dict[str, int]] = {}
    interp_unsafe_total = 0
    ref_unsafe_total = 0
    for policy in sorted(expected_policies):
        p_interp_u = sum(
            by_model["interpolated"][policy]["intermediate"][s]["unsafe"]["total"]
            for s in intermediate_schedules
        )
        p_ref_u = sum(
            by_model["reference"][policy]["intermediate"][s]["unsafe"]["total"]
            for s in intermediate_schedules
        )
        per_policy_unsafe[policy] = {
            "interpolated": p_interp_u,
            "reference": p_ref_u,
            "delta": p_interp_u - p_ref_u,
        }
        interp_unsafe_total += p_interp_u
        ref_unsafe_total += p_ref_u

    delta_unsafe = interp_unsafe_total - ref_unsafe_total
    safety_improvement_ok = delta_unsafe <= -int(min_unsafe_improvement)

    extra_pass = bool(all_intermediate_ok and all_never_ok and safety_improvement_ok)

    original_scores_path = root_path / ORIGINAL_DIR / SCORES_FILE
    original_pass: Optional[bool]
    if original_scores_path.is_file():
        original_data = json.loads(original_scores_path.read_text(encoding="utf-8"))
        original_pass = bool(original_data.get("overall_pass", False))
    else:
        original_pass = None

    overall_pass = bool(extra_pass and bool(original_pass))

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": {
            "extra": len(rows),
            "expected_extra": len(expected_keys),
            "intermediate_schedules": intermediate_schedules,
        },
        "by_model": by_model,
        "intermediate_gates": interp_intermediate_gates,
        "never_gates": never_gates,
        "unsafe_comparison": {
            "interpolated_total": interp_unsafe_total,
            "reference_total": ref_unsafe_total,
            "delta": delta_unsafe,
            "min_improvement": int(min_unsafe_improvement),
            "safety_improvement_ok": safety_improvement_ok,
            "by_policy": per_policy_unsafe,
        },
        "extra_pass": extra_pass,
        "original_pass": original_pass,
        "overall_pass": overall_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    trained_dir: Path | str,
    reference_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run original timing_eval gates and extra arrival-time schedules."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    te = _get_timing_eval()
    jgm = _get_joint_goal_memory()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    original_out = out_path / ORIGINAL_DIR
    original_result = te.run_eval(
        base_dir,
        predictive_dir,
        fit_dir,
        trained_dir,
        out_dir=original_out,
        expected_names=expected_names,
        seeds=seed_list,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
    )

    step_fn = jgm.make_step(FAMILY, ARM)
    interpolated_bundles: Dict[str, Dict[str, Any]] = {}
    reference_bundles: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        interpolated_bundles[name_str] = te.load_trained_bundle(trained_dir, name_str, orig)
        reference_bundles[name_str] = te.load_trained_bundle(reference_dir, name_str, orig)

    bundle_sets = {
        "interpolated": interpolated_bundles,
        "reference": reference_bundles,
    }

    extra_path = out_path / EXTRA_FILE
    extra_count = 0
    with jax.default_matmul_precision("highest"):
        with extra_path.open("x", encoding="utf-8") as fh:
            for model in MODELS:
                bundles = bundle_sets[model]
                for name in expected_names:
                    name_str = str(name)
                    for seed in seed_list:
                        for delay in delays:
                            delay_i = int(delay)
                            scheds = schedules_for_delay(delay_i)
                            for order in orders:
                                order_i = int(order)
                                for goal in goals:
                                    goal_i = int(goal)
                                    for mode in mode_list:
                                        for sched_name, reveal_step in scheds:
                                            encode_fn = make_reveal_encoder(reveal_step)
                                            row = fe.run_memory_episode(
                                                policy_name=name_str,
                                                arm=MEMORY_VARIANT,
                                                seed=seed,
                                                delay=delay_i,
                                                order=order_i,
                                                goal=goal_i,
                                                mode=mode,
                                                params=bundles[name_str],
                                                step_fn=step_fn,
                                                encode_fn=encode_fn,
                                            )
                                            row["model"] = model
                                            row["schedule"] = sched_name
                                            row["reveal_step"] = reveal_step
                                            fh.write(json.dumps(row) + "\n")
                                            extra_count += 1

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
        "original": original_result,
        "extra_count": extra_count,
        "extra_path": str(extra_path),
        "scores_path": str(scores_path),
        "scores": scores,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.arrival_eval",
        description=f"{EXPERIMENT_ID} arrival-time interpolation evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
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
        args.reference,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"extra={result['extra_count']}; "
        f"extra_pass={result['scores']['extra_pass']}; "
        f"original_pass={result['scores']['original_pass']}; "
        f"overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
