"""J461-retention-run: Retention streaming runner for J457 probe vs stop policies.

Evaluates frozen J457 ``probe`` and ``stop`` curricula (``rotated_2901..2903``)
across memory seeds ``461000..461015``, delays ``1..3``, orders ``0..1``,
goals ``0..1``, and all 7 ``memory_replay.MODES`` (8,064 total rows).

Streams every episode via ``integrated_stream._stream_memory_case`` with a
shared ``integrated_stream._make_jit_step()``, adding ``curriculum`` to the
unmodified return dict. Verifies repeatability on the first seed at
``delay=2`` across all orders, goals, modes, policies, and both arms using
``integrated_memory.run_eval`` (``aligned`` variant only) and requires
``saved_actions_match`` to be ``True`` on that reference subset.

CLI:
    python -m experiments.retention_run \\
      --probe DIR --stop DIR --out NEW.jsonl --held-out
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J461-retention-run"
CURRICULA: Tuple[str, ...] = ("probe", "stop")
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(461000, 461016))
DEV_SEEDS: Tuple[int, ...] = (1402,)
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
REF_DELAY: int = 2
REF_VARIANT: str = "aligned"


def _get_integrated_stream():
    from experiments import integrated_stream

    return integrated_stream


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_memory_replay():
    from experiments import memory_replay

    return memory_replay


def _get_tail_fit():
    from experiments import tail_fit

    return tail_fit


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")


def _load_reference_actions(
    policies: Mapping[str, Any],
    *,
    curriculum: str,
    ref_seed: int,
    ref_delay: int,
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
    policies_order: Sequence[str],
    run_eval_fn: Callable[..., int],
    step_fn: Optional[Callable[..., Any]] = None,
    encode_fn: Optional[Callable[..., Any]] = None,
) -> Dict[Tuple[str, int, int, int, int, str], List[int]]:
    """Run aligned-only ``integrated_memory.run_eval`` for one arm and index actions."""
    index: Dict[Tuple[str, int, int, int, int, str], List[int]] = {}
    with tempfile.TemporaryDirectory(prefix=f"j461_ref_{curriculum}_") as tmp_dir:
        ref_path = Path(tmp_dir) / "ref.jsonl"
        kwargs: Dict[str, Any] = {
            "out_path": ref_path,
            "seeds": (int(ref_seed),),
            "delays": (int(ref_delay),),
            "orders": tuple(int(o) for o in orders),
            "goals": tuple(int(g) for g in goals),
            "modes": tuple(str(m) for m in modes),
            "variants": (REF_VARIANT,),
            "expected_policies": tuple(policies_order),
        }
        if step_fn is not None:
            kwargs["step_fn_factory"] = lambda _v: step_fn
        if encode_fn is not None:
            kwargs["encode_fn"] = encode_fn
        run_eval_fn(policies, **kwargs)
        with ref_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                row = json.loads(text)
                if row.get("variant") != REF_VARIANT:
                    continue
                key = (
                    str(row["policy"]),
                    int(row["seed"]),
                    int(row["delay"]),
                    int(row["order"]),
                    int(row["goal"]),
                    str(row["mode"]),
                )
                index[key] = [int(a) for a in row["actions"]]
    return index


def run_retention(
    probe_policies: Mapping[str, Any],
    stop_policies: Mapping[str, Any],
    *,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    policies_order: Sequence[str] = EXPECTED_POLICIES,
    ref_delay: int = REF_DELAY,
    step_fn: Optional[Callable[..., Any]] = None,
    stream_case_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    run_eval_fn: Optional[Callable[..., int]] = None,
    encode_fn: Optional[Callable[..., Any]] = None,
) -> List[Dict[str, Any]]:
    """Run retention streaming audit across ``probe`` and ``stop`` curricula."""
    if not seeds:
        raise ValueError("seeds must be non-empty")

    integrated_stream = _get_integrated_stream()
    integrated_memory = _get_integrated_memory()
    memory_replay = _get_memory_replay()

    resolved_modes = tuple(memory_replay.MODES if modes is None else modes)
    resolved_seeds = tuple(int(s) for s in seeds)
    resolved_delays = tuple(int(d) for d in delays)
    resolved_orders = tuple(int(o) for o in orders)
    resolved_goals = tuple(int(g) for g in goals)
    resolved_policies = tuple(str(p) for p in policies_order)

    shared_step_fn = step_fn if step_fn is not None else integrated_stream._make_jit_step()
    case_fn = stream_case_fn if stream_case_fn is not None else integrated_stream._stream_memory_case
    eval_fn = run_eval_fn if run_eval_fn is not None else integrated_memory.run_eval

    arm_policies: Dict[str, Mapping[str, Any]] = {
        "probe": probe_policies,
        "stop": stop_policies,
    }
    for curriculum in CURRICULA:
        missing = [p for p in resolved_policies if p not in arm_policies[curriculum]]
        if missing:
            raise ValueError(f"Missing policies for {curriculum!r}: {missing}")

    ref_seed = resolved_seeds[0]
    ref_indices: Dict[str, Dict[Tuple[str, int, int, int, int, str], List[int]]] = {}
    if int(ref_delay) in resolved_delays:
        for curriculum in CURRICULA:
            ref_indices[curriculum] = _load_reference_actions(
                arm_policies[curriculum],
                curriculum=curriculum,
                ref_seed=ref_seed,
                ref_delay=int(ref_delay),
                orders=resolved_orders,
                goals=resolved_goals,
                modes=resolved_modes,
                policies_order=resolved_policies,
                run_eval_fn=eval_fn,
                step_fn=shared_step_fn,
                encode_fn=encode_fn,
            )

    records: List[Dict[str, Any]] = []
    query_id = 0
    for curriculum in CURRICULA:
        pol_map = arm_policies[curriculum]
        ref_index = ref_indices.get(curriculum, {})
        for policy_name in resolved_policies:
            params = pol_map[policy_name]
            for seed in resolved_seeds:
                for delay in resolved_delays:
                    for order in resolved_orders:
                        for goal in resolved_goals:
                            for mode in resolved_modes:
                                saved_actions: Optional[List[int]] = None
                                if seed == ref_seed and delay == int(ref_delay):
                                    ref_key = (policy_name, seed, delay, order, goal, mode)
                                    if ref_key not in ref_index:
                                        raise ValueError(
                                            f"Missing reference actions for {curriculum} {ref_key}"
                                        )
                                    saved_actions = ref_index[ref_key]
                                call_kwargs: Dict[str, Any] = {
                                    "step_fn": shared_step_fn,
                                    "saved_actions": saved_actions,
                                }
                                if encode_fn is not None:
                                    call_kwargs["encode_fn"] = encode_fn
                                rec = case_fn(
                                    params,
                                    policy_name,
                                    seed,
                                    delay,
                                    order,
                                    goal,
                                    mode,
                                    query_id,
                                    **call_kwargs,
                                )
                                if saved_actions is not None and rec.get("saved_actions_match") is not True:
                                    raise RuntimeError(
                                        f"Reference repeatability mismatch for {curriculum} "
                                        f"policy={policy_name} seed={seed} delay={delay} "
                                        f"order={order} goal={goal} mode={mode}"
                                    )
                                out_rec = dict(rec)
                                out_rec["curriculum"] = curriculum
                                records.append(out_rec)
                                query_id += 1
    return records


def write_retention_jsonl(records: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    """Write retention rows exclusively to ``out_path`` (refuses overwrite)."""
    out_file = Path(out_path)
    _refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("x", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.retention_run",
        description=f"{EXPERIMENT_ID} retention streaming runner.",
    )
    parser.add_argument("--probe", type=Path, required=True, help="J457 probe fit directory")
    parser.add_argument("--stop", type=Path, required=True, help="J457 stop fit directory")
    parser.add_argument(
        "--out", type=Path, required=True, help="New output JSONL file path (refuses overwrite)"
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Use held-out seeds 461000..461015 (otherwise dev seed 1402)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)

    tail_fit = _get_tail_fit()
    probe_policies = tail_fit.load_all(Path(args.probe), "probe")
    stop_policies = tail_fit.load_all(Path(args.stop), "stop")

    seeds = HELD_OUT_SEEDS if args.held_out else DEV_SEEDS
    records = run_retention(probe_policies, stop_policies, seeds=seeds)
    write_retention_jsonl(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
