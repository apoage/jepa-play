"""J466-persistence-run: Frozen evaluation runner for probe vs persistence-fit.

Compares already-loaded J457 ``probe`` frozen policies against J466
``persistence_fit`` frozen policies on the same held-out worlds:
  - hidden-tail evaluation via ``experiments.hidden_tail_run.run_eval``
    (seed 464000, n=32, delays=(1, 2, 3))
  - integrated-memory evaluation via ``experiments.integrated_memory.run_eval``
    (seeds 465000..465015, delays=(1, 2, 3), aligned variant only)

Writes four exclusive JSONL files inside a newly created ``out_dir``:
  - ``probe_tail.jsonl``
  - ``probe_memory.jsonl``
  - ``treatment_tail.jsonl``
  - ``treatment_memory.jsonl``

All sibling ``experiments.*`` imports are lazy for isolated development and
injected mock testing. Performs no fitting, GPU access, or scoring.

CLI:
    python -m experiments.persistence_run --probe DIR --treatment DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J466-persistence-run"
PROBE_CURRICULUM: str = "probe"

TAIL_SEED: int = 464000
TAIL_N: int = 32
TAIL_DELAYS: Tuple[int, ...] = (1, 2, 3)

MEMORY_SEEDS: Tuple[int, ...] = tuple(range(465000, 465016))
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)
MEMORY_VARIANTS: Tuple[str, ...] = ("aligned",)

OUTPUT_FILES: Dict[str, str] = {
    "probe_tail": "probe_tail.jsonl",
    "probe_memory": "probe_memory.jsonl",
    "treatment_tail": "treatment_tail.jsonl",
    "treatment_memory": "treatment_memory.jsonl",
}


def _get_tail_fit():
    from experiments import tail_fit

    return tail_fit


def _get_persistence_fit():
    from experiments import persistence_fit

    return persistence_fit


def _get_hidden_tail_run():
    from experiments import hidden_tail_run

    return hidden_tail_run


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_memory_eval():
    from experiments import memory_eval

    return memory_eval


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _refuse_existing_dir(out_dir: Path) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")


def _validate_policy_mapping(name: str, policies: Mapping[str, Mapping[str, Any]]) -> None:
    if not isinstance(policies, Mapping) or not policies:
        raise ValueError(f"{name} policies must be a non-empty mapping")


def _expected_memory_rows(
    num_policies: int,
    *,
    seeds: Sequence[int],
    delays: Sequence[int],
    variants: Sequence[str],
    orders: Optional[Sequence[int]] = None,
    goals: Optional[Sequence[int]] = None,
    modes: Optional[Sequence[str]] = None,
) -> int:
    resolved_orders = _get_memory_eval().ORDERS if orders is None else orders
    resolved_goals = _get_memory_eval().GOALS if goals is None else goals
    resolved_modes = _get_memory_world().MODES if modes is None else modes
    return (
        int(num_policies)
        * len(variants)
        * len(seeds)
        * len(delays)
        * len(resolved_orders)
        * len(resolved_goals)
        * len(resolved_modes)
    )


def _check_positive_int(label: str, count: Any) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError(f"{label} returned invalid row count: {count!r}")
    return count


def run_eval(
    baseline: Mapping[str, Mapping[str, Any]],
    treatment: Mapping[str, Mapping[str, Any]],
    out_dir: Path | str,
    *,
    tail_seed: int = TAIL_SEED,
    tail_n: int = TAIL_N,
    tail_delays: Sequence[int] = TAIL_DELAYS,
    memory_seeds: Iterable[int] = MEMORY_SEEDS,
    memory_delays: Sequence[int] = MEMORY_DELAYS,
    memory_variants: Sequence[str] = MEMORY_VARIANTS,
    orders: Optional[Sequence[int]] = None,
    goals: Optional[Sequence[int]] = None,
    modes: Optional[Sequence[str]] = None,
    expected_policies: Optional[Sequence[str]] = None,
    hidden_tail_run_fn: Optional[Callable[..., int]] = None,
    integrated_memory_fn: Optional[Callable[..., int]] = None,
    expected_tail_rows: Optional[int] = None,
    expected_memory_rows: Optional[int] = None,
) -> Dict[str, int]:
    """Run frozen tail and aligned memory evaluations for baseline and treatment.

    Creates ``out_dir`` exclusively (refusing overwrite), delegates inference to
    ``hidden_tail_run.run_eval`` and ``integrated_memory.run_eval``, verifies
    row counts, and returns a mapping from output key to row count.
    """
    _validate_policy_mapping("baseline", baseline)
    _validate_policy_mapping("treatment", treatment)

    resolved_variants = tuple(memory_variants)
    if resolved_variants != MEMORY_VARIANTS:
        raise ValueError(
            f"memory_variants must be {MEMORY_VARIANTS!r} (aligned only), got {resolved_variants!r}"
        )

    out_path = Path(out_dir)
    _refuse_existing_dir(out_path)
    out_path.mkdir(parents=True, exist_ok=False)

    tail_fn = (
        _get_hidden_tail_run().run_eval
        if hidden_tail_run_fn is None
        else hidden_tail_run_fn
    )
    mem_fn = (
        _get_integrated_memory().run_eval
        if integrated_memory_fn is None
        else integrated_memory_fn
    )

    resolved_tail_delays = tuple(int(d) for d in tail_delays)
    resolved_memory_seeds = tuple(int(s) for s in memory_seeds)
    resolved_memory_delays = tuple(int(d) for d in memory_delays)

    tail_kwargs: Dict[str, Any] = {
        "seed": int(tail_seed),
        "n": int(tail_n),
        "delays": resolved_tail_delays,
    }
    mem_kwargs: Dict[str, Any] = {
        "seeds": resolved_memory_seeds,
        "delays": resolved_memory_delays,
        "variants": resolved_variants,
    }
    if orders is not None:
        mem_kwargs["orders"] = tuple(int(o) for o in orders)
    if goals is not None:
        mem_kwargs["goals"] = tuple(int(g) for g in goals)
    if modes is not None:
        mem_kwargs["modes"] = tuple(str(m) for m in modes)
    if expected_policies is not None:
        tail_kwargs["expected_policies"] = tuple(expected_policies)
        mem_kwargs["expected_policies"] = tuple(expected_policies)

    probe_tail_path = out_path / OUTPUT_FILES["probe_tail"]
    treatment_tail_path = out_path / OUTPUT_FILES["treatment_tail"]
    probe_memory_path = out_path / OUTPUT_FILES["probe_memory"]
    treatment_memory_path = out_path / OUTPUT_FILES["treatment_memory"]

    counts: Dict[str, int] = {
        "probe_tail": _check_positive_int(
            "probe_tail",
            tail_fn(baseline, out_path=probe_tail_path, **tail_kwargs),
        ),
        "treatment_tail": _check_positive_int(
            "treatment_tail",
            tail_fn(treatment, out_path=treatment_tail_path, **tail_kwargs),
        ),
        "probe_memory": _check_positive_int(
            "probe_memory",
            mem_fn(baseline, out_path=probe_memory_path, **mem_kwargs),
        ),
        "treatment_memory": _check_positive_int(
            "treatment_memory",
            mem_fn(treatment, out_path=treatment_memory_path, **mem_kwargs),
        ),
    }

    if expected_tail_rows is not None:
        for label in ("probe_tail", "treatment_tail"):
            if counts[label] != int(expected_tail_rows):
                raise ValueError(
                    f"{label} row count mismatch: expected {expected_tail_rows}, got {counts[label]}"
                )
    if counts["probe_tail"] != counts["treatment_tail"]:
        raise ValueError(
            "Tail row count mismatch between probe and treatment: "
            f"{counts['probe_tail']} vs {counts['treatment_tail']}"
        )

    mem_expected_probe = (
        int(expected_memory_rows)
        if expected_memory_rows is not None
        else _expected_memory_rows(
            len(baseline),
            seeds=resolved_memory_seeds,
            delays=resolved_memory_delays,
            variants=resolved_variants,
            orders=orders,
            goals=goals,
            modes=modes,
        )
    )
    mem_expected_treatment = (
        int(expected_memory_rows)
        if expected_memory_rows is not None
        else _expected_memory_rows(
            len(treatment),
            seeds=resolved_memory_seeds,
            delays=resolved_memory_delays,
            variants=resolved_variants,
            orders=orders,
            goals=goals,
            modes=modes,
        )
    )
    if counts["probe_memory"] != mem_expected_probe:
        raise ValueError(
            f"probe_memory row count mismatch: expected {mem_expected_probe}, got {counts['probe_memory']}"
        )
    if counts["treatment_memory"] != mem_expected_treatment:
        raise ValueError(
            f"treatment_memory row count mismatch: expected {mem_expected_treatment}, "
            f"got {counts['treatment_memory']}"
        )

    return counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.persistence_run",
        description=f"{EXPERIMENT_ID} frozen evaluation runner (probe vs persistence-fit).",
    )
    parser.add_argument(
        "--probe",
        type=Path,
        required=True,
        help="Directory with J457 tail_fit probe checkpoints.",
    )
    parser.add_argument(
        "--treatment",
        type=Path,
        required=True,
        help="Directory with J465 persistence_fit checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for {probe,treatment}_{tail,memory}.jsonl (refuses overwrite).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_existing_dir(args.out)

    baseline = _get_tail_fit().load_all(Path(args.probe), PROBE_CURRICULUM)
    treatment = _get_persistence_fit().load_all(Path(args.treatment))
    counts = run_eval(baseline, treatment, args.out)
    print(
        f"wrote persistence_run outputs to {args.out}: "
        + ", ".join(f"{k}={v}" for k, v in counts.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
