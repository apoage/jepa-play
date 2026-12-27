"""J450-extra-time: Extra computation budget runner for J444 mixed policies.

Evaluates unchanged frozen J444 mixed policies (``rotated_2901``, ``rotated_2902``,
``rotated_2903``) on ``composed_world.cases(450000, 32, (1, 2, 3))`` filtered to
``clean`` and ``conflict`` at base budget ``d + 9`` and extra budget ``d + 13``
(``+4`` operations via ``dataclasses.replace`` on ``budget`` only).

Writes separate J435-schema JSONL files for base and extra (1152 rows each on
held-out), verifies prefix consistency and leaves scoring to extra_score. Refuses to overwrite existing
output files.

CLI:
    python -m experiments.extra_time --root FIT_DIR --base BASE_JSONL --extra EXTRA_JSONL --held-out
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import composed_run
from experiments import feedback_transfer

EXPERIMENT_ID: str = "J450-extra-time"
HELD_OUT_SEED: int = 450000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
MODES: Tuple[str, ...] = ("clean", "conflict")
EXTRA_BUDGET: int = 4
ARMS: Tuple[str, ...] = ("feedback",)
EXPECTED_POLICIES: Tuple[str, ...] = composed_run.EXPECTED_POLICIES

CasesFn = Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]


def _load_mixed_policies(root: Path) -> Mapping[str, Mapping[str, Any]]:
    """Lazy import J444 ``combination_fit.load_all(Path(root), 'mixed')``."""
    from experiments import combination_fit

    return combination_fit.load_all(Path(root), "mixed")


def make_cases_fn(
    extra_budget: int = 0,
    base_cases_fn: Optional[CasesFn] = None,
) -> CasesFn:
    """Return a cases callable filtered to ``clean``/``conflict`` with ``budget + extra_budget``."""
    if extra_budget < 0:
        raise ValueError(f"extra_budget must be >= 0, got {extra_budget}")
    resolved_base = (
        composed_run._get_composed_world().cases if base_cases_fn is None else base_cases_fn
    )

    def _filtered_cases(
        seed: int,
        n: int,
        delays: Tuple[int, ...],
    ) -> Iterable[Tuple[Any, Any]]:
        for key, world in resolved_base(seed, n, delays):
            mode = str(key[3])
            if mode not in MODES:
                continue
            if extra_budget:
                world = replace(world, budget=int(world.budget) + int(extra_budget))
            yield key, world

    return _filtered_cases


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _row_id(row: Mapping[str, Any]) -> Tuple[str, str, Tuple[Any, ...]]:
    return (str(row["policy"]), str(row["variant"]), tuple(row["key"]))


def verify_prefix_consistency(
    base_rows: Sequence[Mapping[str, Any]],
    extra_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Require identical base actions/outcomes as prefix and identical terminal routes unless timeout."""
    base_map: Dict[Tuple[str, str, Tuple[Any, ...]], Mapping[str, Any]] = {}
    for row in base_rows:
        rid = _row_id(row)
        if rid in base_map:
            raise ValueError(f"Duplicate base row id: {rid}")
        base_map[rid] = row

    extra_map: Dict[Tuple[str, str, Tuple[Any, ...]], Mapping[str, Any]] = {}
    for row in extra_rows:
        rid = _row_id(row)
        if rid in extra_map:
            raise ValueError(f"Duplicate extra row id: {rid}")
        extra_map[rid] = row

    if set(base_map.keys()) != set(extra_map.keys()):
        raise ValueError(
            f"Base/extra row keys mismatch: {len(base_map)} base vs {len(extra_map)} extra"
        )

    for rid in sorted(base_map.keys()):
        b = base_map[rid]
        e = extra_map[rid]
        b_actions = [int(a) for a in b["actions"]]
        e_actions = [int(a) for a in e["actions"]]
        b_outcomes = [int(o) for o in b["outcomes"]]
        e_outcomes = [int(o) for o in e["outcomes"]]

        if e_actions[: len(b_actions)] != b_actions:
            raise ValueError(f"Action prefix mismatch for {rid}")
        if e_outcomes[: len(b_outcomes)] != b_outcomes:
            raise ValueError(f"Outcome prefix mismatch for {rid}")
        if str(b["terminated_by"]) != "TIMEOUT":
            if str(e["terminated_by"]) != str(b["terminated_by"]):
                raise ValueError(
                    f"Terminal route mismatch for non-timeout {rid}: "
                    f"{b['terminated_by']} vs {e['terminated_by']}"
                )
            if e_actions != b_actions or e_outcomes != b_outcomes:
                raise ValueError(f"Non-timeout trace changed length for {rid}")


def run_extra_time(
    policies: Mapping[str, Mapping[str, Any]],
    *,
    base_path: Path | str,
    extra_path: Path | str,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    extra_budget: int = EXTRA_BUDGET,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    cases_fn: Optional[CasesFn] = None,
    step_fn_factory: Optional[Callable[[str], Callable[..., Any]]] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, Any]], None]] = None,
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Run base (``d+9``) and extra (``d+9+extra_budget``) evaluations and score."""
    base_file = Path(base_path)
    extra_file = Path(extra_path)
    if base_file.resolve() == extra_file.resolve():
        raise ValueError(f"base_path and extra_path must differ: {base_file}")
    composed_run._refuse_overwrite(base_file)
    composed_run._refuse_overwrite(extra_file)

    base_rows_written = feedback_transfer.run_eval(
        policies,
        out_path=base_file,
        seed=seed,
        n=n,
        delays=delays,
        arms=ARMS,
        script_variants=(),
        expected_policies=expected_policies,
        cases_fn=make_cases_fn(0, cases_fn),
        step_fn_factory=step_fn_factory,
        validate_alignment_fn=validate_alignment_fn,
        memory_env_cls=memory_env_cls,
    )
    extra_rows_written = feedback_transfer.run_eval(
        policies,
        out_path=extra_file,
        seed=seed,
        n=n,
        delays=delays,
        arms=ARMS,
        script_variants=(),
        expected_policies=expected_policies,
        cases_fn=make_cases_fn(extra_budget, cases_fn),
        step_fn_factory=step_fn_factory,
        validate_alignment_fn=validate_alignment_fn,
        memory_env_cls=memory_env_cls,
    )

    base_rows = _load_jsonl(base_file)
    extra_rows = _load_jsonl(extra_file)
    verify_prefix_consistency(base_rows, extra_rows)
    report = {}
    report["base_rows"] = base_rows_written
    report["extra_rows"] = extra_rows_written
    report["base_path"] = str(base_file)
    report["extra_path"] = str(extra_file)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.extra_time",
        description=f"{EXPERIMENT_ID} frozen extra-computation evaluation.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J444 mixed combination_fit checkpoints.",
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="New output JSONL file path for base budget d+9 (refuses overwrite).",
    )
    parser.add_argument(
        "--extra",
        type=Path,
        required=True,
        help="New output JSONL file path for extra budget d+13 (refuses overwrite).",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation on composed seed 450000, n=32, delays=(1,2,3).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if Path(args.base).resolve() == Path(args.extra).resolve():
        raise ValueError(f"--base and --extra must differ: {args.base}")
    composed_run._refuse_overwrite(Path(args.base))
    composed_run._refuse_overwrite(Path(args.extra))
    policies = _load_mixed_policies(args.root)
    report = run_extra_time(policies, base_path=args.base, extra_path=args.extra)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
