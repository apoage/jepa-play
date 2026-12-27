"""J430-integrated-memory: Frozen memory evaluation across answer-skip variants.

Evaluates the J425 ``coordinate_fit.load_all`` policies (``rotated_2901``,
``rotated_2902``, ``rotated_2903``; ``identity=False``) across the three
``experiments.answer_skip`` variants (``control``, ``constant``, ``aligned``)
on held-out memory seeds 430000..430031 using all J422 factors (delays 1..3,
orders 0..1, goals 0..1, all 7 modes).

Uses FP32 with ``jax.default_matmul_precision("highest")``, validates
canonical alignment for every policy via ``answer_skip.validate_alignment``,
JIT-compiles ``answer_skip.step`` with ``params`` as a dynamic argument, and
encodes observations with ``feedback_batch.encode(..., "feedback")``.

Writes a single JSONL file and refuses to overwrite an existing path.

CLI:
    python -m experiments.integrated_memory --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax

EXPERIMENT_ID: str = "J430-integrated-memory"
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(430000, 430032))
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
VARIANTS: Tuple[str, ...] = ("control", "constant", "aligned")
FEEDBACK_ARM: str = "feedback"


def _get_answer_skip():
    from experiments import answer_skip

    return answer_skip


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_feedback_eval():
    from experiments import feedback_eval

    return feedback_eval


def _get_memory_eval():
    from experiments import memory_eval

    return memory_eval


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def _validate_manifest_identity_false(root: Path) -> None:
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("identity") is not False:
        raise ValueError(
            f"Expected J425 manifest with identity=False, got {manifest.get('identity')!r}"
        )


def _validate_policies(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
) -> None:
    if not policies:
        raise ValueError("policies must be non-empty")
    if expected_policies is not None:
        expected_set = set(expected_policies)
        got_set = set(policies.keys())
        if got_set != expected_set:
            raise ValueError(
                f"Policy keys mismatch; expected {sorted(expected_set)}, got {sorted(got_set)}"
            )
    if validate_alignment_fn is None:
        validate_alignment_fn = _get_answer_skip().validate_alignment
    for name in sorted(policies.keys()):
        validate_alignment_fn(policies[name])


def make_variant_step_fn(
    variant: str,
    *,
    step_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]:
    """Return a JIT-compiled ``(params, obs, state) -> StepOutput`` for one variant."""
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")
    base_step = _get_answer_skip().step if step_fn is None else step_fn
    bound = functools.partial(base_step, variant=variant)
    return jax.jit(bound)


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    out_path: Path | str,
    seeds: Iterable[int] = HELD_OUT_SEEDS,
    delays: Optional[Sequence[int]] = None,
    orders: Optional[Sequence[int]] = None,
    goals: Optional[Sequence[int]] = None,
    modes: Optional[Sequence[str]] = None,
    variants: Sequence[str] = VARIANTS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]]
    ] = None,
    encode_fn: Optional[Callable[[Any, Optional[int], str], Any]] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
) -> int:
    """Run closed-loop memory evaluation for all policies and variants.

    Writes one JSON object per line to ``out_path`` (refusing overwrite) and
    returns the number of rows written.
    """
    _validate_policies(
        policies,
        expected_policies=expected_policies,
        validate_alignment_fn=validate_alignment_fn,
    )
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")

    out_file = Path(out_path)
    _refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    memory_eval = _get_memory_eval()
    memory_world = _get_memory_world()
    feedback_eval = _get_feedback_eval()

    resolved_delays = tuple(memory_eval.DELAYS if delays is None else delays)
    resolved_orders = tuple(memory_eval.ORDERS if orders is None else orders)
    resolved_goals = tuple(memory_eval.GOALS if goals is None else goals)
    resolved_modes = tuple(memory_world.MODES if modes is None else modes)
    resolved_seeds = [int(s) for s in seeds]

    if encode_fn is None:
        encode_fn = _get_feedback_batch().encode
    if step_fn_factory is None:
        step_fn_factory = make_variant_step_fn

    step_fns: Dict[str, Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = {
        v: step_fn_factory(v) for v in variants
    }

    rows_written = 0
    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for variant in variants:
                    step_fn = step_fns[variant]
                    for seed in resolved_seeds:
                        for delay in resolved_delays:
                            for order in resolved_orders:
                                for goal in resolved_goals:
                                    for mode in resolved_modes:
                                        row = feedback_eval.run_memory_episode(
                                            policy_name=policy_name,
                                            arm=FEEDBACK_ARM,
                                            seed=seed,
                                            delay=int(delay),
                                            order=int(order),
                                            goal=int(goal),
                                            mode=str(mode),
                                            params=params,
                                            step_fn=step_fn,
                                            encode_fn=encode_fn,
                                        )
                                        row["variant"] = str(variant)
                                        f_out.write(
                                            json.dumps(row, separators=(",", ":")) + "\n"
                                        )
                                        rows_written += 1
    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.integrated_memory",
        description=f"{EXPERIMENT_ID} frozen memory evaluation across answer-skip variants.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J425 coordinate_fit checkpoints and manifest (identity=False).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSONL file path (refuses overwrite).",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation on memory seeds 430000..430031.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    _validate_manifest_identity_false(args.root)
    policies = _get_coordinate_fit().load_all(args.root)
    count = run_eval(policies, out_path=args.out)
    print(f"wrote {count} memory rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
