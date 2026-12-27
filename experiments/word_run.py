"""J448-word-run: Frozen aligned control evaluation with word-match adapter.

Evaluates the J425 ``coordinate_fit.load_all`` policies (``rotated_2901``,
``rotated_2902``, ``rotated_2903``; ``identity=False``) using only the
``aligned`` variant of ``experiments.answer_skip`` across the four adapter arms
(``raw``, ``hard``, ``learned``, ``reversed``) and three grounding conditions
(``exact``, ``alias``, ``swapped``) on seeds ``439000..439015`` with delays
1..3, orders 0..1, goals 0..1, and all 7 modes.

For each step, ``feedback_batch.encode(..., "feedback")`` encodes the actual
feedback BEFORE ``word_match.adapt(enc, arm_params, arm)`` adapts the
instantaneous observation, and only then is the aligned ``step_fn`` called.
Uses FP32 with ``jax.default_matmul_precision("highest")``.

All sibling ``experiments.*`` imports are lazy. Refuses to overwrite an
existing output path (exclusive create).

CLI:
    python -m experiments.word_run --root DIR --params PATH.npz --inputs NEW.npy --out NEW.jsonl --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J448-word-run"
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(439000, 439016))
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
VARIANT: str = "aligned"
ARMS: Tuple[str, ...] = ("raw", "hard", "learned", "reversed")
CONDITIONS: Tuple[str, ...] = ("exact", "alias", "swapped")
FEEDBACK_ARM: str = "feedback"


def _get_alias_inputs():
    from experiments import alias_inputs

    return alias_inputs


def _get_alias_run():
    from experiments import alias_run

    return alias_run


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_memory_eval():
    from experiments import memory_eval

    return memory_eval


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_word_match():
    from experiments import word_match

    return word_match


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def load_match_params(path: Path | str) -> Dict[str, jax.Array]:
    """Load learned and reversed FP32 [2] adapter parameters from an .npz file (no pickle)."""
    with np.load(Path(path), allow_pickle=False) as data:
        out: Dict[str, jax.Array] = {}
        for key in ("learned", "reversed"):
            if key not in data.files:
                raise KeyError(f"Missing required parameter array {key!r} in {path}")
            arr = np.asarray(data[key], dtype=np.float32)
            if arr.shape != (2,):
                raise ValueError(f"Expected {key!r} shape (2,), got {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in parameter array {key!r}")
            out[key] = jnp.asarray(arr, dtype=jnp.float32)
    return out


def make_adapted_step_fn(
    base_step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    adapt_fn: Callable[[jax.Array, jax.Array, str], jax.Array],
    arm_params: jax.Array,
    arm: str,
) -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]:
    """Wrap ``base_step_fn`` so ``adapt_fn`` runs on the encoded observation first."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")
    resolved_params = jnp.asarray(arm_params, dtype=jnp.float32)

    def adapted_step_fn(
        params: Mapping[str, jax.Array],
        enc: jax.Array,
        state: jax.Array,
    ) -> Any:
        enc_f32 = jnp.asarray(enc, dtype=jnp.float32)
        adapted = jnp.asarray(adapt_fn(enc_f32, resolved_params, arm), dtype=jnp.float32)
        return base_step_fn(params, adapted, state)

    return adapted_step_fn


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    match_params: Mapping[str, jax.Array],
    projected: np.ndarray,
    *,
    out_path: Path | str,
    seeds: Iterable[int] = HELD_OUT_SEEDS,
    delays: Optional[Sequence[int]] = None,
    orders: Optional[Sequence[int]] = None,
    goals: Optional[Sequence[int]] = None,
    modes: Optional[Sequence[str]] = None,
    arms: Sequence[str] = ARMS,
    conditions: Sequence[str] = CONDITIONS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]]
    ] = None,
    adapt_fn: Optional[Callable[[jax.Array, jax.Array, str], jax.Array]] = None,
    encode_fn: Optional[Callable[[Any, Optional[int], str], Any]] = None,
    make_world_fn: Optional[Callable[..., Any]] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
) -> int:
    """Run closed-loop word-match evaluation and write JSONL (exclusive create).

    Returns the number of rows written.
    """
    integrated_memory = _get_integrated_memory()
    integrated_memory._validate_policies(
        policies,
        expected_policies=expected_policies,
        validate_alignment_fn=validate_alignment_fn,
    )
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(
                f"Unsupported condition {condition!r}; expected one of {CONDITIONS}"
            )
    for key in ("learned", "reversed"):
        if key in arms and key not in match_params:
            raise KeyError(f"Missing match_params entry for arm {key!r}")

    out_file = Path(out_path)
    _refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    alias_run = _get_alias_run()
    memory_eval = _get_memory_eval()
    memory_world = _get_memory_world()

    resolved_delays = tuple(memory_eval.DELAYS if delays is None else delays)
    resolved_orders = tuple(memory_eval.ORDERS if orders is None else orders)
    resolved_goals = tuple(memory_eval.GOALS if goals is None else goals)
    resolved_modes = tuple(memory_world.MODES if modes is None else modes)
    resolved_seeds = [int(s) for s in seeds]

    if encode_fn is None:
        encode_fn = _get_feedback_batch().encode
    if step_fn_factory is None:
        step_fn_factory = integrated_memory.make_variant_step_fn
    if adapt_fn is None:
        adapt_fn = jax.jit(_get_word_match().adapt, static_argnums=(2,))
    if make_world_fn is None:
        make_world_fn = _get_alias_inputs().make_world

    base_step_fn = step_fn_factory(VARIANT)
    zero_params = jnp.zeros((2,), dtype=jnp.float32)
    step_fns: Dict[str, Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = {
        arm: make_adapted_step_fn(
            base_step_fn,
            adapt_fn,
            match_params[arm] if arm in match_params else zero_params,
            arm,
        )
        for arm in arms
    }

    rows_written = 0
    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for arm in arms:
                    step_fn = step_fns[arm]
                    for condition in conditions:
                        for seed in resolved_seeds:
                            for delay in resolved_delays:
                                for order in resolved_orders:
                                    for goal in resolved_goals:
                                        for mode in resolved_modes:
                                            world = make_world_fn(
                                                projected,
                                                seed=seed,
                                                delay=int(delay),
                                                order=int(order),
                                                goal=int(goal),
                                                mode=str(mode),
                                                condition=str(condition),
                                            )
                                            row = alias_run.run_alias_episode(
                                                policy_name=policy_name,
                                                variant=VARIANT,
                                                condition=condition,
                                                seed=seed,
                                                delay=int(delay),
                                                order=int(order),
                                                goal=int(goal),
                                                mode=str(mode),
                                                params=params,
                                                world=world,
                                                step_fn=step_fn,
                                                encode_fn=encode_fn,
                                            )
                                            row["arm"] = str(arm)
                                            f_out.write(
                                                json.dumps(row, separators=(",", ":"))
                                                + "\n"
                                            )
                                            rows_written += 1
    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.word_run",
        description=f"{EXPERIMENT_ID} frozen aligned evaluation with word-match adapter.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J425 coordinate_fit checkpoints and manifest (identity=False).",
    )
    parser.add_argument(
        "--params",
        type=Path,
        required=True,
        help="Path to .npz file containing learned and reversed FP32 [2] arrays.",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Path to raw FP32 .npy teacher embeddings [16, 2, 2, 384].",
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
        help="Confirm held-out evaluation on seeds 439000..439015.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    integrated_memory = _get_integrated_memory()
    integrated_memory._validate_manifest_identity_false(args.root)
    match_params = load_match_params(args.params)
    alias_inputs = _get_alias_inputs()
    raw = alias_inputs.load(args.inputs)
    projected = alias_inputs.project(raw)
    policies = _get_coordinate_fit().load_all(args.root)
    count = run_eval(policies, match_params, projected, out_path=args.out)
    print(f"wrote {count} word-run rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
