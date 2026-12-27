"""J439-alias-run: Frozen control evaluation on canonical vs synonym goal names.

Evaluates the J425 ``coordinate_fit.load_all`` policies (``rotated_2901``,
``rotated_2902``, ``rotated_2903``; ``identity=False``) across the two
``experiments.answer_skip`` variants (``control``, ``aligned``) and four
grounding conditions (``original``, ``exact``, ``alias``, ``swapped``) on
held-out seeds ``439000..439015`` with delays 1..3, orders 0..1, goals 0..1,
and all 7 modes.

Uses FP32 with ``jax.default_matmul_precision("highest")``, JIT-compiled
``integrated_memory.make_variant_step_fn`` (unmasked 7 actions), and
``feedback_batch.encode(..., "feedback")``.

All sibling ``experiments.*`` imports are lazy. Refuses to overwrite an
existing output path (exclusive create).

CLI:
    python -m experiments.alias_run --root .data/j424/first --inputs PATH.npy --out PATH.jsonl --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J439-alias-run"
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(439000, 439016))
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
VARIANTS: Tuple[str, ...] = ("control", "aligned")
CONDITIONS: Tuple[str, ...] = ("original", "exact", "alias", "swapped")
FEEDBACK_ARM: str = "feedback"


def _get_alias_inputs():
    from experiments import alias_inputs

    return alias_inputs


def _get_branch_env():
    from experiments import branch_env

    return branch_env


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


def _get_memory_script():
    from experiments import memory_script

    return memory_script


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def run_alias_episode(
    policy_name: str,
    variant: str,
    condition: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, jax.Array],
    world: Any,
    *,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
) -> Dict[str, Any]:
    """Run one closed-loop episode following ``feedback_eval.run_memory_episode``.

    Uses unmasked ``step_fn`` and ``feedback`` previous-action encoding.
    Returns the ``feedback_eval`` row schema with ``variant`` set to
    ``control``/``aligned`` and ``condition`` set to
    ``original``/``exact``/``alias``/``swapped``.
    """
    memory_world = _get_memory_world()
    memory_eval = _get_memory_eval()
    memory_script = _get_memory_script()
    vec_dim = int(_get_branch_env().VEC_DIM)
    reply_slot = int(memory_script.MEM_REPLY_SLOT)

    env = memory_world.MemoryEnv(world)
    obs = env.reset()

    actions: list[int] = []
    outcomes: list[int] = []
    replies: list[bool] = []
    nodes_after: list[int] = []
    last_obs = obs
    prev_action: Optional[int] = None
    state = jnp.asarray(params["h0"], dtype=jnp.float32)
    done = False

    while not done:
        last_obs = obs
        enc = np.asarray(encode_fn(obs, prev_action, FEEDBACK_ARM), dtype=np.float32)
        out = step_fn(params, jnp.asarray(enc, dtype=jnp.float32), state)
        state = out.state
        action = int(np.asarray(out.action))
        obs, outcome, done = env.step(action)
        prev_action = action
        actions.append(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[reply_slot] > 0.5))
        nodes_after.append(int(env._cursor_node))

    # Post-hoc diagnosis only: whether current vector equals goal at terminal decision.
    terminal_match = bool(
        np.array_equal(last_obs[:vec_dim], last_obs[vec_dim : 2 * vec_dim])
    )
    terminated_by = str(env._terminated_by)

    success, unsupported_answer, error_reason = memory_eval._check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )

    return {
        "policy": str(policy_name),
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "mode": str(mode),
        "variant": str(variant),
        "condition": str(condition),
        "actions": actions,
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "terminal_match": terminal_match,
        "terminated_by": terminated_by,
        "error_reason": error_reason,
    }


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    projected: np.ndarray,
    *,
    out_path: Path | str,
    seeds: Iterable[int] = HELD_OUT_SEEDS,
    delays: Optional[Sequence[int]] = None,
    orders: Optional[Sequence[int]] = None,
    goals: Optional[Sequence[int]] = None,
    modes: Optional[Sequence[str]] = None,
    variants: Sequence[str] = VARIANTS,
    conditions: Sequence[str] = CONDITIONS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]]
    ] = None,
    encode_fn: Optional[Callable[[Any, Optional[int], str], Any]] = None,
    make_world_fn: Optional[Callable[..., Any]] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
) -> int:
    """Run closed-loop alias evaluation and write JSONL (exclusive create).

    Returns the number of rows written.
    """
    integrated_memory = _get_integrated_memory()
    integrated_memory._validate_policies(
        policies,
        expected_policies=expected_policies,
        validate_alignment_fn=validate_alignment_fn,
    )
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(
                f"Unsupported condition {condition!r}; expected one of {CONDITIONS}"
            )

    out_file = Path(out_path)
    _refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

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
    if make_world_fn is None:
        make_world_fn = _get_alias_inputs().make_world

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
                                            row = run_alias_episode(
                                                policy_name=policy_name,
                                                variant=variant,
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
                                            f_out.write(
                                                json.dumps(row, separators=(",", ":"))
                                                + "\n"
                                            )
                                            rows_written += 1
    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.alias_run",
        description=f"{EXPERIMENT_ID} frozen control evaluation on canonical vs synonym goals.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J425 coordinate_fit checkpoints and manifest (identity=False).",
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
    alias_inputs = _get_alias_inputs()
    raw = alias_inputs.load(args.inputs)
    projected = alias_inputs.project(raw)
    policies = _get_coordinate_fit().load_all(args.root)
    count = run_eval(policies, projected, out_path=args.out)
    print(f"wrote {count} alias rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
