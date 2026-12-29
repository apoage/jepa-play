"""J729-alias-live: Closed-loop synonym choice evaluation on frozen dual controller.

Evaluates the frozen dual controller (36604 active params, teacher off,
``offline_complete``) on the 16 familiar object synonym pairs from
``experiments.alias_inputs`` across conditions (``exact``, ``alias``, ``swapped``),
goal timings (``early``, ``late``), delays (1, 3), orders (0, 1), and goals (0, 1).

Three model arms are run in independent processes:
  - ``original``: dual bundle loaded via ``checkpoint_panel._load_model`` with ``--model dual``.
  - ``single``:   same loader with width-38 #138 predictor installed via ``--compact``.
  - ``zero``:     same as ``single`` with only ``read_map[:, 33:]`` zeroed.

Uses the real ``experiments.late_live.make_episode_encoder`` and executes each
episode directly against ``alias_inputs.make_world`` without global monkeypatching.
Writes exactly 768 rows to ``OUT/rows.jsonl`` matching the
``feedback_eval.run_memory_episode`` schema plus ``condition``, ``goal_timing``,
``model``, and ``digest``. Stores no raw vectors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import alias_inputs, checkpoint_panel, late_live
from experiments.branch_env import VEC_DIM
from experiments.memory_eval import _check_evidence
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MemoryEnv

EXPERIMENT_ID: str = "J729-alias-live"
VALID_MODELS: Tuple[str, ...] = ("original", "single", "zero")
CONDITIONS: Tuple[str, ...] = ("exact", "alias", "swapped")
GOAL_TIMINGS: Tuple[str, ...] = ("early", "late")
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODE: str = "offline_complete"
MEMORY_VARIANT: str = "feedback"
SEEDS: Tuple[int, ...] = tuple(
    range(alias_inputs.SEED_BASE, alias_inputs.SEED_BASE + alias_inputs.NUM_PAIRS)
)
PRED_READ_START: int = 33


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def load_projected(path: str | Path) -> np.ndarray:
    """Load and validate an already-projected FP32 unit-vector ``.npy`` file."""
    arr = np.load(Path(path), allow_pickle=False)
    return alias_inputs._validate_array(
        arr,
        (alias_inputs.NUM_PAIRS, 2, 2, alias_inputs.PROJ_DIM),
        "projected",
    )


def zero_predictive_columns(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of ``bundle`` with only ``read_map[:, 33:]`` zeroed."""
    if "read_map" not in bundle:
        raise KeyError("bundle must contain 'read_map'")
    rm = np.array(bundle["read_map"], dtype=np.float32, copy=True)
    if rm.ndim != 2 or rm.shape[1] <= PRED_READ_START:
        raise ValueError(
            f"Expected 2D read_map with > {PRED_READ_START} columns, got shape {rm.shape}"
        )
    rm[:, PRED_READ_START:] = 0.0
    out = dict(bundle)
    out["read_map"] = rm
    return out


def _load_model(
    args: argparse.Namespace,
) -> Tuple[Mapping[str, Any], Callable[..., Any], str]:
    """Load a frozen dual bundle via ``checkpoint_panel._load_model`` with ``--model dual``."""
    model = str(args.model)
    if model not in VALID_MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {VALID_MODELS}")
    dual_args = argparse.Namespace(**vars(args))
    dual_args.model = "dual"
    params, step_fn, label = checkpoint_panel._load_model(dual_args)
    if model == "zero":
        params = zero_predictive_columns(params)
    return params, step_fn, label


def run_alias_episode_world(
    policy_name: str,
    model: str,
    condition: str,
    goal_timing: str,
    digest: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, Any],
    world: Any,
    *,
    step_fn: Callable[[Mapping[str, Any], jax.Array, jax.Array], Any],
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
) -> Dict[str, Any]:
    """Run one closed-loop episode on ``world`` using unmasked ``step_fn``.

    Matches ``feedback_eval.run_memory_episode`` schema plus ``condition``,
    ``goal_timing``, ``model``, and ``digest``. Stores no raw vectors.
    """
    env = MemoryEnv(world)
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
        enc = np.asarray(encode_fn(obs, prev_action, MEMORY_VARIANT), dtype=np.float32)
        out = step_fn(params, jnp.asarray(enc, dtype=jnp.float32), state)
        state = out.state
        action = int(np.asarray(out.action))
        obs, outcome, done = env.step(action)
        prev_action = action
        actions.append(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))

    terminal_match = bool(
        np.array_equal(last_obs[:VEC_DIM], last_obs[VEC_DIM : 2 * VEC_DIM])
    )
    terminated_by = str(env._terminated_by)

    success, unsupported_answer, error_reason = _check_evidence(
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
        "variant": MEMORY_VARIANT,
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
        "condition": str(condition),
        "goal_timing": str(goal_timing),
        "model": str(model),
        "digest": str(digest),
    }


def run_eval(
    params: Mapping[str, Any],
    step_fn: Callable[..., Any],
    projected: np.ndarray,
    *,
    model: str,
    policy_name: str,
    out_dir: Path | str,
    seeds: Iterable[int] = SEEDS,
    conditions: Sequence[str] = CONDITIONS,
    goal_timings: Sequence[str] = GOAL_TIMINGS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    mode: str = MODE,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> int:
    """Run all alias conditions and write ``OUT/rows.jsonl``."""
    if model not in VALID_MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {VALID_MODELS}")
    projected = alias_inputs._validate_array(
        projected,
        (alias_inputs.NUM_PAIRS, 2, 2, alias_inputs.PROJ_DIM),
        "projected",
    )

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    if base_encode is None:
        from experiments import feedback_batch

        base_encode = feedback_batch.encode

    digest_before = checkpoint_panel.numeric_tree_digest(params)
    rows_path = out_path / "rows.jsonl"
    row_count = 0

    with jax.default_matmul_precision("highest"):
        with rows_path.open("x", encoding="utf-8") as fh:
            for seed in seeds:
                seed_i = int(seed)
                for condition in conditions:
                    cond_s = str(condition)
                    for goal_timing in goal_timings:
                        timing_s = str(goal_timing)
                        for delay in delays:
                            delay_i = int(delay)
                            for order in orders:
                                order_i = int(order)
                                for goal in goals:
                                    goal_i = int(goal)
                                    world = alias_inputs.make_world(
                                        projected,
                                        seed=seed_i,
                                        delay=delay_i,
                                        order=order_i,
                                        goal=goal_i,
                                        mode=mode,
                                        condition=cond_s,
                                    )
                                    encode_fn = late_live.make_episode_encoder(
                                        variant=timing_s,
                                        delay=delay_i,
                                        base_encode=base_encode,
                                    )
                                    row = run_alias_episode_world(
                                        policy_name=str(policy_name),
                                        model=str(model),
                                        condition=cond_s,
                                        goal_timing=timing_s,
                                        digest=digest_before,
                                        seed=seed_i,
                                        delay=delay_i,
                                        order=order_i,
                                        goal=goal_i,
                                        mode=mode,
                                        params=params,
                                        world=world,
                                        step_fn=step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    fh.write(
                                        json.dumps(row, separators=(",", ":")) + "\n"
                                    )
                                    row_count += 1

    digest_after = checkpoint_panel.numeric_tree_digest(params)
    if digest_after != digest_before:
        raise RuntimeError(
            f"Frozen checkpoint digest changed during eval: {digest_before} != {digest_after}"
        )

    return row_count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.alias_dual",
        description=f"{EXPERIMENT_ID} closed-loop synonym evaluation on dual controller.",
    )
    parser.add_argument(
        "--model",
        choices=list(VALID_MODELS),
        required=True,
        help="Arm to run: original, single, or zero.",
    )
    parser.add_argument(
        "--projected",
        type=Path,
        required=True,
        help="Already-projected FP32 unit vectors .npy shaped (16, 2, 2, 32).",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--register", type=Path, required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    projected = load_projected(args.projected)
    params, step_fn, label = _load_model(args)
    count = run_eval(
        params,
        step_fn,
        projected,
        model=str(args.model),
        policy_name=label,
        out_dir=args.out,
    )
    print(f"wrote {count} rows to {args.out / 'rows.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
