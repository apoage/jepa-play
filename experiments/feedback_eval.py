"""J422-feedback-eval: Frozen memory and paired-history evaluation for feedback fits.

Evaluates the J421 ``feedback_fit.load_all`` policies (``hidden_2901``..,
``feedback_2901``..) in FP32 with ``jax.default_matmul_precision("highest")``
and unmasked ``jepa_play.read_action.step``.

Writes two JSONL files into a new output directory (refusing overwrite):
  - ``memory.jsonl``: closed-loop memory rollouts on held-out seeds
    422000..422031 across all J415 factors (delays 1..3, orders 0..1,
    goals 0..1, all 7 modes), using J415 row schema with ``variant=arm``
    and ``policy=fit_key``.
  - ``pairs.jsonl``: forced paired-history evaluation on held-out seeds
    422100..422131 across all J418 factors (delays 1..3, orders 0..1,
    goals 0..1, clean/conflict), using J418 row schema with
    ``policy=fit_key`` and ``history_run.eval_episode`` on encoded obs.

No sibling J420/J421/J423 imports happen at module load time.

CLI:
    python -m experiments.feedback_eval --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import history_run
from experiments.branch_env import VEC_DIM
from experiments.memory_eval import (
    DELAYS,
    GOALS,
    ORDERS,
    _check_evidence,
)
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MODES, MemoryEnv, make_world
from jepa_play import read_action

EXPERIMENT_ID: str = "J422-feedback-eval"
MEMORY_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(422000, 422032))
PAIRS_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(422100, 422132))
ARMS: Tuple[str, ...] = ("hidden", "feedback")


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_feedback_fit():
    from experiments import feedback_fit

    return feedback_fit


def _get_history_pair():
    from experiments import history_pair

    return history_pair


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def arm_from_policy_key(policy_key: str) -> str:
    """Extract arm ('hidden' or 'feedback') from a fit key like 'hidden_2901'."""
    prefix = str(policy_key).split("_", 1)[0]
    if prefix not in ARMS:
        raise ValueError(
            f"Policy key {policy_key!r} must start with one of {ARMS}, got {prefix!r}"
        )
    return prefix


def encode_episode_obs(
    obs: np.ndarray,
    actions: Sequence[int],
    arm: str,
    *,
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
) -> np.ndarray:
    """Encode an episode observation sequence with the immediately previous executed action.

    ``obs`` has shape ``(T, D)`` and ``actions`` has length ``T - 1``.
    At ``t == 0``, ``previous_action`` is ``None``.
    At ``t > 0``, ``previous_action`` is ``int(actions[t - 1])``.
    """
    arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError(f"Expected 2D obs with at least 1 row, got shape {arr.shape}")
    if len(actions) != arr.shape[0] - 1:
        raise ValueError(
            f"Expected len(actions) == len(obs) - 1 ({arr.shape[0] - 1}), got {len(actions)}"
        )

    encoded = []
    for t in range(arr.shape[0]):
        prev_action: Optional[int] = None if t == 0 else int(actions[t - 1])
        enc = np.asarray(encode_fn(arr[t], prev_action, arm), dtype=np.float32)
        if enc.ndim != 1:
            raise ValueError(f"encode returned shape {enc.shape}, expected 1D vector")
        encoded.append(enc)
    return np.asarray(encoded, dtype=np.float32)


def run_memory_episode(
    policy_name: str,
    arm: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, jax.Array],
    *,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
) -> Dict[str, Any]:
    """Run one closed-loop memory episode with unmasked step and previous-action encoding."""
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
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
        enc = np.asarray(encode_fn(obs, prev_action, arm), dtype=np.float32)
        out = step_fn(params, jnp.asarray(enc, dtype=jnp.float32), state)
        state = out.state
        action = int(np.asarray(out.action))
        obs, outcome, done = env.step(action)
        prev_action = action
        actions.append(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))

    # Post-hoc diagnosis only: whether current vector equals goal at terminal decision.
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
        "variant": str(arm),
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
    *,
    out_dir: Path | str,
    memory_seeds: Iterable[int] = MEMORY_HELD_OUT_SEEDS,
    pairs_seeds: Iterable[int] = PAIRS_HELD_OUT_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    make_pair_fn: Optional[
        Callable[[int, int, int, int], Tuple[Dict[str, Any], Dict[str, Any]]]
    ] = None,
) -> Dict[str, int]:
    """Run memory and forced paired-history evaluations and write JSONL files.

    Refuses to overwrite an existing non-empty ``out_dir`` or existing output files.
    Returns counts ``{"memory_rows": ..., "pairs_rows": ...}``.
    """
    if not policies:
        raise ValueError("policies must be non-empty")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    if step_fn is None:
        step_fn = jax.jit(read_action.step)
    if encode_fn is None:
        encode_fn = _get_feedback_batch().encode
    if make_pair_fn is None:
        make_pair_fn = _get_history_pair().make_pair

    mem_seeds = [int(s) for s in memory_seeds]
    pair_seeds = [int(s) for s in pairs_seeds]
    memory_path = out_path / "memory.jsonl"
    pairs_path = out_path / "pairs.jsonl"

    memory_rows = 0
    pairs_rows = 0

    with jax.default_matmul_precision("highest"):
        with memory_path.open("x", encoding="utf-8") as f_mem:
            for policy_name in sorted(policies.keys()):
                arm = arm_from_policy_key(policy_name)
                params = policies[policy_name]
                for seed in mem_seeds:
                    for delay in delays:
                        for order in orders:
                            for goal in goals:
                                for mode in modes:
                                    row = run_memory_episode(
                                        policy_name=policy_name,
                                        arm=arm,
                                        seed=seed,
                                        delay=int(delay),
                                        order=int(order),
                                        goal=int(goal),
                                        mode=str(mode),
                                        params=params,
                                        step_fn=step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    f_mem.write(json.dumps(row, separators=(",", ":")) + "\n")
                                    memory_rows += 1

        with pairs_path.open("x", encoding="utf-8") as f_pair:
            for policy_name in sorted(policies.keys()):
                arm = arm_from_policy_key(policy_name)
                params = policies[policy_name]
                for seed in pair_seeds:
                    for delay in delays:
                        for order in orders:
                            for goal in goals:
                                clean, conflict = make_pair_fn(
                                    seed, int(delay), int(order), int(goal)
                                )
                                for mode, ep in (("clean", clean), ("conflict", conflict)):
                                    raw_obs = np.asarray(ep["obs"], dtype=np.float32)
                                    ep_actions = [int(a) for a in ep["actions"]]
                                    enc_obs = encode_episode_obs(
                                        raw_obs,
                                        ep_actions,
                                        arm,
                                        encode_fn=encode_fn,
                                    )
                                    logits, reset_logits = history_run.eval_episode(
                                        params, enc_obs, step_fn=step_fn
                                    )
                                    row = {
                                        "policy": str(policy_name),
                                        "seed": int(seed),
                                        "delay": int(delay),
                                        "order": int(order),
                                        "goal": int(goal),
                                        "mode": mode,
                                        "actions": ep_actions,
                                        "outcomes": [int(o) for o in ep["outcomes"]],
                                        "witness": int(ep["witness"]),
                                        "logits": logits,
                                        "reset_logits": reset_logits,
                                        "suffix_hash": history_run.suffix_hash(enc_obs),
                                    }
                                    f_pair.write(json.dumps(row, sort_keys=True) + "\n")
                                    pairs_rows += 1

    return {"memory_rows": memory_rows, "pairs_rows": pairs_rows}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.feedback_eval",
        description=f"{EXPERIMENT_ID} memory and paired-history evaluation.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Directory with J421 fits.")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for memory.jsonl and pairs.jsonl.",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation on memory 422000..422031 and pairs 422100..422131.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    feedback_fit = _get_feedback_fit()
    policies = feedback_fit.load_all(args.root)
    counts = run_eval(policies, out_dir=args.out)
    print(
        f"wrote {counts['memory_rows']} memory rows and "
        f"{counts['pairs_rows']} pair rows to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
