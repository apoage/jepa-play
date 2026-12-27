"""J619-memory-stream: Async latent visual stream sample for frozen J611 policy.

Runs the sample grid (seed=617000, delay=1, order=0, goal=0, rotated_2902,
normal map, all seven memory_world.MODES) using a lazy import of
``experiments.predictor_memory.load_bundle(base, predictive, fit, name)``.

Each executed step submits a detached full 144-d state vector to
``jepa_play.expression.ExpressionStream`` without blocking stdout action label
output. After all action labels are emitted, the stream is drained and
``--out NEW_DIR/sample.json`` is written with episode records, ordered
action/tile digests, and coverage metadata. No binary assets are written.

CLI:
    python -m demos.predictor_memory_stream \
        --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, TextIO

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    RETURN,
    SAVE,
    VEC_DIM,
)
from experiments.memory_eval import _check_evidence
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MODES, MemoryEnv, make_world
from jepa_play.expression import ExpressionStream, LatentVisualRenderer
from jepa_play.read_action import READ

EXPERIMENT_ID: str = "J619-memory-stream"
DEFAULT_SEED: int = 617000
DEFAULT_DELAY: int = 1
DEFAULT_ORDER: int = 0
DEFAULT_GOAL: int = 0
DEFAULT_POLICY: str = "rotated_2902"
DEFAULT_ARM: str = "feedback"
DEFAULT_STATE_DIM: int = 144
DEFAULT_TILE_SIZE: int = 16

ACTION_LABELS: Dict[int, str] = {
    SAVE: "SAVE",
    INSPECT_0: "INSPECT_0",
    INSPECT_1: "INSPECT_1",
    RETURN: "RETURN",
    ANSWER: "ANSWER",
    ABSTAIN: "ABSTAIN",
    READ: "READ",
}


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def _lazy_load_bundle(base: Path, predictive: Path, fit: Path, name: str) -> Any:
    from experiments import predictor_memory

    return predictor_memory.load_bundle(base, predictive, fit, name)


def _lazy_encode_fn() -> Callable[[np.ndarray, Optional[int], str], np.ndarray]:
    from experiments import feedback_batch

    return feedback_batch.encode


def run_sample(
    params: Mapping[str, Any],
    *,
    out_dir: Path | str,
    policy_name: str = DEFAULT_POLICY,
    seed: int = DEFAULT_SEED,
    delay: int = DEFAULT_DELAY,
    order: int = DEFAULT_ORDER,
    goal: int = DEFAULT_GOAL,
    modes: Sequence[str] = MODES,
    arm: str = DEFAULT_ARM,
    step_fn: Callable[[Mapping[str, Any], jax.Array, jax.Array], Any],
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    stdout: Optional[TextIO] = None,
) -> Dict[str, Any]:
    """Run the memory sample grid with async ExpressionStream and write sample.json."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    if encode_fn is None:
        encode_fn = _lazy_encode_fn()
    if stdout is None:
        stdout = sys.stdout

    h0 = np.asarray(params["h0"], dtype=np.float32).reshape(-1)
    state_dim = int(h0.shape[0])
    if render_fn is None:
        renderer = LatentVisualRenderer(latent_dim=state_dim, size=tile_size, seed=619)
        render_fn = renderer.render

    episodes: list[Dict[str, Any]] = []
    ordered_actions: list[Dict[str, Any]] = []

    with jax.default_matmul_precision("highest"):
        with ExpressionStream(render_fn, keep_tiles=False) as stream:
            for query_id, mode in enumerate(modes):
                world = make_world(
                    seed=int(seed),
                    delay=int(delay),
                    order=int(order),
                    goal=int(goal),
                    mode=str(mode),
                )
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
                segment_index = 0

                while not done:
                    last_obs = obs
                    enc = np.asarray(encode_fn(obs, prev_action, arm), dtype=np.float32)
                    out = step_fn(params, jnp.asarray(enc, dtype=jnp.float32), state)
                    state = out.state
                    action = int(np.asarray(out.action))
                    label = ACTION_LABELS.get(action, f"ACTION_{action}")

                    detached_state = np.array(
                        np.asarray(state, dtype=np.float32).reshape(-1),
                        dtype=np.float32,
                        copy=True,
                    )
                    stream.submit(query_id, segment_index, detached_state)

                    stdout.write(f"{mode}[{segment_index}]: {label}\n")
                    stdout.flush()

                    ordered_actions.append(
                        {
                            "query_id": int(query_id),
                            "segment_index": int(segment_index),
                            "mode": str(mode),
                            "action": int(action),
                            "label": label,
                        }
                    )

                    obs, outcome, done = env.step(action)
                    prev_action = action
                    actions.append(action)
                    outcomes.append(int(outcome))
                    replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
                    nodes_after.append(int(env._cursor_node))
                    segment_index += 1

                terminal_match = bool(
                    np.array_equal(last_obs[:VEC_DIM], last_obs[VEC_DIM : 2 * VEC_DIM])
                )
                terminated_by = str(env._terminated_by)

                success, unsupported_answer, error_reason = _check_evidence(
                    mode=str(mode),
                    order=int(order),
                    goal=int(goal),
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

                episodes.append(
                    {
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
                )

            tiles = stream.drain()

    ordered_tiles = [
        {
            "query_id": int(tile.query_id),
            "segment_index": int(tile.segment_index),
            "digest": str(tile.digest),
        }
        for tile in tiles
    ]
    expected_keys = [
        (entry["query_id"], entry["segment_index"]) for entry in ordered_actions
    ]
    rendered_keys = [
        (tile["query_id"], tile["segment_index"]) for tile in ordered_tiles
    ]
    exact_order_match = expected_keys == rendered_keys

    coverage = {
        "expected": len(expected_keys),
        "rendered": len(rendered_keys),
        "exact_order_match": bool(exact_order_match),
        "complete": bool(len(expected_keys) == len(rendered_keys) and exact_order_match),
    }

    payload: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "policy": str(policy_name),
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "state_dim": state_dim,
        "modes": [str(m) for m in modes],
        "episodes": episodes,
        "ordered_actions": ordered_actions,
        "ordered_tiles": ordered_tiles,
        "coverage": coverage,
    }

    sample_path = out_path / "sample.json"
    with sample_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.predictor_memory_stream",
        description=f"{EXPERIMENT_ID} sample stream runner.",
    )
    parser.add_argument("--base", type=Path, required=True, help="Base policy directory.")
    parser.add_argument(
        "--predictive", type=Path, required=True, help="Predictive model directory."
    )
    parser.add_argument("--fit", type=Path, required=True, help="Fit directory.")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for sample.json.",
    )
    parser.add_argument("--policy", type=str, default=DEFAULT_POLICY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument("--goal", type=int, default=DEFAULT_GOAL)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)

    bundle = _lazy_load_bundle(args.base, args.predictive, args.fit, args.policy)
    from experiments.live_prediction_eval import make_arm_step
    step_fn = make_arm_step("normal")
    payload = run_sample(
        bundle,
        out_dir=args.out,
        policy_name=args.policy,
        seed=args.seed,
        delay=args.delay,
        order=args.order,
        goal=args.goal,
        step_fn=step_fn,
        tile_size=args.tile_size,
    )
    cov = payload["coverage"]
    print(
        f"wrote sample.json ({len(payload['episodes'])} episodes, "
        f"{cov['rendered']}/{cov['expected']} tiles, complete={cov['complete']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
