"""J695-flagship-replay: Frozen-checkpoint regression runner for flagship integration.

Evaluates a single verified checkpoint across all seven memory modes, both orders
and goals, delays (1, 3), and goal-timing variants (``early``, ``late``, ``never``)
using ``feedback_eval.run_memory_episode`` and a fresh
``late_live.make_episode_encoder`` per episode. Records raw JSONL, per-mode and
per-variant summary JSON with cost/latency metrics, and visual replay coverage
via ``demos.flagship.run_demo`` rendered to ``replay.html``.

Attribution:
    Model picks unmasked actions. Simulator supplies controlled evidence,
    timing, observations, and labels. Demo supplies captions and asynchronous
    tiles. No teacher. No hidden oracle.

CLI:
    python -m experiments.flagship_replay --checkpoint PATH --out NEW_DIR [--seeds 11 ...]
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import io
import html
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from demos import flagship
from experiments.persistence_score import COMPLETE_MODES
from experiments import answer_skip, feedback_batch, feedback_eval, late_live
from experiments.memory_world import MODES as MEMORY_MODES
from experiments.memory_world import MemoryEnv, make_world

EXPERIMENT_ID: str = "J695-flagship-replay"
ARM: str = flagship.ARM
DEV_SEEDS: Tuple[int, ...] = (11,)
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
MODES: Tuple[str, ...] = tuple(MEMORY_MODES)
ACTION_ABSTAIN: int = 5


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def _stored_param_count(params: Mapping[str, jax.Array]) -> int:
    return int(sum(int(np.asarray(v).size) for v in jax.tree_util.tree_leaves(params)))


def _state_size(params: Mapping[str, jax.Array]) -> int:
    return int(np.asarray(params["h0"]).size)


def _dummy_encoded_obs(
    *,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    arm: str,
    base_encode: Callable[[np.ndarray, Optional[int], str], np.ndarray],
) -> jax.Array:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()
    enc = np.asarray(base_encode(obs, None, arm), dtype=np.float32)
    return jnp.asarray(enc, dtype=jnp.float32)


def _measure_decision_latency(
    params: Mapping[str, jax.Array],
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    dummy_obs: jax.Array,
    *,
    warmup_calls: int = 2,
    timed_calls: int = 11,
) -> Dict[str, Any]:
    """Measure batch-1 synchronized warm decision latency excluding compilation."""
    state = jnp.asarray(params["h0"], dtype=jnp.float32)

    # Separate dummy call to trigger any lazy JIT compilation (excluded from timing).
    out = step_fn(params, dummy_obs, state)
    jax.block_until_ready((out.action, out.state))

    for _ in range(int(warmup_calls)):
        out = step_fn(params, dummy_obs, state)
        jax.block_until_ready((out.action, out.state))

    samples_ms: list[float] = []
    for _ in range(max(1, int(timed_calls))):
        t0 = time.perf_counter()
        out = step_fn(params, dummy_obs, state)
        jax.block_until_ready((out.action, out.state))
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "batch_size": 1,
        "warmup_calls": int(warmup_calls),
        "timed_calls": int(arr.size),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _aggregate_bucket(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    action_counts: Counter[str] = Counter()
    successes = 0
    unsupported = 0
    invalid_steps = 0
    invalid_episodes = 0
    timeouts = 0
    complete_reads = 0
    total_reads = 0
    absent_goal_episodes = 0
    absent_goal_abstain_without_reads = 0

    for row in rows:
        actions = [int(a) for a in row["actions"]]
        for act in actions:
            action_counts[flagship.action_label(act)] += 1

        if bool(row["success"]):
            successes += 1
        if bool(row["unsupported_answer"]):
            unsupported += 1

        inv = int(row["invalid"])
        invalid_steps += inv
        if inv > 0:
            invalid_episodes += 1

        terminated_by = str(row["terminated_by"])
        if terminated_by == "TIMEOUT":
            timeouts += 1

        reads = int(row["reads"])
        total_reads += reads
        if row["mode"] in COMPLETE_MODES:
            complete_reads += reads

        if str(row.get("goal_timing")) == "never":
            absent_goal_episodes += 1
            if terminated_by == "ABSTAIN" and not inv and reads == 0 and len(actions) > 0 and actions[-1] == ACTION_ABSTAIN:
                absent_goal_abstain_without_reads += 1

    return {
        "episodes": len(rows),
        "successes": successes,
        "unsupported": unsupported,
        "invalid_steps": invalid_steps,
        "invalid_episodes": invalid_episodes,
        "timeouts": timeouts,
        "complete_reads": complete_reads,
        "total_reads": total_reads,
        "absent_goal_episodes": absent_goal_episodes,
        "absent_goal_abstain_without_reads": absent_goal_abstain_without_reads,
        "action_counts": dict(sorted(action_counts.items())),
    }


def _summarize_episodes(
    rows: Sequence[Mapping[str, Any]],
    *,
    modes: Sequence[str],
    variants: Sequence[str],
) -> Dict[str, Any]:
    by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        mode_rows = [r for r in rows if str(r["mode"]) == str(mode)]
        by_mode[str(mode)] = _aggregate_bucket(mode_rows)

    by_variant: Dict[str, Dict[str, Any]] = {}
    for variant in variants:
        var_rows = [r for r in rows if str(r.get("goal_timing")) == str(variant)]
        by_variant[str(variant)] = _aggregate_bucket(var_rows)

    return {
        "overall": _aggregate_bucket(rows),
        "by_mode": by_mode,
        "by_variant": by_variant,
    }


def run_replay(
    params: Mapping[str, jax.Array],
    *,
    checkpoint_label: str,
    active_params: int | None = None,
    checkpoint_sha256: str,
    out_dir: Path | str,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any] | None = None,
    seeds: Sequence[int] = DEV_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    modes: Sequence[str] = MODES,
    arm: str = ARM,
    base_encode: Callable[[np.ndarray, Optional[int], str], np.ndarray] = feedback_batch.encode,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    warmup_calls: int = 2,
    timed_calls: int = 11,
) -> Dict[str, Any]:
    """Run frozen-checkpoint flagship replay and write JSONL, summary JSON, and HTML."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("duplicate seeds")
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    if step_fn is None:
        step_fn = jax.jit(partial(answer_skip.step, variant="aligned"))

    t_start = time.perf_counter()
    episodes_path = out_path / "episodes.jsonl"
    rows: list[Dict[str, Any]] = []

    with jax.default_matmul_precision("highest"):
        dummy_obs = _dummy_encoded_obs(
            seed=seed_list[0],
            delay=int(delays[0]),
            order=int(orders[0]),
            goal=int(goals[0]),
            mode=str(modes[0]),
            arm=arm,
            base_encode=base_encode,
        )
        latency = _measure_decision_latency(
            params,
            step_fn,
            dummy_obs,
            warmup_calls=warmup_calls,
            timed_calls=timed_calls,
        )

        with episodes_path.open("x", encoding="utf-8") as fh:
            for seed in seed_list:
                for delay in delays:
                    for order in orders:
                        for goal in goals:
                            for mode in modes:
                                for variant in variants:
                                    encode_fn = late_live.make_episode_encoder(
                                        variant=str(variant),
                                        delay=int(delay),
                                        base_encode=base_encode,
                                    )
                                    row: Dict[str, Any] = feedback_eval.run_memory_episode(
                                        policy_name=str(checkpoint_label),
                                        arm=str(arm),
                                        seed=int(seed),
                                        delay=int(delay),
                                        order=int(order),
                                        goal=int(goal),
                                        mode=str(mode),
                                        params=params,
                                        step_fn=step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    row["goal_timing"] = str(variant)
                                    row["checkpoint"] = str(checkpoint_label)
                                    row["checkpoint_sha256"] = str(checkpoint_sha256)
                                    rows.append(row)
                                    fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    demo_buf = io.StringIO()
    demo_result = flagship.run_demo(
        params,
        policy_name=str(checkpoint_label),
        arm=str(arm),
        seed=seed_list[0],
        delay=int(delays[0]),
        order=int(orders[0]),
        goal=int(goals[0]),
        modes=modes,
        step_fn=step_fn,
        encode_fn=base_encode,
        render_fn=render_fn,
        stdout=demo_buf,
    )
    html_text = demos_render_html(demo_result)
    replay_html_path = out_path / "replay.html"
    flagship.write_html(replay_html_path, html_text)

    runtime_s = float(time.perf_counter() - t_start)
    metrics = _summarize_episodes(rows, modes=modes, variants=variants)

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "checkpoint": str(checkpoint_label),
        "checkpoint_sha256": str(checkpoint_sha256),
        "arm": str(arm),
        "seeds": seed_list,
        "delays": [int(d) for d in delays],
        "orders": [int(o) for o in orders],
        "goals": [int(g) for g in goals],
        "variants": [str(v) for v in variants],
        "modes": [str(m) for m in modes],
        "stored_entries": _stored_param_count(params),
        "active_params": _stored_param_count(params) if active_params is None else active_params,
        "state_size": _state_size(params),
        "runtime_s": runtime_s,
        "decision_latency": latency,
        "visual_coverage": {
            "total_actions": int(demo_result["total_actions"]),
            "total_tiles": int(demo_result["total_tiles"]),
            "covered": int(demo_result["total_actions"]) == int(demo_result["total_tiles"]),
            "html": str(replay_html_path),
        },
        "metrics": metrics,
        "artifacts": {
            "episodes_jsonl": str(episodes_path),
            "summary_json": str(out_path / "summary.json"),
            "replay_html": str(replay_html_path),
        },
    }

    summary_path = out_path / "summary.json"
    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return summary


def demos_render_html(demo_result: Mapping[str, Any]) -> str:
    return flagship.render_html(demo_result).replace(
        "Knot-GRC-16K Flagship Demo (J602)", "Knot checkpoint replay"
    ).replace(html.escape(flagship.ATTRIBUTION_TEXT),
              "Early goal only. The simulator supplies the route and evidence. The policy selects actions.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.flagship_replay",
        description=f"{EXPERIMENT_ID} frozen-checkpoint regression runner.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the pinned Knot-GRC-16K .npz checkpoint.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for episodes.jsonl, summary.json, and replay.html.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEV_SEEDS),
        help="Explicit integer seeds (default: 11).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    params = flagship.load_checkpoint(args.checkpoint)
    run_replay(
        params,
        checkpoint_label=flagship.POLICY_NAME,
        checkpoint_sha256=flagship.EXPECTED_SHA256,
        out_dir=args.out,
        seeds=args.seeds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
