"""J358-echo-pairs: Forced-observation paired echo replay extraction (Gate B).

Runs frozen J355 ``echo_fit.load_frozen`` checkpoints (continuous and
reset-each-frame) plus equality and time-only control scripts over paired
``echo`` / ``new`` observation prefixes from ``experiments.echo_world``.

No feedback, no action masks, no truth columns in output rows.

API:
    - ``collect(root, seeds=DEFAULT_SEEDS) -> list[dict]``

CLI (exclusive output directory):
    python -m experiments.echo_pairs ROOT OUT
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import echo_fit
from experiments import echo_world
from jepa_play import read_action

EXPERIMENT_ID: str = "J358-echo-pairs"
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(356000, 356128))
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
TIMES: Tuple[int, ...] = (2, 3)
CONDITIONS: Tuple[str, ...] = ("echo", "new")
FIT_SEEDS: Tuple[int, ...] = echo_fit.FIT_SEEDS  # (2501, 2502, 2503)

ADVANCE: int = echo_world.ADVANCE  # 0
INSPECT_0: int = echo_world.INSPECT_0  # 1
INSPECT_1: int = echo_world.INSPECT_1  # 2
NUM_ACTIONS: int = int(read_action.NUM_ACTIONS)  # 7


def _script_logits(chosen: int) -> List[float]:
    return [1.0 if a == chosen else -1.0 for a in range(NUM_ACTIONS)]


def _remember_side(frame0: np.ndarray) -> int:
    return INSPECT_0 if np.array_equal(frame0[:32], frame0[32:64]) else INSPECT_1


def _replay_model(
    params: Mapping[str, jax.Array],
    stream: np.ndarray,
    *,
    reset_each_frame: bool,
) -> Tuple[List[float], List[int]]:
    h0 = params["h0"]
    state = h0
    prefix: List[int] = []
    t_last = int(stream.shape[0]) - 1
    last_logits: List[float] = []

    with jax.default_matmul_precision("highest"):
        for idx in range(stream.shape[0]):
            if reset_each_frame:
                state = h0
            obs = jnp.asarray(stream[idx], dtype=jnp.float32)
            out = read_action.step(params, obs, state)
            state = out.state
            logits_np = np.asarray(out.logits, dtype=np.float32)
            if not bool(np.all(np.isfinite(logits_np))):
                raise RuntimeError(f"Non-finite logits at step {idx}")
            if idx < t_last:
                prefix.append(int(np.argmax(logits_np)))
            else:
                last_logits = [float(x) for x in logits_np]

    return last_logits, prefix


def _replay_equality_script(stream: np.ndarray) -> Tuple[List[float], List[int]]:
    side = _remember_side(stream[0])
    t_last = int(stream.shape[0]) - 1
    prefix: List[int] = []
    last_logits: List[float] = []

    for idx in range(stream.shape[0]):
        is_repeat = idx >= 1 and np.array_equal(stream[idx], stream[idx - 1])
        chosen = side if is_repeat else ADVANCE
        if idx < t_last:
            prefix.append(int(chosen))
        else:
            last_logits = _script_logits(int(chosen))

    return last_logits, prefix


def _replay_time_script(stream: np.ndarray) -> Tuple[List[float], List[int]]:
    side = _remember_side(stream[0])
    t_last = int(stream.shape[0]) - 1
    prefix: List[int] = []
    last_logits: List[float] = []

    for idx in range(stream.shape[0]):
        chosen = side if idx in (2, 4) else ADVANCE
        if idx < t_last:
            prefix.append(int(chosen))
        else:
            last_logits = _script_logits(int(chosen))

    # Keep side memory readable even when the clock selects advance.
    if chosen == ADVANCE:
        last_logits[side] = 0.0
    return last_logits, prefix


def _make_row(
    *,
    policy: str,
    seed: int,
    order: int,
    goal: int,
    t: int,
    condition: str,
    logits: List[float],
    prefix: List[int],
) -> Dict[str, Any]:
    if len(logits) != NUM_ACTIONS or not all(math.isfinite(x) for x in logits):
        raise ValueError(f"Invalid logits for {policy} seed={seed} t={t} {condition}")
    if len(prefix) != t or any(not (0 <= a < NUM_ACTIONS) for a in prefix):
        raise ValueError(f"Invalid prefix for {policy} seed={seed} t={t} {condition}")
    return {
        "policy": str(policy),
        "seed": int(seed),
        "order": int(order),
        "goal": int(goal),
        "t": int(t),
        "condition": str(condition),
        "logits": [float(x) for x in logits],
        "prefix": [int(a) for a in prefix],
    }


def _collect_with_fingerprints(
    root: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    frozen = echo_fit.load_frozen(Path(root))
    for fs in FIT_SEEDS:
        if fs not in frozen:
            raise ValueError(f"Missing frozen fit seed {fs}")

    fp_before: Dict[str, str] = {
        str(fs): read_action.param_fingerprint(frozen[fs]) for fs in FIT_SEEDS
    }

    seed_list = [int(s) for s in seeds]
    rows: List[Dict[str, Any]] = []

    for seed in seed_list:
        for order in ORDERS:
            for goal in GOALS:
                for t in TIMES:
                    echo_stream = echo_world.frames(seed, t - 1, order, goal)[: t + 1]
                    new_stream = echo_world.frames(seed, t, order, goal)[: t + 1]

                    if not np.array_equal(echo_stream[:t], new_stream[:t]):
                        raise RuntimeError(
                            f"Paired prefix mismatch for seed={seed} order={order} goal={goal} t={t}"
                        )
                    if not np.array_equal(echo_stream[t], echo_stream[t - 1]):
                        raise RuntimeError(
                            f"Echo final frame does not repeat previous for seed={seed} t={t}"
                        )
                    if np.array_equal(new_stream[t], new_stream[t - 1]):
                        raise RuntimeError(
                            f"New final frame unexpectedly repeats previous for seed={seed} t={t}"
                        )

                    pairs = (("echo", echo_stream), ("new", new_stream))

                    for fs in FIT_SEEDS:
                        params = frozen[fs]
                        for condition, stream in pairs:
                            logits, prefix = _replay_model(
                                params, stream, reset_each_frame=False
                            )
                            rows.append(
                                _make_row(
                                    policy=f"fit-{fs}",
                                    seed=seed,
                                    order=order,
                                    goal=goal,
                                    t=t,
                                    condition=condition,
                                    logits=logits,
                                    prefix=prefix,
                                )
                            )
                        for condition, stream in pairs:
                            logits, prefix = _replay_model(
                                params, stream, reset_each_frame=True
                            )
                            rows.append(
                                _make_row(
                                    policy=f"reset-{fs}",
                                    seed=seed,
                                    order=order,
                                    goal=goal,
                                    t=t,
                                    condition=condition,
                                    logits=logits,
                                    prefix=prefix,
                                )
                            )

                    for condition, stream in pairs:
                        logits, prefix = _replay_equality_script(stream)
                        rows.append(
                            _make_row(
                                policy="script",
                                seed=seed,
                                order=order,
                                goal=goal,
                                t=t,
                                condition=condition,
                                logits=logits,
                                prefix=prefix,
                            )
                        )

                    for condition, stream in pairs:
                        logits, prefix = _replay_time_script(stream)
                        rows.append(
                            _make_row(
                                policy="fixed",
                                seed=seed,
                                order=order,
                                goal=goal,
                                t=t,
                                condition=condition,
                                logits=logits,
                                prefix=prefix,
                            )
                        )

    fp_after: Dict[str, str] = {
        str(fs): read_action.param_fingerprint(frozen[fs]) for fs in FIT_SEEDS
    }
    if fp_after != fp_before:
        raise RuntimeError("Frozen parameter fingerprint changed during extraction")

    return rows, fp_before


def collect(
    root: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> List[Dict[str, Any]]:
    """Collect forced-observation paired echo/new replay rows."""
    rows, _ = _collect_with_fingerprints(Path(root), seeds=seeds)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="J358-echo-pairs extraction CLI")
    parser.add_argument("root", type=Path, help="Frozen J355 checkpoint directory")
    parser.add_argument("out", type=Path, help="Output directory (must not exist)")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=False)
    rows, fingerprints = _collect_with_fingerprints(args.root, seeds=DEFAULT_SEEDS)

    traces_path = args.out / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    meta: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "root": str(args.root),
        "seeds": list(DEFAULT_SEEDS),
        "orders": list(ORDERS),
        "goals": list(GOALS),
        "times": list(TIMES),
        "conditions": list(CONDITIONS),
        "policies": (
            [f"fit-{fs}" for fs in FIT_SEEDS]
            + [f"reset-{fs}" for fs in FIT_SEEDS]
            + ["script", "fixed"]
        ),
        "num_rows": len(rows),
        "fingerprints": fingerprints,
        "matmul_precision": "highest",
    }
    (args.out / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
