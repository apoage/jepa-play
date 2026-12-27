"""J418-history-run: Frozen terminal-decision evaluation on paired histories.

Evaluates the six original J407 ``joint_fit.load_all`` policies (plain/stable
seeds 2901, 2902, 2903) using ``jepa_play.read_action.step`` from ``h0`` in
FP32 with ``jax.default_matmul_precision("highest")``.

For each episode from ``experiments.history_pair.make_pair(seed, delay, order, goal)``:
  - ``logits``: 7 unmasked logits after processing ``obs[0] .. obs[-1]`` from ``h0``.
  - ``reset_logits``: 7 unmasked logits after resetting state to ``h0``
    just before ``obs[-2]`` and processing ``obs[-2]``, ``obs[-1]``.
  - ``suffix_hash``: SHA-256 hex digest of ``obs[-2:]`` as contiguous
    little-endian FP32 bytes.

No sibling experiment imports happen at module load time.

CLI:
    python -m experiments.history_run --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J418-history-run"
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(418000, 418032))
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("clean", "conflict")
NUM_ACTIONS: int = 7


def _get_read_action():
    from jepa_play import read_action

    return read_action


def _get_joint_fit():
    from experiments import joint_fit

    return joint_fit


def _get_history_pair():
    from experiments import history_pair

    return history_pair


def suffix_hash(obs: np.ndarray) -> str:
    """Return SHA-256 hex digest of the final two observations (contiguous <f4)."""
    arr = np.asarray(obs, dtype="<f4")
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D obs with at least 2 rows, got shape {arr.shape}")
    tail = np.ascontiguousarray(arr[-2:], dtype="<f4")
    return hashlib.sha256(tail.tobytes()).hexdigest()


def _to_finite_logits(logits: Any, *, label: str) -> list[float]:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.shape != (NUM_ACTIONS,):
        raise ValueError(f"{label} expected shape ({NUM_ACTIONS},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} contains non-finite values")
    return [float(x) for x in arr.tolist()]


def eval_episode(
    params: Mapping[str, jax.Array],
    obs: np.ndarray,
    *,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any] | None = None,
) -> Tuple[list[float], list[float]]:
    """Run deterministic FP32 highest-precision evaluation on one episode.

    Returns ``(logits, reset_logits)`` where:
      - ``logits`` is produced by stepping ``obs[0]..obs[-1]`` from ``h0``.
      - ``reset_logits`` resets state to ``h0`` just before ``obs[-2]`` and
        steps ``obs[-2]``, ``obs[-1]``.
    """
    arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D obs with at least 2 rows, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("obs contains non-finite values")

    if step_fn is None:
        step_fn = _get_read_action().step

    obs_jnp = jnp.asarray(arr, dtype=jnp.float32)
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
    t_len = int(obs_jnp.shape[0])
    reset_idx = t_len - 2

    with jax.default_matmul_precision("highest"):
        state = h0
        last_out = None
        for t in range(t_len):
            last_out = step_fn(params, obs_jnp[t], state)
            state = last_out.state
        full_logits = _to_finite_logits(last_out.logits, label="logits")

        reset_state = h0
        reset_out = None
        for t in range(reset_idx, t_len):
            reset_out = step_fn(params, obs_jnp[t], reset_state)
            reset_state = reset_out.state
        reset_logits = _to_finite_logits(reset_out.logits, label="reset_logits")

    return full_logits, reset_logits


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    out_path: Path,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    make_pair_fn: Callable[[int, int, int, int], Tuple[Dict[str, Any], Dict[str, Any]]] | None = None,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any] | None = None,
) -> int:
    """Evaluate all policies on paired histories and write a new JSONL file."""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if make_pair_fn is None:
        make_pair_fn = _get_history_pair().make_pair
    if step_fn is None:
        step_fn = _get_read_action().step

    rows_written = 0
    with out_path.open("x", encoding="utf-8") as fh:
        for policy_name in sorted(policies.keys()):
            params = policies[policy_name]
            for seed in seeds:
                for delay in delays:
                    for order in orders:
                        for goal in goals:
                            clean, conflict = make_pair_fn(
                                int(seed), int(delay), int(order), int(goal)
                            )
                            for mode, ep in (("clean", clean), ("conflict", conflict)):
                                obs = np.asarray(ep["obs"], dtype=np.float32)
                                logits, reset_logits = eval_episode(
                                    params, obs, step_fn=step_fn
                                )
                                row = {
                                    "policy": str(policy_name),
                                    "seed": int(seed),
                                    "delay": int(delay),
                                    "order": int(order),
                                    "goal": int(goal),
                                    "mode": mode,
                                    "actions": [int(a) for a in ep["actions"]],
                                    "outcomes": [int(o) for o in ep["outcomes"]],
                                    "witness": int(ep["witness"]),
                                    "logits": logits,
                                    "reset_logits": reset_logits,
                                    "suffix_hash": suffix_hash(obs),
                                }
                                fh.write(json.dumps(row, sort_keys=True) + "\n")
                                rows_written += 1
    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.history_run",
        description="J418-history-run frozen terminal-decision evaluation.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Directory with J407 fits.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path (must not exist).")
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation on fresh seeds 418000..418031.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    joint_fit = _get_joint_fit()
    policies = joint_fit.load_all(args.root)
    count = run_eval(policies, out_path=args.out)
    print(f"wrote {count} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
