"""J593-shifted-live: Closed-loop displaced start marker evaluation.

Tests whether the frozen J588 normal controller follows a displaced start
marker or depends on fixed preview timing.

Conditions (under ``OUT/{canonical,shifted}/episodes.jsonl``):
  - ``canonical``: unchanged observation stream.
  - ``shifted``: only current vector coords ``[:32]`` change on the initial
    all-``INSPECT_0`` prefix. Replaces ``[start, preview0, preview1, neutral0]``
    with ``[neutral0, start, preview0, preview1]`` using ``neutral0`` from
    ``memory_world.make_world(seed=seed, delay=delay, order=0, goal=0, mode=mode)``
    via a FIFO of already-observed current vectors. Stops perturbing immediately
    after any non-``INSPECT_0`` action. Original environment is unchanged so
    ``terminal_match`` uses the raw underlying observation.

All sibling ``experiments.*`` imports are lazy so mock tests can patch package
attributes cleanly.

CLI:
    python -m experiments.shifted_live live --fit path/normal --out OUT
    python -m experiments.shifted_score score --root OUT
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments.branch_env import INSPECT_0, VEC_DIM

EXPERIMENT_ID: str = "J593-shifted-live"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TEST_SEEDS: Tuple[int, ...] = tuple(range(594000, 594032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
CONDITIONS: Tuple[str, ...] = ("canonical", "shifted")
ARM: str = "feedback"
READ_ARM: str = "normal"
MODE: str = "offline_complete"
SHIFT_LEN: int = 4


def _get_read_live() -> Any:
    from experiments import read_live

    return read_live


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_feedback_batch() -> Any:
    from experiments import feedback_batch

    return feedback_batch


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def get_neutral0(seed: int, delay: int, *, mode: str = MODE) -> np.ndarray:
    """Return the first neutral distractor vector for ``seed`` independent of order/goal."""
    memory_world = _get_memory_world()
    world = memory_world.make_world(
        seed=int(seed),
        delay=int(delay),
        order=0,
        goal=0,
        mode=mode,
    )
    vec = np.asarray(world.node_vecs[memory_world.NEUTRAL_IDS[0]], dtype=np.float32)
    return vec.copy()


def make_shifted_encoder(
    variant: str,
    delay: int,
    *,
    neutral0: np.ndarray,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Callable[[np.ndarray, Optional[int], str], np.ndarray]:
    """Create a fresh per-episode encoder that shifts only the initial all-INSPECT_0 prefix.

    Uses a FIFO of already-observed current vectors ``obs[:VEC_DIM]`` to replace
    ``[start, preview0, preview1, neutral0]`` with
    ``[neutral0, start, preview0, preview1]``. Stops perturbing immediately
    after any non-``INSPECT_0`` action or once ``SHIFT_LEN`` steps have elapsed.
    Never mutates the caller's ``obs`` array.
    """
    n0 = np.asarray(neutral0, dtype=np.float32)
    if n0.shape != (VEC_DIM,):
        raise ValueError(f"neutral0 must have shape ({VEC_DIM},), got {n0.shape}")
    n0_copy = n0.copy()

    if base_encode is None:
        base_encode = _get_feedback_batch().encode
    late_live = _get_late_live()
    inner_encode = late_live.make_episode_encoder(
        variant=variant,
        delay=delay,
        base_encode=base_encode,
    )

    fifo: Deque[np.ndarray] = deque()
    step_idx = 0
    prefix_active = True

    def encode(obs: np.ndarray, previous_action: Optional[int], arm: str) -> np.ndarray:
        nonlocal step_idx, prefix_active
        arr = np.asarray(obs, dtype=np.float32)
        obs_in = arr

        if prefix_active:
            if step_idx == 0:
                fifo.append(arr[:VEC_DIM].copy())
                obs_in = arr.copy()
                obs_in[:VEC_DIM] = n0_copy
            elif previous_action != INSPECT_0 or step_idx >= SHIFT_LEN:
                prefix_active = False
            else:
                fifo.append(arr[:VEC_DIM].copy())
                shifted_vec = fifo.popleft()
                obs_in = arr.copy()
                obs_in[:VEC_DIM] = shifted_vec
                if step_idx == SHIFT_LEN - 1:
                    prefix_active = False

        step_idx += 1
        return inner_encode(obs_in, previous_action, arm)

    return encode


def _load_normal_policies(
    fit_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load expected checkpoints from ``fit_dir``."""
    root = Path(fit_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Fit directory not found: {root}")
    read_live = _get_read_live()
    policies: Dict[str, Dict[str, jax.Array]] = {}
    for name in expected_names:
        policies[str(name)] = read_live.load_policy(root / f"{name}.npz")
    return policies


def run_live(
    fit_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    read_arm: str = READ_ARM,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Dict[str, int]:
    """Run canonical and shifted live evaluations and write JSONL files."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    policies = _load_normal_policies(fit_dir, expected_names=expected_names)
    if step_fn is None:
        step_fn = _get_read_live().make_arm_step(read_arm)
    if base_encode is None:
        base_encode = _get_feedback_batch().encode
    late_live = _get_late_live()
    feedback_eval = _get_feedback_eval()

    seed_list = [int(s) for s in seeds]
    out_path.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    with jax.default_matmul_precision("highest"):
        for condition in CONDITIONS:
            cond_dir = out_path / condition
            cond_dir.mkdir(parents=True, exist_ok=True)
            episodes_path = cond_dir / "episodes.jsonl"
            row_count = 0
            with episodes_path.open("x", encoding="utf-8") as fh:
                for policy_name in sorted(policies.keys()):
                    params = policies[policy_name]
                    for seed in seed_list:
                        for delay in delays:
                            neutral0 = (
                                get_neutral0(seed, delay, mode=MODE)
                                if condition == "shifted"
                                else None
                            )
                            for order in orders:
                                for goal in goals:
                                    for variant in variants:
                                        if condition == "canonical":
                                            encode_fn = late_live.make_episode_encoder(
                                                variant=str(variant),
                                                delay=int(delay),
                                                base_encode=base_encode,
                                            )
                                        else:
                                            assert neutral0 is not None
                                            encode_fn = make_shifted_encoder(
                                                variant=str(variant),
                                                delay=int(delay),
                                                neutral0=neutral0,
                                                base_encode=base_encode,
                                            )
                                        row: Dict[str, Any] = feedback_eval.run_memory_episode(
                                            policy_name=str(policy_name),
                                            arm=ARM,
                                            seed=int(seed),
                                            delay=int(delay),
                                            order=int(order),
                                            goal=int(goal),
                                            mode=MODE,
                                            params=params,
                                            step_fn=step_fn,
                                            encode_fn=encode_fn,
                                        )
                                        row["variant"] = str(variant)
                                        fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                                        row_count += 1
            counts[condition] = row_count

    return counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.shifted_live",
        description=f"{EXPERIMENT_ID} displaced start marker live evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_live = sub.add_parser("live", help="Run canonical and shifted live episodes.")
    p_live.add_argument("--fit", type=Path, required=True, help="Path to fit/normal directory.")
    p_live.add_argument("--out", type=Path, required=True, help="New output directory.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "live":
        _refuse_overwrite(args.out)
        counts = run_live(args.fit, out_dir=args.out)
        print(f"wrote shifted_live episodes to {args.out}: {counts}")
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
