"""J547-late-live: Closed-loop delayed-goal memory evaluation.

Runs frozen ``reverse_fit.load_all`` policies on ``feedback_eval.run_memory_episode``
with ``arm="feedback"``, ``mode="offline_complete"``, and aligned
``jepa_play.policy_step.step`` in FP32 with ``jax.default_matmul_precision("highest")``.

Variants:
  - ``early``: normal goal observation on every step.
  - ``late``: zeroes ``encoded[32:64]`` for zero-based decision indices ``t < delay + 3``.
  - ``never``: always zeroes ``encoded[32:64]``.

Writes flat JSONL records matching ``feedback_eval.run_memory_episode`` output
with ``variant`` overwritten to ``"early"``, ``"late"``, or ``"never"``.

CLI:
    python -m experiments.late_live --fit FIT --out OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import feedback_batch, feedback_eval, reverse_fit
from experiments.branch_env import VEC_DIM
from jepa_play import policy_step

EXPERIMENT_ID: str = "J547-late-live"
ARM: str = "feedback"
MODE: str = "offline_complete"
SEEDS: Tuple[int, ...] = tuple(range(547000, 547032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
GOAL_START: int = VEC_DIM
GOAL_END: int = 2 * VEC_DIM


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def make_episode_encoder(
    variant: str,
    delay: int,
    *,
    base_encode: Callable[[np.ndarray, Optional[int], str], np.ndarray] = feedback_batch.encode,
) -> Callable[[np.ndarray, Optional[int], str], np.ndarray]:
    """Create a fresh stateful per-episode encoder closure.

    Zeroes ``encoded[32:64]`` for:
      - ``variant == "never"``: all steps
      - ``variant == "late"``: zero-based decision indices ``t < delay + 3``
      - ``variant == "early"``: never
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    reveal_step = int(delay) + 3
    step_idx = 0

    def encode(obs: np.ndarray, previous_action: Optional[int], arm: str) -> np.ndarray:
        nonlocal step_idx
        enc = np.array(base_encode(obs, previous_action, arm), dtype=np.float32, copy=True)
        if variant == "never" or (variant == "late" and step_idx < reveal_step):
            enc[GOAL_START:GOAL_END] = 0.0
        step_idx += 1
        return enc

    return encode


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    out_dir: Path | str,
    seeds: Iterable[int] = SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
    base_encode: Callable[[np.ndarray, Optional[int], str], np.ndarray] = feedback_batch.encode,
) -> int:
    """Run J547 delayed-goal evaluation and write ``episodes.jsonl``."""
    if not policies:
        raise ValueError("policies must be non-empty")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    use_default_step = step_fn is None
    if use_default_step:
        step_fn = jax.jit(policy_step.step)

    seed_list = [int(s) for s in seeds]
    episodes_path = out_path / "episodes.jsonl"
    row_count = 0

    with jax.default_matmul_precision("highest"):
        with episodes_path.open("x", encoding="utf-8") as fh:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                if use_default_step:
                    policy_step.validate_alignment(params)
                for seed in seed_list:
                    for delay in delays:
                        for order in orders:
                            for goal in goals:
                                for variant in variants:
                                    encode_fn = make_episode_encoder(
                                        variant=str(variant),
                                        delay=int(delay),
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

    return row_count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.late_live",
        description=f"{EXPERIMENT_ID} closed-loop delayed-goal evaluation.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory containing frozen reverse_fit checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for episodes.jsonl.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    policies = reverse_fit.load_all(args.fit)
    count = run_eval(policies, out_dir=args.out)
    print(f"wrote {count} episodes to {args.out / 'episodes.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
