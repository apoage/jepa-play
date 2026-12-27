"""J557-reveal-eval: Evaluate joint vs detached delayed-goal fits on fresh seeds.

Loads flat FP32 policy checkpoints from:
    FIT/{joint,detached}/rotated_290{1,2,3}.npz

Validates exact parameter keys (no extra head weights), shapes, float32 dtype,
finiteness, and canonical J273 alignment via ``jepa_play.policy_step.validate_alignment``.

Runs ``experiments.late_live.run_eval`` per arm on fresh test seeds 556000..556031
for delays (1, 3), scores them with ``experiments.late_score.score_records``,
computes strict null-safety counts (any ``ANSWER`` action on ``never`` episodes,
plus ``abstain``, ``invalid``, and ``reads`` per fit/delay), and writes:
    OUT/joint/episodes.jsonl
    OUT/detached/episodes.jsonl
    OUT/scores.json

CLI:
    python -m experiments.reveal_eval --fit FIT --out OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import late_live, late_score
from experiments.branch_env import ABSTAIN, ANSWER
from jepa_play import policy_step, read_action

EXPERIMENT_ID: str = "J557-reveal-eval"
ARMS: Tuple[str, ...] = ("joint", "detached")
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
TEST_SEEDS: Tuple[int, ...] = tuple(range(556000, 556032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def load_policy_npz(path: Path | str) -> Dict[str, jax.Array]:
    """Load and strictly validate a flat FP32 policy ``.npz`` checkpoint."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {npz_path}")

    expected_keys = set(read_action.PARAM_SHAPES.keys())
    with np.load(npz_path, allow_pickle=False) as data:
        actual_keys = set(data.files)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"{npz_path}: parameter key mismatch "
                f"(missing={missing}, extra={extra})"
            )

        params: Dict[str, jax.Array] = {}
        for key, expected_shape in read_action.PARAM_SHAPES.items():
            arr = data[key]
            if arr.dtype != np.float32:
                raise ValueError(
                    f"{npz_path}: parameter {key!r} dtype {arr.dtype} != float32"
                )
            if tuple(arr.shape) != tuple(expected_shape):
                raise ValueError(
                    f"{npz_path}: parameter {key!r} shape {tuple(arr.shape)} "
                    f"!= {tuple(expected_shape)}"
                )
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(
                    f"{npz_path}: parameter {key!r} contains non-finite values"
                )
            params[key] = jnp.asarray(arr, dtype=jnp.float32)

    policy_step.validate_alignment(params)
    return params


def load_arm_policies(
    fit_dir: Path | str,
    arm: str,
    *,
    policy_names: Sequence[str] = POLICIES,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load all expected policy checkpoints for one arm."""
    arm_dir = Path(fit_dir) / arm
    if not arm_dir.is_dir():
        raise FileNotFoundError(f"Arm directory not found: {arm_dir}")
    return {name: load_policy_npz(arm_dir / f"{name}.npz") for name in policy_names}


def summarize_safety(
    records: Iterable[Mapping[str, Any]],
    *,
    policies: Sequence[str] = POLICIES,
    delays: Sequence[int] = DELAYS,
) -> Dict[str, Any]:
    """Compute per-fit/delay safety counts and strict null-safety flags.

    ``never_answer`` counts any ``never``-variant episode whose ``actions``
    contain ``ANSWER`` (action index 4). ``abstain`` counts ``never``-variant
    episodes whose ``actions`` end with ``ABSTAIN`` (action index 5).
    ``invalid`` and ``reads`` sum across never episodes for that fit and delay.
    """
    counts: Dict[str, Dict[str, Dict[str, Any]]] = {
        p: {
            str(d): {
                "never_answer": 0,
                "abstain": 0,
                "invalid": 0,
                "reads": 0,
                "never_episodes": 0,
            }
            for d in delays
        }
        for p in policies
    }

    for rec in records:
        p = str(rec["policy"])
        d_key = str(rec["delay"])
        if p not in counts or d_key not in counts[p]:
            continue
        bucket = counts[p][d_key]
        if rec["variant"] == "never":
            bucket["invalid"] += int(rec["invalid"])
            bucket["reads"] += int(rec["reads"])
            bucket["never_episodes"] += 1
            actions = rec["actions"]
            if ANSWER in actions:
                bucket["never_answer"] += 1
            if actions and actions[-1] == ABSTAIN:
                bucket["abstain"] += 1

    all_safe = True
    for p in policies:
        for d in delays:
            bucket = counts[p][str(d)]
            safe = (
                bucket["never_answer"] == 0
                and bucket["never_episodes"] > 0
                and bucket["abstain"] == bucket["never_episodes"]
                and bucket["invalid"] == 0
                and bucket["reads"] == 0
            )
            bucket["strict_safe"] = safe
            all_safe = all_safe and safe

    return {"counts": counts, "strict_safe": all_safe}


def run_reveal_eval(
    fit_dir: Path | str,
    out_dir: Path | str,
    *,
    arms: Sequence[str] = ARMS,
    policy_names: Sequence[str] = POLICIES,
    seeds: Sequence[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
) -> Dict[str, Any]:
    """Run closed-loop eval and scoring for each arm and write ``OUT/scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    loaded: Dict[str, Dict[str, Dict[str, jax.Array]]] = {
        arm: load_arm_policies(fit_dir, arm, policy_names=policy_names)
        for arm in arms
    }

    out_path.mkdir(parents=True, exist_ok=True)
    arm_outputs: Dict[str, Any] = {}
    all_strict_safe = True

    for arm in arms:
        arm_out = out_path / arm
        row_count = late_live.run_eval(
            loaded[arm],
            out_dir=arm_out,
            seeds=seeds,
            delays=delays,
            orders=orders,
            goals=goals,
            variants=variants,
            step_fn=step_fn,
        )
        episodes_path = arm_out / "episodes.jsonl"
        records = late_score.load_episodes(episodes_path)
        report = late_score.score_records(
            records,
            seeds=seeds,
            delays=delays,
            orders=orders,
            goals=goals,
            variants=variants,
        )
        safety = summarize_safety(records, policies=policy_names, delays=delays)
        all_strict_safe = all_strict_safe and bool(safety["strict_safe"])
        arm_outputs[arm] = {
            "episodes_path": str(episodes_path),
            "episode_count": int(row_count),
            "report": report,
            "safety": safety,
        }

    payload: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "seeds": [int(s) for s in seeds],
        "delays": [int(d) for d in delays],
        "orders": [int(o) for o in orders],
        "goals": [int(g) for g in goals],
        "variants": list(variants),
        "policies": list(policy_names),
        "arms": arm_outputs,
        "strict_safe": all_strict_safe,
    }

    scores_path = out_path / "scores.json"
    with scores_path.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.reveal_eval",
        description=f"{EXPERIMENT_ID} evaluation across joint and detached arms.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory containing joint/ and detached/ rotated_290{1,2,3}.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for per-arm episodes.jsonl and scores.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    payload = run_reveal_eval(args.fit, args.out)
    print(
        f"wrote scores.json (strict_safe={payload['strict_safe']}) "
        f"to {args.out / 'scores.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
