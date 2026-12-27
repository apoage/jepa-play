"""J573-vector-eval: Evaluate dense, vector, and scramble fits on fresh seeds.

Loads flat FP32 policy checkpoints from:
    FIT/{dense,vector,scramble}/rotated_290{1,2,3}.npz

Validates each checkpoint with ``experiments.vector_cell.validate(params, arm)``.
JIT-compiles ``experiments.vector_cell.step`` with static ``arm`` and runs
``experiments.late_live.run_eval`` on fresh test seeds 571000..571031 for
delays (1, 3), orders (0, 1), goals (0, 1), and variants ("early", "late", "never").

Scores each arm with ``experiments.live_contract.score(records, seeds=..., policies=...)``
using the default threshold, and writes:
    OUT/{arm}/episodes.jsonl
    OUT/scores.json   (dict keyed by arm)

All inter-lane imports are lazy so this module can be imported and tested with
mocked sibling modules.

CLI:
    python -m experiments.vector_eval --fit FIT --out OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J573-vector-eval"
ARMS: Tuple[str, ...] = ("dense", "vector", "scramble")
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
TEST_SEEDS: Tuple[int, ...] = tuple(range(571000, 571032))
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


def load_policy_npz(path: Path | str, arm: str) -> Dict[str, jax.Array]:
    """Load and validate a flat policy ``.npz`` checkpoint for ``arm``."""
    from experiments import vector_cell

    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        params: Dict[str, jax.Array] = {
            key: jnp.asarray(data[key]) for key in data.files
        }

    vector_cell.validate(params, arm)
    return params


def load_arm_policies(
    fit_dir: Path | str,
    arm: str,
    *,
    policy_names: Sequence[str] = POLICIES,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load and validate all expected policy checkpoints for one arm."""
    arm_dir = Path(fit_dir) / arm
    if not arm_dir.is_dir():
        raise FileNotFoundError(f"Arm directory not found: {arm_dir}")
    return {
        name: load_policy_npz(arm_dir / f"{name}.npz", arm)
        for name in policy_names
    }


def make_step_fn(arm: str) -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]:
    """Return a JIT-compiled step function with static ``arm``."""
    from experiments import vector_cell

    def _step(params: Mapping[str, jax.Array], observation: jax.Array, state: jax.Array) -> Any:
        return vector_cell.step(params, observation, state, arm=arm)

    return jax.jit(_step)


def _load_episodes(path: Path) -> list[Dict[str, Any]]:
    records: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def run_vector_eval(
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
) -> Dict[str, Any]:
    """Run closed-loop eval and authoritative scoring for each arm.

    Writes ``OUT/{arm}/episodes.jsonl`` and ``OUT/scores.json`` (a dict keyed
    by arm whose values are ``live_contract.score`` results with default threshold).
    """
    from experiments import late_live, live_contract

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    loaded: Dict[str, Dict[str, Dict[str, jax.Array]]] = {
        arm: load_arm_policies(fit_dir, arm, policy_names=policy_names)
        for arm in arms
    }

    out_path.mkdir(parents=True, exist_ok=True)
    scores: Dict[str, Any] = {}

    for arm in arms:
        arm_out = out_path / arm
        step_fn = make_step_fn(arm)
        late_live.run_eval(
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
        records = _load_episodes(episodes_path)
        scores[arm] = live_contract.score(
            records,
            seeds=seeds,
            policies=policy_names,
        )

    scores_path = out_path / "scores.json"
    with scores_path.open("x", encoding="utf-8") as fh:
        json.dump(scores, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return scores


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.vector_eval",
        description=f"{EXPERIMENT_ID} evaluation across dense, vector, and scramble arms.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory containing dense/, vector/, and scramble/ rotated_290{1,2,3}.npz.",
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
    scores = run_vector_eval(args.fit, args.out)
    print(f"wrote scores.json (arms={list(scores.keys())}) to {args.out / 'scores.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
