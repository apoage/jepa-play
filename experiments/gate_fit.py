"""J319-gate-fit: Isolate gate initialization at fixed size on J314 revision batch.

Reuses ``experiments.revision_fit`` and ``experiments.memory_fit`` without
duplicating training or IO logic. Runs each arm in ``gate_prior.ARMS`` across
seeds ``2501..2503`` sequentially from scratch into ``<output>/<arm>/`` with a
unique arm-bound experiment ID.

CLI (fit only, refuses overwrite):
    python -m experiments.gate_fit --output .data/j319/first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import control_traces as j264
from experiments import gate_prior
from experiments import memory_fit
from experiments import revision_fit
from jepa_play import read_action

EXPERIMENT_ID: str = "J319-gate-fit"
EXPECTED_BATCH_HASH: str = "6651b4c47096f3a3d81ce0f6c3579e90077f9ea221d521939b8e73a874c1516b"
ARMS: Tuple[str, ...] = gate_prior.ARMS
FIT_SEEDS: Tuple[int, ...] = revision_fit.FIT_SEEDS
DEFAULT_EPOCHS: int = revision_fit.DEFAULT_EPOCHS
DEFAULT_BATCH_SIZE: int = revision_fit.DEFAULT_BATCH_SIZE
DEFAULT_LR: float = revision_fit.DEFAULT_LR
SUMMARY_FILENAME: str = "gate_summary.json"


def arm_experiment_id(arm: str) -> str:
    """Return the unique experiment identifier bound to ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    return f"{EXPERIMENT_ID}-{arm}"


def arm_initializer(arm: str) -> Callable[[int], Dict[str, jax.Array]]:
    """Return a pure initializer callable bound to ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    def _init(seed: int) -> Dict[str, jax.Array]:
        return gate_prior.initialize(int(seed), arm)

    return _init


def _gate_stats(
    init_params: Mapping[str, jax.Array],
    final_params: Mapping[str, jax.Array],
) -> Dict[str, Any]:
    sl = gate_prior.GATE_SLICE
    init_bz = np.asarray(init_params["bz"][sl], dtype=np.float32)
    final_bz = np.asarray(final_params["bz"][sl], dtype=np.float32)
    init_wz = np.asarray(init_params["wz"][sl, :], dtype=np.float32)
    final_wz = np.asarray(final_params["wz"][sl, :], dtype=np.float32)
    return {
        "initial_fingerprint": read_action.param_fingerprint(init_params),
        "final_fingerprint": read_action.param_fingerprint(final_params),
        "initial_bz_first4": [float(x) for x in init_bz],
        "final_bz_first4": [float(x) for x in final_bz],
        "initial_wz_first4_norm": float(np.linalg.norm(init_wz)),
        "final_wz_first4_norm": float(np.linalg.norm(final_wz)),
        "bz_first4_drift_norm": float(np.linalg.norm(final_bz - init_bz)),
        "wz_first4_drift_norm": float(np.linalg.norm(final_wz - init_wz)),
    }


def run_fit(
    output_dir: Path,
    *,
    batch: Optional[j264.TrainingBatch] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run sequential J319 fits for every arm in ``gate_prior.ARMS``."""
    output_dir = Path(output_dir)
    memory_fit._refuse_overwrite(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_batch = revision_fit.training_batch() if batch is None else batch
    b_hash = revision_fit.batch_hash(train_batch)
    if batch is None and b_hash != EXPECTED_BATCH_HASH:
        raise ValueError(
            f"J314 training batch hash mismatch: {b_hash} != {EXPECTED_BATCH_HASH}"
        )

    arms_summary: Dict[str, Dict[str, Any]] = {}
    aligned_matches_default: Dict[str, bool] = {}

    for arm in ARMS:
        arm_dir = output_dir / arm
        exp_id = arm_experiment_id(arm)
        init_fn = arm_initializer(arm)
        revision_fit.run_fit(
            arm_dir,
            batch=train_batch,
            fit_seeds=fit_seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            initializer=init_fn,
            experiment_id=exp_id,
        )

        seed_stats: Dict[str, Dict[str, Any]] = {}
        for seed in fit_seeds:
            s = int(seed)
            init_params = init_fn(s)
            ckpt_path = arm_dir / revision_fit._checkpoint_filename(s)
            final_params = memory_fit._load_params_npz(ckpt_path)
            stats = _gate_stats(init_params, final_params)
            if arm == "aligned":
                default_fp = read_action.param_fingerprint(memory_fit.init_memory_params(s))
                aligned_matches_default[str(s)] = (stats["initial_fingerprint"] == default_fp)
            seed_stats[str(s)] = stats

        arms_summary[arm] = {
            "experiment": exp_id,
            "subdir": arm,
            "seeds": seed_stats,
        }

    summary: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "arms": list(ARMS),
        "batch_hash": b_hash,
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "aligned_matches_default": aligned_matches_default,
        "arm_summaries": arms_summary,
    }
    (output_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def load_frozen(data_dir: Path) -> Dict[str, Dict[int, Dict[str, jax.Array]]]:
    """Load and verify frozen J319 checkpoints keyed by ``arm`` then ``fit_seed``."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing J319 output directory: {data_dir}")

    loaded: Dict[str, Dict[int, Dict[str, jax.Array]]] = {}
    for arm in ARMS:
        arm_dir = data_dir / arm
        loaded[arm] = revision_fit.load_frozen(
            arm_dir,
            initializer=arm_initializer(arm),
            experiment_id=arm_experiment_id(arm),
            expected_batch_hash=EXPECTED_BATCH_HASH,
        )
    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J319-gate-fit CLI")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for frozen J319 arm subdirectories (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_fit(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
