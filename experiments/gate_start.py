"""J370-gate-start: Two-scalar gate initialization experiment on J366 recipe.

Reuses ``experiments.echo_latch_fit`` training and strict reload machinery with
a distinct experiment identity and protocol. For both arms, initializes
``theta`` from ``echo_latch.initial(seed)`` with only:
    - ``theta[291] = -8.0`` (``wz[15, 30]``)
    - ``theta[292] =  4.0`` (``bz[15]``)
All other 291 entries remain bit-identical. All 293 slots remain trainable.

API:
    - ``initial(seed) -> np.ndarray`` (float32, shape ``(293,)``)
    - ``run_fit(root, ...) -> dict[str, Any]``
    - ``load_frozen(root) -> dict[tuple[str, int], dict[str, jax.Array]]``

CLI (fit only, refuses overwrite):
    python -m experiments.gate_start fit ROOT
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import echo_latch
from experiments import echo_latch_fit

EXPERIMENT_ID: str = "J370-gate-start"
ARMS: Tuple[str, ...] = echo_latch_fit.ARMS
TRAIN_SEEDS: Tuple[int, ...] = echo_latch_fit.TRAIN_SEEDS
FIT_SEEDS: Tuple[int, ...] = echo_latch_fit.FIT_SEEDS
DEFAULT_EPOCHS: int = echo_latch_fit.DEFAULT_EPOCHS
DEFAULT_BATCH_SIZE: int = echo_latch_fit.DEFAULT_BATCH_SIZE
DEFAULT_LR: float = echo_latch_fit.DEFAULT_LR
THETA_SIZE: int = echo_latch_fit.THETA_SIZE
MAX_STEPS: int = echo_latch_fit.MAX_STEPS

WZ_GATE_IDX: int = 291
BZ_GATE_IDX: int = 292
INIT_WZ_GATE: np.float32 = np.float32(-8.0)
INIT_BZ_GATE: np.float32 = np.float32(4.0)

PROTOCOL: Dict[str, Any] = {
    **echo_latch_fit.PROTOCOL,
    "initial_gate_recipe": "echo_latch_plus_wz15_30=-8_bz15=4",
    "initial_gate_indices": [WZ_GATE_IDX, BZ_GATE_IDX],
    "initial_gate_values": [float(INIT_WZ_GATE), float(INIT_BZ_GATE)],
}


def initial(seed: int) -> np.ndarray:
    """Return initial FP32 theta vector of shape ``(293,)``.

    Takes ``echo_latch.initial(seed)`` and sets only ``theta[291] = -8.0``
    (``wz[15, 30]``) and ``theta[292] = 4.0`` (``bz[15]``), leaving the other
    291 entries bit-identical.
    """
    base = np.asarray(echo_latch.initial(int(seed)))
    if base.dtype != np.float32 or base.shape != (THETA_SIZE,):
        raise ValueError(
            f"Expected echo_latch.initial to return float32 ({THETA_SIZE},), "
            f"got {base.dtype} {base.shape}"
        )
    theta = np.array(base, dtype=np.float32, copy=True)
    theta[WZ_GATE_IDX] = INIT_WZ_GATE
    theta[BZ_GATE_IDX] = INIT_BZ_GATE
    return np.ascontiguousarray(theta, dtype=np.float32)


def run_fit(
    root: Path,
    *,
    arms: Sequence[str] = ARMS,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J370 gate-start fits sequentially (connected then disconnected)."""
    return echo_latch_fit.run_fit(
        root,
        arms=arms,
        train_seeds=train_seeds,
        fit_seeds=fit_seeds,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        initial_fn=initial,
        experiment_id=EXPERIMENT_ID,
        protocol=PROTOCOL,
    )


def load_frozen(root: Path) -> Dict[Tuple[str, int], Dict[str, jax.Array]]:
    """Load and strictly verify frozen J370 checkpoints."""
    return echo_latch_fit.load_frozen(
        root,
        initial_fn=initial,
        experiment_id=EXPERIMENT_ID,
        protocol=PROTOCOL,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J370-gate-start CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("fit", help="Run J370 gate-start fits")
    fit_parser.add_argument(
        "root",
        type=Path,
        help="Output directory for frozen J370 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    if args.command == "fit":
        run_fit(args.root)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
