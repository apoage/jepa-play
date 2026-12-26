"""J334-protect-operation: Does preserving an authored operation stabilize learned control?

Compares three arms initialized identically from J330 ``transfer``:
  - ``plastic``: freezes J273 comparison rows only (``w1[:64]``, ``b1[:64]``).
  - ``protected``: additionally freezes the exact 1,203 assigned transplant slots
    (``plan_transplant.W1_B1_ROWS`` in ``w1``, ``b1``; ``plan_transplant.STATE_ROWS``
    in ``wz``, ``bz``, ``wh``, ``bh``, ``h0``).
  - ``unrelated``: additionally freezes the same tensor types and 1,203 slots using
    hidden rows ``78..83`` inclusive and state rows ``16, 17, 18``.

CLI:
    python -m experiments.protect_operation fit .data/j334/first
    python -m experiments.protect_operation evaluate .data/j334/first
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import plan_transplant as plan
from experiments import revision_eval, revision_fit, transplant_score
from jepa_play import read_action

EXPERIMENT_ID: str = "J334-protect-operation"
ARMS: Tuple[str, ...] = ("plastic", "protected", "unrelated")
FRESH_SEEDS: Tuple[int, ...] = tuple(range(334100, 334132))

UNRELATED_W1_B1_ROWS: Tuple[int, ...] = (78, 79, 80, 81, 82, 83)
UNRELATED_STATE_ROWS: Tuple[int, ...] = (16, 17, 18)

PROTECTED_ROWS: Dict[str, Tuple[int, ...]] = {
    "w1": plan.W1_B1_ROWS,
    "b1": plan.W1_B1_ROWS,
    "wz": plan.STATE_ROWS,
    "bz": plan.STATE_ROWS,
    "wh": plan.STATE_ROWS,
    "bh": plan.STATE_ROWS,
    "h0": plan.STATE_ROWS,
}

UNRELATED_ROWS: Dict[str, Tuple[int, ...]] = {
    "w1": UNRELATED_W1_B1_ROWS,
    "b1": UNRELATED_W1_B1_ROWS,
    "wz": UNRELATED_STATE_ROWS,
    "bz": UNRELATED_STATE_ROWS,
    "wh": UNRELATED_STATE_ROWS,
    "bh": UNRELATED_STATE_ROWS,
    "h0": UNRELATED_STATE_ROWS,
}

EXPECTED_PROTECTED_SLOTS: int = 1203


def frozen_rows_for_arm(arm: str) -> Optional[Dict[str, Tuple[int, ...]]]:
    """Return optional extra frozen row map for ``arm``, or ``None`` for ``plastic``."""
    if arm == "plastic":
        return None
    if arm == "protected":
        return {k: tuple(v) for k, v in PROTECTED_ROWS.items()}
    if arm == "unrelated":
        return {k: tuple(v) for k, v in UNRELATED_ROWS.items()}
    raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")


def config(arm: str) -> Dict[str, Any]:
    """Return ``revision_fit`` kwargs for ``arm``."""
    rows = frozen_rows_for_arm(arm)
    cfg: Dict[str, Any] = {
        "initializer": partial(plan.initialize, arm="transfer"),
        "experiment_id": f"J334-{arm}",
        "project_h0": True,
    }
    if rows is not None:
        cfg["extra_frozen_rows"] = rows
    return cfg


def count_slots(
    params: Mapping[str, jax.Array],
    extra_frozen_rows: Optional[Mapping[str, Sequence[int]]],
) -> int:
    """Count total scalar entries covered by ``extra_frozen_rows``."""
    if not extra_frozen_rows:
        return 0
    total = 0
    for name, rows in extra_frozen_rows.items():
        arr = params[name]
        total += int(np.asarray(arr)[list(rows)].size)
    return total


def fit(root: Path) -> Dict[str, Any]:
    """Precheck initial states, verify shared fingerprints, and fit all three arms."""
    root = Path(root)
    batch = revision_fit.training_batch()
    root.mkdir(exist_ok=False, parents=True)

    counts: Dict[str, Dict[int, int]] = {}
    fingerprints: Dict[str, Dict[int, str]] = {}
    for arm in ARMS:
        init_fn = config(arm)["initializer"]
        arm_counts: Dict[int, int] = {}
        arm_fps: Dict[int, str] = {}
        for seed in revision_fit.FIT_SEEDS:
            params = init_fn(int(seed))
            arm_counts[int(seed)] = int(transplant_score.precheck(params, batch))
            arm_fps[int(seed)] = read_action.param_fingerprint(params)
        counts[arm] = arm_counts
        fingerprints[arm] = arm_fps

    # Validate identical initial fingerprints across all arms for each fit seed.
    ref_fps = fingerprints[ARMS[0]]
    for arm in ARMS[1:]:
        if fingerprints[arm] != ref_fps:
            raise RuntimeError(
                f"Initial fingerprint mismatch between {ARMS[0]!r} and {arm!r}"
            )

    initial_payload: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "counts": {arm: {str(k): v for k, v in vals.items()} for arm, vals in counts.items()},
        "initial_fingerprints": {
            arm: {str(k): v for k, v in vals.items()} for arm, vals in fingerprints.items()
        },
    }
    (root / "initial.json").write_text(
        json.dumps(initial_payload, indent=2) + "\n", encoding="utf-8"
    )
    if any(n for values in counts.values() for n in values.values()):
        raise RuntimeError("Initial complete group, aborting before fitting")

    manifests: Dict[str, Any] = {}
    for arm in ARMS:
        manifests[arm] = revision_fit.run_fit(root / arm, batch=batch, **config(arm))
    return manifests


def evaluate(root: Path) -> None:
    """Load verified checkpoints for all arms and run frozen J315 fresh evaluation."""
    root = Path(root)
    batch_hash = revision_fit.batch_hash(revision_fit.training_batch())
    for arm in ARMS:
        fits = revision_fit.load_frozen(
            root / arm, expected_batch_hash=batch_hash, **config(arm)
        )
        revision_eval.run_evaluation(
            fits,
            root / f"live-{arm}",
            seeds=FRESH_SEEDS,
            delay_pairs=revision_eval.ALL_DELAY_PAIRS,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    with jax.default_matmul_precision("highest"):
        if args.phase == "fit":
            fit(args.root)
        else:
            evaluate(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
