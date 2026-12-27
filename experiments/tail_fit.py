"""J457-tail-fit: Supervised curriculum wrapper over J444 combination_fit.

Trains the frozen 15,727-parameter J444 architecture on
``experiments.tail_batch.training_batch(curriculum)`` (``probe`` or ``stop``)
using unchanged ``experiments.combination_fit.run_fit(..., "mixed", batch=...)``
defaults, and records curriculum provenance in a separate ``curriculum.json``
sidecar without modifying the J444 ``manifest.json``.

All sibling ``experiments.*`` imports are lazy for mock testing.

API:
    - ``run_fit(out_dir: Path, curriculum: str) -> dict[str, Any]``
    - ``load_all(root: Path, curriculum: str) -> dict[str, Any]``
    - CLI: ``python -m experiments.tail_fit --curriculum stop|probe --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J457-tail-fit"
CURRICULA: Tuple[str, ...] = ("stop", "probe")
BASE_ARM: str = "mixed"
TRAINING_SEED: int = 456000
EXPECTED_ROWS: int = 3968
SIDECAR_NAME: str = "curriculum.json"


def _get_tail_batch():
    from experiments import tail_batch

    return tail_batch


def _get_combination_fit():
    from experiments import combination_fit

    return combination_fit


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _validate_curriculum(curriculum: str) -> str:
    if curriculum not in CURRICULA:
        raise ValueError(f"Unknown curriculum {curriculum!r}; expected one of {CURRICULA}")
    return curriculum


def run_fit(out_dir: Path, curriculum: str) -> Dict[str, Any]:
    """Run J444 combination_fit on the requested tail curriculum and write sidecar."""
    _validate_curriculum(curriculum)
    out_dir = Path(out_dir)

    tail_batch = _get_tail_batch()
    combination_fit = _get_combination_fit()
    chain_fit = _get_chain_fit()

    batch = tail_batch.training_batch(curriculum)
    num_rows = int(batch["obs"].shape[0])
    if num_rows != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} training rows for curriculum {curriculum!r}, "
            f"got {num_rows}"
        )
    b_hash = chain_fit.batch_hash(batch)

    manifest = combination_fit.run_fit(out_dir, BASE_ARM, batch=batch)
    if manifest.get("batch_hash") != b_hash:
        raise ValueError("J444 manifest batch_hash does not match tail_batch hash")
    if int(manifest.get("num_train_examples", -1)) != EXPECTED_ROWS:
        raise ValueError(
            f"J444 manifest num_train_examples mismatch; expected {EXPECTED_ROWS}, "
            f"got {manifest.get('num_train_examples')!r}"
        )

    sidecar: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "curriculum": curriculum,
        "base_arm": BASE_ARM,
        "training_seed": TRAINING_SEED,
        "num_train_examples": EXPECTED_ROWS,
        "batch_hash": b_hash,
    }
    (out_dir / SIDECAR_NAME).write_text(
        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_all(root: Path, curriculum: str) -> Dict[str, Any]:
    """Validate curriculum.json and J444 manifest metadata before delegating to load_all."""
    _validate_curriculum(curriculum)
    root = Path(root)

    sidecar_path = root / SIDECAR_NAME
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Missing curriculum sidecar: {sidecar_path}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))

    if sidecar.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment in {SIDECAR_NAME}: {sidecar.get('experiment')!r}")
    if sidecar.get("curriculum") != curriculum:
        raise ValueError(
            f"Curriculum mismatch; expected {curriculum!r}, got {sidecar.get('curriculum')!r}"
        )
    if sidecar.get("base_arm") != BASE_ARM:
        raise ValueError(
            f"Base arm mismatch; expected {BASE_ARM!r}, got {sidecar.get('base_arm')!r}"
        )
    if sidecar.get("training_seed") != TRAINING_SEED:
        raise ValueError(
            f"Training seed mismatch; expected {TRAINING_SEED}, "
            f"got {sidecar.get('training_seed')!r}"
        )
    if int(sidecar.get("num_train_examples", -1)) != EXPECTED_ROWS:
        raise ValueError(
            f"num_train_examples mismatch; expected {EXPECTED_ROWS}, "
            f"got {sidecar.get('num_train_examples')!r}"
        )
    b_hash = sidecar.get("batch_hash")
    if not isinstance(b_hash, str) or len(b_hash) != 64:
        raise ValueError(f"Invalid or missing batch_hash in {SIDECAR_NAME}")

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing J444 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("batch_hash") != b_hash:
        raise ValueError("J444 manifest batch_hash does not match curriculum.json")
    if int(manifest.get("num_train_examples", -1)) != EXPECTED_ROWS:
        raise ValueError("J444 manifest num_train_examples does not match 3968")

    tail_batch = _get_tail_batch()
    chain_fit = _get_chain_fit()
    expected_batch = tail_batch.training_batch(curriculum)
    if int(expected_batch["obs"].shape[0]) != EXPECTED_ROWS:
        raise ValueError(
            f"Recomputed batch row count mismatch; expected {EXPECTED_ROWS}, "
            f"got {int(expected_batch['obs'].shape[0])}"
        )
    if chain_fit.batch_hash(expected_batch) != b_hash:
        raise ValueError("Recomputed tail_batch hash does not match curriculum.json")

    combination_fit = _get_combination_fit()
    return combination_fit._load_checkpoints(root, BASE_ARM, manifest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J457-tail-fit CLI")
    parser.add_argument(
        "--curriculum",
        choices=CURRICULA,
        required=True,
        help="Training curriculum: stop or probe",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for checkpoints, manifest, and curriculum.json",
    )
    args = parser.parse_args(argv)
    run_fit(args.out, curriculum=args.curriculum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
