"""J480-investigate-fit: Frozen imitation fit for investigate-return-retrieve curriculum.

Reuses ``experiments.combination_fit.run_fit(out_dir, "mixed", batch=batch)``
with the standard joint stable objective (no J465 extra persistence term) on
``experiments.investigate_batch.training_batch(seed=479000, n=48)`` (3968 rows, T=13).

Writes an immutable unique sidecar (``investigate_sidecar.json``) identifying
the new curriculum, batch parameters, and batch hash alongside the standard
``combination_fit`` manifest and checkpoints.

On ``load_all(root)``, strictly validates the sidecar, manifest, schedule, and
recomputed batch hash before delegating to ``combination_fit._load_checkpoints``.

All sibling ``experiments.*`` imports are lazy for mock testing.

API:
    - ``run_fit(out_dir: Path, ...) -> dict[str, Any]``
    - ``load_all(root: Path) -> dict[str, dict[str, jax.Array]]``
    - CLI: ``python -m experiments.investigate_fit --out FIT_DIR``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax

EXPERIMENT_ID: str = "J480-investigate-fit"
CURRICULUM: str = "investigate"
BASE_EXPERIMENT_ID: str = "J444-combination-fit"
BASE_ARM: str = "mixed"
CHECKPOINT_ARM: str = "rotated"
LOSS_ARM: str = "stable"
BATCH_SOURCE: str = "experiments.investigate_batch.training_batch"
DEFAULT_BATCH_SEED: int = 479000
DEFAULT_BATCH_N: int = 48
EXPECTED_ROWS: int = 3968
EXPECTED_TIME_STEPS: int = 13
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
DEFAULT_EPOCHS: int = 16
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 0.003
DEFAULT_IDENTITY: bool = False
DEFAULT_RNG_OFFSET: int = 10000
H0_CLIP: Tuple[float, float] = (-1.0, 1.0)
SIDECAR_FILENAME: str = "investigate_sidecar.json"


def _get_investigate_batch():
    from experiments import investigate_batch

    return investigate_batch


def _get_combination_fit():
    from experiments import combination_fit

    return combination_fit


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _get_chain_stability():
    from experiments import chain_stability

    return chain_stability


def run_fit(
    out_dir: Path,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    batch_seed: int = DEFAULT_BATCH_SEED,
    batch_n: int = DEFAULT_BATCH_N,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    identity: bool = DEFAULT_IDENTITY,
) -> Dict[str, Any]:
    """Run J480 investigate fits via combination_fit.run_fit and write sidecar."""
    chain_fit = _get_chain_fit()
    combination_fit = _get_combination_fit()
    investigate_batch = _get_investigate_batch()

    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)

    train_batch = (
        investigate_batch.training_batch(seed=int(batch_seed), n=int(batch_n))
        if batch is None
        else batch
    )
    b_hash = chain_fit.batch_hash(train_batch)
    num_train_examples = int(train_batch["obs"].shape[0])
    time_steps = int(train_batch["obs"].shape[1])

    manifest = combination_fit.run_fit(
        out_dir,
        BASE_ARM,
        batch=train_batch,
        fit_seeds=fit_seeds,
        epochs=int(epochs),
        batch_size=int(batch_size),
        lr=float(lr),
        identity=bool(identity),
    )

    sidecar: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "curriculum": CURRICULUM,
        "base_experiment": BASE_EXPERIMENT_ID,
        "base_arm": BASE_ARM,
        "checkpoint_arm": CHECKPOINT_ARM,
        "loss_arm": LOSS_ARM,
        "batch_source": BATCH_SOURCE,
        "batch_seed": int(batch_seed),
        "batch_n": int(batch_n),
        "num_train_examples": num_train_examples,
        "time_steps": time_steps,
        "batch_hash": b_hash,
        "manifest_batch_hash": manifest["batch_hash"],
        "identity": bool(identity),
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "rng_offset": int(DEFAULT_RNG_OFFSET),
        "h0_clip": list(H0_CLIP),
        "matmul_precision": "highest",
        "stability_weight": _get_chain_stability().STABILITY_WEIGHT,
    }
    sidecar_path = out_dir / SIDECAR_FILENAME
    if sidecar_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing sidecar: {sidecar_path}")
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sidecar


def _validate_sidecar(sidecar: Mapping[str, Any]) -> None:
    if sidecar.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected sidecar experiment: {sidecar.get('experiment')!r}")
    if sidecar.get("frozen") is not True:
        raise ValueError("Sidecar is not marked frozen")
    if sidecar.get("curriculum") != CURRICULUM:
        raise ValueError(
            f"Curriculum mismatch; expected {CURRICULUM!r}, got {sidecar.get('curriculum')!r}"
        )
    if sidecar.get("base_experiment") != BASE_EXPERIMENT_ID:
        raise ValueError(
            f"Base experiment mismatch; expected {BASE_EXPERIMENT_ID!r}, got {sidecar.get('base_experiment')!r}"
        )
    if sidecar.get("base_arm") != BASE_ARM:
        raise ValueError(f"Base arm mismatch; expected {BASE_ARM!r}")
    if sidecar.get("checkpoint_arm") != CHECKPOINT_ARM:
        raise ValueError(f"Checkpoint arm mismatch; expected {CHECKPOINT_ARM!r}")
    if sidecar.get("loss_arm") != LOSS_ARM:
        raise ValueError(f"Loss arm mismatch; expected {LOSS_ARM!r}")
    if sidecar.get("batch_source") != BATCH_SOURCE:
        raise ValueError(f"Batch source mismatch; expected {BATCH_SOURCE!r}")
    if sidecar.get("batch_seed") != DEFAULT_BATCH_SEED:
        raise ValueError(
            f"Batch seed mismatch; expected {DEFAULT_BATCH_SEED}, got {sidecar.get('batch_seed')!r}"
        )
    if sidecar.get("batch_n") != DEFAULT_BATCH_N:
        raise ValueError(
            f"Batch n mismatch; expected {DEFAULT_BATCH_N}, got {sidecar.get('batch_n')!r}"
        )
    if sidecar.get("identity") is not DEFAULT_IDENTITY:
        raise ValueError(f"Identity flag mismatch; expected {DEFAULT_IDENTITY!r}")
    if sidecar.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError(f"Fit seeds mismatch; expected {list(FIT_SEEDS)}")
    if (
        sidecar.get("epochs") != DEFAULT_EPOCHS
        or sidecar.get("batch_size") != DEFAULT_BATCH_SIZE
        or float(sidecar.get("lr", -1.0)) != float(DEFAULT_LR)
        or sidecar.get("rng_offset") != DEFAULT_RNG_OFFSET
        or sidecar.get("h0_clip") != list(H0_CLIP)
        or sidecar.get("matmul_precision") != "highest"
        or sidecar.get("stability_weight") != 1.0
    ):
        raise ValueError("Training schedule mismatch in sidecar")
    b_hash = sidecar.get("batch_hash")
    if not isinstance(b_hash, str) or len(b_hash) != 64:
        raise ValueError("Invalid or missing batch_hash in sidecar")
    if sidecar.get("manifest_batch_hash") != b_hash:
        raise ValueError("manifest_batch_hash does not match batch_hash in sidecar")


def load_all(root: Path) -> Dict[str, Dict[str, jax.Array]]:
    """Load and strictly validate all three frozen investigate-fit checkpoints."""
    root = Path(root)
    sidecar_path = root / SIDECAR_FILENAME
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Missing sidecar: {sidecar_path}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    _validate_sidecar(sidecar)

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    combination_fit = _get_combination_fit()
    combination_fit._validate_manifest_header(manifest, BASE_ARM)

    if manifest.get("batch_hash") != sidecar["batch_hash"]:
        raise ValueError("Manifest batch_hash does not match sidecar batch_hash")
    if int(manifest.get("num_train_examples", -1)) != int(sidecar.get("num_train_examples", -2)):
        raise ValueError("Manifest num_train_examples does not match sidecar")

    chain_fit = _get_chain_fit()
    investigate_batch = _get_investigate_batch()
    expected_batch = investigate_batch.training_batch(
        seed=DEFAULT_BATCH_SEED, n=DEFAULT_BATCH_N
    )
    expected_rows = int(expected_batch["obs"].shape[0])
    expected_t = int(expected_batch["obs"].shape[1])
    if expected_rows != EXPECTED_ROWS:
        raise ValueError(
            f"Recomputed batch row count mismatch; expected {EXPECTED_ROWS}, got {expected_rows}"
        )
    if expected_t != EXPECTED_TIME_STEPS:
        raise ValueError(
            f"Recomputed batch time steps mismatch; expected {EXPECTED_TIME_STEPS}, got {expected_t}"
        )
    if int(sidecar.get("num_train_examples", -1)) != expected_rows:
        raise ValueError("num_train_examples mismatch in sidecar")
    if int(sidecar.get("time_steps", -1)) != expected_t:
        raise ValueError("time_steps mismatch in sidecar")
    if sidecar["batch_hash"] != chain_fit.batch_hash(expected_batch):
        raise ValueError(
            "Training batch does not match recomputed investigate_batch batch"
        )

    return combination_fit._load_checkpoints(root, BASE_ARM, manifest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J480-investigate-fit CLI")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for frozen checkpoints, manifest, and sidecar",
    )
    args = parser.parse_args(argv)
    run_fit(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
