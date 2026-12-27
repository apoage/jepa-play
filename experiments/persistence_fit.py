"""J465-persistence-fit: Frozen imitation fit with persistence state penalty.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller from
scratch on ``experiments.tail_batch.training_batch("probe")`` (3968 rows)
using ``experiments.coordinate_fit._fit_single`` with
``experiments.persistence_loss.loss(params, obs, actions, valid, reset, keys)``
and the same optimizer/schedule settings as ``experiments.combination_fit.run_fit``.

Records its own distinct manifest (``J465-persistence-fit``) including penalty
identity. On ``load_all``, validates all metadata and the recomputed batch hash
before delegating to ``combination_fit._load_checkpoints`` through an in-memory
header adapter only (never mislabeling the checkpoint on disk).

All sibling ``experiments.*`` imports are lazy for mock testing.

API:
    - ``run_fit(out_dir: Path, ...) -> dict[str, Any]``
    - ``load_all(root: Path) -> dict[str, dict[str, jax.Array]]``
    - CLI: ``python -m experiments.persistence_fit --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax

EXPERIMENT_ID: str = "J465-persistence-fit"
CURRICULUM: str = "probe"
BASE_ARM: str = "mixed"
CHECKPOINT_ARM: str = "rotated"
LOSS_NAME: str = "experiments.persistence_loss.loss"
LOSS_ARM: str = "stable"
PERSISTENCE_WEIGHT: float = 1.0
EXPECTED_ROWS: int = 3968
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
DEFAULT_EPOCHS: int = 16
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 0.003
DEFAULT_IDENTITY: bool = False
DEFAULT_RNG_OFFSET: int = 10000
H0_CLIP: Tuple[float, float] = (-1.0, 1.0)
TOTAL_PARAMS: int = 15727
FROZEN_PARAMS: int = 7104
TRAINABLE_PARAMS: int = 8623


def _get_tail_batch():
    from experiments import tail_batch

    return tail_batch


def _get_persistence_loss():
    from experiments import persistence_loss

    return persistence_loss


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_combination_fit():
    from experiments import combination_fit

    return combination_fit


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _get_chain_stability():
    from experiments import chain_stability

    return chain_stability


def _ckpt_filename(seed: int) -> str:
    return f"combination_{BASE_ARM}_s{int(seed)}.npz"


def run_fit(
    out_dir: Path,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    identity: bool = DEFAULT_IDENTITY,
) -> Dict[str, Any]:
    """Run J465 persistence fits across all seeds and write a distinct manifest."""
    chain_fit = _get_chain_fit()
    coordinate_fit = _get_coordinate_fit()
    tail_batch = _get_tail_batch()
    persistence_loss = _get_persistence_loss()

    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_batch = (
        tail_batch.training_batch(CURRICULUM) if batch is None else batch
    )
    b_hash = chain_fit.batch_hash(train_batch)
    num_train_examples = int(train_batch["obs"].shape[0])

    def _loss_fn(params, obs, actions, valid, reset, keys):
        return persistence_loss.loss(params, obs, actions, valid, reset, keys)

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for seed in fit_seeds:
        params, record = coordinate_fit._fit_single(
            fit_seed=int(seed),
            batch=train_batch,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            identity=bool(identity),
            loss_fn=_loss_fn,
        )
        key = f"{CHECKPOINT_ARM}_{int(seed)}"
        filename = _ckpt_filename(int(seed))
        chain_fit._save_params_npz(out_dir / filename, params)
        checkpoints[key] = {
            "arm": CHECKPOINT_ARM,
            "fit_seed": int(seed),
            "path": filename,
            "initial_fingerprint": record["initial_fingerprint"],
            "fingerprint": record["final_fingerprint"],
        }
        fits[key] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "curriculum": CURRICULUM,
        "checkpoint_arm": CHECKPOINT_ARM,
        "loss_name": LOSS_NAME,
        "loss_arm": LOSS_ARM,
        "persistence_weight": float(PERSISTENCE_WEIGHT),
        "identity": bool(identity),
        "fit_seeds": [int(s) for s in fit_seeds],
        "num_train_examples": num_train_examples,
        "batch_hash": b_hash,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "rng_offset": int(DEFAULT_RNG_OFFSET),
        "h0_clip": list(H0_CLIP),
        "matmul_precision": "highest",
        "stability_weight": _get_chain_stability().STABILITY_WEIGHT,
        "total_params": int(TOTAL_PARAMS),
        "frozen_params": int(FROZEN_PARAMS),
        "trainable_params": int(TRAINABLE_PARAMS),
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _validate_manifest_header(manifest: Mapping[str, Any]) -> None:
    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    if manifest.get("curriculum") != CURRICULUM:
        raise ValueError(
            f"Curriculum mismatch; expected {CURRICULUM!r}, got {manifest.get('curriculum')!r}"
        )
    if manifest.get("checkpoint_arm") != CHECKPOINT_ARM:
        raise ValueError(
            f"Checkpoint arm mismatch; expected {CHECKPOINT_ARM!r}"
        )
    if manifest.get("loss_name") != LOSS_NAME:
        raise ValueError(
            f"Loss name mismatch; expected {LOSS_NAME!r}, got {manifest.get('loss_name')!r}"
        )
    if manifest.get("loss_arm") != LOSS_ARM:
        raise ValueError(f"Loss arm mismatch; expected {LOSS_ARM!r}")
    if float(manifest.get("persistence_weight", -1.0)) != float(PERSISTENCE_WEIGHT):
        raise ValueError(
            f"Persistence weight mismatch; expected {PERSISTENCE_WEIGHT}, "
            f"got {manifest.get('persistence_weight')!r}"
        )
    if manifest.get("identity") is not DEFAULT_IDENTITY:
        raise ValueError(f"Identity flag mismatch; expected {DEFAULT_IDENTITY!r}")
    if manifest.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError(f"Fit seeds mismatch; expected {list(FIT_SEEDS)}")
    if (
        manifest.get("epochs") != DEFAULT_EPOCHS
        or manifest.get("batch_size") != DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(DEFAULT_LR)
        or manifest.get("rng_offset") != DEFAULT_RNG_OFFSET
        or manifest.get("h0_clip") != list(H0_CLIP)
        or manifest.get("matmul_precision") != "highest"
        or manifest.get("stability_weight") != 1.0
    ):
        raise ValueError("Training schedule mismatch in manifest")
    if (
        manifest.get("total_params") != TOTAL_PARAMS
        or manifest.get("frozen_params") != FROZEN_PARAMS
        or manifest.get("trainable_params") != TRAINABLE_PARAMS
    ):
        raise ValueError("Parameter count mismatch in manifest")
    b_hash = manifest.get("batch_hash")
    if not isinstance(b_hash, str) or len(b_hash) != 64:
        raise ValueError("Invalid or missing batch_hash in manifest")


def load_all(root: Path) -> Dict[str, Dict[str, jax.Array]]:
    """Load and strictly validate all three frozen persistence-fit checkpoints."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest)

    chain_fit = _get_chain_fit()
    tail_batch = _get_tail_batch()
    expected_batch = tail_batch.training_batch(CURRICULUM)
    expected_rows = int(expected_batch["obs"].shape[0])
    if expected_rows != EXPECTED_ROWS:
        raise ValueError(
            f"Recomputed batch row count mismatch; expected {EXPECTED_ROWS}, "
            f"got {expected_rows}"
        )
    if int(manifest.get("num_train_examples", -1)) != expected_rows:
        raise ValueError("num_train_examples mismatch in manifest")
    if manifest["batch_hash"] != chain_fit.batch_hash(expected_batch):
        raise ValueError(
            f"Training batch for curriculum {CURRICULUM!r} does not match recomputed tail_batch batch"
        )

    combination_fit = _get_combination_fit()
    adapter = dict(manifest)
    adapter["experiment"] = combination_fit.EXPERIMENT_ID
    adapter["arm"] = BASE_ARM
    return combination_fit._load_checkpoints(root, BASE_ARM, adapter)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J465-persistence-fit CLI")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for frozen checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_fit(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
