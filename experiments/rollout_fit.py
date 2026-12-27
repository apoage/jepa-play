"""J486-rollout-fit: Frozen imitation fit with double-weight or rollout stability penalty.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller from
scratch on ``experiments.investigate_batch.training_batch()`` (3968 rows)
using ``experiments.coordinate_fit._fit_single`` with
``experiments.rollout_loss.loss(params, obs, actions, valid, reset, keys, arm=arm)``
and the same optimizer/schedule settings as J480 / ``experiments.combination_fit.run_fit``.

Records its own distinct manifest (``J486-rollout-fit``) including arm,
loss name, and penalty weight. On ``load_all``, validates all metadata and the
recomputed batch hash before delegating to ``combination_fit._load_checkpoints``
through an in-memory header adapter only (never mislabeling the checkpoint on disk).

All sibling ``experiments.*`` imports are lazy for mock testing.

API:
    - ``run_fit(out_dir: Path, arm: str, ...) -> dict[str, Any]``
    - ``load_all(root: Path, arm: str) -> dict[str, dict[str, jax.Array]]``
    - CLI: ``python -m experiments.rollout_fit --arm double|rollout --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax

EXPERIMENT_ID: str = "J486-rollout-fit"
ARMS: Tuple[str, ...] = ("double", "rollout")
BASE_ARM: str = "mixed"
CHECKPOINT_ARM: str = "rotated"
LOSS_NAME: str = "experiments.rollout_loss.loss"
LOSS_ARM: str = "stable"
PENALTY_WEIGHT: float = 1.0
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


def _get_investigate_batch():
    from experiments import investigate_batch

    return investigate_batch


def _get_rollout_loss():
    from experiments import rollout_loss

    return rollout_loss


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
    arm: str,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    identity: bool = DEFAULT_IDENTITY,
) -> Dict[str, Any]:
    """Run J486 rollout/double fits for one arm across all seeds and write manifest."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    chain_fit = _get_chain_fit()
    coordinate_fit = _get_coordinate_fit()
    investigate_batch = _get_investigate_batch()
    rollout_loss = _get_rollout_loss()

    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_batch = investigate_batch.training_batch() if batch is None else batch
    b_hash = chain_fit.batch_hash(train_batch)
    num_train_examples = int(train_batch["obs"].shape[0])

    loss_fn = functools.partial(rollout_loss.loss, arm=arm)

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
            loss_fn=loss_fn,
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
        "arm": arm,
        "checkpoint_arm": CHECKPOINT_ARM,
        "loss_name": LOSS_NAME,
        "loss_arm": LOSS_ARM,
        "penalty_weight": float(PENALTY_WEIGHT),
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


def _validate_manifest_header(manifest: Mapping[str, Any], arm: str) -> None:
    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    if manifest.get("arm") != arm:
        raise ValueError(f"Arm mismatch; expected {arm!r}, got {manifest.get('arm')!r}")
    if manifest.get("checkpoint_arm") != CHECKPOINT_ARM:
        raise ValueError(f"Checkpoint arm mismatch; expected {CHECKPOINT_ARM!r}")
    if manifest.get("loss_name") != LOSS_NAME:
        raise ValueError(
            f"Loss name mismatch; expected {LOSS_NAME!r}, got {manifest.get('loss_name')!r}"
        )
    if manifest.get("loss_arm") != LOSS_ARM:
        raise ValueError(f"Loss arm mismatch; expected {LOSS_ARM!r}")
    if float(manifest.get("penalty_weight", -1.0)) != float(PENALTY_WEIGHT):
        raise ValueError(
            f"Penalty weight mismatch; expected {PENALTY_WEIGHT}, "
            f"got {manifest.get('penalty_weight')!r}"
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


def load_all(root: Path, arm: str) -> Dict[str, Dict[str, jax.Array]]:
    """Load and strictly validate all three frozen rollout-fit checkpoints."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest, arm)

    chain_fit = _get_chain_fit()
    investigate_batch = _get_investigate_batch()
    expected_batch = investigate_batch.training_batch()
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
            f"Training batch for arm {arm!r} does not match recomputed investigate_batch batch"
        )

    combination_fit = _get_combination_fit()
    adapter = dict(manifest)
    adapter["experiment"] = combination_fit.EXPERIMENT_ID
    adapter["arm"] = BASE_ARM
    return combination_fit._load_checkpoints(root, BASE_ARM, adapter)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J486-rollout-fit CLI")
    parser.add_argument(
        "--arm",
        choices=ARMS,
        required=True,
        help="Training arm: double or rollout",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for frozen checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_fit(args.out, arm=args.arm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
