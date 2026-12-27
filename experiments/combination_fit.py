"""J444-combination-fit: Frozen imitation training for combination transfer arms.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller from
scratch on ``experiments.combination_batch.training_batch(arm)`` (``separate``
or ``mixed``) using ``experiments.coordinate_fit._fit_single`` with J425
hyperparameters.

Protocol:
    - Arms: ``separate`` | ``mixed``
    - Checkpoint keys: ``rotated_2901``, ``rotated_2902``, ``rotated_2903``
    - Source batch: ``combination_batch.training_batch(arm)``
    - View: ``coordinate_view.transform(batch, epoch, identity=False)``
    - Loss: ``joint_batch.loss(..., arm="stable")``
    - Fit seeds: (2901, 2902, 2903)
    - Epochs: 16, batch_size: 64, optax.adam(0.003), identity=False
    - Precision: FP32 with ``jax.default_matmul_precision("highest")``
    - Frozen comparison rows: w1[:64], b1[:64] (7,104 frozen, 8,623 trainable)
    - Final checkpoint only; no scoring while fitting; no overwrite.

All sibling ``experiments.*`` and ``jepa_play.read_action`` imports are lazy
for mock testing.

API:
    - ``load_all(root: Path, arm: str) -> dict[str, dict[str, jax.Array]]``
    - ``run_fit(out_dir: Path, arm: str, ...) -> dict[str, Any]``
    - CLI: ``python -m experiments.combination_fit --arm separate|mixed --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J444-combination-fit"
ARMS: Tuple[str, ...] = ("separate", "mixed")
CHECKPOINT_ARM: str = "rotated"
LOSS_ARM: str = "stable"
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


def _get_read_action():
    from jepa_play import read_action

    return read_action


def _get_memory_fit():
    from experiments import memory_fit

    return memory_fit


def _get_combination_batch():
    from experiments import combination_batch

    return combination_batch


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_joint_batch():
    from experiments import joint_batch

    return joint_batch


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _get_chain_stability():
    from experiments import chain_stability

    return chain_stability


def _ckpt_filename(arm: str, seed: int) -> str:
    return f"combination_{arm}_s{int(seed)}.npz"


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
    """Run J444 combination fits for one arm across all seeds and write manifest."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    chain_fit = _get_chain_fit()
    coordinate_fit = _get_coordinate_fit()
    combination_batch = _get_combination_batch()
    joint_batch = _get_joint_batch()
    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_batch = (
        combination_batch.training_batch(arm) if batch is None else batch
    )
    b_hash = chain_fit.batch_hash(train_batch)
    num_train_examples = int(train_batch["obs"].shape[0])

    stable_loss_fn = functools.partial(joint_batch.loss, arm=LOSS_ARM)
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
            loss_fn=stable_loss_fn,
        )
        key = f"{CHECKPOINT_ARM}_{int(seed)}"
        filename = _ckpt_filename(arm, int(seed))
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
        "loss_arm": LOSS_ARM,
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
        raise ValueError(
            f"Checkpoint arm mismatch; expected {CHECKPOINT_ARM!r}"
        )
    if manifest.get("loss_arm") != LOSS_ARM:
        raise ValueError(f"Loss arm mismatch; expected {LOSS_ARM!r}")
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
    """Load and strictly validate all three frozen combination-fit checkpoints."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest, arm)

    chain_fit = _get_chain_fit()
    combination_batch = _get_combination_batch()
    expected_batch = combination_batch.training_batch(arm)
    if manifest["batch_hash"] != chain_fit.batch_hash(expected_batch):
        raise ValueError(
            f"Training batch for arm {arm!r} does not match recomputed combination_batch batch"
        )
    if int(manifest.get("num_train_examples", -1)) != int(expected_batch["obs"].shape[0]):
        raise ValueError("num_train_examples mismatch in manifest")

    return _load_checkpoints(root, arm, manifest)


def _load_checkpoints(
    root: Path, arm: str, manifest: Mapping[str, Any]
) -> Dict[str, Dict[str, jax.Array]]:
    """Validate checkpoint files after the caller verifies its own training batch."""
    _validate_manifest_header(manifest, arm)
    chain_fit = _get_chain_fit()
    expected_keys = {f"{CHECKPOINT_ARM}_{s}" for s in FIT_SEEDS}
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}")

    read_action = _get_read_action()
    memory_fit = _get_memory_fit()
    loaded: Dict[str, Dict[str, jax.Array]] = {}

    for s in FIT_SEEDS:
        key = f"{CHECKPOINT_ARM}_{s}"
        entry = ckpts[key]
        fit = fits[key]
        expected_file = _ckpt_filename(arm, s)
        if entry.get("path") != expected_file:
            raise ValueError(f"Unexpected checkpoint filename for {key}")
        if entry.get("arm") != CHECKPOINT_ARM or entry.get("fit_seed") != s:
            raise ValueError(f"Checkpoint metadata mismatch for {key}")
        if fit.get("arm") != CHECKPOINT_ARM or fit.get("fit_seed") != s:
            raise ValueError(f"Fit metadata mismatch for {key}")
        ckpt_path = root / expected_file
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

        init_params = memory_fit.init_memory_params(s)
        init_fp = read_action.param_fingerprint(init_params)
        if (
            entry.get("initial_fingerprint") != init_fp
            or fit.get("initial_fingerprint") != init_fp
        ):
            raise ValueError(f"Initial fingerprint mismatch for {key}")

        params = chain_fit._load_params_npz(ckpt_path)
        fp = read_action.param_fingerprint(params)
        if fp != entry.get("fingerprint") or fp != fit.get("final_fingerprint"):
            raise ValueError(f"Final fingerprint mismatch for {key}")
        if not fit.get("frozen_rows_byte_equal") or not memory_fit.verify_frozen_rows_byte_equal(
            init_params, params
        ):
            raise ValueError(f"Frozen comparison rows corrupted for {key}")
        if len(fit.get("history", [])) != DEFAULT_EPOCHS:
            raise ValueError(f"Epoch history length mismatch for {key}")

        for epoch, row in enumerate(fit["history"]):
            if row.get("epoch") != epoch or not np.isfinite(row.get("loss", np.nan)):
                raise ValueError(f"Invalid epoch history for {key}")
        loaded[key] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J444-combination-fit CLI")
    parser.add_argument(
        "--arm",
        choices=ARMS,
        required=True,
        help="Training arm: separate or mixed",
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
