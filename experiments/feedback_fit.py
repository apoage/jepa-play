"""J421-feedback-fit: Matched imitation training for hidden vs feedback arms.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller on the
per-arm combined batch from ``experiments.feedback_batch.training_batch(arm)``
using ``experiments.joint_batch.loss(..., arm="stable")`` and J392 fit machinery
(``experiments.chain_stability_fit._fit_single``).

Arms:
    - ``hidden``: memory slots 66, 67 always zero.
    - ``feedback``: memory slots 66, 67 encode previous executed INSPECT_0/1.

Protocol (identical to J407 stable settings):
    - Fit seeds: (2901, 2902, 2903)
    - Loss: ``experiments.joint_batch.loss(..., arm="stable")``
    - Epochs: 16, batch_size: 64, optax.adam(0.003)
    - Permutations: chain_fit.epoch_permutations (default_rng(fit_seed + 10000))
    - Frozen comparison rows: w1[:64], b1[:64] (7,104 frozen, 8,623 trainable)
    - Precision: FP32 with jax.default_matmul_precision("highest")
    - Clip h0 to [-1.0, 1.0] after each update
    - Final checkpoint only; no scoring while fitting.

All sibling ``experiments.*`` imports are lazy for mock testing.

API:
    - ``load_all(root: Path) -> dict[str, dict[str, jax.Array]]``
    - ``run_fit(out_dir: Path, ...) -> dict[str, Any]``
    - CLI: ``python -m experiments.feedback_fit --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J421-feedback-fit"
ARMS: Tuple[str, ...] = ("hidden", "feedback")
LOSS_ARM: str = "stable"
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
DEFAULT_EPOCHS: int = 16
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 0.003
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


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_joint_batch():
    from experiments import joint_batch

    return joint_batch


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _get_chain_stability():
    from experiments import chain_stability

    return chain_stability


def _get_chain_stability_fit():
    from experiments import chain_stability_fit

    return chain_stability_fit


def _ckpt_filename(arm: str, seed: int) -> str:
    return f"feedback_{arm}_s{int(seed)}.npz"


def run_fit(
    out_dir: Path,
    *,
    batches: Optional[Mapping[str, Mapping[str, Any]]] = None,
    arms: Sequence[str] = ARMS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J421 feedback fits for all (arm, seed) pairs and write manifest."""
    chain_fit = _get_chain_fit()
    chain_stability_fit = _get_chain_stability_fit()
    feedback_batch = _get_feedback_batch()
    joint_batch = _get_joint_batch()
    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stable_loss_fn = functools.partial(joint_batch.loss, arm=LOSS_ARM)
    batch_hashes: Dict[str, str] = {}
    num_train_examples: Dict[str, int] = {}
    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
        train_batch = (
            feedback_batch.training_batch(arm) if batches is None else batches[arm]
        )
        batch_hashes[arm] = chain_fit.batch_hash(train_batch)
        num_train_examples[arm] = int(train_batch["obs"].shape[0])

        for seed in fit_seeds:
            params, record = chain_stability_fit._fit_single(
                arm=arm,
                fit_seed=int(seed),
                batch=train_batch,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
                loss_fn=stable_loss_fn,
            )
            key = f"{arm}_{int(seed)}"
            filename = _ckpt_filename(arm, int(seed))
            chain_fit._save_params_npz(out_dir / filename, params)
            checkpoints[key] = {
                "arm": arm,
                "fit_seed": int(seed),
                "path": filename,
                "initial_fingerprint": record["initial_fingerprint"],
                "fingerprint": record["final_fingerprint"],
            }
            fits[key] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "arms": list(arms),
        "loss_arm": LOSS_ARM,
        "fit_seeds": [int(s) for s in fit_seeds],
        "num_train_examples": num_train_examples,
        "batch_hashes": batch_hashes,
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
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _validate_manifest_header(manifest: Mapping[str, Any]) -> None:
    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    if manifest.get("arms") != list(ARMS):
        raise ValueError(f"Arms mismatch; expected {list(ARMS)}")
    if manifest.get("loss_arm") != LOSS_ARM:
        raise ValueError(f"Loss arm mismatch; expected {LOSS_ARM!r}")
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
    b_hashes = manifest.get("batch_hashes")
    if not isinstance(b_hashes, Mapping) or set(b_hashes.keys()) != set(ARMS):
        raise ValueError("Invalid or missing batch_hashes in manifest")
    for arm in ARMS:
        b_hash = b_hashes.get(arm)
        if not isinstance(b_hash, str) or len(b_hash) != 64:
            raise ValueError(f"Invalid or missing batch_hash for arm {arm!r}")
    n_examples = manifest.get("num_train_examples")
    if not isinstance(n_examples, Mapping) or set(n_examples.keys()) != set(ARMS):
        raise ValueError("Invalid or missing num_train_examples in manifest")


def load_all(root: Path) -> Dict[str, Dict[str, jax.Array]]:
    """Load and strictly validate all six frozen feedback checkpoints."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest)

    chain_fit = _get_chain_fit()
    feedback_batch = _get_feedback_batch()
    for arm in ARMS:
        expected_batch = feedback_batch.training_batch(arm)
        if manifest["batch_hashes"][arm] != chain_fit.batch_hash(expected_batch):
            raise ValueError(
                f"Training batch for arm {arm!r} does not match recomputed feedback_batch batch"
            )
        if int(manifest["num_train_examples"].get(arm, -1)) != int(expected_batch["obs"].shape[0]):
            raise ValueError(f"num_train_examples mismatch in manifest for arm {arm!r}")

    expected_keys = {f"{a}_{s}" for a in ARMS for s in FIT_SEEDS}
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}")

    read_action = _get_read_action()
    memory_fit = _get_memory_fit()
    loaded: Dict[str, Dict[str, jax.Array]] = {}

    for a in ARMS:
        for s in FIT_SEEDS:
            key = f"{a}_{s}"
            entry = ckpts[key]
            fit = fits[key]
            expected_file = _ckpt_filename(a, s)
            if entry.get("path") != expected_file:
                raise ValueError(f"Unexpected checkpoint filename for {key}")
            if entry.get("arm") != a or entry.get("fit_seed") != s:
                raise ValueError(f"Checkpoint metadata mismatch for {key}")
            if fit.get("arm") != a or fit.get("fit_seed") != s:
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
    parser = argparse.ArgumentParser(description="J421-feedback-fit CLI")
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
