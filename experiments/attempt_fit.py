"""J404-attempt-fit: Matched imitation training for attempt-tracking arms.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller on the
J400 ``compose`` training batch from ``experiments.evidence_batch`` using the
J391 ``stable`` loss plus auxiliary attempt-representation MSE from
``experiments.attempt_targets.loss`` routed through the optional ``loss_fn``
callback in ``experiments.chain_stability_fit._fit_single``.

Arms (both trained on identical ``compose`` data with ``objective_arm="stable"``):
    - ``identity``: auxiliary targets ``[seen1, seen2]`` in ``{-1, +1}``.
    - ``count``: auxiliary targets thermometer ``[>=1 distinct, both distinct]``.

Protocol:
    - Fit seeds: (2901, 2902, 2903) per arm
    - Train seed: 400000, n=96, delays (1, 2), slots 0-3 (no k2)
    - Epochs: 16, batch_size: 64, optax.adam(0.003)
    - Permutations: chain_fit.epoch_permutations (default_rng(fit_seed + 10000))
    - Frozen comparison rows: w1[:64], b1[:64] (7,104 frozen, 8,623 trainable)
    - Precision: FP32 with jax.default_matmul_precision("highest")
    - Clip h0 to [-1.0, 1.0] after each update
    - Final checkpoint only; strict load_all before any fresh evaluation.

No imports from sibling modules or J403-405 at import time (lazy imports).

API:
    - ``load_all(root: Path) -> dict[str, dict[str, jax.Array]]``
    - ``run_fit(out_dir: Path, ...) -> dict[str, Any]``
    - CLI: ``python -m experiments.attempt_fit --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J404-attempt-fit"
ARMS: Tuple[str, ...] = ("identity", "count")
OBJECTIVE_ARM: str = "stable"
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
TRAIN_SEED: int = 400000
TRAIN_N: int = 96
DEFAULT_EPOCHS: int = 16
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 0.003
DEFAULT_RNG_OFFSET: int = 10000
H0_CLIP: Tuple[float, float] = (-1.0, 1.0)
ATTEMPT_WEIGHT: float = 1.0
TOTAL_PARAMS: int = 15727
FROZEN_PARAMS: int = 7104
TRAINABLE_PARAMS: int = 8623


def _get_read_action():
    from jepa_play import read_action

    return read_action


def _get_memory_fit():
    from experiments import memory_fit

    return memory_fit


def _get_evidence_batch():
    from experiments import evidence_batch

    return evidence_batch


def _get_attempt_targets():
    from experiments import attempt_targets

    return attempt_targets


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
    return f"attempt_{arm}_s{int(seed)}.npz"


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value.lower())


def _make_loss_fn(arm: str):
    attempt_targets = _get_attempt_targets()

    def _loss_fn(params, obs, actions, valid, reset, keys):
        return attempt_targets.loss(params, obs, actions, valid, reset, keys, arm=arm)

    return _loss_fn


def run_fit(
    out_dir: Path,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    arms: Sequence[str] = ARMS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J404 attempt fits for all (arm, seed) pairs and write manifest."""
    chain_fit = _get_chain_fit()
    chain_stability_fit = _get_chain_stability_fit()
    evidence_batch = _get_evidence_batch()

    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_batch = (
        evidence_batch.training_batch("compose", seed=TRAIN_SEED, n=TRAIN_N)
        if batch is None
        else batch
    )
    if batch is None and len(train_batch["obs"]) != TRAIN_N * 16:
        raise ValueError("Unexpected training grid size")
    num_examples = int(train_batch["obs"].shape[0])
    b_hash = chain_fit.batch_hash(train_batch)

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
        arm_loss_fn = _make_loss_fn(arm)
        for seed in fit_seeds:
            params, raw_record = chain_stability_fit._fit_single(
                arm=OBJECTIVE_ARM,
                fit_seed=int(seed),
                batch=train_batch,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
                loss_fn=arm_loss_fn,
            )
            record = dict(raw_record)
            record["objective_arm"] = str(record.get("arm", OBJECTIVE_ARM))
            record["arm"] = arm

            key = f"{arm}_{int(seed)}"
            filename = _ckpt_filename(arm, int(seed))
            chain_fit._save_params_npz(out_dir / filename, params)
            checkpoints[key] = {
                "arm": arm,
                "objective_arm": record["objective_arm"],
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
        "objective_arm": OBJECTIVE_ARM,
        "fit_seeds": [int(s) for s in fit_seeds],
        "train_seed": int(TRAIN_SEED),
        "train_n": int(TRAIN_N),
        "num_train_examples": num_examples,
        "batch_hash": b_hash,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "rng_offset": int(DEFAULT_RNG_OFFSET),
        "h0_clip": list(H0_CLIP),
        "matmul_precision": "highest",
        "stability_weight": _get_chain_stability().STABILITY_WEIGHT,
        "attempt_weight": float(ATTEMPT_WEIGHT),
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
    if manifest.get("objective_arm") != OBJECTIVE_ARM:
        raise ValueError(f"Objective arm mismatch; expected {OBJECTIVE_ARM!r}")
    if manifest.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError(f"Fit seeds mismatch; expected {list(FIT_SEEDS)}")
    if (
        manifest.get("train_seed") != TRAIN_SEED
        or manifest.get("train_n") != TRAIN_N
        or manifest.get("epochs") != DEFAULT_EPOCHS
        or manifest.get("batch_size") != DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(DEFAULT_LR)
        or manifest.get("rng_offset") != DEFAULT_RNG_OFFSET
        or manifest.get("h0_clip") != list(H0_CLIP)
        or manifest.get("matmul_precision") != "highest"
        or manifest.get("stability_weight") != 1.0
        or manifest.get("attempt_weight") != ATTEMPT_WEIGHT
    ):
        raise ValueError("Training schedule mismatch in manifest")
    if (
        manifest.get("total_params") != TOTAL_PARAMS
        or manifest.get("frozen_params") != FROZEN_PARAMS
        or manifest.get("trainable_params") != TRAINABLE_PARAMS
    ):
        raise ValueError("Parameter count mismatch in manifest")
    if not _is_sha256_hex(manifest.get("batch_hash")):
        raise ValueError("Invalid or missing batch_hash in manifest")


def load_all(root: Path) -> Dict[str, Dict[str, jax.Array]]:
    """Load and strictly validate all six frozen attempt checkpoints."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest)

    chain_fit = _get_chain_fit()
    evidence_batch = _get_evidence_batch()
    expected_batch = evidence_batch.training_batch("compose", seed=TRAIN_SEED, n=TRAIN_N)
    if manifest["batch_hash"] != chain_fit.batch_hash(expected_batch):
        raise ValueError("Training batch does not match recomputed compose evidence_batch")
    if int(manifest.get("num_train_examples", -1)) != int(expected_batch["obs"].shape[0]):
        raise ValueError("num_train_examples mismatch in manifest")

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
            if (
                entry.get("arm") != a
                or entry.get("objective_arm") != OBJECTIVE_ARM
                or entry.get("fit_seed") != s
            ):
                raise ValueError(f"Checkpoint metadata mismatch for {key}")
            if (
                fit.get("arm") != a
                or fit.get("objective_arm") != OBJECTIVE_ARM
                or fit.get("fit_seed") != s
            ):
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
            chain_fit._validate_params_strict(params)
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
    parser = argparse.ArgumentParser(description="J404-attempt-fit CLI")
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
