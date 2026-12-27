"""J425-coordinate-fit: Imitation training with per-epoch coordinate views.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller from
scratch on ``experiments.feedback_batch.training_batch("feedback")`` with a
deterministic signed coordinate permutation applied before each epoch via
``experiments.coordinate_view.transform(batch, epoch, identity=...)``.

Matches ``experiments.chain_stability_fit._fit_single`` with
``experiments.joint_batch.loss(..., arm="stable")``, except that each epoch
transforms the training batch before applying the same permutation from
``experiments.chain_fit.epoch_permutations``.

Protocol:
    - Arm: ``rotated`` (keys: ``rotated_2901``, ``rotated_2902``, ``rotated_2903``)
    - Source batch: ``feedback_batch.training_batch("feedback")``
    - View: ``coordinate_view.transform(batch, epoch, identity=False)``
    - Loss: ``joint_batch.loss(..., arm="stable")``
    - Fit seeds: (2901, 2902, 2903)
    - Epochs: 16, batch_size: 64, optax.adam(0.003)
    - Permutations: ``chain_fit.epoch_permutations(fit_seed, epochs, num_examples)``
    - Frozen comparison rows: w1[:64], b1[:64] (7,104 frozen, 8,623 trainable)
    - Precision: FP32 with ``jax.default_matmul_precision("highest")``
    - Clip ``h0`` to [-1.0, 1.0] after each update
    - Final checkpoint only; no scoring while fitting; no overwrite.

All sibling ``experiments.*`` and ``jepa_play.read_action`` imports are lazy
for mock testing.

API:
    - ``load_all(root: Path) -> dict[str, dict[str, jax.Array]]``
    - ``run_fit(out_dir: Path, ...) -> dict[str, Any]``
    - CLI: ``python -m experiments.coordinate_fit --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J425-coordinate-fit"
ARM: str = "rotated"
SOURCE_ARM: str = "feedback"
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


def _get_coordinate_view():
    from experiments import coordinate_view

    return coordinate_view


def _get_joint_batch():
    from experiments import joint_batch

    return joint_batch


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _get_chain_stability():
    from experiments import chain_stability

    return chain_stability


def _ckpt_filename(seed: int) -> str:
    return f"coordinate_{ARM}_s{int(seed)}.npz"


def _fit_single(
    *,
    fit_seed: int,
    batch: Mapping[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    identity: bool = False,
    loss_fn: Optional[Callable[..., jax.Array]] = None,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    """Fit one ``rotated`` checkpoint matching ``chain_stability_fit._fit_single``."""
    read_action = _get_read_action()
    memory_fit = _get_memory_fit()
    chain_fit = _get_chain_fit()
    coordinate_view = _get_coordinate_view()
    joint_batch = _get_joint_batch()

    num_examples = int(batch["obs"].shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size

    init_params = memory_fit.init_memory_params(int(fit_seed))
    chain_fit._validate_params_strict(init_params)
    init_fp = read_action.param_fingerprint(init_params)
    params = {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in init_params.items()}

    optimizer = optax.adam(learning_rate=float(lr))
    opt_state = optimizer.init(params)

    resolved_loss_fn = (
        loss_fn
        if loss_fn is not None
        else functools.partial(joint_batch.loss, arm=LOSS_ARM)
    )

    def _loss_fn(p, obs_b, act_b, val_b, rst_b, key_b):
        with jax.default_matmul_precision("highest"):
            return resolved_loss_fn(p, obs_b, act_b, val_b, rst_b, key_b)

    @jax.jit
    def _train_step(p, state, obs_b, act_b, val_b, rst_b, key_b):
        loss_val, grads = jax.value_and_grad(_loss_fn)(p, obs_b, act_b, val_b, rst_b, key_b)
        grads = memory_fit.mask_grads(grads)
        updates, new_state = optimizer.update(grads, state, p)
        new_params = optax.apply_updates(p, updates)
        new_params["h0"] = jnp.clip(new_params["h0"], H0_CLIP[0], H0_CLIP[1])
        return new_params, new_state, loss_val

    perms = chain_fit.epoch_permutations(int(fit_seed), int(epochs), num_examples)
    history: List[Dict[str, float]] = []

    for epoch_idx, perm in enumerate(perms):
        epoch_batch = coordinate_view.transform(batch, int(epoch_idx), identity=bool(identity))
        obs_all = epoch_batch["obs"]
        act_all = epoch_batch["actions"]
        val_all = epoch_batch["valid"]
        rst_all = epoch_batch["reset"]
        key_all = epoch_batch["keys"]

        ep_loss = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            params, opt_state, l_val = _train_step(
                params,
                opt_state,
                jnp.asarray(obs_all[sl], dtype=jnp.float32),
                jnp.asarray(act_all[sl], dtype=jnp.int32),
                jnp.asarray(val_all[sl], dtype=bool),
                jnp.asarray(rst_all[sl], dtype=bool),
                jnp.asarray(key_all[sl], dtype=jnp.int32),
            )
            loss_value = float(l_val)
            if not np.isfinite(loss_value):
                raise ValueError(f"Nonfinite training loss for {ARM} seed {fit_seed}")
            ep_loss += loss_value
        history.append({"epoch": float(epoch_idx), "loss": ep_loss / batches_per_epoch})

    chain_fit._validate_params_strict(params)
    if not memory_fit.verify_frozen_rows_byte_equal(init_params, params):
        raise RuntimeError(f"Frozen comparison rows changed during fit for {ARM} seed {fit_seed}")

    final_fp = read_action.param_fingerprint(params)
    record: Dict[str, Any] = {
        "arm": ARM,
        "fit_seed": int(fit_seed),
        "initial_fingerprint": init_fp,
        "final_fingerprint": final_fp,
        "frozen_rows_byte_equal": True,
        "history": history,
    }
    return params, record


def run_fit(
    out_dir: Path,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    identity: bool = False,
) -> Dict[str, Any]:
    """Run J425 coordinate-invariant fits for all seeds and write manifest."""
    chain_fit = _get_chain_fit()
    feedback_batch = _get_feedback_batch()
    coordinate_view = _get_coordinate_view()
    joint_batch = _get_joint_batch()
    out_dir = Path(out_dir)
    chain_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_batch = (
        feedback_batch.training_batch(SOURCE_ARM) if batch is None else batch
    )
    b_hash = chain_fit.batch_hash(train_batch)
    num_train_examples = int(train_batch["obs"].shape[0])
    epoch_batch_hashes = [
        chain_fit.batch_hash(
            coordinate_view.transform(train_batch, int(e), identity=bool(identity))
        )
        for e in range(int(epochs))
    ]

    stable_loss_fn = functools.partial(joint_batch.loss, arm=LOSS_ARM)
    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for seed in fit_seeds:
        params, record = _fit_single(
            fit_seed=int(seed),
            batch=train_batch,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            identity=bool(identity),
            loss_fn=stable_loss_fn,
        )
        key = f"{ARM}_{int(seed)}"
        filename = _ckpt_filename(int(seed))
        chain_fit._save_params_npz(out_dir / filename, params)
        checkpoints[key] = {
            "arm": ARM,
            "fit_seed": int(seed),
            "path": filename,
            "initial_fingerprint": record["initial_fingerprint"],
            "fingerprint": record["final_fingerprint"],
        }
        fits[key] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "arm": ARM,
        "source_arm": SOURCE_ARM,
        "loss_arm": LOSS_ARM,
        "identity": bool(identity),
        "fit_seeds": [int(s) for s in fit_seeds],
        "num_train_examples": num_train_examples,
        "batch_hash": b_hash,
        "epoch_batch_hashes": epoch_batch_hashes,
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
    if manifest.get("arm") != ARM:
        raise ValueError(f"Arm mismatch; expected {ARM!r}")
    if manifest.get("source_arm") != SOURCE_ARM:
        raise ValueError(f"Source arm mismatch; expected {SOURCE_ARM!r}")
    if manifest.get("loss_arm") != LOSS_ARM:
        raise ValueError(f"Loss arm mismatch; expected {LOSS_ARM!r}")
    if not isinstance(manifest.get("identity"), bool):
        raise ValueError("Invalid or missing identity flag in manifest")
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
    epoch_hashes = manifest.get("epoch_batch_hashes")
    if (
        not isinstance(epoch_hashes, list)
        or len(epoch_hashes) != DEFAULT_EPOCHS
        or any(not isinstance(h, str) or len(h) != 64 for h in epoch_hashes)
    ):
        raise ValueError("Invalid or missing epoch_batch_hashes in manifest")


def load_all(root: Path) -> Dict[str, Dict[str, jax.Array]]:
    """Load and strictly validate all three frozen coordinate-fit checkpoints."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest)

    chain_fit = _get_chain_fit()
    feedback_batch = _get_feedback_batch()
    coordinate_view = _get_coordinate_view()
    identity = bool(manifest["identity"])

    expected_batch = feedback_batch.training_batch(SOURCE_ARM)
    if manifest["batch_hash"] != chain_fit.batch_hash(expected_batch):
        raise ValueError(
            "Training batch does not match recomputed feedback_batch('feedback') batch"
        )
    if int(manifest.get("num_train_examples", -1)) != int(expected_batch["obs"].shape[0]):
        raise ValueError("num_train_examples mismatch in manifest")

    for e in range(DEFAULT_EPOCHS):
        transformed = coordinate_view.transform(expected_batch, e, identity=identity)
        if manifest["epoch_batch_hashes"][e] != chain_fit.batch_hash(transformed):
            raise ValueError(
                f"Epoch {e} batch hash does not match recomputed coordinate_view.transform"
            )

    expected_keys = {f"{ARM}_{s}" for s in FIT_SEEDS}
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}")

    read_action = _get_read_action()
    memory_fit = _get_memory_fit()
    loaded: Dict[str, Dict[str, jax.Array]] = {}

    for s in FIT_SEEDS:
        key = f"{ARM}_{s}"
        entry = ckpts[key]
        fit = fits[key]
        expected_file = _ckpt_filename(s)
        if entry.get("path") != expected_file:
            raise ValueError(f"Unexpected checkpoint filename for {key}")
        if entry.get("arm") != ARM or entry.get("fit_seed") != s:
            raise ValueError(f"Checkpoint metadata mismatch for {key}")
        if fit.get("arm") != ARM or fit.get("fit_seed") != s:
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
    parser = argparse.ArgumentParser(description="J425-coordinate-fit CLI")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for frozen checkpoints and manifest (must not exist / be empty)",
    )
    parser.add_argument(
        "--identity",
        action="store_true",
        help="Pass identity=True to coordinate_view.transform (control run)",
    )
    args = parser.parse_args(argv)
    run_fit(args.out, identity=bool(args.identity))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
