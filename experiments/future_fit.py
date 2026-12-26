"""J308-future-fit: Matched information and compute for outcome prediction.

Trains three arms ('joint', 'direct', 'detached') per seed (2501..2503) from
scratch on the J295 training batch plus J307 action-conditioned consequence
prefixes. All arms share the exact same compute graph, initialization,
imitation batch shuffles, and prefix minibatch schedule:

- ``joint``: base CE + 0.1 * aux_loss (consequence gradients flow into recurrence)
- ``detached``: base CE + 0.1 * aux_loss with stop_gradient(h) before aux head
- ``direct``: base CE + 0.1 * aux_loss (stop_gradient) + 0.1 * direct_loss

The auxiliary affine head (W [32, 2], b [2], initialized to zeros) is discarded
after training and never saved in the deployed NPZ checkpoints.

API:
    - ``prefix_batch_schedule(fit_seed, total_updates, num_prefixes, prefix_batch_size)``
    - ``prefix_hash(pairs) -> str``
    - ``init_aux_head() -> dict[str, jax.Array]``
    - ``compute_losses(params, aux_head, obs_b, act_b, val_b, p_inputs, p_index, p_match, arm)``
    - ``run_fit(output_dir, *, batch=None, pairs=None, ...) -> dict[str, Any]``
    - ``load_frozen(data_dir: Path) -> dict[int, dict[str, dict[str, jax.Array]]]``

CLI (refuses overwrite):
    python -m experiments.future_fit --output .data/j308/first
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import control_traces as j264
from experiments import fit_control as j265
from experiments import memory_fit as j295
from jepa_play import read_action

EXPERIMENT_ID: str = "J308-future-fit"
ARMS: Tuple[str, ...] = ("joint", "direct", "detached")
FIT_SEEDS: Tuple[int, ...] = j295.FIT_SEEDS  # (2501, 2502, 2503)
DEFAULT_EPOCHS: int = j295.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = j295.DEFAULT_BATCH_SIZE  # 64
DEFAULT_PREFIX_BATCH_SIZE: int = 32
DEFAULT_LR: float = j295.DEFAULT_LR  # 0.003
AUX_WEIGHT: float = 0.1
DIRECT_WEIGHT: float = 0.1
PREFIX_RNG_OFFSET: int = 308000
AUX_OUTPUT_DIM: int = 2
AUX_PARAM_KEYS: Tuple[str, ...] = ("aux_w", "aux_b")


def prefix_hash(pairs: Any) -> str:
    """Deterministic SHA-256 hash over a FuturePairs object."""
    h = hashlib.sha256()
    inputs = np.asarray(pairs.inputs, dtype=np.float32)
    index = np.asarray(pairs.index, dtype=np.int32)
    match = np.asarray(pairs.match, dtype=np.float32)
    for arr in (inputs, index, match):
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def init_aux_head() -> Dict[str, jax.Array]:
    """Initialize discarded auxiliary affine head W [32, 2], b [2] to zeros."""
    return {
        "aux_w": jnp.zeros((read_action.STATE_DIM, AUX_OUTPUT_DIM), dtype=jnp.float32),
        "aux_b": jnp.zeros((AUX_OUTPUT_DIM,), dtype=jnp.float32),
    }


def prefix_batch_schedule(
    fit_seed: int,
    total_updates: int,
    num_prefixes: int,
    prefix_batch_size: int = DEFAULT_PREFIX_BATCH_SIZE,
) -> np.ndarray:
    """Build deterministic cycling permutations of prefix indices.

    Uses ``np.random.default_rng(308000 + fit_seed)``. For the standard
    protocol (1440 updates, 1536 prefixes, batch 32), this draws exactly
    30 permutations of 1536.
    """
    if total_updates <= 0:
        raise ValueError(f"total_updates must be positive, got {total_updates}")
    if num_prefixes <= 0:
        raise ValueError(f"num_prefixes must be positive, got {num_prefixes}")
    if prefix_batch_size <= 0 or num_prefixes % prefix_batch_size != 0:
        raise ValueError(
            f"num_prefixes={num_prefixes} must be divisible by "
            f"prefix_batch_size={prefix_batch_size}"
        )

    rng = np.random.default_rng(PREFIX_RNG_OFFSET + int(fit_seed))
    batches_per_perm = num_prefixes // prefix_batch_size
    schedule = np.empty((total_updates, prefix_batch_size), dtype=np.int32)

    update_idx = 0
    while update_idx < total_updates:
        perm = rng.permutation(num_prefixes).astype(np.int32)
        for b in range(batches_per_perm):
            if update_idx >= total_updates:
                break
            schedule[update_idx] = perm[b * prefix_batch_size : (b + 1) * prefix_batch_size]
            update_idx += 1
    return schedule


def _validate_tie_free_match(match: np.ndarray) -> None:
    """Ensure every row of match has a unique argmax (no ties)."""
    if match.ndim != 2 or match.shape[1] != AUX_OUTPUT_DIM:
        raise ValueError(f"match must have shape [N, 2], got {match.shape}")
    if np.any(match[:, 0] == match[:, 1]):
        raise ValueError("match contains tied outcome columns; labels must be tie-free")


def compute_losses(
    params: Mapping[str, jax.Array],
    aux_head: Mapping[str, jax.Array],
    obs_b: jax.Array,
    act_b: jax.Array,
    val_b: jax.Array,
    p_inputs: jax.Array,
    p_index: jax.Array,
    p_match: jax.Array,
    *,
    arm: str | jax.Array,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Compute matched total, CE, auxiliary, and direct control losses.

    All arms execute the exact same forward graph:
    - Base masked CE via ``j295.compute_ce_loss``
    - ``j295.scan_policy`` on prefix batch ``p_inputs``
    - Gather post-update state ``h`` and ``logits`` at fork index ``p_index``
    - Auxiliary sigmoid binary CE across both columns and cases
    - Direct 7-way softmax CE on fork logits with label ``1 + argmax(p_match)``

    For ``detached`` and ``direct``, ``stop_gradient`` is applied to ``h``
    before the auxiliary head. ``direct_loss`` is added to total loss only
    for ``arm == 'direct'``.
    """
    # Dynamic scalar switches keep one compiled graph across fits and arms.
    arm_id = ARMS.index(arm) if isinstance(arm, str) else arm

    with jax.default_matmul_precision("highest"):
        ce_loss, _ = j295.compute_ce_loss(params, obs_b, act_b, val_b)

        p_states, p_logits = j295.scan_policy(params, p_inputs)
        batch_idx = jnp.arange(p_inputs.shape[0])
        h_fork = p_states[batch_idx, p_index]
        fork_logits = p_logits[batch_idx, p_index]

        h_for_aux = jnp.where(arm_id == ARMS.index("joint"), h_fork, jax.lax.stop_gradient(h_fork))
        aux_logits = h_for_aux @ aux_head["aux_w"] + aux_head["aux_b"]
        aux_loss = jnp.mean(optax.sigmoid_binary_cross_entropy(aux_logits, p_match))

        direct_labels = 1 + jnp.argmax(p_match, axis=-1)
        direct_loss = jnp.mean(
            optax.softmax_cross_entropy_with_integer_labels(fork_logits, direct_labels)
        )

        direct_term = jnp.where(arm_id == ARMS.index("direct"), direct_loss, 0.0)
        total_loss = (
            ce_loss
            + jnp.asarray(AUX_WEIGHT, dtype=jnp.float32) * aux_loss
            + jnp.asarray(DIRECT_WEIGHT, dtype=jnp.float32) * direct_term
        )

    metrics = {
        "total_loss": total_loss,
        "ce_loss": ce_loss,
        "aux_loss": aux_loss,
        "direct_loss": direct_loss,
    }
    return total_loss, metrics


def _save_params_npz(path: Path, params: Mapping[str, jax.Array]) -> None:
    if any(k in params for k in AUX_PARAM_KEYS):
        raise ValueError("Auxiliary head params must never be saved to deployed checkpoint")
    read_action.validate_params(params)
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    np.savez(path, **arrays)


def _load_params_npz(path: Path) -> Dict[str, jax.Array]:
    with np.load(path) as data:
        if any(k in data.files for k in AUX_PARAM_KEYS):
            raise ValueError(f"Unexpected auxiliary params in checkpoint: {path}")
        params = {k: jnp.asarray(data[k], dtype=jnp.float32) for k in data.files}
    read_action.validate_params(params)
    return params


def _refuse_overwrite(output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: {output_dir}"
            )


@lru_cache(maxsize=4)
def _compiled_step(lr: float):
    optimizer = optax.adam(learning_rate=lr)

    def _loss_fn(state_dict, obs_b, act_b, val_b, p_in, p_idx, p_mat, arm):
        return compute_losses(
            state_dict["params"],
            state_dict["aux_head"],
            obs_b,
            act_b,
            val_b,
            p_in,
            p_idx,
            p_mat,
            arm=arm,
        )

    @jax.jit
    def _train_step(state_dict, opt_st, obs_b, act_b, val_b, p_in, p_idx, p_mat, arm):
        (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
            state_dict, obs_b, act_b, val_b, p_in, p_idx, p_mat, arm
        )
        masked_p_grads = j295.mask_grads(grads["params"])
        grads = {"params": masked_p_grads, "aux_head": grads["aux_head"]}
        updates, new_opt_st = optimizer.update(grads, opt_st, state_dict)
        new_state_dict = optax.apply_updates(state_dict, updates)
        return new_state_dict, new_opt_st, metrics

    return _train_step


def _fit_single_arm(
    *,
    fit_seed: int,
    arm: str,
    batch: j264.TrainingBatch,
    pairs: Any,
    epochs: int,
    batch_size: int,
    prefix_batch_size: int,
    lr: float,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    num_examples = int(batch.observations.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size
    total_updates = epochs * batches_per_epoch

    init_params = j295.init_memory_params(fit_seed)
    init_fp = read_action.param_fingerprint(init_params)
    params = dict(init_params)
    aux_head = init_aux_head()

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init({"params": params, "aux_head": aux_head})

    p_inputs_all = np.asarray(pairs.inputs, dtype=np.float32)
    p_index_all = np.asarray(pairs.index, dtype=np.int32)
    p_match_all = np.asarray(pairs.match, dtype=np.float32)
    _validate_tie_free_match(p_match_all)

    perms = j265.epoch_shuffles(fit_seed, epochs, num_examples)
    prefix_sched = prefix_batch_schedule(
        fit_seed=fit_seed,
        total_updates=total_updates,
        num_prefixes=int(p_inputs_all.shape[0]),
        prefix_batch_size=prefix_batch_size,
    )

    _train_step = _compiled_step(lr)
    arm_id = jnp.asarray(ARMS.index(arm), dtype=jnp.int32)
    state_dict = {"params": params, "aux_head": aux_head}
    history: List[Dict[str, float]] = []
    update_idx = 0

    for epoch_idx, perm in enumerate(perms):
        ep_ce = 0.0
        ep_aux = 0.0
        ep_direct = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            p_sl = prefix_sched[update_idx]
            state_dict, opt_state, metrics = _train_step(
                state_dict,
                opt_state,
                jnp.asarray(batch.observations[sl], dtype=jnp.float32),
                jnp.asarray(batch.actions[sl], dtype=jnp.int32),
                jnp.asarray(batch.valid[sl], dtype=bool),
                jnp.asarray(p_inputs_all[p_sl], dtype=jnp.float32),
                jnp.asarray(p_index_all[p_sl], dtype=jnp.int32),
                jnp.asarray(p_match_all[p_sl], dtype=jnp.float32),
                arm_id,
            )
            ep_ce += float(metrics["ce_loss"])
            ep_aux += float(metrics["aux_loss"])
            ep_direct += float(metrics["direct_loss"])
            update_idx += 1

        history.append(
            {
                "epoch": float(epoch_idx),
                "ce_loss": ep_ce / batches_per_epoch,
                "aux_loss": ep_aux / batches_per_epoch,
                "direct_loss": ep_direct / batches_per_epoch,
            }
        )

    final_params = state_dict["params"]
    if not j295.verify_frozen_rows_byte_equal(init_params, final_params):
        raise RuntimeError(
            f"Frozen comparison rows changed during fit for seed {fit_seed} arm {arm}"
        )

    final_fp = read_action.param_fingerprint(final_params)
    record: Dict[str, Any] = {
        "fit_seed": int(fit_seed),
        "arm": arm,
        "initial_fingerprint": init_fp,
        "final_fingerprint": final_fp,
        "frozen_rows_byte_equal": True,
        "history": history,
    }
    return final_params, record


def run_fit(
    output_dir: Path,
    *,
    batch: Optional[j264.TrainingBatch] = None,
    pairs: Optional[Any] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    arms: Sequence[str] = ARMS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    prefix_batch_size: int = DEFAULT_PREFIX_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J308 three-arm fits and save deployed params and manifest without overwrite."""
    output_dir = Path(output_dir)
    _refuse_overwrite(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_batch = j295.training_batch() if batch is None else batch
    if pairs is None:
        from experiments.future_pairs import build_pairs

        pairs = build_pairs()

    b_hash = j295.batch_hash(train_batch)
    p_hash = prefix_hash(pairs)

    checkpoints: Dict[str, Dict[str, Dict[str, Any]]] = {}
    fits: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for seed in fit_seeds:
        seed_key = str(int(seed))
        checkpoints[seed_key] = {}
        fits[seed_key] = {}
        for arm in arms:
            params, record = _fit_single_arm(
                fit_seed=int(seed),
                arm=arm,
                batch=train_batch,
                pairs=pairs,
                epochs=epochs,
                batch_size=batch_size,
                prefix_batch_size=prefix_batch_size,
                lr=lr,
            )
            filename = f"{arm}_s{int(seed)}.npz"
            _save_params_npz(output_dir / filename, params)
            checkpoints[seed_key][arm] = {
                "fit_seed": int(seed),
                "arm": arm,
                "path": filename,
                "initial_fingerprint": record["initial_fingerprint"],
                "fingerprint": record["final_fingerprint"],
            }
            fits[seed_key][arm] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "arms": list(arms),
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "prefix_batch_size": int(prefix_batch_size),
        "lr": float(lr),
        "aux_weight": float(AUX_WEIGHT),
        "direct_weight": float(DIRECT_WEIGHT),
        "prefix_rng_offset": int(PREFIX_RNG_OFFSET),
        "num_train_examples": int(train_batch.observations.shape[0]),
        "num_prefix_examples": int(np.asarray(pairs.inputs).shape[0]),
        "batch_hash": b_hash,
        "prefix_hash": p_hash,
        "total_params": int(read_action.TOTAL_PARAMS),
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_frozen(data_dir: Path) -> Dict[int, Dict[str, Dict[str, jax.Array]]]:
    """Load and verify frozen J308 checkpoints keyed by seed then arm."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    if manifest.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError(f"Fit seeds mismatch; expected {list(FIT_SEEDS)}")
    if manifest.get("arms") != list(ARMS):
        raise ValueError(f"Arms mismatch; expected {list(ARMS)}")
    if (
        manifest.get("num_train_examples") != 5760
        or manifest.get("num_prefix_examples") != 1536
        or manifest.get("epochs") != DEFAULT_EPOCHS
        or manifest.get("batch_size") != DEFAULT_BATCH_SIZE
        or manifest.get("prefix_batch_size") != DEFAULT_PREFIX_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(DEFAULT_LR)
        or float(manifest.get("aux_weight", -1.0)) != float(AUX_WEIGHT)
        or float(manifest.get("direct_weight", -1.0)) != float(DIRECT_WEIGHT)
        or int(manifest.get("prefix_rng_offset", -1)) != int(PREFIX_RNG_OFFSET)
    ):
        raise ValueError("Training schedule mismatch in manifest")
    if manifest.get("total_params") != read_action.TOTAL_PARAMS:
        raise ValueError("total_params mismatch in manifest")
    for h_key in ("batch_hash", "prefix_hash"):
        if not isinstance(manifest.get(h_key), str) or len(manifest[h_key]) != 64:
            raise ValueError(f"Invalid or missing {h_key} in manifest")

    from experiments.future_pairs import build_pairs
    if manifest["batch_hash"] != j295.batch_hash(j295.training_batch()):
        raise ValueError("Unexpected demonstration batch")
    if manifest["prefix_hash"] != prefix_hash(build_pairs()):
        raise ValueError("Unexpected consequence examples")

    loaded: Dict[int, Dict[str, Dict[str, jax.Array]]] = {}
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    expected_keys = {str(s) for s in FIT_SEEDS}
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}")

    for seed in FIT_SEEDS:
        seed_key = str(seed)
        if set(ckpts[seed_key].keys()) != set(ARMS) or set(fits[seed_key].keys()) != set(ARMS):
            raise ValueError(f"Arm keys mismatch for seed {seed}; expected {list(ARMS)}")

        init_params = j295.init_memory_params(seed)
        init_fp = read_action.param_fingerprint(init_params)
        loaded[int(seed)] = {}

        for arm in ARMS:
            entry = ckpts[seed_key][arm]
            fit = fits[seed_key][arm]
            if any(row.get("fit_seed") != seed or row.get("arm") != arm for row in (fit, entry)):
                raise ValueError(f"Incorrect fit identity for {seed}/{arm}")
            expected_name = f"{arm}_s{seed}.npz"
            if entry["path"] != expected_name:
                raise ValueError(f"Unexpected checkpoint filename for {seed}/{arm}")
            ckpt_path = data_dir / expected_name
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

            if entry["initial_fingerprint"] != init_fp or fit["initial_fingerprint"] != init_fp:
                raise ValueError(f"Initial fingerprint mismatch for {seed}/{arm}")

            params = _load_params_npz(ckpt_path)
            if not all(bool(jnp.all(jnp.isfinite(v))) for v in params.values()):
                raise ValueError(f"Non-finite parameter found for {seed}/{arm}")

            fp = read_action.param_fingerprint(params)
            if fp != entry["fingerprint"] or fp != fit["final_fingerprint"]:
                raise ValueError(f"Final fingerprint mismatch for {seed}/{arm}")
            if not fit.get("frozen_rows_byte_equal") or not j295.verify_frozen_rows_byte_equal(
                init_params, params
            ):
                raise ValueError(f"Frozen comparison rows corrupted for {seed}/{arm}")
            if len(fit.get("history", [])) != DEFAULT_EPOCHS:
                raise ValueError(f"Epoch history length mismatch for {seed}/{arm}")

            for epoch, metrics in enumerate(fit["history"]):
                if metrics.get("epoch") != epoch or not all(
                    np.isfinite(metrics.get(key, np.nan))
                    for key in ("ce_loss", "aux_loss", "direct_loss")
                ):
                    raise ValueError(f"Invalid history for {seed}/{arm} epoch {epoch}")
            loaded[int(seed)][arm] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J308-future-fit CLI")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for frozen J308 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_fit(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
