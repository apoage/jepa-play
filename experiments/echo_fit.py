"""J355-echo-fit: Variable-timing echo predictor fitting (Gate B timing primitive).

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` recurrent
controller from ``memory_fit.init_memory_params`` on single-request J354
echo-world rollouts (max 5 steps per episode, delay in {1, 3} during training).

Loss is masked sigmoid binary cross-entropy summed over valid sampled action
logits vs observed packet bits over all executed steps, divided by the total
valid count per minibatch. Actions are aligned to the current frame with no
future information, no marker/step/delay/outcome/mask inputs, and no decoder.

API:
    - ``dataset_hash(obs, actions, packets, valid) -> str``
    - ``sample_counts(actions, packets, valid, *, delays=None) -> dict[str, Any]``
    - ``compute_bce_loss(params, observations, actions, packets, valid) -> tuple[jax.Array, jax.Array]``
    - ``run_fit(root, *, train_seeds=TRAIN_SEEDS, fit_seeds=FIT_SEEDS, ...) -> dict[str, Any]``
    - ``load_frozen(root) -> dict[int, dict[str, jax.Array]]``

CLI (fit only, refuses overwrite):
    python -m experiments.echo_fit fit ROOT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import fit_control as j265
from experiments import memory_fit
from experiments import sensor_fit as j346
from jepa_play import read_action

EXPERIMENT_ID: str = "J355-echo-fit"
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(354000, 355024))  # 1024 seeds
TRAIN_DELAYS: Tuple[int, ...] = (1, 3)
TRAIN_ORDERS: Tuple[int, ...] = (0, 1)
TRAIN_GOALS: Tuple[int, ...] = (0, 1)
FIT_SEEDS: Tuple[int, ...] = memory_fit.FIT_SEEDS  # (2501, 2502, 2503)
DEFAULT_EPOCHS: int = memory_fit.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = memory_fit.DEFAULT_BATCH_SIZE  # 64
DEFAULT_LR: float = memory_fit.DEFAULT_LR  # 0.003

MAX_STEPS: int = 5

PROTOCOL: Dict[str, Any] = {
    "obs_dim": int(read_action.OBS_DIM),
    "state_dim": int(read_action.STATE_DIM),
    "num_actions": int(read_action.NUM_ACTIONS),
    "max_steps": MAX_STEPS,
    "delays": list(TRAIN_DELAYS),
    "orders": list(TRAIN_ORDERS),
    "goals": list(TRAIN_GOALS),
    "loss": "masked_sigmoid_bce_sum_over_valid_executed_steps",
    "h0_clipped": True,
    "frozen_rows": ["w1[:64]", "b1[:64]"],
    "matmul_precision": "highest",
    "feedback_to_core": False,
}


def _import_echo_world():
    """Lazy import of J354 ``experiments.echo_world``."""
    from experiments import echo_world

    return echo_world


def _validate_dataset_arrays(
    obs: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
    valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_a = np.asarray(obs, dtype=np.float32)
    actions_a = np.asarray(actions, dtype=np.int32)
    packets_a = np.asarray(packets, dtype=np.int32)
    valid_a = np.asarray(valid, dtype=bool)

    if obs_a.ndim != 3 or obs_a.shape[1:] != (MAX_STEPS, read_action.OBS_DIM):
        raise ValueError(
            f"Expected obs shape [N, {MAX_STEPS}, {read_action.OBS_DIM}], got {obs_a.shape}"
        )
    n = int(obs_a.shape[0])
    if (
        actions_a.shape != (n, MAX_STEPS)
        or packets_a.shape != (n, MAX_STEPS)
        or valid_a.shape != (n, MAX_STEPS)
    ):
        raise ValueError(
            f"Mismatched dataset shapes for N={n}: "
            f"actions={actions_a.shape}, packets={packets_a.shape}, valid={valid_a.shape}"
        )
    if not bool(np.all(np.isfinite(obs_a))):
        raise ValueError("obs contains non-finite values")
    if n > 0:
        if int(np.min(actions_a)) < 0 or int(np.max(actions_a)) >= read_action.NUM_ACTIONS:
            raise ValueError(f"actions must lie in [0, {read_action.NUM_ACTIONS - 1}]")
        if not bool(np.all((packets_a == 0) | (packets_a == 1))):
            raise ValueError("packets must be binary 0 or 1")
        if not bool(np.all(valid_a[:, 0])):
            raise ValueError("step 0 must be valid for every episode")
        # Valid steps must form a contiguous prefix in every row.
        if bool(np.any(~valid_a[:, :-1] & valid_a[:, 1:])):
            raise ValueError("valid mask must be a contiguous prefix per episode")
        inv = ~valid_a
        if bool(np.any(actions_a[inv] != 0)):
            raise ValueError("invalid actions must be zero-padded")
        if bool(np.any(packets_a[inv] != 0)):
            raise ValueError("invalid packets must be zero-padded")
        if bool(np.any(obs_a[inv] != 0.0)):
            raise ValueError("invalid observations must be zero-padded")
    return obs_a, actions_a, packets_a, valid_a


def dataset_hash(
    obs: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
    valid: np.ndarray,
) -> str:
    """Deterministic SHA-256 hash over ``(obs, actions, packets, valid)``."""
    obs_a, actions_a, packets_a, valid_a = _validate_dataset_arrays(
        obs, actions, packets, valid
    )
    hasher = hashlib.sha256()
    for name, arr in (
        ("obs", obs_a),
        ("actions", actions_a),
        ("packets", packets_a),
        ("valid", valid_a),
    ):
        c_arr = np.ascontiguousarray(arr)
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(c_arr.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(c_arr.shape).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(c_arr.tobytes())
    return hasher.hexdigest()


def _infer_train_delays(n: int) -> Optional[np.ndarray]:
    """Infer per-episode delay array from the J354 nesting order when exact."""
    per_seed = len(TRAIN_DELAYS) * len(TRAIN_ORDERS) * len(TRAIN_GOALS)
    if n == 0 or n % per_seed != 0:
        return None
    n_seeds = n // per_seed
    pattern = np.repeat(
        np.asarray(TRAIN_DELAYS, dtype=np.int32),
        len(TRAIN_ORDERS) * len(TRAIN_GOALS),
    )
    return np.tile(pattern, n_seeds)


def _step_bucket(acts: np.ndarray, pkts: np.ndarray) -> Dict[str, Any]:
    return {
        "valid": int(acts.shape[0]),
        "hits": int(np.sum(pkts == 1)),
        "misses": int(np.sum(pkts == 0)),
        "by_action": {
            str(a): int(np.sum(acts == a)) for a in range(read_action.NUM_ACTIONS)
        },
    }


def sample_counts(
    actions: np.ndarray,
    packets: np.ndarray,
    valid: np.ndarray,
    *,
    delays: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Count valid steps, hits, misses, and action exposure per step and delay."""
    actions_a = np.asarray(actions, dtype=np.int32)
    packets_a = np.asarray(packets, dtype=np.int32)
    valid_a = np.asarray(valid, dtype=bool)
    n = int(valid_a.shape[0])

    # Terminal step index per episode (last valid step).
    lengths = np.sum(valid_a, axis=1)
    term_idx = np.maximum(lengths - 1, 0)
    term_acts = actions_a[np.arange(n), term_idx] if n > 0 else np.empty((0,), dtype=np.int32)
    term_pkts = packets_a[np.arange(n), term_idx] if n > 0 else np.empty((0,), dtype=np.int32)
    term_insp = (term_acts == 1) | (term_acts == 2)

    by_step: Dict[str, Any] = {}
    for t in range(MAX_STEPS):
        m = valid_a[:, t]
        by_step[str(t)] = _step_bucket(actions_a[m, t], packets_a[m, t])

    counts: Dict[str, Any] = {
        "total_rows": n,
        "total_valid": int(np.sum(valid_a)),
        "terminal_inspection_count": int(np.sum(term_insp)),
        "terminal_inspection_hits": int(np.sum(term_pkts[term_insp] == 1)),
        "steps": by_step,
        "by_delay": {},
    }

    delay_arr = _infer_train_delays(n) if delays is None else np.asarray(delays, dtype=np.int32)
    if delay_arr is not None and delay_arr.shape == (n,):
        for d in sorted(int(x) for x in np.unique(delay_arr)):
            dm = delay_arr == d
            d_steps: Dict[str, Any] = {}
            for t in range(MAX_STEPS):
                m = dm & valid_a[:, t]
                d_steps[str(t)] = _step_bucket(actions_a[m, t], packets_a[m, t])
            d_term_insp = dm & term_insp
            counts["by_delay"][str(d)] = {
                "episodes": int(np.sum(dm)),
                "total_valid": int(np.sum(valid_a[dm])),
                "terminal_inspection_count": int(np.sum(d_term_insp)),
                "terminal_inspection_hits": int(np.sum(term_pkts[d_term_insp] == 1)),
                "steps": d_steps,
            }

    return counts


def compute_bce_loss(
    params: Mapping[str, jax.Array],
    observations: jax.Array,
    actions: jax.Array,
    packets: jax.Array,
    valid: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Masked sigmoid BCE summed over valid executed steps, divided by valid count.

    Aligns each executed action ``actions[b, t]`` to the logit produced at frame
    ``t`` with no future information.

    Returns ``(loss, logits)`` where ``logits`` has shape ``[B, 5, 7]``.
    """
    with jax.default_matmul_precision("highest"):
        _, logits = memory_fit.scan_policy(params, observations)
        b_idx = jnp.arange(observations.shape[0], dtype=jnp.int32)[:, None]
        t_idx = jnp.arange(observations.shape[1], dtype=jnp.int32)[None, :]
        exec_logits = logits[b_idx, t_idx, actions]
        targets = packets.astype(jnp.float32)
        valid_f = valid.astype(jnp.float32)
        bce = optax.sigmoid_binary_cross_entropy(exec_logits, targets)
        loss = jnp.sum(bce * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)
    return loss, logits


def _ckpt_filename(fit_seed: int) -> str:
    return f"echo_s{int(fit_seed)}.npz"


def _fit_single_seed(
    *,
    fit_seed: int,
    obs: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
    valid: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    num_examples = int(obs.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size

    init_params = memory_fit.init_memory_params(int(fit_seed))
    init_fp = read_action.param_fingerprint(init_params)
    params = dict(init_params)

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    def _loss_fn(p, obs_b, act_b, pkt_b, val_b):
        loss, _ = compute_bce_loss(p, obs_b, act_b, pkt_b, val_b)
        return loss

    @jax.jit
    def _train_step(p, state, obs_b, act_b, pkt_b, val_b):
        loss, grads = jax.value_and_grad(_loss_fn)(p, obs_b, act_b, pkt_b, val_b)
        grads = memory_fit.mask_grads(grads)
        updates, new_state = optimizer.update(grads, state, p)
        new_params = optax.apply_updates(p, updates)
        new_params["h0"] = jnp.clip(new_params["h0"], -1.0, 1.0)
        return new_params, new_state, loss

    perms = j265.epoch_shuffles(int(fit_seed), int(epochs), num_examples)
    history: List[Dict[str, float]] = []
    update_count = 0

    for epoch_idx, perm in enumerate(perms):
        ep_loss = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            params, opt_state, l_val = _train_step(
                params,
                opt_state,
                jnp.asarray(obs[sl], dtype=jnp.float32),
                jnp.asarray(actions[sl], dtype=jnp.int32),
                jnp.asarray(packets[sl], dtype=jnp.int32),
                jnp.asarray(valid[sl], dtype=bool),
            )
            l_float = float(l_val)
            if not math.isfinite(l_float):
                raise RuntimeError(
                    f"Non-finite loss {l_float} at epoch={epoch_idx} "
                    f"batch={b} seed={fit_seed}"
                )
            ep_loss += l_float
            update_count += 1
        history.append(
            {"epoch": float(epoch_idx), "bce_loss": ep_loss / batches_per_epoch}
        )

    if not memory_fit.verify_frozen_rows_byte_equal(init_params, params):
        raise RuntimeError(
            f"Frozen comparison rows changed during fit for seed={fit_seed}"
        )

    final_fp = read_action.param_fingerprint(params)
    record: Dict[str, Any] = {
        "fit_seed": int(fit_seed),
        "initial_fingerprint": init_fp,
        "final_fingerprint": final_fp,
        "frozen_rows_byte_equal": True,
        "finite_loss": True,
        "update_count": int(update_count),
        "history": history,
    }
    return params, record


def run_fit(
    root: Path,
    *,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J355 echo-world fits sequentially and save verified manifest."""
    root = Path(root)
    j346._refuse_overwrite(root)
    root.mkdir(parents=True, exist_ok=True)

    echo_world = _import_echo_world()
    seeds_tuple = tuple(int(s) for s in train_seeds)

    obs, actions, packets, valid = _validate_dataset_arrays(
        *echo_world.training_data(seeds=seeds_tuple)
    )
    d_hash = dataset_hash(obs, actions, packets, valid)
    counts = sample_counts(actions, packets, valid)

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for seed in fit_seeds:
        params, record = _fit_single_seed(
            fit_seed=int(seed),
            obs=obs,
            actions=actions,
            packets=packets,
            valid=valid,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
        )
        key = str(int(seed))
        filename = _ckpt_filename(int(seed))
        j346._save_params_npz(root / filename, params)
        checkpoints[key] = {
            "fit_seed": int(seed),
            "path": filename,
            "initial_fingerprint": record["initial_fingerprint"],
            "fingerprint": record["final_fingerprint"],
        }
        fits[key] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(PROTOCOL),
        "train_seeds": list(seeds_tuple),
        "num_train_examples": int(obs.shape[0]),
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "total_params": int(read_action.TOTAL_PARAMS),
        "dataset_hash": d_hash,
        "sample_counts": counts,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_frozen(root: Path) -> Dict[int, Dict[str, jax.Array]]:
    """Load and strictly verify frozen J355 checkpoints."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Protocol mismatch in manifest")
    if manifest.get("train_seeds") != list(TRAIN_SEEDS):
        raise ValueError("train_seeds mismatch in manifest")
    if manifest.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError(f"fit_seeds mismatch; expected {list(FIT_SEEDS)}")
    if (
        manifest.get("epochs") != DEFAULT_EPOCHS
        or manifest.get("batch_size") != DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(DEFAULT_LR)
    ):
        raise ValueError("Training schedule mismatch in manifest")
    if manifest.get("total_params") != read_action.TOTAL_PARAMS:
        raise ValueError("total_params mismatch in manifest")

    d_hash = manifest.get("dataset_hash")
    if not isinstance(d_hash, str) or len(d_hash) != 64:
        raise ValueError("Invalid or missing dataset_hash in manifest")

    echo_world = _import_echo_world()
    obs, actions, packets, valid = _validate_dataset_arrays(
        *echo_world.training_data(seeds=TRAIN_SEEDS)
    )
    if int(obs.shape[0]) != manifest.get("num_train_examples"):
        raise ValueError("num_train_examples mismatch against reconstructed dataset")
    if d_hash != dataset_hash(obs, actions, packets, valid):
        raise ValueError("Dataset hash mismatch against reconstructed dataset")
    if manifest.get("sample_counts") != sample_counts(actions, packets, valid):
        raise ValueError("sample_counts mismatch against reconstructed dataset")

    expected_updates = int(DEFAULT_EPOCHS) * (int(obs.shape[0]) // int(DEFAULT_BATCH_SIZE))
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    expected_keys = {str(s) for s in FIT_SEEDS}
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(
            f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}"
        )

    loaded: Dict[int, Dict[str, jax.Array]] = {}
    for seed in FIT_SEEDS:
        key = str(seed)
        entry = ckpts[key]
        fit = fits[key]
        if entry.get("fit_seed") != seed or fit.get("fit_seed") != seed:
            raise ValueError("Fit identity mismatch")
        expected_file = _ckpt_filename(seed)
        if entry.get("path") != expected_file:
            raise ValueError(f"Unexpected checkpoint filename for seed {seed}")
        ckpt_path = root / expected_file
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

        init_params = memory_fit.init_memory_params(seed)
        init_fp = read_action.param_fingerprint(init_params)
        if entry.get("initial_fingerprint") != init_fp or fit.get("initial_fingerprint") != init_fp:
            raise ValueError(f"Initial fingerprint mismatch for seed={seed}")

        with np.load(ckpt_path, allow_pickle=False) as archive:
            raw = dict(archive)
        if any(value.dtype != np.float32 for value in raw.values()):
            raise ValueError("Checkpoint tensors must be stored as FP32")
        params = {name: jnp.asarray(value) for name, value in raw.items()}
        read_action.validate_params(params)
        fp = read_action.param_fingerprint(params)
        if fp != entry.get("fingerprint") or fp != fit.get("final_fingerprint"):
            raise ValueError(f"Final fingerprint mismatch for seed={seed}")
        if not fit.get("frozen_rows_byte_equal") or not memory_fit.verify_frozen_rows_byte_equal(
            init_params, params
        ):
            raise ValueError(f"Frozen comparison rows corrupted for seed={seed}")
        if fit.get("finite_loss") is not True:
            raise ValueError(f"Manifest does not confirm finite loss for seed={seed}")
        if fit.get("update_count") != expected_updates:
            raise ValueError(
                f"update_count mismatch for seed={seed}: "
                f"{fit.get('update_count')} != {expected_updates}"
            )
        history = fit.get("history", [])
        if len(history) != DEFAULT_EPOCHS:
            raise ValueError(f"Epoch history length mismatch for seed={seed}")
        for epoch, row in enumerate(history):
            if row.get("epoch") != epoch:
                raise ValueError("Epoch mismatch")
            if not math.isfinite(float(row.get("bce_loss", float("nan")))):
                raise ValueError(f"Non-finite bce_loss in manifest for seed={seed}")

        loaded[int(seed)] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J355-echo-fit CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("fit", help="Run echo-world fits")
    fit_parser.add_argument(
        "root",
        type=Path,
        help="Output directory for frozen J355 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    if args.command == "fit":
        run_fit(args.root)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
