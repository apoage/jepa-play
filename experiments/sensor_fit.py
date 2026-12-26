"""J346-sensor-fit: Sampled binary sensory prediction fitting for J345.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` recurrent
controller from ``memory_fit.init_memory_params`` on passively observed
frames with a single executed random action at the final valid frame.
Loss is masked sigmoid binary cross-entropy on the executed action's logit
at ``lengths[i] - 1`` only (no expert action targets, no imitation, no
decoder, no auxiliary loss).

Two arms are trained sequentially with identical initializations, epoch
shuffles, and observations:
    - ``"observed"``: true observed packet presence bits (``shuffled=False``)
    - ``"shuffled"``: packet bits shuffled per action bucket (``shuffled=True``)

API:
    - ``dataset_hash(obs, lengths, actions, packets) -> str``
    - ``compute_bce_loss(params, observations, lengths, actions, packets) -> tuple[jax.Array, jax.Array]``
    - ``run_fit(root, *, train_seeds=TRAIN_SEEDS, fit_seeds=FIT_SEEDS, ...) -> dict[str, Any]``
    - ``load_frozen(root, arm) -> dict[int, dict[str, jax.Array]]``

CLI (fit only, refuses overwrite):
    python -m experiments.sensor_fit fit ROOT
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
from jepa_play import read_action

EXPERIMENT_ID: str = "J346-sensor-fit"
ARMS: Tuple[str, str] = ("observed", "shuffled")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(345000, 345512))  # 512 seeds
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
TRAIN_ORDERS: Tuple[int, ...] = (0, 1)
TRAIN_GOALS: Tuple[int, ...] = (0, 1)
FIT_SEEDS: Tuple[int, ...] = memory_fit.FIT_SEEDS  # (2501, 2502, 2503)
DEFAULT_EPOCHS: int = memory_fit.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = memory_fit.DEFAULT_BATCH_SIZE  # 64
DEFAULT_LR: float = memory_fit.DEFAULT_LR  # 0.003

PROTOCOL: Dict[str, Any] = {
    "obs_dim": int(read_action.OBS_DIM),
    "state_dim": int(read_action.STATE_DIM),
    "num_actions": int(read_action.NUM_ACTIONS),
    "delays": list(TRAIN_DELAYS),
    "orders": list(TRAIN_ORDERS),
    "goals": list(TRAIN_GOALS),
    "loss": "masked_sigmoid_bce_executed_action_last_frame",
    "h0_clipped": True,
    "frozen_rows": ["w1[:64]", "b1[:64]"],
    "matmul_precision": "highest",
}


def _import_sensor_world():
    """Lazy import of J345 ``experiments.sensor_world``."""
    from experiments import sensor_world

    return sensor_world


def _validate_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    return arm


def _validate_dataset_arrays(
    obs: np.ndarray,
    lengths: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_a = np.asarray(obs, dtype=np.float32)
    lengths_a = np.asarray(lengths, dtype=np.int32)
    actions_a = np.asarray(actions, dtype=np.int32)
    packets_a = np.asarray(packets, dtype=np.int32)

    if obs_a.ndim != 3 or obs_a.shape[2] != read_action.OBS_DIM:
        raise ValueError(
            f"Expected obs shape [N, T, {read_action.OBS_DIM}], got {obs_a.shape}"
        )
    n, t_max, _ = obs_a.shape
    if lengths_a.shape != (n,) or actions_a.shape != (n,) or packets_a.shape != (n,):
        raise ValueError(
            f"Mismatched dataset lengths for N={n}: "
            f"lengths={lengths_a.shape}, actions={actions_a.shape}, packets={packets_a.shape}"
        )
    if not bool(np.all(np.isfinite(obs_a))):
        raise ValueError("obs contains non-finite values")
    if n > 0:
        if int(np.min(lengths_a)) < 1 or int(np.max(lengths_a)) > t_max:
            raise ValueError(
                f"lengths must lie in [1, {t_max}], got "
                f"[{int(np.min(lengths_a))}, {int(np.max(lengths_a))}]"
            )
        if int(np.min(actions_a)) < 0 or int(np.max(actions_a)) >= read_action.NUM_ACTIONS:
            raise ValueError(
                f"actions must lie in [0, {read_action.NUM_ACTIONS - 1}]"
            )
        if not bool(np.all((packets_a == 0) | (packets_a == 1))):
            raise ValueError("packets must be binary 0 or 1")
    return obs_a, lengths_a, actions_a, packets_a


def dataset_hash(
    obs: np.ndarray,
    lengths: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
) -> str:
    """Deterministic SHA-256 hash over ``(obs, lengths, actions, packets)``."""
    obs_a, lengths_a, actions_a, packets_a = _validate_dataset_arrays(
        obs, lengths, actions, packets
    )
    hasher = hashlib.sha256()
    for name, arr in (
        ("obs", obs_a),
        ("lengths", lengths_a),
        ("actions", actions_a),
        ("packets", packets_a),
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


def compute_bce_loss(
    params: Mapping[str, jax.Array],
    observations: jax.Array,
    lengths: jax.Array,
    actions: jax.Array,
    packets: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Masked sigmoid BCE on the executed action's logit at the last valid frame.

    Returns ``(loss, logits)`` where ``logits`` has shape ``[B, T, 7]``.
    """
    with jax.default_matmul_precision("highest"):
        _, logits = memory_fit.scan_policy(params, observations)
        batch_idx = jnp.arange(observations.shape[0], dtype=jnp.int32)
        last_idx = lengths - 1
        exec_logits = logits[batch_idx, last_idx, actions]
        targets = packets.astype(jnp.float32)
        loss = jnp.mean(optax.sigmoid_binary_cross_entropy(exec_logits, targets))
    return loss, logits


def _ckpt_filename(arm: str, fit_seed: int) -> str:
    return f"sensor_{arm}_s{int(fit_seed)}.npz"


def _save_params_npz(path: Path, params: Mapping[str, jax.Array]) -> None:
    memory_fit._save_params_npz(path, params)


def _load_params_npz(path: Path) -> Dict[str, jax.Array]:
    return memory_fit._load_params_npz(path)


def _refuse_overwrite(root: Path) -> None:
    memory_fit._refuse_overwrite(root)


def _fit_single_seed(
    *,
    fit_seed: int,
    obs: np.ndarray,
    lengths: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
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

    def _loss_fn(p, obs_b, len_b, act_b, pkt_b):
        loss, _ = compute_bce_loss(p, obs_b, len_b, act_b, pkt_b)
        return loss

    @jax.jit
    def _train_step(p, state, obs_b, len_b, act_b, pkt_b):
        loss, grads = jax.value_and_grad(_loss_fn)(p, obs_b, len_b, act_b, pkt_b)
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
                jnp.asarray(lengths[sl], dtype=jnp.int32),
                jnp.asarray(actions[sl], dtype=jnp.int32),
                jnp.asarray(packets[sl], dtype=jnp.int32),
            )
            l_float = float(l_val)
            if not math.isfinite(l_float):
                raise RuntimeError(
                    f"Non-finite loss {l_float} at epoch={epoch_idx} batch={b} seed={fit_seed}"
                )
            ep_loss += l_float
            update_count += 1
        history.append(
            {"epoch": float(epoch_idx), "bce_loss": ep_loss / batches_per_epoch}
        )

    if not memory_fit.verify_frozen_rows_byte_equal(init_params, params):
        raise RuntimeError(
            f"Frozen comparison rows changed during fit for seed {fit_seed}"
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
    """Run J346 observed/shuffled fits sequentially and save verified manifest."""
    root = Path(root)
    _refuse_overwrite(root)
    root.mkdir(parents=True, exist_ok=True)

    sensor_world = _import_sensor_world()
    seeds_tuple = tuple(int(s) for s in train_seeds)

    dataset_hashes: Dict[str, str] = {}
    checkpoints: Dict[str, Dict[str, Dict[str, Any]]] = {}
    fits: Dict[str, Dict[str, Dict[str, Any]]] = {}
    num_train_examples: Optional[int] = None

    for arm in ARMS:
        obs, lengths, actions, packets = _validate_dataset_arrays(
            *sensor_world.training_data(seeds=seeds_tuple, shuffled=(arm == "shuffled"))
        )
        if num_train_examples is None:
            num_train_examples = int(obs.shape[0])
        elif int(obs.shape[0]) != num_train_examples:
            raise ValueError(
                f"Arm {arm!r} example count {obs.shape[0]} != {num_train_examples}"
            )
        dataset_hashes[arm] = dataset_hash(obs, lengths, actions, packets)
        checkpoints[arm] = {}
        fits[arm] = {}

        for seed in fit_seeds:
            params, record = _fit_single_seed(
                fit_seed=int(seed),
                obs=obs,
                lengths=lengths,
                actions=actions,
                packets=packets,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
            )
            filename = _ckpt_filename(arm, int(seed))
            _save_params_npz(root / filename, params)
            checkpoints[arm][str(int(seed))] = {
                "fit_seed": int(seed),
                "path": filename,
                "initial_fingerprint": record["initial_fingerprint"],
                "fingerprint": record["final_fingerprint"],
            }
            fits[arm][str(int(seed))] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(PROTOCOL),
        "arms": list(ARMS),
        "train_seeds": list(seeds_tuple),
        "num_train_examples": int(num_train_examples or 0),
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "total_params": int(read_action.TOTAL_PARAMS),
        "dataset_hashes": dataset_hashes,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_frozen(root: Path, arm: str) -> Dict[int, Dict[str, jax.Array]]:
    """Load and strictly verify frozen J346 checkpoints for ``arm``."""
    arm = _validate_arm(arm)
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
    if manifest.get("arms") != list(ARMS):
        raise ValueError(f"Arms mismatch in manifest; expected {list(ARMS)}")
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

    d_hashes = manifest.get("dataset_hashes", {})
    if not isinstance(d_hashes.get(arm), str) or len(d_hashes[arm]) != 64:
        raise ValueError(f"Invalid or missing dataset_hashes[{arm!r}] in manifest")

    sensor_world = _import_sensor_world()
    obs, lengths, actions, packets = _validate_dataset_arrays(
        *sensor_world.training_data(seeds=TRAIN_SEEDS, shuffled=(arm == "shuffled"))
    )
    if int(obs.shape[0]) != manifest.get("num_train_examples"):
        raise ValueError("num_train_examples mismatch against reconstructed dataset")
    if d_hashes[arm] != dataset_hash(obs, lengths, actions, packets):
        raise ValueError(f"Dataset hash mismatch for arm {arm!r}")

    expected_updates = int(DEFAULT_EPOCHS) * (int(obs.shape[0]) // int(DEFAULT_BATCH_SIZE))
    ckpts = manifest.get("checkpoints", {}).get(arm, {})
    fits = manifest.get("fits", {}).get(arm, {})
    expected_keys = {str(s) for s in FIT_SEEDS}
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(
            f"Checkpoint/fit keys mismatch for arm {arm!r}; expected {sorted(expected_keys)}"
        )

    loaded: Dict[int, Dict[str, jax.Array]] = {}
    for seed in FIT_SEEDS:
        key = str(seed)
        entry = ckpts[key]
        fit = fits[key]
        if entry.get("fit_seed") != seed or fit.get("fit_seed") != seed:
            raise ValueError("Fit identity mismatch")
        expected_file = _ckpt_filename(arm, seed)
        if entry.get("path") != expected_file:
            raise ValueError(f"Unexpected checkpoint filename for seed {seed}")
        ckpt_path = root / expected_file
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

        init_params = memory_fit.init_memory_params(seed)
        init_fp = read_action.param_fingerprint(init_params)
        if entry.get("initial_fingerprint") != init_fp or fit.get("initial_fingerprint") != init_fp:
            raise ValueError(f"Initial fingerprint mismatch for arm={arm!r} seed={seed}")

        params = _load_params_npz(ckpt_path)
        fp = read_action.param_fingerprint(params)
        if fp != entry.get("fingerprint") or fp != fit.get("final_fingerprint"):
            raise ValueError(f"Final fingerprint mismatch for arm={arm!r} seed={seed}")
        if not fit.get("frozen_rows_byte_equal") or not memory_fit.verify_frozen_rows_byte_equal(
            init_params, params
        ):
            raise ValueError(f"Frozen comparison rows corrupted for arm={arm!r} seed={seed}")
        if fit.get("finite_loss") is not True:
            raise ValueError(f"Manifest does not confirm finite loss for arm={arm!r} seed={seed}")
        if fit.get("update_count") != expected_updates:
            raise ValueError(
                f"update_count mismatch for arm={arm!r} seed={seed}: "
                f"{fit.get('update_count')} != {expected_updates}"
            )
        history = fit.get("history", [])
        if len(history) != DEFAULT_EPOCHS:
            raise ValueError(f"Epoch history length mismatch for arm={arm!r} seed={seed}")
        for epoch, row in enumerate(history):
            if row.get("epoch") != epoch:
                raise ValueError("Epoch mismatch")
            if not math.isfinite(float(row.get("bce_loss", float("nan")))):
                raise ValueError(f"Non-finite bce_loss in manifest for arm={arm!r} seed={seed}")

        loaded[int(seed)] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J346-sensor-fit CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("fit", help="Run observed and shuffled fits")
    fit_parser.add_argument(
        "root",
        type=Path,
        help="Output directory for frozen J346 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    if args.command == "fit":
        run_fit(args.root)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
