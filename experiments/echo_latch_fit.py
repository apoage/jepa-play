"""J366-latch-fit: Learned first-side latch and timing-aggregation fit in J360 core.

Starts from ``experiments.echo_circuit.build(disconnected=False)`` (with only
``w1[30, 78 + 14]`` zeroed when ``disconnected=True``) and optimizes only the
293-element FP32 parameter vector ``theta`` via lazy ``experiments.echo_latch``
(``initial``, ``assemble``, and ``verify_frozen``):
    - ``theta[:260]``: J362 plastic slots
      (``wh[16, 60:88]``, ``bh[16]``, ``wa``, ``ba``, ``read_w``, ``read_b``)
    - ``theta[260:293]``: latch side candidate and update gate slots
      (``wh[15, :30]``, ``bh[15]``, ``wz[15, 30]``, ``bz[15]``)

All other parameters (including ``h0`` and the temporal comparison rows) remain
frozen bytewise. No weight decay, no action masks, no teacher actions, no
rebalancing or checkpoint selection.

API:
    - ``theta_fingerprint(theta) -> str``
    - ``verify_frozen_constants_byte_equal(base_params, candidate_params) -> bool``
    - ``run_fit(root, *, arms=ARMS, train_seeds=TRAIN_SEEDS, fit_seeds=FIT_SEEDS, ...) -> dict[str, Any]``
    - ``load_frozen(root) -> dict[tuple[str, int], dict[str, jax.Array]]``

CLI (fit only, refuses overwrite):
    python -m experiments.echo_latch_fit fit ROOT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import echo_circuit
from experiments import echo_fit
from experiments import fit_control as j265
from experiments import sensor_fit as j346
from jepa_play import read_action

EXPERIMENT_ID: str = "J366-latch-fit"
ARMS: Tuple[str, ...] = ("connected", "disconnected")
TRAIN_SEEDS: Tuple[int, ...] = echo_fit.TRAIN_SEEDS
TRAIN_DELAYS: Tuple[int, ...] = echo_fit.TRAIN_DELAYS
TRAIN_ORDERS: Tuple[int, ...] = echo_fit.TRAIN_ORDERS
TRAIN_GOALS: Tuple[int, ...] = echo_fit.TRAIN_GOALS
FIT_SEEDS: Tuple[int, ...] = echo_fit.FIT_SEEDS
DEFAULT_EPOCHS: int = echo_fit.DEFAULT_EPOCHS
DEFAULT_BATCH_SIZE: int = echo_fit.DEFAULT_BATCH_SIZE
DEFAULT_LR: float = echo_fit.DEFAULT_LR
THETA_SIZE: int = 293
MAX_STEPS: int = echo_fit.MAX_STEPS
FLAG_TO_GATE_COL: int = 78 + 14

TRAINABLE_SLICES: Tuple[str, ...] = (
    "wh[16,60:88]",
    "bh[16]",
    "wa",
    "ba",
    "read_w",
    "read_b",
    "wh[15,:30]",
    "bh[15]",
    "wz[15,30]",
    "bz[15]",
)

PROTOCOL: Dict[str, Any] = {
    "obs_dim": int(read_action.OBS_DIM),
    "state_dim": int(read_action.STATE_DIM),
    "num_actions": int(read_action.NUM_ACTIONS),
    "max_steps": MAX_STEPS,
    "delays": list(TRAIN_DELAYS),
    "orders": list(TRAIN_ORDERS),
    "goals": list(TRAIN_GOALS),
    "arms": list(ARMS),
    "theta_size": THETA_SIZE,
    "trainable_slices": list(TRAINABLE_SLICES),
    "disconnected_ablation": "w1[30,92]=0",
    "optimizer": "adam",
    "weight_decay": 0.0,
    "loss": "masked_sigmoid_bce_sum_over_valid_executed_steps",
    "h0_clipped": False,
    "matmul_precision": "highest",
    "feedback_to_core": False,
}

_FROZEN_FULL_KEYS: Tuple[str, ...] = ("w1", "b1", "h0")


def _import_echo_world():
    """Lazy import of J354 ``experiments.echo_world``."""
    from experiments import echo_world

    return echo_world


def _import_echo_latch():
    """Lazy import of J365 ``experiments.echo_latch``."""
    from experiments import echo_latch

    return echo_latch


def _entry_key(arm: str, fit_seed: int) -> str:
    return f"{arm}-{int(fit_seed)}"


def _ckpt_filename(arm: str, fit_seed: int) -> str:
    return f"latch_{arm}_s{int(fit_seed)}.npz"


def _expected_base_params(disconnected: bool) -> Dict[str, jax.Array]:
    """Return J360 connected base params, optionally zeroing only w1[30, 78+14]."""
    base = dict(echo_circuit.build(disconnected=False))
    if disconnected:
        base["w1"] = base["w1"].at[30, FLAG_TO_GATE_COL].set(jnp.float32(0.0))
    return base


def _validate_theta(theta: np.ndarray) -> np.ndarray:
    arr = np.asarray(theta)
    if arr.dtype != np.float32:
        raise ValueError(f"Expected theta dtype float32, got {arr.dtype}")
    if arr.shape != (THETA_SIZE,):
        raise ValueError(f"Expected theta shape ({THETA_SIZE},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("theta contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float32)


def theta_fingerprint(theta: np.ndarray) -> str:
    """Deterministic SHA-256 fingerprint over a raw FP32 ``theta`` vector."""
    arr = _validate_theta(theta)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def verify_frozen_constants_byte_equal(
    base_params: Mapping[str, Any],
    candidate_params: Mapping[str, Any],
) -> bool:
    """Return True iff every non-trainable entry is byte-equal in FP32."""
    for key in _FROZEN_FULL_KEYS:
        a = np.asarray(base_params[key])
        b = np.asarray(candidate_params[key])
        if a.dtype != np.float32 or b.dtype != np.float32 or a.shape != b.shape:
            return False
        if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
            return False

    # wh: all entries except wh[16, 60:88] and wh[15, :30]
    wh_a = np.asarray(base_params["wh"])
    wh_b = np.asarray(candidate_params["wh"])
    if wh_a.dtype != np.float32 or wh_b.dtype != np.float32 or wh_a.shape != wh_b.shape:
        return False
    wh_mask = np.ones(wh_a.shape, dtype=bool)
    wh_mask[16, 60:88] = False
    wh_mask[15, :30] = False
    if not np.array_equal(wh_a[wh_mask].view(np.uint32), wh_b[wh_mask].view(np.uint32)):
        return False

    # bh: all entries except bh[16] and bh[15]
    bh_a = np.asarray(base_params["bh"])
    bh_b = np.asarray(candidate_params["bh"])
    if bh_a.dtype != np.float32 or bh_b.dtype != np.float32 or bh_a.shape != bh_b.shape:
        return False
    bh_mask = np.ones(bh_a.shape, dtype=bool)
    bh_mask[16] = False
    bh_mask[15] = False
    if not np.array_equal(bh_a[bh_mask].view(np.uint32), bh_b[bh_mask].view(np.uint32)):
        return False

    # wz: all entries except wz[15, 30]
    wz_a = np.asarray(base_params["wz"])
    wz_b = np.asarray(candidate_params["wz"])
    if wz_a.dtype != np.float32 or wz_b.dtype != np.float32 or wz_a.shape != wz_b.shape:
        return False
    wz_mask = np.ones(wz_a.shape, dtype=bool)
    wz_mask[15, 30] = False
    if not np.array_equal(wz_a[wz_mask].view(np.uint32), wz_b[wz_mask].view(np.uint32)):
        return False

    # bz: all entries except bz[15]
    bz_a = np.asarray(base_params["bz"])
    bz_b = np.asarray(candidate_params["bz"])
    if bz_a.dtype != np.float32 or bz_b.dtype != np.float32 or bz_a.shape != bz_b.shape:
        return False
    bz_mask = np.ones(bz_a.shape, dtype=bool)
    bz_mask[15] = False
    if not np.array_equal(bz_a[bz_mask].view(np.uint32), bz_b[bz_mask].view(np.uint32)):
        return False

    return True


def _save_theta_npz(path: Path, theta: np.ndarray) -> None:
    arr = _validate_theta(theta)
    np.savez(path, theta=arr)


def _load_theta_npz(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"theta"}:
            raise ValueError(
                f"Expected checkpoint keys ['theta'], got {sorted(archive.files)}"
            )
        raw = archive["theta"]
    return _validate_theta(raw)


def _fit_single_arm_seed(
    *,
    arm: str,
    fit_seed: int,
    obs: np.ndarray,
    actions: np.ndarray,
    packets: np.ndarray,
    valid: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    initial_fn: Optional[Callable[[int], np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, jax.Array], Dict[str, Any]]:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}")
    num_examples = int(obs.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size
    disconnected = arm == "disconnected"

    echo_latch = _import_echo_latch()
    init_fn = echo_latch.initial if initial_fn is None else initial_fn
    base_params = _expected_base_params(disconnected=disconnected)

    init_theta = _validate_theta(init_fn(int(fit_seed)))
    init_theta_fp = theta_fingerprint(init_theta)
    init_params = echo_latch.assemble(init_theta, disconnected=disconnected)
    read_action.validate_params(init_params)
    if not echo_latch.verify_frozen(init_params, disconnected=disconnected) or not (
        verify_frozen_constants_byte_equal(base_params, init_params)
    ):
        raise RuntimeError(
            f"Initial assembled params modified frozen constants for arm={arm} seed={fit_seed}"
        )
    init_fp = read_action.param_fingerprint(init_params)

    theta = jnp.asarray(init_theta, dtype=jnp.float32)
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(theta)

    def _loss_fn(th, obs_b, act_b, pkt_b, val_b):
        with jax.default_matmul_precision("highest"):
            p = echo_latch.assemble(th, disconnected=disconnected)
            loss, _ = echo_fit.compute_bce_loss(p, obs_b, act_b, pkt_b, val_b)
        return loss

    @jax.jit
    def _train_step(th, state, obs_b, act_b, pkt_b, val_b):
        loss, grad = jax.value_and_grad(_loss_fn)(th, obs_b, act_b, pkt_b, val_b)
        updates, new_state = optimizer.update(grad, state, th)
        new_th = optax.apply_updates(th, updates)
        return new_th, new_state, loss

    perms = j265.epoch_shuffles(int(fit_seed), int(epochs), num_examples)
    history: List[Dict[str, float]] = []
    update_count = 0

    for epoch_idx, perm in enumerate(perms):
        ep_loss = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            theta, opt_state, l_val = _train_step(
                theta,
                opt_state,
                jnp.asarray(obs[sl], dtype=jnp.float32),
                jnp.asarray(actions[sl], dtype=jnp.int32),
                jnp.asarray(packets[sl], dtype=jnp.int32),
                jnp.asarray(valid[sl], dtype=bool),
            )
            l_float = float(l_val)
            if not math.isfinite(l_float):
                raise RuntimeError(
                    f"Non-finite loss {l_float} at arm={arm} epoch={epoch_idx} "
                    f"batch={b} seed={fit_seed}"
                )
            if not bool(jnp.all(jnp.isfinite(theta))):
                raise RuntimeError(
                    f"Non-finite theta update at arm={arm} epoch={epoch_idx} "
                    f"batch={b} seed={fit_seed}"
                )
            ep_loss += l_float
            update_count += 1
        history.append(
            {"epoch": float(epoch_idx), "bce_loss": ep_loss / batches_per_epoch}
        )

    final_theta = _validate_theta(np.asarray(theta, dtype=np.float32))
    final_theta_fp = theta_fingerprint(final_theta)
    final_params = echo_latch.assemble(final_theta, disconnected=disconnected)
    read_action.validate_params(final_params)
    if not echo_latch.verify_frozen(final_params, disconnected=disconnected) or not (
        verify_frozen_constants_byte_equal(base_params, final_params)
    ):
        raise RuntimeError(
            f"Frozen constants changed during fit for arm={arm} seed={fit_seed}"
        )
    final_fp = read_action.param_fingerprint(final_params)

    record: Dict[str, Any] = {
        "arm": arm,
        "fit_seed": int(fit_seed),
        "initial_theta_fingerprint": init_theta_fp,
        "final_theta_fingerprint": final_theta_fp,
        "initial_fingerprint": init_fp,
        "final_fingerprint": final_fp,
        "frozen_constants_byte_equal": True,
        "finite_loss": True,
        "finite_updates": True,
        "update_count": int(update_count),
        "history": history,
    }
    return final_theta, final_params, record


def run_fit(
    root: Path,
    *,
    arms: Sequence[str] = ARMS,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    initial_fn: Optional[Callable[[int], np.ndarray]] = None,
    experiment_id: str = EXPERIMENT_ID,
    protocol: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run J366 latch fits sequentially (connected then disconnected)."""
    root = Path(root)
    j346._refuse_overwrite(root)
    root.mkdir(parents=True, exist_ok=True)

    echo_world = _import_echo_world()
    seeds_tuple = tuple(int(s) for s in train_seeds)
    arms_tuple = tuple(str(a) for a in arms)
    fit_seeds_tuple = tuple(int(s) for s in fit_seeds)
    active_protocol = dict(PROTOCOL if protocol is None else protocol)

    obs, actions, packets, valid = echo_fit._validate_dataset_arrays(
        *echo_world.training_data(seeds=seeds_tuple)
    )
    d_hash = echo_fit.dataset_hash(obs, actions, packets, valid)
    counts = echo_fit.sample_counts(actions, packets, valid)

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for arm in arms_tuple:
        for seed in fit_seeds_tuple:
            final_theta, _, record = _fit_single_arm_seed(
                arm=arm,
                fit_seed=seed,
                obs=obs,
                actions=actions,
                packets=packets,
                valid=valid,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
                initial_fn=initial_fn,
            )
            key = _entry_key(arm, seed)
            filename = _ckpt_filename(arm, seed)
            _save_theta_npz(root / filename, final_theta)
            checkpoints[key] = {
                "arm": arm,
                "fit_seed": seed,
                "path": filename,
                "initial_theta_fingerprint": record["initial_theta_fingerprint"],
                "theta_fingerprint": record["final_theta_fingerprint"],
                "initial_fingerprint": record["initial_fingerprint"],
                "fingerprint": record["final_fingerprint"],
            }
            fits[key] = record

    manifest: Dict[str, Any] = {
        "experiment": str(experiment_id),
        "frozen": True,
        "protocol": active_protocol,
        "arms": list(arms_tuple),
        "train_seeds": list(seeds_tuple),
        "num_train_examples": int(obs.shape[0]),
        "fit_seeds": list(fit_seeds_tuple),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "total_params": int(read_action.TOTAL_PARAMS),
        "theta_size": THETA_SIZE,
        "dataset_hash": d_hash,
        "sample_counts": counts,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_frozen(
    root: Path,
    *,
    initial_fn: Optional[Callable[[int], np.ndarray]] = None,
    experiment_id: str = EXPERIMENT_ID,
    protocol: Optional[Mapping[str, Any]] = None,
) -> Dict[Tuple[str, int], Dict[str, jax.Array]]:
    """Load and strictly verify frozen J366 checkpoints.

    Returns ``dict[(arm, seed), params]`` with arm strings
    ``"connected"``/``"disconnected"`` and integer seeds.
    """
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_protocol = dict(PROTOCOL if protocol is None else protocol)
    if manifest.get("experiment") != str(experiment_id):
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    if manifest.get("protocol") != expected_protocol:
        raise ValueError("Protocol mismatch in manifest")
    if manifest.get("arms") != list(ARMS):
        raise ValueError(f"arms mismatch; expected {list(ARMS)}")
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
    if manifest.get("theta_size") != THETA_SIZE:
        raise ValueError("theta_size mismatch in manifest")

    d_hash = manifest.get("dataset_hash")
    if not isinstance(d_hash, str) or len(d_hash) != 64:
        raise ValueError("Invalid or missing dataset_hash in manifest")

    echo_world = _import_echo_world()
    obs, actions, packets, valid = echo_fit._validate_dataset_arrays(
        *echo_world.training_data(seeds=TRAIN_SEEDS)
    )
    if int(obs.shape[0]) != manifest.get("num_train_examples"):
        raise ValueError("num_train_examples mismatch against reconstructed dataset")
    if d_hash != echo_fit.dataset_hash(obs, actions, packets, valid):
        raise ValueError("Dataset hash mismatch against reconstructed dataset")
    if manifest.get("sample_counts") != echo_fit.sample_counts(actions, packets, valid):
        raise ValueError("sample_counts mismatch against reconstructed dataset")

    expected_updates = int(DEFAULT_EPOCHS) * (int(obs.shape[0]) // int(DEFAULT_BATCH_SIZE))
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    expected_keys = {_entry_key(arm, seed) for arm in ARMS for seed in FIT_SEEDS}
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(
            f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}"
        )

    echo_latch = _import_echo_latch()
    init_fn = echo_latch.initial if initial_fn is None else initial_fn
    loaded: Dict[Tuple[str, int], Dict[str, jax.Array]] = {}
    for arm in ARMS:
        disconnected = arm == "disconnected"
        base_params = _expected_base_params(disconnected=disconnected)
        for seed in FIT_SEEDS:
            key = _entry_key(arm, seed)
            entry = ckpts[key]
            fit = fits[key]
            if (
                entry.get("arm") != arm
                or fit.get("arm") != arm
                or entry.get("fit_seed") != seed
                or fit.get("fit_seed") != seed
            ):
                raise ValueError(f"Fit identity mismatch for {key}")
            expected_file = _ckpt_filename(arm, seed)
            if entry.get("path") != expected_file:
                raise ValueError(f"Unexpected checkpoint filename for {key}")
            ckpt_path = root / expected_file
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

            init_theta = _validate_theta(init_fn(int(seed)))
            init_theta_fp = theta_fingerprint(init_theta)
            if (
                entry.get("initial_theta_fingerprint") != init_theta_fp
                or fit.get("initial_theta_fingerprint") != init_theta_fp
            ):
                raise ValueError(f"Initial theta fingerprint mismatch for {key}")

            init_params = echo_latch.assemble(init_theta, disconnected=disconnected)
            init_fp = read_action.param_fingerprint(init_params)
            if (
                entry.get("initial_fingerprint") != init_fp
                or fit.get("initial_fingerprint") != init_fp
            ):
                raise ValueError(f"Initial fingerprint mismatch for {key}")

            theta = _load_theta_npz(ckpt_path)
            t_fp = theta_fingerprint(theta)
            if (
                t_fp != entry.get("theta_fingerprint")
                or t_fp != fit.get("final_theta_fingerprint")
            ):
                raise ValueError(f"Final theta fingerprint mismatch for {key}")

            params = echo_latch.assemble(theta, disconnected=disconnected)
            read_action.validate_params(params)
            fp = read_action.param_fingerprint(params)
            if fp != entry.get("fingerprint") or fp != fit.get("final_fingerprint"):
                raise ValueError(f"Final fingerprint mismatch for {key}")
            if (
                not fit.get("frozen_constants_byte_equal")
                or not echo_latch.verify_frozen(params, disconnected=disconnected)
                or not verify_frozen_constants_byte_equal(base_params, params)
            ):
                raise ValueError(f"Frozen constants corrupted for {key}")
            if fit.get("finite_loss") is not True:
                raise ValueError(f"Manifest does not confirm finite loss for {key}")
            if fit.get("finite_updates") is not True:
                raise ValueError(f"Manifest does not confirm finite updates for {key}")
            if fit.get("update_count") != expected_updates:
                raise ValueError(
                    f"update_count mismatch for {key}: "
                    f"{fit.get('update_count')} != {expected_updates}"
                )
            history = fit.get("history", [])
            if len(history) != DEFAULT_EPOCHS:
                raise ValueError(f"Epoch history length mismatch for {key}")
            for epoch, row in enumerate(history):
                if row.get("epoch") != epoch:
                    raise ValueError(f"Epoch mismatch for {key}")
                if not math.isfinite(float(row.get("bce_loss", float("nan")))):
                    raise ValueError(f"Non-finite bce_loss in manifest for {key}")

            loaded[(arm, int(seed))] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J366-latch-fit CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("fit", help="Run latch echo fits")
    fit_parser.add_argument(
        "root",
        type=Path,
        help="Output directory for frozen J366 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    if args.command == "fit":
        run_fit(args.root)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
