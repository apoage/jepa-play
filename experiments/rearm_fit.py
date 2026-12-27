"""J374-rearm-fit: Learn recurrent memory-rearming routing in the J360 core.

Freezes the entire 15,727-entry J360 ``read_action`` construction except the
32-element FP32 slice ``theta = w1[30, 78:]``.

Arms:
  - ``connected``: all 32 entries of ``w1[30, 78:]`` are trainable.
  - ``blind``: effective row index 16 (``STATE_TIMING``) is clamped to ``0.0``
    at initialization and after every optimizer step.

CLI (refuses overwrite):
    python -m experiments.rearm_fit --out NEW_DIR
"""

from __future__ import annotations

import argparse
import hashlib
from functools import cache
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import echo_circuit
from experiments import echo_rearm
from jepa_play import read_action

EXPERIMENT_ID: str = "J374-rearm-fit"
ARMS: Tuple[str, ...] = ("connected", "blind")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(374000, 374032))
TRAIN_SCHEDULES: Tuple[Tuple[int, int], ...] = ((1, 3), (3, 1), (2, 2))
BINARY_PAIRS: Tuple[Tuple[int, int, int, int], ...] = echo_rearm.BINARY_PAIRS
FIT_SEEDS: Tuple[int, ...] = (2701, 2702, 2703)
DEV_SEEDS: Tuple[int, ...] = echo_rearm.DEV_SEEDS

DEFAULT_EPOCHS: int = 20
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 0.02

HIDDEN_FLAG_ROW: int = echo_circuit.HIDDEN_FLAG  # 30
STATE_OFFSET: int = echo_circuit.STATE_OFFSET  # 78
FLAG_INDEX: int = echo_circuit.STATE_FLAG  # 14
TIMING_INDEX: int = echo_circuit.STATE_TIMING  # 16
THETA_SIZE: int = read_action.STATE_DIM  # 32
UNROLL_STEPS: int = 8

INIT_STD: float = 0.02
INIT_FLAG_OFFSET: float = 0.5
PERM_SEED_OFFSET: int = 10000

PROTOCOL: Dict[str, Any] = {
    "obs_dim": int(read_action.OBS_DIM),
    "state_dim": int(read_action.STATE_DIM),
    "num_actions": int(read_action.NUM_ACTIONS),
    "unroll_steps": UNROLL_STEPS,
    "trainable_slice": f"w1[{HIDDEN_FLAG_ROW},{STATE_OFFSET}:]",
    "theta_size": THETA_SIZE,
    "flag_index": FLAG_INDEX,
    "timing_index": TIMING_INDEX,
    "init_std": INIT_STD,
    "init_flag_offset": INIT_FLAG_OFFSET,
    "blind_clamp_index": TIMING_INDEX,
    "blind_clamp_value": 0.0,
    "arms": list(ARMS),
    "schedules": [list(s) for s in TRAIN_SCHEDULES],
    "optimizer": "adam",
    "lr": DEFAULT_LR,
    "batch_size": DEFAULT_BATCH_SIZE,
    "epochs": DEFAULT_EPOCHS,
    "perm_seed_offset": PERM_SEED_OFFSET,
    "loss": "equal_mean_sigmoid_bce_echo_logits_1_2",
    "reset_between_requests": False,
    "observe_both_echoes_on_error": True,
    "last_iterate_only": True,
    "matmul_precision": "highest",
}


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        if path.is_file() or any(path.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")


def _entry_key(arm: str, fit_seed: int) -> str:
    return f"{arm}-{int(fit_seed)}"


def _ckpt_filename(arm: str, fit_seed: int) -> str:
    return f"rearm_{arm}_s{int(fit_seed)}.npz"


def _validate_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    return arm


def _validate_theta(theta: np.ndarray, *, arm: Optional[str] = None) -> np.ndarray:
    arr = np.asarray(theta)
    if arr.dtype != np.float32:
        raise ValueError(f"Expected theta dtype float32, got {arr.dtype}")
    if arr.shape != (THETA_SIZE,):
        raise ValueError(f"Expected theta shape ({THETA_SIZE},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("theta contains non-finite values")
    if arm == "blind" and float(arr[TIMING_INDEX]) != 0.0:
        raise ValueError(
            f"Blind arm requires theta[{TIMING_INDEX}] == 0.0, got {arr[TIMING_INDEX]}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def theta_fingerprint(theta: np.ndarray) -> str:
    """Deterministic SHA-256 fingerprint over a raw FP32 ``theta`` vector."""
    arr = _validate_theta(theta)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def config_fingerprint(
    *,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    schedules: Sequence[Tuple[int, int]] = TRAIN_SCHEDULES,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> str:
    """Deterministic SHA-256 fingerprint of the training configuration."""
    payload = {
        "experiment": EXPERIMENT_ID,
        "protocol": PROTOCOL,
        "train_seeds": [int(s) for s in train_seeds],
        "schedules": [[int(d1), int(d2)] for d1, d2 in schedules],
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def epoch_permutations(fit_seed: int, epochs: int, num_examples: int) -> List[np.ndarray]:
    """Return consecutive epoch permutations from ``default_rng(fit_seed + 10000)``."""
    rng = np.random.default_rng(int(fit_seed) + PERM_SEED_OFFSET)
    return [rng.permutation(int(num_examples)) for _ in range(int(epochs))]


def schedule_fingerprint(fit_seed: int, epochs: int, num_examples: int) -> str:
    """Deterministic SHA-256 fingerprint over epoch permutation order."""
    hasher = hashlib.sha256()
    for perm in epoch_permutations(fit_seed, epochs, num_examples):
        hasher.update(np.ascontiguousarray(perm, dtype=np.int64).tobytes())
    return hasher.hexdigest()


def initial_theta(fit_seed: int, arm: str) -> np.ndarray:
    """Return initial FP32 ``theta`` vector for ``(fit_seed, arm)``."""
    _validate_arm(arm)
    rng = np.random.default_rng(int(fit_seed))
    theta = rng.normal(0.0, INIT_STD, THETA_SIZE).astype(np.float32)
    theta[FLAG_INDEX] = np.float32(theta[FLAG_INDEX] + np.float32(INIT_FLAG_OFFSET))
    if arm == "blind":
        theta[TIMING_INDEX] = np.float32(0.0)
    return _validate_theta(theta, arm=arm)


def assemble_params(
    theta: jax.Array | np.ndarray,
    *,
    arm: str = "connected",
    base_params: Optional[Mapping[str, jax.Array]] = None,
) -> Dict[str, jax.Array]:
    """Insert ``theta`` into ``w1[30, 78:]`` of the J360 parameters."""
    _validate_arm(arm)
    base = dict(echo_circuit.build(disconnected=False) if base_params is None else base_params)
    th = jnp.asarray(theta, dtype=jnp.float32)
    if arm == "blind":
        th = th.at[TIMING_INDEX].set(jnp.float32(0.0))
    w1 = base["w1"].at[HIDDEN_FLAG_ROW, STATE_OFFSET:].set(th)
    params = dict(base)
    params["w1"] = w1
    return params


def verify_frozen_constants_byte_equal(
    base_params: Mapping[str, Any],
    candidate_params: Mapping[str, Any],
) -> bool:
    """Return True iff every entry outside ``w1[30, 78:]`` is byte-equal in FP32."""
    if set(base_params.keys()) != set(candidate_params.keys()):
        return False
    for key in base_params:
        a = np.asarray(base_params[key])
        b = np.asarray(candidate_params[key])
        if a.dtype != np.float32 or b.dtype != np.float32 or a.shape != b.shape:
            return False
        if key == "w1":
            mask = np.ones(a.shape, dtype=bool)
            mask[HIDDEN_FLAG_ROW, STATE_OFFSET:] = False
            if not np.array_equal(a[mask].view(np.uint32), b[mask].view(np.uint32)):
                return False
        else:
            if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
                return False
    return True


def _save_theta_npz(path: Path, theta: np.ndarray, *, arm: Optional[str] = None) -> None:
    arr = _validate_theta(theta, arm=arm)
    np.savez(path, theta=arr)


def _load_theta_npz(path: Path, *, arm: Optional[str] = None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"theta"}:
            raise ValueError(
                f"Expected checkpoint keys ['theta'], got {sorted(archive.files)}"
            )
        raw = archive["theta"]
    return _validate_theta(raw, arm=arm)


def _target_action(order: int, goal: int) -> int:
    return echo_rearm._target_action(order, goal)


def build_dataset(
    seeds: Sequence[int] = TRAIN_SEEDS,
    schedules: Sequence[Tuple[int, int]] = TRAIN_SCHEDULES,
    *,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Dict[str, np.ndarray]:
    """Build canonical ``(seed, schedule, o1, g1, o2, g2)`` training dataset."""
    ew = echo_world if echo_world is not None else echo_rearm._load_echo_world()
    be = branch_env if branch_env is not None else echo_rearm._load_branch_env()

    obs_list: List[np.ndarray] = []
    echo_list: List[Tuple[int, int]] = []
    target_list: List[np.ndarray] = []
    meta_list: List[Tuple[int, int, int, int, int, int, int]] = []

    for s in seeds:
        for d1, d2 in schedules:
            for o1, g1, o2, g2 in BINARY_PAIRS:
                f1, f2 = echo_rearm._build_pair_frames(
                    int(s), int(d1), int(d2), o1, g1, o2, g2,
                    echo_world=ew, branch_env=be,
                )
                l1 = int(f1.shape[0])
                l2 = int(f2.shape[0])
                if l1 + l2 != UNROLL_STEPS:
                    raise ValueError(
                        f"Expected {UNROLL_STEPS}-step pair for schedule {(d1, d2)}, "
                        f"got {l1} + {l2} = {l1 + l2}"
                    )
                seq = np.concatenate([f1, f2], axis=0).astype(np.float32, copy=False)
                t1 = _target_action(o1, g1)
                t2 = _target_action(o2, g2)
                targets = np.array(
                    [
                        [1.0 if t1 == 1 else 0.0, 1.0 if t1 == 2 else 0.0],
                        [1.0 if t2 == 1 else 0.0, 1.0 if t2 == 2 else 0.0],
                    ],
                    dtype=np.float32,
                )
                obs_list.append(seq)
                echo_list.append((l1 - 1, l1 + l2 - 1))
                target_list.append(targets)
                meta_list.append((int(s), int(d1), int(d2), int(o1), int(g1), int(o2), int(g2)))

    if not obs_list:
        raise ValueError("Dataset is empty")

    return {
        "obs": np.stack(obs_list, axis=0).astype(np.float32, copy=False),
        "echo_steps": np.asarray(echo_list, dtype=np.int32),
        "targets": np.stack(target_list, axis=0).astype(np.float32, copy=False),
        "meta": np.asarray(meta_list, dtype=np.int32),
    }


def dataset_hash(data: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 fingerprint over the canonical dataset arrays."""
    hasher = hashlib.sha256()
    for key in ("obs", "echo_steps", "targets", "meta"):
        arr = np.ascontiguousarray(data[key])
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def compute_echo_bce_loss(
    params: Mapping[str, jax.Array],
    obs_b: jax.Array,
    echo_steps_b: jax.Array,
    targets_b: jax.Array,
) -> jax.Array:
    """Equal mean sigmoid BCE on inspection logits ``1, 2`` at both echo steps.

    Runs the full 8-step unroll from ``h0`` with no reset and observes both
    echoes even on errors. No loss is applied to any other step.
    """
    # obs_b: (B, 8, 78), echo_steps_b: (B, 2), targets_b: (B, 2, 2)
    batch_size = obs_b.shape[0]
    h0 = jnp.broadcast_to(params["h0"], (batch_size, params["h0"].shape[0]))
    vmap_step = jax.vmap(lambda obs, st: read_action.step(params, obs, st), in_axes=(0, 0))

    def _scan_body(state: jax.Array, obs_t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        out = vmap_step(obs_t, state)
        return out.state, out.logits

    # Transpose to (T, B, OBS_DIM) for scan
    _, logits_tb = jax.lax.scan(_scan_body, h0, jnp.swapaxes(obs_b, 0, 1))
    logits_bt = jnp.swapaxes(logits_tb, 0, 1)  # (B, T, 7)

    batch_idx = jnp.arange(batch_size)[:, None]
    echo_logits = logits_bt[batch_idx, echo_steps_b, 1:3]  # (B, 2, 2)
    bce = optax.sigmoid_binary_cross_entropy(echo_logits, targets_b)
    return jnp.mean(bce)


def _fit_single_arm_seed(
    *,
    arm: str,
    fit_seed: int,
    data: Mapping[str, np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    _validate_arm(arm)
    obs = data["obs"]
    echo_steps = data["echo_steps"]
    targets = data["targets"]
    num_examples = int(obs.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size

    base_params = echo_circuit.build(disconnected=False)
    init_theta = initial_theta(int(fit_seed), arm)
    init_theta_fp = theta_fingerprint(init_theta)
    init_params = assemble_params(init_theta, arm=arm, base_params=base_params)
    read_action.validate_params(init_params)
    if not verify_frozen_constants_byte_equal(base_params, init_params):
        raise RuntimeError(
            f"Initial params modified frozen constants for arm={arm} seed={fit_seed}"
        )
    init_fp = read_action.param_fingerprint(init_params)

    theta = jnp.asarray(init_theta, dtype=jnp.float32)
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(theta)

    def _loss_fn(th, obs_b, echo_b, tgt_b):
        with jax.default_matmul_precision("highest"):
            p = assemble_params(th, arm=arm, base_params=base_params)
            return compute_echo_bce_loss(p, obs_b, echo_b, tgt_b)

    @jax.jit
    def _train_step(th, state, obs_b, echo_b, tgt_b):
        loss, grad = jax.value_and_grad(_loss_fn)(th, obs_b, echo_b, tgt_b)
        updates, new_state = optimizer.update(grad, state, th)
        new_th = optax.apply_updates(th, updates)
        if arm == "blind":
            new_th = new_th.at[TIMING_INDEX].set(jnp.float32(0.0))
        return new_th, new_state, loss

    perms = epoch_permutations(int(fit_seed), int(epochs), num_examples)
    sched_fp = schedule_fingerprint(int(fit_seed), int(epochs), num_examples)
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
                jnp.asarray(echo_steps[sl], dtype=jnp.int32),
                jnp.asarray(targets[sl], dtype=jnp.float32),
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

    final_theta = _validate_theta(np.asarray(theta, dtype=np.float32), arm=arm)
    final_theta_fp = theta_fingerprint(final_theta)
    final_params = assemble_params(final_theta, arm=arm, base_params=base_params)
    read_action.validate_params(final_params)
    if not verify_frozen_constants_byte_equal(base_params, final_params):
        raise RuntimeError(
            f"Frozen constants changed during fit for arm={arm} seed={fit_seed}"
        )
    final_fp = read_action.param_fingerprint(final_params)

    record: Dict[str, Any] = {
        "arm": arm,
        "fit_seed": int(fit_seed),
        "schedule_fingerprint": sched_fp,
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
    return final_theta, record


def run_fit(
    out: Path | str,
    *,
    arms: Sequence[str] = ARMS,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    schedules: Sequence[Tuple[int, int]] = TRAIN_SCHEDULES,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Dict[str, Any]:
    """Run all J374 rearm fits and write frozen checkpoints and ``manifest.json``."""
    out_dir = Path(out)
    _refuse_overwrite(out_dir)

    arms_tuple = tuple(_validate_arm(str(a)) for a in arms)
    seeds_tuple = tuple(int(s) for s in train_seeds)
    sched_tuple = tuple((int(d1), int(d2)) for d1, d2 in schedules)
    fit_seeds_tuple = tuple(int(s) for s in fit_seeds)

    data = build_dataset(
        seeds_tuple, sched_tuple, echo_world=echo_world, branch_env=branch_env
    )
    d_hash = dataset_hash(data)
    cfg_fp = config_fingerprint(
        train_seeds=seeds_tuple,
        schedules=sched_tuple,
        fit_seeds=fit_seeds_tuple,
        epochs=int(epochs),
        batch_size=int(batch_size),
        lr=float(lr),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for arm in arms_tuple:
        for seed in fit_seeds_tuple:
            final_theta, record = _fit_single_arm_seed(
                arm=arm,
                fit_seed=seed,
                data=data,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
            )
            key = _entry_key(arm, seed)
            filename = _ckpt_filename(arm, seed)
            _save_theta_npz(out_dir / filename, final_theta, arm=arm)
            checkpoints[key] = {
                "arm": arm,
                "fit_seed": int(seed),
                "path": filename,
                "schedule_fingerprint": record["schedule_fingerprint"],
                "initial_theta_fingerprint": record["initial_theta_fingerprint"],
                "theta_fingerprint": record["final_theta_fingerprint"],
                "initial_fingerprint": record["initial_fingerprint"],
                "fingerprint": record["final_fingerprint"],
            }
            fits[key] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(PROTOCOL),
        "config_fingerprint": cfg_fp,
        "arms": list(arms_tuple),
        "train_seeds": list(seeds_tuple),
        "schedules": [list(s) for s in sched_tuple],
        "fit_seeds": list(fit_seeds_tuple),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "num_train_examples": int(data["obs"].shape[0]),
        "total_params": int(read_action.TOTAL_PARAMS),
        "theta_size": THETA_SIZE,
        "dataset_hash": d_hash,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


@cache
def _canonical_dataset_hash() -> str:
    """Rebuild the fixed training set once per evaluation process."""
    return dataset_hash(build_dataset())


def load_frozen(
    root: Path | str,
    arm: str,
    seed: int,
    *,
    initial: bool = False,
) -> Dict[str, jax.Array]:
    """Load and strictly verify a frozen (or initial) J374 parameter dict."""
    _validate_arm(arm)
    seed_i = int(seed)
    root_path = Path(root)
    manifest_path = root_path / "manifest.json"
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
        raise ValueError(f"arms mismatch; expected {list(ARMS)}")
    if manifest.get("train_seeds") != list(TRAIN_SEEDS):
        raise ValueError("train_seeds mismatch in manifest")
    if manifest.get("schedules") != [list(s) for s in TRAIN_SCHEDULES]:
        raise ValueError("schedules mismatch in manifest")
    if manifest.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError(f"fit_seeds mismatch; expected {list(FIT_SEEDS)}")
    if (
        manifest.get("epochs") != DEFAULT_EPOCHS
        or manifest.get("batch_size") != DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(DEFAULT_LR)
    ):
        raise ValueError("Training schedule mismatch in manifest")
    if manifest.get("total_params") != int(read_action.TOTAL_PARAMS):
        raise ValueError("total_params mismatch in manifest")
    if manifest.get("theta_size") != THETA_SIZE:
        raise ValueError("theta_size mismatch in manifest")

    expected_cfg = config_fingerprint()
    if manifest.get("config_fingerprint") != expected_cfg:
        raise ValueError("config_fingerprint mismatch in manifest")

    d_hash = manifest.get("dataset_hash")
    if d_hash != _canonical_dataset_hash():
        raise ValueError("Invalid or missing dataset_hash in manifest")

    num_examples = int(manifest.get("num_train_examples", -1))
    expected_num = len(TRAIN_SEEDS) * len(TRAIN_SCHEDULES) * len(BINARY_PAIRS)
    if num_examples != expected_num:
        raise ValueError(
            f"num_train_examples mismatch: {num_examples} != {expected_num}"
        )

    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    expected_keys = {_entry_key(a, s) for a in ARMS for s in FIT_SEEDS}
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(
            f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}"
        )

    key = _entry_key(arm, seed_i)
    if key not in expected_keys:
        raise ValueError(f"Unknown (arm, seed) pair: ({arm!r}, {seed_i})")

    entry = ckpts[key]
    fit = fits[key]
    if (
        entry.get("arm") != arm
        or fit.get("arm") != arm
        or entry.get("fit_seed") != seed_i
        or fit.get("fit_seed") != seed_i
    ):
        raise ValueError(f"Fit identity mismatch for {key}")

    expected_sched = schedule_fingerprint(seed_i, DEFAULT_EPOCHS, num_examples)
    if (
        entry.get("schedule_fingerprint") != expected_sched
        or fit.get("schedule_fingerprint") != expected_sched
    ):
        raise ValueError(f"schedule_fingerprint mismatch for {key}")

    base_params = echo_circuit.build(disconnected=False)
    init_theta = initial_theta(seed_i, arm)
    init_theta_fp = theta_fingerprint(init_theta)
    if (
        entry.get("initial_theta_fingerprint") != init_theta_fp
        or fit.get("initial_theta_fingerprint") != init_theta_fp
    ):
        raise ValueError(f"Initial theta fingerprint mismatch for {key}")

    init_params = assemble_params(init_theta, arm=arm, base_params=base_params)
    read_action.validate_params(init_params)
    init_fp = read_action.param_fingerprint(init_params)
    if (
        entry.get("initial_fingerprint") != init_fp
        or fit.get("initial_fingerprint") != init_fp
    ):
        raise ValueError(f"Initial fingerprint mismatch for {key}")

    if initial:
        return init_params

    expected_file = _ckpt_filename(arm, seed_i)
    if entry.get("path") != expected_file:
        raise ValueError(f"Unexpected checkpoint filename for {key}")
    ckpt_path = root_path / expected_file
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

    theta = _load_theta_npz(ckpt_path, arm=arm)
    t_fp = theta_fingerprint(theta)
    if (
        t_fp != entry.get("theta_fingerprint")
        or t_fp != fit.get("final_theta_fingerprint")
    ):
        raise ValueError(f"Final theta fingerprint mismatch for {key}")

    params = assemble_params(theta, arm=arm, base_params=base_params)
    read_action.validate_params(params)
    fp = read_action.param_fingerprint(params)
    if fp != entry.get("fingerprint") or fp != fit.get("final_fingerprint"):
        raise ValueError(f"Final fingerprint mismatch for {key}")

    if not fit.get("frozen_constants_byte_equal") or not verify_frozen_constants_byte_equal(
        base_params, params
    ):
        raise ValueError(f"Frozen constants corrupted for {key}")
    if fit.get("finite_loss") is not True:
        raise ValueError(f"Manifest does not confirm finite loss for {key}")
    if fit.get("finite_updates") is not True:
        raise ValueError(f"Manifest does not confirm finite updates for {key}")

    expected_updates = int(DEFAULT_EPOCHS) * (num_examples // int(DEFAULT_BATCH_SIZE))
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

    return params


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for frozen J374 checkpoints and manifest",
    )
    args = parser.parse_args(argv)
    run_fit(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
