"""J385-chain-fit: Aligned imitation training for chained two-task BranchEnv episodes.

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller on paired
(E1, E2) episodes from ``experiments.chain_preview.training_batch``.

Arms:
    - ``carry``: starts from ``h0`` once at t=0 and carries state across E1 -> E2.
    - ``restart``: replaces state with ``stop_gradient(h0)`` immediately before E2
      (where ``reset[t]`` is True), using the same MOVED inputs.

Protocol:
    - Fit seeds: (2901, 2902, 2903)
    - Train seed: 384000, n=32 (1,536 pairs)
    - Epochs: 16, batch_size: 64, optax.adam(0.003)
    - Permutations: np.random.default_rng(fit_seed + 10000).permutation(N) per epoch
    - Frozen comparison rows: w1[:64], b1[:64] (7,104 frozen, 8,623 trainable)
    - Precision: FP32 with jax.default_matmul_precision("highest")
    - Clip h0 to [-1.0, 1.0] after each update
    - Final checkpoint only; no scoring while fitting.

No imports from sibling modules at import time (lazy imports for mock testing).

API:
    - ``load_frozen(root: Path, arm: str, seed: int) -> dict[str, jax.Array]``
    - ``run_fit(out_dir: Path, ...) -> dict[str, Any]``
    - CLI: ``python -m experiments.chain_fit --out NEW_DIR``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J385-chain-fit"
ARMS: Tuple[str, ...] = ("carry", "restart")
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
TRAIN_SEED: int = 384000
TRAIN_N: int = 32
DEFAULT_EPOCHS: int = 16
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 0.003
DEFAULT_RNG_OFFSET: int = 10000
H0_CLIP: Tuple[float, float] = (-1.0, 1.0)
OBS_DIM: int = 78
SEQ_LEN: int = 12
TOTAL_PARAMS: int = 15727
FROZEN_PARAMS: int = 7104
TRAINABLE_PARAMS: int = 8623
BATCH_KEYS: Tuple[str, ...] = ("obs", "actions", "valid", "reset", "keys")


def _get_read_action():
    from jepa_play import read_action

    return read_action


def _get_memory_fit():
    from experiments import memory_fit

    return memory_fit


def _get_chain_preview():
    from experiments import chain_preview

    return chain_preview


def epoch_permutations(fit_seed: int, epochs: int, num_examples: int) -> List[np.ndarray]:
    """Generate consecutive epoch permutations using default_rng(fit_seed + 10000)."""
    rng = np.random.default_rng(int(fit_seed) + DEFAULT_RNG_OFFSET)
    return [rng.permutation(int(num_examples)) for _ in range(int(epochs))]


def validate_batch(batch: Mapping[str, Any]) -> None:
    """Validate shape and dtype of a chain_preview training batch dict."""
    for key in BATCH_KEYS:
        if key not in batch:
            raise ValueError(f"Missing batch key: {key!r}")
    obs = np.asarray(batch["obs"])
    actions = np.asarray(batch["actions"])
    valid = np.asarray(batch["valid"])
    reset = np.asarray(batch["reset"])
    keys = np.asarray(batch["keys"])

    if obs.ndim != 3 or obs.shape[2] != OBS_DIM or obs.dtype != np.float32:
        raise ValueError(f"obs must be float32 [N, T, {OBS_DIM}], got {obs.dtype} {obs.shape}")
    n, t = obs.shape[0], obs.shape[1]
    if n <= 0 or t <= 0:
        raise ValueError(f"Empty batch shape: {obs.shape}")
    if actions.shape != (n, t) or actions.dtype != np.int32:
        raise ValueError(f"actions must be int32 [{n}, {t}], got {actions.dtype} {actions.shape}")
    if valid.shape != (n, t) or valid.dtype != np.bool_:
        raise ValueError(f"valid must be bool [{n}, {t}], got {valid.dtype} {valid.shape}")
    if reset.shape != (n, t) or reset.dtype != np.bool_:
        raise ValueError(f"reset must be bool [{n}, {t}], got {reset.dtype} {reset.shape}")
    if keys.shape != (n, 7) or keys.dtype != np.int32:
        raise ValueError(f"keys must be int32 [{n}, 7], got {keys.dtype} {keys.shape}")
    if not np.all(np.isfinite(obs)):
        raise ValueError("obs contains non-finite values")


def batch_hash(batch: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash over a training batch dict."""
    validate_batch(batch)
    h = hashlib.sha256()
    for key in BATCH_KEYS:
        arr = np.ascontiguousarray(batch[key])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _validate_params_strict(params: Mapping[str, jax.Array]) -> None:
    """Validate parameter schema, FP32 dtype, finiteness, and total count."""
    read_action = _get_read_action()
    read_action.validate_params(params)
    total = 0
    for name, arr in params.items():
        np_arr = np.asarray(arr)
        if np_arr.dtype != np.float32:
            raise ValueError(f"Parameter {name!r} must be float32, got {np_arr.dtype}")
        if not np.all(np.isfinite(np_arr)):
            raise ValueError(f"Parameter {name!r} contains non-finite values")
        total += int(np_arr.size)
    if total != TOTAL_PARAMS:
        raise ValueError(f"Expected {TOTAL_PARAMS} total params, got {total}")


def scan_policy(
    params: Mapping[str, jax.Array],
    observations: jax.Array,
    reset: jax.Array,
    *,
    arm: str,
) -> Tuple[jax.Array, jax.Array]:
    """Recurrently scan ``read_action.step`` over [B, T, 78].

    For ``carry``, ``reset`` is ignored and state carries from t=0 ``h0``.
    For ``restart``, when ``reset[:, t]`` is True, state is replaced with
    ``jax.lax.stop_gradient(h0)`` before stepping at t.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    read_action = _get_read_action()
    batch_size = observations.shape[0]
    h0 = jnp.broadcast_to(params["h0"], (batch_size, read_action.STATE_DIM))
    obs_tm = jnp.swapaxes(observations, 0, 1)
    reset_tm = jnp.swapaxes(reset, 0, 1)

    h0_detached = jax.lax.stop_gradient(h0)

    def _scan_fn(state: jax.Array, inputs: Tuple[jax.Array, jax.Array]):
        obs_t, rst_t = inputs
        if arm == "restart":
            state = jnp.where(rst_t[:, None], h0_detached, state)
        out = read_action.step(params, obs_t, state)
        return out.state, (out.state, out.logits)

    _, (states_tm, logits_tm) = jax.lax.scan(_scan_fn, h0, (obs_tm, reset_tm))
    return jnp.swapaxes(states_tm, 0, 1), jnp.swapaxes(logits_tm, 0, 1)


def compute_ce_loss(
    params: Mapping[str, jax.Array],
    observations: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    reset: jax.Array,
    *,
    arm: str,
) -> Tuple[jax.Array, jax.Array]:
    """Masked mean step cross-entropy over valid steps only (FP32 highest)."""
    with jax.default_matmul_precision("highest"):
        _, logits = scan_policy(params, observations, reset, arm=arm)
        valid_f = valid.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)
    return ce_loss, logits


def _save_params_npz(path: Path, params: Mapping[str, jax.Array]) -> None:
    _validate_params_strict(params)
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    np.savez(path, **arrays)


def _load_params_npz(path: Path) -> Dict[str, jax.Array]:
    with np.load(path) as data:
        raw = {k: data[k] for k in data.files}
    _validate_params_strict(raw)
    params = {k: jnp.asarray(v) for k, v in raw.items()}
    _validate_params_strict(params)
    return params


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")


def _ckpt_filename(arm: str, seed: int) -> str:
    return f"chain_{arm}_s{int(seed)}.npz"


def _fit_single(
    *,
    arm: str,
    fit_seed: int,
    batch: Mapping[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    read_action = _get_read_action()
    memory_fit = _get_memory_fit()

    num_examples = int(batch["obs"].shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(f"num_examples={num_examples} not divisible by batch_size={batch_size}")
    batches_per_epoch = num_examples // batch_size

    init_params = memory_fit.init_memory_params(int(fit_seed))
    _validate_params_strict(init_params)
    init_fp = read_action.param_fingerprint(init_params)
    params = {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in init_params.items()}

    optimizer = optax.adam(learning_rate=float(lr))
    opt_state = optimizer.init(params)

    def _loss_fn(p, obs_b, act_b, val_b, rst_b):
        loss, _ = compute_ce_loss(p, obs_b, act_b, val_b, rst_b, arm=arm)
        return loss

    @jax.jit
    def _train_step(p, state, obs_b, act_b, val_b, rst_b):
        loss, grads = jax.value_and_grad(_loss_fn)(p, obs_b, act_b, val_b, rst_b)
        grads = memory_fit.mask_grads(grads)
        updates, new_state = optimizer.update(grads, state, p)
        new_params = optax.apply_updates(p, updates)
        new_params["h0"] = jnp.clip(new_params["h0"], H0_CLIP[0], H0_CLIP[1])
        return new_params, new_state, loss

    perms = epoch_permutations(int(fit_seed), int(epochs), num_examples)
    history: List[Dict[str, float]] = []

    obs_all = batch["obs"]
    act_all = batch["actions"]
    val_all = batch["valid"]
    rst_all = batch["reset"]

    for epoch_idx, perm in enumerate(perms):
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
            )
            loss_value = float(l_val)
            if not np.isfinite(loss_value):
                raise ValueError("Nonfinite training loss")
            ep_loss += loss_value
        history.append({"epoch": float(epoch_idx), "ce_loss": ep_loss / batches_per_epoch})

    _validate_params_strict(params)
    if not memory_fit.verify_frozen_rows_byte_equal(init_params, params):
        raise RuntimeError(f"Frozen comparison rows changed during fit for {arm} seed {fit_seed}")

    final_fp = read_action.param_fingerprint(params)
    record: Dict[str, Any] = {
        "arm": arm,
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
    arms: Sequence[str] = ARMS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J385 chain fits for all (arm, seed) pairs and write manifest."""
    out_dir = Path(out_dir)
    _refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_batch = (
        _get_chain_preview().training_batch(seed=TRAIN_SEED, n=TRAIN_N) if batch is None else batch
    )
    b_hash = batch_hash(train_batch)

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
        for seed in fit_seeds:
            params, record = _fit_single(
                arm=arm,
                fit_seed=int(seed),
                batch=train_batch,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
            )
            key = f"{arm}_{int(seed)}"
            filename = _ckpt_filename(arm, int(seed))
            _save_params_npz(out_dir / filename, params)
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
        "fit_seeds": [int(s) for s in fit_seeds],
        "train_seed": int(TRAIN_SEED),
        "train_n": int(TRAIN_N),
        "num_train_examples": int(train_batch["obs"].shape[0]),
        "batch_hash": b_hash,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "rng_offset": int(DEFAULT_RNG_OFFSET),
        "h0_clip": list(H0_CLIP),
        "matmul_precision": "highest",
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


def load_frozen(root: Path, arm: str, seed: int) -> Dict[str, jax.Array]:
    """Load and strictly validate all six frozen entries, returning params for (arm, seed)."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    if int(seed) not in FIT_SEEDS:
        raise ValueError(f"Unknown fit seed {seed!r}; expected one of {FIT_SEEDS}")

    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_header(manifest)

    expected_batch = _get_chain_preview().training_batch(seed=TRAIN_SEED, n=TRAIN_N)
    if manifest["batch_hash"] != batch_hash(expected_batch):
        raise ValueError("Training batch does not match recomputed chain_preview batch")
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
            if entry.get("arm") != a or entry.get("fit_seed") != s:
                raise ValueError(f"Checkpoint metadata mismatch for {key}")
            if fit.get("arm") != a or fit.get("fit_seed") != s:
                raise ValueError(f"Fit metadata mismatch for {key}")
            ckpt_path = root / expected_file
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

            init_params = memory_fit.init_memory_params(s)
            init_fp = read_action.param_fingerprint(init_params)
            if entry.get("initial_fingerprint") != init_fp or fit.get("initial_fingerprint") != init_fp:
                raise ValueError(f"Initial fingerprint mismatch for {key}")

            params = _load_params_npz(ckpt_path)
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
                if row.get("epoch") != epoch or not np.isfinite(row.get("ce_loss", np.nan)):
                    raise ValueError(f"Invalid epoch history for {key}")
            loaded[key] = params

    return loaded[f"{arm}_{int(seed)}"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J385-chain-fit CLI")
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
