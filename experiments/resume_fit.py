"""J381-resume-fit: Supervised affine fitting of the branch resumption detector.

Collects post-step 32-dim recurrent states and binary ``env.done`` targets from
unmodified ``branch_rearm.build(False)`` rollouts on ``direct`` and ``deep``
matched pairs, then fits ONLY ``w1[77, 78:]`` and ``b1[77]`` of
``branch_rearm.build(True)`` using full-batch MSE with ``optax.adam(0.02)`` for
256 FP32 updates.

No optimization runs inside unit tests; the lead runs the CLI under GPU lease.
"""

from __future__ import annotations

import argparse
import hashlib
from functools import cache
import json
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import branch_clock, branch_rearm
from experiments.branch_env import MAX_OPS, BranchEnv, BranchWorld, generate_dev_pairs
from jepa_play import read_action

EXPERIMENT_ID = "J381-resume-fit"

TRAIN_SEED = 381000
TRAIN_PAIRS_PER_STRATUM = 16
TRAIN_STRATA: tuple[str, ...] = ("direct", "deep")

FIT_SEEDS: tuple[int, ...] = (2801, 2802, 2803)
ARMS: tuple[str, ...] = ("true", "shuffled")

LEARNING_RATE = 0.02
NUM_UPDATES = 256
SHUFFLE_SEED_OFFSET = 10000
INIT_STD = 0.02

U_REARM = branch_rearm.U_REARM  # 77
STATE_DIM = read_action.STATE_DIM  # 32
OBS_DIM = read_action.OBS_DIM  # 78
STATE_SLICE = slice(OBS_DIM, OBS_DIM + STATE_DIM)  # 78:110
THETA_DIM = STATE_DIM + 1  # 33 (32 weights + 1 bias)

DATASET_FILENAME = "dataset.npz"
MANIFEST_FILENAME = "manifest.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_npz_name(arm: str, fit_seed: int) -> str:
    return f"fit_{arm}_{int(fit_seed)}.npz"


def compute_training_fingerprint(
    *,
    seed: int,
    pairs_per_stratum: int,
    strata: tuple[str, ...],
    max_ops: int,
    X: np.ndarray,
    y: np.ndarray,
    world_ids: list[str] | tuple[str, ...],
) -> str:
    """Compute a canonical SHA-256 fingerprint for collected training data."""
    x_arr = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
    h = hashlib.sha256()
    meta = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "pairs_per_stratum": int(pairs_per_stratum),
        "strata": list(strata),
        "max_ops": int(max_ops),
        "x_shape": list(x_arr.shape),
        "x_dtype": str(x_arr.dtype),
        "y_shape": list(y_arr.shape),
        "y_dtype": str(y_arr.dtype),
        "world_ids": list(world_ids),
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\x00")
    h.update(x_arr.tobytes())
    h.update(b"\x00")
    h.update(y_arr.tobytes())
    return h.hexdigest()


def init_theta(fit_seed: int) -> np.ndarray:
    """Draw the 33-value FP32 initial detector vector (32 weights + 1 bias)."""
    return np.random.default_rng(int(fit_seed)).normal(0.0, INIT_STD, THETA_DIM).astype(np.float32)


def shuffle_targets(y: np.ndarray, fit_seed: int) -> np.ndarray:
    """Return paired shuffled binary targets using ``fit_seed + 10000``."""
    y_arr = np.asarray(y, dtype=np.float32)
    return np.random.default_rng(int(fit_seed) + SHUFFLE_SEED_OFFSET).permutation(y_arr).astype(np.float32)


def apply_theta(
    base_edited: Mapping[str, jax.Array],
    theta: np.ndarray | jax.Array,
) -> dict[str, jax.Array]:
    """Replace ONLY ``w1[77, 78:]`` and ``b1[77]`` of an edited parameter dict."""
    arr = np.asarray(theta, dtype=np.float32)
    if arr.shape != (THETA_DIM,):
        raise ValueError(f"Expected theta shape ({THETA_DIM},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("theta contains non-finite values")

    w1 = jnp.asarray(base_edited["w1"], dtype=jnp.float32).at[U_REARM, STATE_SLICE].set(
        jnp.asarray(arr[:STATE_DIM], dtype=jnp.float32)
    )
    b1 = jnp.asarray(base_edited["b1"], dtype=jnp.float32).at[U_REARM].set(
        jnp.asarray(arr[STATE_DIM], dtype=jnp.float32)
    )
    params = dict(base_edited)
    params["w1"] = w1
    params["b1"] = b1
    read_action.validate_params(params)
    return params


def _rollout_tree(
    world: BranchWorld,
    jnp_params: Mapping[str, jax.Array],
    max_ops: int,
) -> tuple[list[np.ndarray], list[float], bool, bool, bool]:
    """Roll out a single tree with unmodified controller and collect post-step states."""
    env = BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = jnp.asarray(jnp_params["h0"], dtype=jnp.float32)

    xs: list[np.ndarray] = []
    ys: list[float] = []
    done = False
    read_taken = False

    for _ in range(max_ops):
        pvec = jnp.asarray(branch_clock.pack(obs), dtype=jnp.float32)
        out = read_action.step(jnp_params, pvec, state)
        action = int(out.action)
        next_state = out.state

        if action == read_action.READ:
            read_taken = True
            break

        obs, _, done = env.step(action)
        xs.append(np.asarray(next_state, dtype=np.float32))
        ys.append(1.0 if done else 0.0)
        state = next_state
        if done:
            break

    correct_val = env.score()[0] if done else False
    invalid = bool(env._invalid_ops) or read_taken
    timeout = env._terminated_by == "TIMEOUT"
    solved = bool(correct_val) and not invalid and not timeout
    return xs, ys, solved, invalid, timeout


def collect_experience(
    *,
    seed: int = TRAIN_SEED,
    pairs_per_stratum: int = TRAIN_PAIRS_PER_STRATUM,
    strata: tuple[str, ...] = TRAIN_STRATA,
    max_ops: int = MAX_OPS,
    params: Mapping[str, jax.Array] | None = None,
) -> dict[str, Any]:
    """Collect post-step 32-state vectors and binary ``env.done`` targets.

    Iterates in exact order: ``stratum`` -> ``pair`` -> ``(complete, missing)``.
    Does not emit ``h0`` examples.
    """
    ctrl_params = branch_rearm.build(False) if params is None else params
    jnp_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in ctrl_params.items()}
    read_action.validate_params(jnp_params)

    pairs_by_stratum = generate_dev_pairs(seed=seed, pairs_per_stratum=pairs_per_stratum)

    xs: list[np.ndarray] = []
    ys: list[float] = []
    world_ids: list[str] = []
    n_trees = 0
    n_solved = 0
    n_invalid = 0
    n_timeouts = 0

    for stratum in strata:
        for pair in pairs_by_stratum[stratum]:
            for world in (pair.complete, pair.missing):
                tx, ty, solved, invalid, timeout = _rollout_tree(world, jnp_params, max_ops)
                xs.extend(tx)
                ys.extend(ty)
                world_ids.append(world.world_id)
                n_trees += 1
                n_solved += int(solved)
                n_invalid += int(invalid)
                n_timeouts += int(timeout)

    expected_trees = len(strata) * int(pairs_per_stratum) * 2
    if n_trees != expected_trees or n_solved != expected_trees or n_invalid != 0 or n_timeouts != 0:
        raise RuntimeError(
            f"Collection gate failed: trees={n_trees}/{expected_trees}, "
            f"solved={n_solved}/{expected_trees}, invalid={n_invalid}, timeouts={n_timeouts}"
        )

    X = np.stack(xs, axis=0).astype(np.float32) if xs else np.zeros((0, STATE_DIM), dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32)
    fingerprint = compute_training_fingerprint(
        seed=seed,
        pairs_per_stratum=pairs_per_stratum,
        strata=strata,
        max_ops=max_ops,
        X=X,
        y=y,
        world_ids=world_ids,
    )
    return {
        "X": X,
        "y": y,
        "world_ids": world_ids,
        "seed": int(seed),
        "pairs_per_stratum": int(pairs_per_stratum),
        "strata": list(strata),
        "max_ops": int(max_ops),
        "n_trees": n_trees,
        "n_solved": n_solved,
        "n_invalid": n_invalid,
        "n_timeouts": n_timeouts,
        "n_examples": int(X.shape[0]),
        "n_events": int(np.sum(y > 0.5)),
        "training_fingerprint": fingerprint,
    }


def event_metrics(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> tuple[float, int]:
    """Return full-batch MSE loss and event error count at threshold 0.5."""
    x_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    t_arr = np.asarray(theta, dtype=np.float32)
    preds = x_arr @ t_arr[:STATE_DIM] + t_arr[STATE_DIM]
    loss = float(np.mean((preds - y_arr) ** 2))
    errors = int(np.sum((preds >= 0.5) != (y_arr >= 0.5)))
    return loss, errors


def fit_affine(
    X: np.ndarray,
    y: np.ndarray,
    theta0: np.ndarray,
    *,
    learning_rate: float = LEARNING_RATE,
    num_updates: int = NUM_UPDATES,
) -> dict[str, Any]:
    """Fit unrectified affine event predictor with full-batch MSE and Adam."""
    x_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    t0 = np.asarray(theta0, dtype=np.float32)

    if x_arr.ndim != 2 or x_arr.shape[1] != STATE_DIM:
        raise ValueError(f"Expected X shape (N, {STATE_DIM}), got {x_arr.shape}")
    if y_arr.shape != (x_arr.shape[0],):
        raise ValueError(f"Expected y shape ({x_arr.shape[0]},), got {y_arr.shape}")
    if t0.shape != (THETA_DIM,):
        raise ValueError(f"Expected theta0 shape ({THETA_DIM},), got {t0.shape}")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr)) and np.all(np.isfinite(t0))):
        raise ValueError("Non-finite input to fit_affine")

    optimizer = optax.adam(learning_rate=float(learning_rate))
    x_j = jnp.asarray(x_arr, dtype=jnp.float32)
    y_j = jnp.asarray(y_arr, dtype=jnp.float32)
    theta = jnp.asarray(t0, dtype=jnp.float32)
    opt_state = optimizer.init(theta)

    def _loss_fn(t: jnp.ndarray) -> jnp.ndarray:
        with jax.default_matmul_precision("highest"):
            preds = x_j @ t[:STATE_DIM] + t[STATE_DIM]
            return jnp.mean((preds - y_j) ** 2)

    loss_and_grad = jax.value_and_grad(_loss_fn)

    def _body(_i: int, carry: tuple[jnp.ndarray, Any]) -> tuple[jnp.ndarray, Any]:
        t, s = carry
        _, grads = loss_and_grad(t)
        updates, s_next = optimizer.update(grads, s, t)
        t_next = optax.apply_updates(t, updates)
        return t_next, s_next

    theta_final_j, _ = jax.lax.fori_loop(0, int(num_updates), _body, (theta, opt_state))
    theta_final = np.asarray(theta_final_j, dtype=np.float32)

    if not bool(np.all(np.isfinite(theta_final))):
        raise RuntimeError("Fitted theta contains non-finite values")

    loss_init, errors_init = event_metrics(x_arr, y_arr, t0)
    loss_final, errors_final = event_metrics(x_arr, y_arr, theta_final)
    return {
        "theta_init": t0,
        "theta_final": theta_final,
        "loss_init": loss_init,
        "loss_final": loss_final,
        "errors_init": errors_init,
        "errors_final": errors_final,
        "num_updates": int(num_updates),
        "learning_rate": float(learning_rate),
    }


def _expected_schedule(
    *,
    seed: int,
    pairs_per_stratum: int,
    strata: tuple[str, ...],
    max_ops: int,
    fit_seeds: tuple[int, ...],
    learning_rate: float,
    num_updates: int,
) -> dict[str, Any]:
    return {
        "train_seed": int(seed),
        "pairs_per_stratum": int(pairs_per_stratum),
        "strata": list(strata),
        "max_ops": int(max_ops),
        "fit_seeds": [int(s) for s in fit_seeds],
        "arms": list(ARMS),
        "optimizer": "optax.adam",
        "learning_rate": float(learning_rate),
        "num_updates": int(num_updates),
        "loss": "full_batch_mse",
        "precision": "float32_highest",
        "shuffle_seed_offset": SHUFFLE_SEED_OFFSET,
        "init_std": INIT_STD,
        "theta_dim": THETA_DIM,
    }


def run_fit(
    out_dir: Path,
    *,
    seed: int = TRAIN_SEED,
    pairs_per_stratum: int = TRAIN_PAIRS_PER_STRATUM,
    strata: tuple[str, ...] = TRAIN_STRATA,
    max_ops: int = MAX_OPS,
    fit_seeds: tuple[int, ...] = FIT_SEEDS,
    learning_rate: float = LEARNING_RATE,
    num_updates: int = NUM_UPDATES,
) -> dict[str, Any]:
    """Collect data, run paired true/shuffled fits, and freeze artifacts."""
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_path}")

    dataset = collect_experience(
        seed=seed,
        pairs_per_stratum=pairs_per_stratum,
        strata=strata,
        max_ops=max_ops,
    )
    out_path.mkdir(parents=True, exist_ok=False)

    dataset_path = out_path / DATASET_FILENAME
    np.savez(
        dataset_path,
        X=dataset["X"],
        y=dataset["y"],
        world_ids=np.asarray(dataset["world_ids"], dtype=str),
    )

    base_edited = branch_rearm.build(True)
    runs: dict[str, dict[str, Any]] = {}

    for fit_seed in fit_seeds:
        theta0 = init_theta(fit_seed)
        init_params = apply_theta(base_edited, theta0)
        init_param_hash = read_action.param_fingerprint(init_params)

        for arm in ARMS:
            y_arm = dataset["y"] if arm == "true" else shuffle_targets(dataset["y"], fit_seed)
            result = fit_affine(
                dataset["X"],
                y_arm,
                theta0,
                learning_rate=learning_rate,
                num_updates=num_updates,
            )
            final_params = apply_theta(base_edited, result["theta_final"])
            final_param_hash = read_action.param_fingerprint(final_params)

            npz_name = _run_npz_name(arm, fit_seed)
            npz_path = out_path / npz_name
            np.savez(
                npz_path,
                theta_init=result["theta_init"],
                theta_final=result["theta_final"],
                y_arm=y_arm,
            )
            run_key = f"{arm}:{int(fit_seed)}"
            runs[run_key] = {
                "arm": arm,
                "seed": int(fit_seed),
                "npz_file": npz_name,
                "npz_sha256": _sha256_file(npz_path),
                "initial_param_hash": init_param_hash,
                "final_param_hash": final_param_hash,
                "loss_init": result["loss_init"],
                "loss_final": result["loss_final"],
                "errors_init": result["errors_init"],
                "errors_final": result["errors_final"],
            }

    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "training_fingerprint": dataset["training_fingerprint"],
        "dataset_file": DATASET_FILENAME,
        "dataset_sha256": _sha256_file(dataset_path),
        "n_trees": dataset["n_trees"],
        "n_solved": dataset["n_solved"],
        "n_invalid": dataset["n_invalid"],
        "n_timeouts": dataset["n_timeouts"],
        "n_examples": dataset["n_examples"],
        "n_events": dataset["n_events"],
        "schedule": _expected_schedule(
            seed=seed,
            pairs_per_stratum=pairs_per_stratum,
            strata=strata,
            max_ops=max_ops,
            fit_seeds=fit_seeds,
            learning_rate=learning_rate,
            num_updates=num_updates,
        ),
        "runs": runs,
    }
    manifest_path = out_path / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


@cache
def _canonical_fingerprint() -> str:
    return collect_experience()["training_fingerprint"]


def load_frozen(
    root: Path,
    arm: str,
    seed: int,
    *,
    initial: bool = False,
) -> dict[str, jax.Array]:
    """Load and verify a frozen J381 fit checkpoint as full ``read_action`` params."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    root_path = Path(root)
    manifest_path = root_path / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError(f"Manifest experiment_id mismatch: {manifest.get('experiment_id')!r}")

    schedule = manifest.get("schedule")
    if not isinstance(schedule, dict):
        raise ValueError("Manifest missing schedule")
    expected = _expected_schedule(
        seed=TRAIN_SEED, pairs_per_stratum=TRAIN_PAIRS_PER_STRATUM,
        strata=TRAIN_STRATA, max_ops=MAX_OPS, fit_seeds=FIT_SEEDS,
        learning_rate=LEARNING_RATE, num_updates=NUM_UPDATES,
    )
    if schedule != expected:
        raise ValueError("Manifest schedule mismatch")

    dataset_name = manifest.get("dataset_file")
    if dataset_name != DATASET_FILENAME:
        raise ValueError(f"Unexpected dataset_file: {dataset_name!r}")
    dataset_path = root_path / dataset_name
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {dataset_path}")
    if _sha256_file(dataset_path) != manifest.get("dataset_sha256"):
        raise ValueError("Dataset SHA-256 mismatch against manifest")

    with np.load(dataset_path, allow_pickle=False) as ds:
        X = np.asarray(ds["X"], dtype=np.float32)
        y = np.asarray(ds["y"], dtype=np.float32)
        world_ids = [str(w) for w in ds["world_ids"].tolist()]

    recomputed_fp = compute_training_fingerprint(
        seed=int(schedule["train_seed"]),
        pairs_per_stratum=int(schedule["pairs_per_stratum"]),
        strata=tuple(schedule["strata"]),
        max_ops=int(schedule["max_ops"]),
        X=X,
        y=y,
        world_ids=world_ids,
    )
    if recomputed_fp != manifest.get("training_fingerprint") or recomputed_fp != _canonical_fingerprint():
        raise ValueError("Stale manifest: recomputed training_fingerprint does not match")

    run_key = f"{arm}:{int(seed)}"
    runs = manifest.get("runs", {})
    if run_key not in runs:
        raise KeyError(f"Run {run_key!r} not found in manifest")
    entry = runs[run_key]

    if (seed not in FIT_SEEDS or entry.get("seed") != seed or entry.get("arm") != arm
            or entry.get("npz_file") != _run_npz_name(arm, seed)):
        raise ValueError("Checkpoint identity mismatch")
    npz_path = root_path / entry["npz_file"]
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing run archive: {npz_path}")
    if _sha256_file(npz_path) != entry.get("npz_sha256"):
        raise ValueError(f"Run archive SHA-256 mismatch for {run_key}")

    with np.load(npz_path, allow_pickle=False) as archive:
        if any(archive[k].dtype != np.float32 for k in ("theta_init", "theta_final", "y_arm")):
            raise ValueError("Expected FP32 archive")
        if not np.array_equal(archive["y_arm"], y if arm == "true" else shuffle_targets(y, seed)):
            raise ValueError("Target mismatch")
        theta_init = archive["theta_init"]
        if not np.array_equal(theta_init, init_theta(seed)):
            raise ValueError("Start mismatch")
        theta_final = np.asarray(archive["theta_final"], dtype=np.float32)

    for label, arr in (("theta_init", theta_init), ("theta_final", theta_final)):
        if arr.shape != (THETA_DIM,):
            raise ValueError(f"{run_key} {label} shape {arr.shape} != ({THETA_DIM},)")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{run_key} {label} contains non-finite values")

    base_edited = branch_rearm.build(True)
    init_params = apply_theta(base_edited, theta_init)
    final_params = apply_theta(base_edited, theta_final)

    if read_action.param_fingerprint(init_params) != entry.get("initial_param_hash"):
        raise ValueError(f"{run_key} initial_param_hash mismatch")
    if read_action.param_fingerprint(final_params) != entry.get("final_param_hash"):
        raise ValueError(f"{run_key} final_param_hash mismatch")

    return init_params if initial else final_params


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J381-resume-fit: fit and freeze branch resumption detectors")
    parser.add_argument("--out", type=Path, required=True, help="New output directory for frozen artifacts")
    args = parser.parse_args(argv)
    manifest = run_fit(args.out)
    print(f"J381 complete: training_fingerprint={manifest['training_fingerprint'][:16]} runs={len(manifest['runs'])}")


if __name__ == "__main__":
    main()
