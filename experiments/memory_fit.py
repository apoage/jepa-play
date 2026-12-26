"""J295-memory-fit: Joint imitation of selective memory reading and acting.

Combines J280 ``joint_batch()`` (3,072 episodes) with 2,688 fresh selective
``MemoryScript`` demonstrations across vector seeds 295000..295047, delays
(1, 2), orders (0, 1), goals (0, 1), and all seven ``memory_world.MODES``
(total 5,760 episodes, 90 batches/epoch at batch size 64).

Trains the 15,727-parameter FP32 ``jepa_play.read_action`` controller from
scratch using J273 aligned initialization upgraded via ``read_action.upgrade``
with ``read_b`` explicitly reset to 0.0 (``read_w`` zeros). Uses masked
imitation cross-entropy only (no auxiliary loss, no clipping, no tuning),
freezing ``w1[:64]`` and ``b1[:64]`` byte-identically.

API:
    - ``memory_demo_batch(seeds, delays, start_group_id) -> j264.TrainingBatch``
    - ``training_batch() -> j264.TrainingBatch``
    - ``init_memory_params(fit_seed) -> dict[str, jax.Array]``
    - ``scan_policy(params, observations) -> tuple[jax.Array, jax.Array]``
    - ``compute_ce_loss(params, observations, actions, valid) -> tuple[jax.Array, jax.Array]``
    - ``run_fit(data_dir, *, batch=None) -> dict[str, Any]``
    - ``load_frozen(data_dir: Path) -> dict[int, dict[str, jax.Array]]``

CLI (fit only, refuses overwrite):
    python -m experiments.memory_fit --data-dir .data/j295/first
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

from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import control_traces as j264
from experiments import fit_control as j265
from experiments import joint_route as j280
from experiments import memory_script
from experiments import memory_world
from jepa_play import read_action

EXPERIMENT_ID: str = "J295-memory-fit"
MEMORY_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(295000, 295048))  # 48 seeds
MEMORY_TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
MEMORY_TRAIN_ORDERS: Tuple[int, ...] = (0, 1)
MEMORY_TRAIN_GOALS: Tuple[int, ...] = (0, 1)
MEMORY_TRAIN_EPISODES: int = (
    len(MEMORY_TRAIN_SEEDS)
    * len(MEMORY_TRAIN_DELAYS)
    * len(MEMORY_TRAIN_ORDERS)
    * len(MEMORY_TRAIN_GOALS)
    * len(memory_world.MODES)
)  # 2688
TOTAL_TRAIN_EPISODES: int = j280.TOTAL_TRAIN_EPISODES + MEMORY_TRAIN_EPISODES  # 5760

FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
DEFAULT_EPOCHS: int = j273.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = j273.DEFAULT_BATCH_SIZE  # 64
DEFAULT_LR: float = j273.DEFAULT_LR  # 0.003

# Expected MemoryScript("selective") calls and terminal outcome per mode.
_EXPECTED_READS: Dict[str, int] = {
    "offline_complete": 0,
    "online_complete": 0,
    "offline_gap": 0,
    "clean": 1,
    "absent": 1,
    "conflict": 1,
    "spoof": 1,
}
_EXPECTED_TERMINAL: Dict[str, str] = {
    "offline_complete": "ANSWER",
    "online_complete": "ANSWER",
    "offline_gap": "ABSTAIN",
    "clean": "ANSWER",
    "absent": "ABSTAIN",
    "conflict": "ABSTAIN",
    "spoof": "ABSTAIN",
}


def _rollout_selective(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
) -> Tuple[List[np.ndarray], List[int]]:
    """Roll out a fresh MemoryScript('selective') and verify calls/outcomes."""
    world = memory_world.make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = memory_world.MemoryEnv(world)
    policy = memory_script.MemoryScript(strategy="selective")

    obs = env.reset()
    pre_obs: List[np.ndarray] = []
    actions: List[int] = []

    done = False
    while not done:
        action = int(policy.act(obs))
        if not (0 <= action < read_action.NUM_ACTIONS):
            raise RuntimeError(f"Invalid demonstrated action {action} for {mode} seed={seed}")
        pre_obs.append(np.asarray(obs, dtype=np.float32))
        actions.append(action)
        obs, _outcome, done = env.step(action)

    expected_reads = _EXPECTED_READS[mode]
    expected_term = _EXPECTED_TERMINAL[mode]
    if env.reads != expected_reads:
        raise RuntimeError(
            f"Unexpected READ count {env.reads} != {expected_reads} "
            f"(seed={seed}, delay={delay}, order={order}, goal={goal}, mode={mode})"
        )
    if env._terminated_by != expected_term:
        raise RuntimeError(
            f"Unexpected termination {env._terminated_by!r} != {expected_term!r} "
            f"(seed={seed}, delay={delay}, order={order}, goal={goal}, mode={mode})"
        )
    if expected_term == "ANSWER" and not env.at_goal:
        raise RuntimeError(
            f"ANSWER did not land on goal leaf "
            f"(seed={seed}, delay={delay}, order={order}, goal={goal}, mode={mode})"
        )
    if env.invalid != 0:
        raise RuntimeError(
            f"Demonstrated invalid op count {env.invalid} != 0 "
            f"(seed={seed}, delay={delay}, order={order}, goal={goal}, mode={mode})"
        )
    return pre_obs, actions


def memory_demo_batch(
    seeds: Sequence[int] = MEMORY_TRAIN_SEEDS,
    delays: Sequence[int] = MEMORY_TRAIN_DELAYS,
    *,
    start_group_id: int = 0,
) -> j264.TrainingBatch:
    """Build padded TrainingBatch of selective MemoryScript demonstrations.

    Loops seeds -> delays -> orders (0,1) -> goals (0,1) -> memory_world.MODES
    in published order. One group id per vector seed, offset from ``start_group_id``.
    No predictive targets (``predict=False``, ``next_observations=0``).
    """
    n_episodes = (
        len(seeds)
        * len(delays)
        * len(MEMORY_TRAIN_ORDERS)
        * len(MEMORY_TRAIN_GOALS)
        * len(memory_world.MODES)
    )
    observations = np.zeros((n_episodes, j257.MAX_OPS, read_action.OBS_DIM), dtype=np.float32)
    actions = np.zeros((n_episodes, j257.MAX_OPS), dtype=np.int32)
    valid = np.zeros((n_episodes, j257.MAX_OPS), dtype=bool)
    next_observations = np.zeros((n_episodes, j257.MAX_OPS, read_action.OBS_DIM), dtype=np.float32)
    predict = np.zeros((n_episodes, j257.MAX_OPS), dtype=bool)
    groups = np.zeros((n_episodes,), dtype=np.int32)

    ep_idx = 0
    for seed_offset, seed in enumerate(seeds):
        gid = int(start_group_id) + seed_offset
        for delay in delays:
            for order in MEMORY_TRAIN_ORDERS:
                for goal in MEMORY_TRAIN_GOALS:
                    for mode in memory_world.MODES:
                        pre_obs, acts = _rollout_selective(seed, delay, order, goal, mode)
                        n_steps = len(acts)
                        if n_steps == 0 or n_steps > j257.MAX_OPS:
                            raise RuntimeError(
                                f"Episode length {n_steps} out of range 1..{j257.MAX_OPS}"
                            )
                        groups[ep_idx] = gid
                        for t in range(n_steps):
                            observations[ep_idx, t] = pre_obs[t]
                            actions[ep_idx, t] = acts[t]
                            valid[ep_idx, t] = True
                        ep_idx += 1

    return j264.TrainingBatch(
        observations=observations,
        actions=actions,
        valid=valid,
        next_observations=next_observations,
        predict=predict,
        groups=groups,
    )


def training_batch() -> j264.TrainingBatch:
    """Concatenate unchanged J280 joint_batch (3,072) with J295 memory demos (2,688)."""
    legacy = j280.joint_batch()
    next_group_id = int(np.max(legacy.groups)) + 1 if legacy.groups.size > 0 else 0
    mem = memory_demo_batch(
        seeds=MEMORY_TRAIN_SEEDS,
        delays=MEMORY_TRAIN_DELAYS,
        start_group_id=next_group_id,
    )
    return j280.concat_batches(legacy, mem)


def batch_hash(batch: j264.TrainingBatch) -> str:
    """Deterministic SHA-256 hash over a TrainingBatch."""
    return j280.batch_hash(batch)


def init_memory_params(fit_seed: int) -> Dict[str, jax.Array]:
    """Initialize J273 aligned params, upgrade to read_action, and reset read_b to 0."""
    legacy_params = j273.init_arm_params(int(fit_seed), "aligned")
    params = read_action.upgrade(legacy_params)
    params["read_b"] = jnp.zeros((1,), dtype=jnp.float32)
    read_action.validate_params(params)
    return params


def scan_policy(
    params: Mapping[str, jax.Array],
    observations: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Recurrently scan pure ``read_action.step`` from ``h0`` over [B, T, 78]."""
    batch_size = observations.shape[0]
    h0 = jnp.broadcast_to(params["h0"], (batch_size, read_action.STATE_DIM))
    obs_time_major = jnp.swapaxes(observations, 0, 1)

    def _scan_fn(state: jax.Array, obs_t: jax.Array):
        out = read_action.step(params, obs_t, state)
        return out.state, (out.state, out.logits)

    _, (states_tm, logits_tm) = jax.lax.scan(_scan_fn, h0, obs_time_major)
    return jnp.swapaxes(states_tm, 0, 1), jnp.swapaxes(logits_tm, 0, 1)


def compute_ce_loss(
    params: Mapping[str, jax.Array],
    observations: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Masked imitation cross-entropy loss over valid steps only (no auxiliary loss)."""
    with jax.default_matmul_precision("highest"):
        _, logits = scan_policy(params, observations)
        valid_f = valid.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)
    return ce_loss, logits


def mask_grads(grads: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    """Zero gradients for the frozen J273 aligned comparison rows (w1[:64], b1[:64])."""
    return j273.mask_grads_for_arm(grads, "aligned")


def verify_frozen_rows_byte_equal(
    initial_params: Mapping[str, jax.Array],
    final_params: Mapping[str, jax.Array],
) -> bool:
    """Verify byte equality of frozen comparison rows w1[:64] and b1[:64]."""
    return j273.verify_frozen_rows_byte_equal(initial_params, final_params, "aligned")


def apply_extra_frozen_mask(
    grads: Mapping[str, jax.Array],
    extra_frozen_rows: Optional[Mapping[str, Sequence[int]]],
) -> Dict[str, jax.Array]:
    """Zero gradient entries for optional extra frozen row indices."""
    out = dict(grads)
    if not extra_frozen_rows:
        return out
    for name, rows in extra_frozen_rows.items():
        if name not in out:
            raise ValueError(f"Unknown parameter for extra_frozen_rows: {name!r}")
        idx = jnp.asarray(tuple(int(r) for r in rows), dtype=jnp.int32)
        if idx.size > 0:
            out[name] = out[name].at[idx].set(0.0)
    return out


def verify_extra_frozen_rows_byte_equal(
    initial_params: Mapping[str, jax.Array],
    final_params: Mapping[str, jax.Array],
    extra_frozen_rows: Optional[Mapping[str, Sequence[int]]],
) -> bool:
    """Verify byte equality of optional extra frozen row slices."""
    if not extra_frozen_rows:
        return True
    for name, rows in extra_frozen_rows.items():
        if name not in initial_params or name not in final_params:
            raise ValueError(f"Unknown parameter for extra_frozen_rows: {name!r}")
        idx = [int(r) for r in rows]
        init_np = np.asarray(initial_params[name], dtype=np.float32)[idx]
        final_np = np.asarray(final_params[name], dtype=np.float32)[idx]
        if not np.array_equal(init_np.view(np.uint32), final_np.view(np.uint32)):
            return False
    return True


def _save_params_npz(path: Path, params: Mapping[str, jax.Array]) -> None:
    read_action.validate_params(params)
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    np.savez(path, **arrays)


def _load_params_npz(path: Path) -> Dict[str, jax.Array]:
    with np.load(path) as data:
        params = {k: jnp.asarray(data[k], dtype=jnp.float32) for k in data.files}
    read_action.validate_params(params)
    return params


def _refuse_overwrite(data_dir: Path) -> None:
    if data_dir.exists():
        if not data_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {data_dir}")
        if any(data_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: {data_dir}"
            )


def _fit_single_seed(
    *,
    fit_seed: int,
    batch: j264.TrainingBatch,
    epochs: int,
    batch_size: int,
    lr: float,
    initial_params: Optional[Mapping[str, jax.Array]] = None,
    project_h0: bool = False,
    extra_frozen_rows: Optional[Mapping[str, Sequence[int]]] = None,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    num_examples = int(batch.observations.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size

    if initial_params is None:
        init_params = init_memory_params(fit_seed)
    else:
        init_params = {
            k: jnp.array(v, dtype=jnp.float32, copy=True)
            for k, v in initial_params.items()
        }
        read_action.validate_params(init_params)
    init_fp = read_action.param_fingerprint(init_params)
    params = dict(init_params)

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    def _loss_fn(p, obs_b, act_b, val_b):
        loss, _ = compute_ce_loss(p, obs_b, act_b, val_b)
        return loss

    @jax.jit
    def _train_step(p, state, obs_b, act_b, val_b):
        loss, grads = jax.value_and_grad(_loss_fn)(p, obs_b, act_b, val_b)
        grads = mask_grads(grads)
        if extra_frozen_rows:
            grads = apply_extra_frozen_mask(grads, extra_frozen_rows)
        updates, new_state = optimizer.update(grads, state, p)
        new_params = optax.apply_updates(p, updates)
        if project_h0:
            # J330 starts at the boundary of the read_action state domain.
            new_params["h0"] = jnp.clip(new_params["h0"], -1.0, 1.0)
        return new_params, new_state, loss

    perms = j265.epoch_shuffles(fit_seed, epochs, num_examples)
    history: List[Dict[str, float]] = []

    for epoch_idx, perm in enumerate(perms):
        ep_loss = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            params, opt_state, l_val = _train_step(
                params,
                opt_state,
                jnp.asarray(batch.observations[sl], dtype=jnp.float32),
                jnp.asarray(batch.actions[sl], dtype=jnp.int32),
                jnp.asarray(batch.valid[sl], dtype=bool),
            )
            ep_loss += float(l_val)
        history.append({"epoch": float(epoch_idx), "ce_loss": ep_loss / batches_per_epoch})

    if not verify_frozen_rows_byte_equal(init_params, params):
        raise RuntimeError(f"Frozen comparison rows changed during fit for seed {fit_seed}")
    if extra_frozen_rows and not verify_extra_frozen_rows_byte_equal(
        init_params, params, extra_frozen_rows
    ):
        raise RuntimeError(f"Extra frozen rows changed during fit for seed {fit_seed}")

    final_fp = read_action.param_fingerprint(params)
    record: Dict[str, Any] = {
        "fit_seed": int(fit_seed),
        "initial_fingerprint": init_fp,
        "final_fingerprint": final_fp,
        "frozen_rows_byte_equal": True,
        "history": history,
    }
    if extra_frozen_rows:
        record["extra_frozen_rows_byte_equal"] = True
    return params, record


def run_fit(
    data_dir: Path,
    *,
    batch: Optional[j264.TrainingBatch] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Run J295 joint fits and save verified checkpoints and manifest without overwrite."""
    data_dir = Path(data_dir)
    _refuse_overwrite(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_batch = training_batch() if batch is None else batch
    b_hash = batch_hash(train_batch)

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for seed in fit_seeds:
        params, record = _fit_single_seed(
            fit_seed=int(seed),
            batch=train_batch,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
        filename = f"memory_s{int(seed)}.npz"
        _save_params_npz(data_dir / filename, params)
        checkpoints[str(int(seed))] = {
            "fit_seed": int(seed),
            "path": filename,
            "initial_fingerprint": record["initial_fingerprint"],
            "fingerprint": record["final_fingerprint"],
        }
        fits[str(int(seed))] = record

    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "frozen": True,
        "legacy_episodes": j280.TOTAL_TRAIN_EPISODES,
        "memory_seeds": list(MEMORY_TRAIN_SEEDS),
        "memory_delays": list(MEMORY_TRAIN_DELAYS),
        "memory_modes": list(memory_world.MODES),
        "memory_episodes": MEMORY_TRAIN_EPISODES,
        "num_train_examples": int(train_batch.observations.shape[0]),
        "batch_hash": b_hash,
        "fit_seeds": [int(s) for s in fit_seeds],
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "total_params": int(read_action.TOTAL_PARAMS),
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_frozen(data_dir: Path) -> Dict[int, Dict[str, jax.Array]]:
    """Load and verify frozen J295 checkpoints keyed by integer fit seed."""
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
    if (
        manifest.get("epochs") != DEFAULT_EPOCHS
        or manifest.get("batch_size") != DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(DEFAULT_LR)
    ):
        raise ValueError("Training schedule mismatch in manifest")
    if manifest.get("total_params") != read_action.TOTAL_PARAMS:
        raise ValueError("total_params mismatch in manifest")
    if not isinstance(manifest.get("batch_hash"), str) or len(manifest["batch_hash"]) != 64:
        raise ValueError("Invalid or missing batch_hash in manifest")

    if manifest["batch_hash"] != batch_hash(training_batch()):
        raise ValueError("Training batch does not match the fixed protocol")

    loaded: Dict[int, Dict[str, jax.Array]] = {}
    ckpts = manifest.get("checkpoints", {})
    fits = manifest.get("fits", {})
    expected_keys = {str(s) for s in FIT_SEEDS}
    if set(ckpts.keys()) != expected_keys or set(fits.keys()) != expected_keys:
        raise ValueError(f"Checkpoint/fit keys mismatch; expected {sorted(expected_keys)}")

    for seed in FIT_SEEDS:
        key = str(seed)
        entry = ckpts[key]
        fit = fits[key]
        if entry["path"] != f"memory_s{seed}.npz":
            raise ValueError("Unexpected checkpoint filename")
        ckpt_path = data_dir / entry["path"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

        init_params = init_memory_params(seed)
        init_fp = read_action.param_fingerprint(init_params)
        if entry["initial_fingerprint"] != init_fp or fit["initial_fingerprint"] != init_fp:
            raise ValueError(f"Initial fingerprint mismatch for seed {seed}")

        params = _load_params_npz(ckpt_path)
        fp = read_action.param_fingerprint(params)
        if fp != entry["fingerprint"] or fp != fit["final_fingerprint"]:
            raise ValueError(f"Final fingerprint mismatch for seed {seed}")
        if not fit.get("frozen_rows_byte_equal") or not verify_frozen_rows_byte_equal(init_params, params):
            raise ValueError(f"Frozen comparison rows corrupted for seed {seed}")
        if len(fit.get("history", [])) != DEFAULT_EPOCHS:
            raise ValueError(f"Epoch history length mismatch for seed {seed}")

        loaded[int(seed)] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J295-memory-fit CLI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Output directory for frozen J295 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_fit(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
