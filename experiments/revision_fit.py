"""J314-revision-fit: Conditional revision imitation in the existing read_action cell.

Reuses ``experiments.memory_fit`` training and IO helpers without modifying
historical code. Lazily imports ``experiments.revision_world`` inside
``training_batch`` (or accepts an injected ``world_module`` for tests).

CLI (fit only, refuses overwrite):
    python -m experiments.revision_fit --output .data/j314/first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import control_traces as j264
from experiments import memory_fit
from experiments import memory_world
from jepa_play import read_action

EXPERIMENT_ID: str = "J314-revision-fit"
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(313000, 313032))  # 32 seeds
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
TRAIN_ORDERS: Tuple[int, ...] = (0, 1)
TRAIN_GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = (
    "online_clean",
    "offline_clean",
    "flip",
    "keep",
    "absent",
    "offline_uncertain",
)
MAX_STEPS: int = 16
TOTAL_TRAIN_EPISODES: int = (
    len(TRAIN_SEEDS)
    * len(TRAIN_DELAYS)
    * len(TRAIN_DELAYS)
    * len(TRAIN_ORDERS)
    * len(TRAIN_GOALS)
    * len(MODES)
)  # 3072

FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
DEFAULT_EPOCHS: int = memory_fit.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = memory_fit.DEFAULT_BATCH_SIZE  # 64
DEFAULT_LR: float = memory_fit.DEFAULT_LR  # 0.003

_EXPECTED_READS: Dict[str, int] = {
    "online_clean": 0,
    "offline_clean": 0,
    "flip": 1,
    "keep": 1,
    "absent": 1,
    "offline_uncertain": 0,
}
_EXPECTED_TERMINAL: Dict[str, str] = {
    "online_clean": "ANSWER",
    "offline_clean": "ANSWER",
    "flip": "ANSWER",
    "keep": "ANSWER",
    "absent": "ABSTAIN",
    "offline_uncertain": "ABSTAIN",
}


def _import_revision_world():
    from experiments import revision_world

    return revision_world


def _rollout_demo(
    world_module: Any,
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
) -> Tuple[List[np.ndarray], List[int]]:
    """Roll out a J313 demo in MemoryEnv and verify legality and terminal outcome."""
    world = world_module.make_world(seed, d1, d2, order, goal, mode)
    demo = tuple(int(a) for a in world_module.demo_actions(d1, d2, order, goal, mode))
    if len(demo) == 0 or len(demo) > MAX_STEPS:
        raise RuntimeError(
            f"Demo length {len(demo)} out of range 1..{MAX_STEPS} "
            f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
        )

    env = memory_world.MemoryEnv(world)
    obs = env.reset()
    pre_obs: List[np.ndarray] = []
    actions: List[int] = []

    done = False
    for step_idx, action in enumerate(demo):
        if done:
            raise RuntimeError(
                f"Episode terminated early at step {step_idx}/{len(demo)} "
                f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
            )
        if not (0 <= action < read_action.NUM_ACTIONS):
            raise RuntimeError(
                f"Invalid demonstrated action {action} at step {step_idx} "
                f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
            )
        pre_obs.append(np.asarray(obs, dtype=np.float32))
        actions.append(action)
        obs, _outcome, done = env.step(action)

    if not done:
        raise RuntimeError(
            f"Demo did not terminate episode after {len(demo)} steps "
            f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
        )
    if env.invalid != 0:
        raise RuntimeError(
            f"Demonstrated invalid op count {env.invalid} != 0 "
            f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
        )

    expected_reads = _EXPECTED_READS[mode]
    expected_term = _EXPECTED_TERMINAL[mode]
    if env.reads != expected_reads:
        raise RuntimeError(
            f"Unexpected READ count {env.reads} != {expected_reads} "
            f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
        )
    if env._terminated_by != expected_term:
        raise RuntimeError(
            f"Unexpected termination {env._terminated_by!r} != {expected_term!r} "
            f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
        )
    if expected_term == "ANSWER" and not env.at_goal:
        raise RuntimeError(
            f"ANSWER did not land on goal leaf "
            f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
        )
    return pre_obs, actions


def training_batch(
    seeds: Sequence[int] = TRAIN_SEEDS,
    *,
    world_module: Any = None,
) -> j264.TrainingBatch:
    """Build padded TrainingBatch (max length 16) for J313 conditional revision.

    Nests ``seed -> d1 -> d2 -> order -> goal -> mode`` in J313 order with
    ``d1, d2 in (1, 2)``, ``order, goal in (0, 1)``, and ``mode in MODES``.
    """
    wm = _import_revision_world() if world_module is None else world_module
    modes = tuple(wm.MODES)
    if modes != MODES:
        raise ValueError(f"revision_world.MODES mismatch: {modes!r} != {MODES!r}")

    n_episodes = (
        len(seeds)
        * len(TRAIN_DELAYS)
        * len(TRAIN_DELAYS)
        * len(TRAIN_ORDERS)
        * len(TRAIN_GOALS)
        * len(modes)
    )
    observations = np.zeros((n_episodes, MAX_STEPS, read_action.OBS_DIM), dtype=np.float32)
    actions = np.zeros((n_episodes, MAX_STEPS), dtype=np.int32)
    valid = np.zeros((n_episodes, MAX_STEPS), dtype=bool)
    next_observations = np.zeros((n_episodes, MAX_STEPS, read_action.OBS_DIM), dtype=np.float32)
    predict = np.zeros((n_episodes, MAX_STEPS), dtype=bool)
    groups = np.zeros((n_episodes,), dtype=np.int32)

    ep_idx = 0
    for seed_offset, seed in enumerate(seeds):
        for d1 in TRAIN_DELAYS:
            for d2 in TRAIN_DELAYS:
                for order in TRAIN_ORDERS:
                    for goal in TRAIN_GOALS:
                        for mode in modes:
                            pre_obs, acts = _rollout_demo(wm, seed, d1, d2, order, goal, mode)
                            n_steps = len(acts)
                            groups[ep_idx] = seed_offset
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


def batch_hash(batch: j264.TrainingBatch) -> str:
    """Deterministic SHA-256 hash over a TrainingBatch."""
    return memory_fit.batch_hash(batch)


def _checkpoint_filename(fit_seed: int) -> str:
    return f"revision_s{int(fit_seed)}.npz"


def run_fit(
    output_dir: Path,
    *,
    batch: Optional[j264.TrainingBatch] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    initializer: Optional[Callable[[int], Mapping[str, jax.Array]]] = None,
    experiment_id: Optional[str] = None,
    project_h0: bool = False,
    extra_frozen_rows: Optional[Mapping[str, Sequence[int]]] = None,
    train_seeds: Optional[Sequence[int]] = None,
    train_modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run sequential J314 fits and save verified checkpoints and manifest."""
    output_dir = Path(output_dir)
    memory_fit._refuse_overwrite(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_batch = training_batch() if batch is None else batch
    b_hash = batch_hash(train_batch)
    exp_id = EXPERIMENT_ID if experiment_id is None else experiment_id
    manifest_seeds = [int(s) for s in (TRAIN_SEEDS if train_seeds is None else train_seeds)]
    manifest_modes = [str(m) for m in (MODES if train_modes is None else train_modes)]

    checkpoints: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Dict[str, Any]] = {}

    for seed in fit_seeds:
        fit_kwargs: Dict[str, Any] = {
            "fit_seed": int(seed),
            "batch": train_batch,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
        }
        if initializer is not None:
            fit_kwargs["initial_params"] = initializer(int(seed))
        if project_h0:
            fit_kwargs["project_h0"] = True
        if extra_frozen_rows is not None:
            fit_kwargs["extra_frozen_rows"] = extra_frozen_rows
        params, record = memory_fit._fit_single_seed(**fit_kwargs)
        filename = _checkpoint_filename(int(seed))
        memory_fit._save_params_npz(output_dir / filename, params)
        checkpoints[str(int(seed))] = {
            "fit_seed": int(seed),
            "path": filename,
            "initial_fingerprint": record["initial_fingerprint"],
            "fingerprint": record["final_fingerprint"],
        }
        fits[str(int(seed))] = record

    manifest: Dict[str, Any] = {
        "experiment": exp_id,
        "frozen": True,
        "train_seeds": manifest_seeds,
        "train_delays": list(TRAIN_DELAYS),
        "train_modes": manifest_modes,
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
    if project_h0:
        manifest["project_h0"] = True
    if extra_frozen_rows is not None:
        manifest["extra_frozen_rows"] = {
            k: [int(r) for r in v] for k, v in extra_frozen_rows.items()
        }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_frozen(
    data_dir: Path,
    *,
    initializer: Optional[Callable[[int], Mapping[str, jax.Array]]] = None,
    experiment_id: Optional[str] = None,
    project_h0: bool = False,
    extra_frozen_rows: Optional[Mapping[str, Sequence[int]]] = None,
    expected_batch_hash: Optional[str] = None,
    train_seeds: Optional[Sequence[int]] = None,
    train_modes: Optional[Sequence[str]] = None,
) -> Dict[int, Dict[str, jax.Array]]:
    """Load and verify frozen J314 checkpoints keyed by integer fit seed."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_exp_id = EXPERIMENT_ID if experiment_id is None else experiment_id
    if manifest.get("experiment") != expected_exp_id:
        raise ValueError(f"Unexpected experiment: {manifest.get('experiment')!r}")
    if manifest.get("project_h0", False) is not project_h0:
        raise ValueError("Initial state projection mismatch")
    expected_extra = (
        None
        if extra_frozen_rows is None
        else {k: [int(r) for r in v] for k, v in extra_frozen_rows.items()}
    )
    if manifest.get("extra_frozen_rows") != expected_extra:
        raise ValueError("Extra frozen rows mismatch in manifest")
    if manifest.get("frozen") is not True:
        raise ValueError("Manifest is not marked frozen")
    expected_seeds = [int(s) for s in (TRAIN_SEEDS if train_seeds is None else train_seeds)]
    expected_modes = [str(m) for m in (MODES if train_modes is None else train_modes)]
    for field, expected in (("train_seeds", expected_seeds), ("train_delays", list(TRAIN_DELAYS)),
                            ("train_modes", expected_modes)):
        if manifest.get(field) != expected:
            raise ValueError(f"Incorrect {field} in training manifest")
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
    if manifest.get("num_train_examples") != TOTAL_TRAIN_EPISODES:
        raise ValueError(
            f"num_train_examples mismatch; expected {TOTAL_TRAIN_EPISODES}, "
            f"got {manifest.get('num_train_examples')!r}"
        )
    if not isinstance(manifest.get("batch_hash"), str) or len(manifest["batch_hash"]) != 64:
        raise ValueError("Invalid or missing batch_hash in manifest")

    target_batch_hash = (
        batch_hash(training_batch()) if expected_batch_hash is None else expected_batch_hash
    )
    if manifest["batch_hash"] != target_batch_hash:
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
        if entry.get("fit_seed") != seed or fit.get("fit_seed") != seed:
            raise ValueError(f"Incorrect fit identity for seed {seed}")
        expected_name = _checkpoint_filename(seed)
        if entry.get("path") != expected_name:
            raise ValueError(f"Unexpected checkpoint filename for seed {seed}")
        ckpt_path = data_dir / entry["path"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

        init_params = (
            memory_fit.init_memory_params(seed)
            if initializer is None
            else initializer(seed)
        )
        init_fp = read_action.param_fingerprint(init_params)
        if entry.get("initial_fingerprint") != init_fp or fit.get("initial_fingerprint") != init_fp:
            raise ValueError(f"Initial fingerprint mismatch for seed {seed}")

        params = memory_fit._load_params_npz(ckpt_path)
        for name, arr in params.items():
            if not bool(np.all(np.isfinite(np.asarray(arr)))):
                raise ValueError(f"Non-finite parameter {name!r} for seed {seed}")

        fp = read_action.param_fingerprint(params)
        if fp != entry.get("fingerprint") or fp != fit.get("final_fingerprint"):
            raise ValueError(f"Final fingerprint mismatch for seed {seed}")
        if not fit.get("frozen_rows_byte_equal") or not memory_fit.verify_frozen_rows_byte_equal(
            init_params, params
        ):
            raise ValueError(f"Frozen comparison rows corrupted for seed {seed}")
        if extra_frozen_rows is not None and (
            not fit.get("extra_frozen_rows_byte_equal")
            or not memory_fit.verify_extra_frozen_rows_byte_equal(
                init_params, params, extra_frozen_rows
            )
        ):
            raise ValueError(f"Extra frozen rows corrupted for seed {seed}")
        history = fit.get("history")
        if not isinstance(history, list) or len(history) != DEFAULT_EPOCHS:
            raise ValueError(f"Epoch history length mismatch for seed {seed}")

        for epoch, metrics in enumerate(history):
            if metrics.get("epoch") != epoch or not np.isfinite(metrics.get("ce_loss", np.nan)):
                raise ValueError(f"Invalid history for seed {seed} epoch {epoch}")
        loaded[int(seed)] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J314-revision-fit CLI")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for frozen J314 checkpoints and manifest (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_fit(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
