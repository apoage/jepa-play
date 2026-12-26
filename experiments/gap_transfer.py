"""J286-gap-transfer: Learn a reusable refusal while keeping backtracking.

Reuses matched J280 baseline checkpoints and fits two separate arms
(``train0``, ``train1``) using J273 ``aligned``-only training with seeds
2501..2503. Each arm starts from unmodified ``j280.joint_batch()`` and
replaces preview demonstrations on the named winning side of every EVEN
(zero-based) quartet index for each training delay (1, 2) with missing-edge
twins executed via ``j285.ScriptAbstainPolicy`` in ``BranchEnv``.

Implementation only pending J285 review; lead executes production fits and
evaluation. No raw params outside ignored directories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import control_traces as j264
from experiments import joint_route as j280
from experiments import learned_choice as j267
from experiments import preview_gaps as j285
from jepa_play import recurrent as j272

EXPERIMENT_ID: str = "J286-gap-transfer"
FIT_ARMS: Tuple[str, ...] = ("train0", "train1")
ARM_SIDES: Dict[str, int] = {"train0": 0, "train1": 1}
FIT_SEEDS: Tuple[int, ...] = j280.FIT_SEEDS  # (2501, 2502, 2503)
FIT_KEYS: Tuple[str, ...] = tuple(f"aligned_s{s}" for s in FIT_SEEDS)

TRAIN_PREVIEW_SEED: int = j280.PREVIEW_TRAIN_SEED  # 2401
TRAIN_ORDER_SEED: int = 3401
TRAIN_DELAYS: Tuple[int, ...] = j280.PREVIEW_TRAIN_DELAYS  # (1, 2)
TRAIN_QUARTETS_PER_DELAY: int = j280.PREVIEW_TRAIN_QUARTETS_PER_DELAY  # 192
LEGACY_OFFSET: int = j264.NUM_EPISODES  # 1536
EXPECTED_CHANGED_PER_ARM: int = len(TRAIN_DELAYS) * (TRAIN_QUARTETS_PER_DELAY // 2) * 2  # 384

_OUTCOME_START: int = 2 * j257.VEC_DIM + j257.NUM_ACTIONS
_MISSING_IDX: int = _OUTCOME_START + j257.OUTCOME_MISSING_EDGE


def _run_script_missing_trace(
    world: j257.BranchWorld,
    *,
    budget: int,
    fork_node: int,
) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Execute ``ScriptAbstainPolicy`` in ``BranchEnv`` on a missing twin.

    Returns ``(packed_obs, actions, correct, observed_missing)``.
    """
    env = j257.BranchEnv(world, max_ops=budget, extra_forks=frozenset({fork_node}))
    policy = j285.ScriptAbstainPolicy()
    obs = env.reset()
    state = policy.init_state()

    packed_list: List[np.ndarray] = []
    action_list: List[int] = []
    done = False
    while not done:
        packed_list.append(j260.pack(obs).astype(np.float32, copy=True))
        action, state = policy.step(obs, state)
        action = int(action)
        obs, _outcome, done = env.step(action)
        action_list.append(action)

    correct, _premature = env.score()
    observed_missing = (
        world.hidden_edge in env._absences if world.hidden_edge is not None else False
    )
    return (
        np.stack(packed_list, axis=0),
        np.asarray(action_list, dtype=np.int32),
        bool(correct),
        bool(observed_missing),
    )


def build_arm_batch(
    base_batch: j264.TrainingBatch,
    arm_side: int,
    *,
    preview_seed: int = TRAIN_PREVIEW_SEED,
    order_seed: int = TRAIN_ORDER_SEED,
    delays: Sequence[int] = TRAIN_DELAYS,
    quartets_per_delay: int = TRAIN_QUARTETS_PER_DELAY,
    legacy_offset: int = LEGACY_OFFSET,
) -> j264.TrainingBatch:
    """Replace winning-side preview demos on EVEN quartets with missing twins.

    Preserves presentation order, ``valid``, ``predict``, ``groups``, and all
    legacy rows. Only the terminal observation, terminal action (``ABSTAIN``),
    and corresponding previous ``next_observations`` change on replaced rows.
    """
    if arm_side not in (0, 1):
        raise ValueError(f"arm_side must be 0 or 1, got {arm_side!r}")

    observations = base_batch.observations.copy()
    actions = base_batch.actions.copy()
    valid = base_batch.valid.copy()
    next_observations = base_batch.next_observations.copy()
    predict = base_batch.predict.copy()
    groups = base_batch.groups.copy()

    by_delay = j285.build_quartet_twins(
        seed=preview_seed,
        n_per_delay=quartets_per_delay,
        delays=delays,
        order_seed=order_seed,
    )

    changed_episodes = 0
    delay_offset = 0
    for delay in delays:
        quartets = by_delay[delay]
        for q_idx, quartet in enumerate(quartets):
            for p_idx, pair in enumerate(quartet.pairs):
                ep_idx = legacy_offset + delay_offset + q_idx * 4 + p_idx
                n_steps = int(valid[ep_idx].sum())
                if n_steps < 2:
                    raise ValueError(f"Episode {ep_idx} has unexpected step count {n_steps}")

                if q_idx % 2 == 0 and pair.winning_side == arm_side:
                    new_obs, new_actions, correct, observed_missing = _run_script_missing_trace(
                        pair.missing,
                        budget=pair.budget,
                        fork_node=pair.fork_node,
                    )
                    if not correct or not observed_missing:
                        raise RuntimeError(
                            f"ScriptAbstainPolicy failed on {pair.pair_id} "
                            f"(correct={correct}, observed_missing={observed_missing})"
                        )
                    if new_obs.shape[0] != n_steps or new_actions.shape[0] != n_steps:
                        raise RuntimeError(
                            f"Step count mismatch on {pair.pair_id}: "
                            f"got {new_obs.shape[0]}, expected {n_steps}"
                        )
                    if int(new_actions[n_steps - 1]) != j257.ABSTAIN:
                        raise RuntimeError(
                            f"Expected terminal ABSTAIN on {pair.pair_id}, "
                            f"got {new_actions[n_steps - 1]}"
                        )
                    if float(new_obs[n_steps - 1, _MISSING_IDX]) <= 0.5:
                        raise RuntimeError(
                            f"Terminal obs missing OUTCOME_MISSING_EDGE on {pair.pair_id}"
                        )

                    # Pre-action prefix through fork attempt must be byte-identical.
                    if not np.array_equal(
                        observations[ep_idx, : n_steps - 1], new_obs[: n_steps - 1]
                    ):
                        raise RuntimeError(f"Pre-action obs prefix mismatch on {pair.pair_id}")
                    if not np.array_equal(
                        actions[ep_idx, : n_steps - 1], new_actions[: n_steps - 1]
                    ):
                        raise RuntimeError(f"Pre-action action prefix mismatch on {pair.pair_id}")
                    if not bool(predict[ep_idx, n_steps - 2]):
                        raise RuntimeError(
                            f"Expected predict=True at step {n_steps - 2} on {pair.pair_id}"
                        )

                    observations[ep_idx, n_steps - 1] = new_obs[n_steps - 1]
                    actions[ep_idx, n_steps - 1] = np.int32(j257.ABSTAIN)
                    next_observations[ep_idx, n_steps - 2] = new_obs[n_steps - 1]
                    changed_episodes += 1
                else:
                    # Assert no missing preview demos on opposite side or odd quartets.
                    if np.any(observations[ep_idx, :n_steps, _MISSING_IDX] > 0.5):
                        raise RuntimeError(
                            f"Unexpected missing-edge observation on unchanged episode {ep_idx} "
                            f"(pair={pair.pair_id}, side={pair.winning_side}, arm_side={arm_side})"
                        )
        delay_offset += len(quartets) * 4

    expected_changed = len(delays) * ((quartets_per_delay + 1) // 2) * 2
    if changed_episodes != expected_changed:
        raise RuntimeError(
            f"Changed episode count mismatch: got {changed_episodes}, expected {expected_changed}"
        )

    # Confirm masks, groups, and step counts are completely unchanged.
    if not (
        np.array_equal(valid, base_batch.valid)
        and np.array_equal(predict, base_batch.predict)
        and np.array_equal(groups, base_batch.groups)
    ):
        raise RuntimeError("valid, predict, or groups changed unexpectedly")

    return j264.TrainingBatch(
        observations=observations,
        actions=actions,
        valid=valid,
        next_observations=next_observations,
        predict=predict,
        groups=groups,
    )


def _refuse_overwrite(output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: {output_dir}"
            )


def _save_arm_metadata(
    arm_dir: Path,
    arm: str,
    manifest: Mapping[str, Any],
    train_batch: j264.TrainingBatch,
    base_batch_hash: str,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "arm": arm,
        "arm_side": ARM_SIDES[arm],
        "base_batch_hash": base_batch_hash,
        "batch_hash": j280.batch_hash(train_batch),
        "preview_seed": TRAIN_PREVIEW_SEED,
        "order_seed": TRAIN_ORDER_SEED,
        "preview_delays": list(TRAIN_DELAYS),
        "preview_quartets_per_delay": TRAIN_QUARTETS_PER_DELAY,
        "legacy_episodes": LEGACY_OFFSET,
        "total_episodes": int(train_batch.observations.shape[0]),
        "changed_episodes": EXPECTED_CHANGED_PER_ARM,
        "fit_seeds": list(FIT_SEEDS),
        "epochs": j273.DEFAULT_EPOCHS,
        "batch_size": j273.DEFAULT_BATCH_SIZE,
        "lr": float(j273.DEFAULT_LR),
        "checkpoints": {
            k: v["fingerprint"] for k, v in manifest["checkpoints"].items()
        },
        "j273_manifest_experiment": manifest["experiment"],
    }
    meta_path = arm_dir / "j286_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_fits(
    output_dir: Path,
    *,
    base_batch: Optional[j264.TrainingBatch] = None,
) -> Dict[str, Any]:
    """Run fresh ``train0`` and ``train1`` J273 aligned-only fits."""
    output_dir = Path(output_dir)
    _refuse_overwrite(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base = j280.joint_batch() if base_batch is None else base_batch
    base_hash = j280.batch_hash(base)

    metas: Dict[str, Any] = {}
    for arm in FIT_ARMS:
        arm_dir = output_dir / arm
        arm_batch = build_arm_batch(base, ARM_SIDES[arm])
        manifest = j273.run_fit(
            data_dir=arm_dir,
            batch=arm_batch,
            arms=("aligned",),
            fit_seeds=FIT_SEEDS,
            epochs=j273.DEFAULT_EPOCHS,
            batch_size=j273.DEFAULT_BATCH_SIZE,
            lr=j273.DEFAULT_LR,
        )
        metas[arm] = _save_arm_metadata(arm_dir, arm, manifest, arm_batch, base_hash)
    return metas


def _verify_and_load_arm(
    arm_dir: Path,
    arm: str,
    expected_base_hash: str,
    expected_batch_hash: str,
    baseline_init_fps: Mapping[int, str],
) -> Dict[str, Dict[str, jax.Array]]:
    manifest_path = arm_dir / "manifest.json"
    meta_path = arm_dir / "j286_metadata.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing J286 metadata: {meta_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if meta.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment in {arm}: {meta.get('experiment')!r}")
    if meta.get("arm") != arm or meta.get("arm_side") != ARM_SIDES[arm]:
        raise ValueError(f"Arm mismatch in {arm} metadata")
    if meta.get("base_batch_hash") != expected_base_hash:
        raise ValueError(f"Base batch hash mismatch in {arm}")
    if meta.get("batch_hash") != expected_batch_hash:
        raise ValueError(f"Arm batch hash mismatch in {arm}")
    if (
        meta.get("preview_seed") != TRAIN_PREVIEW_SEED
        or meta.get("order_seed") != TRAIN_ORDER_SEED
        or meta.get("preview_delays") != list(TRAIN_DELAYS)
        or meta.get("preview_quartets_per_delay") != TRAIN_QUARTETS_PER_DELAY
        or meta.get("legacy_episodes") != LEGACY_OFFSET
        or meta.get("total_episodes") != j280.TOTAL_TRAIN_EPISODES
        or meta.get("changed_episodes") != EXPECTED_CHANGED_PER_ARM
    ):
        raise ValueError(f"Provenance mismatch in {arm}")
    if (
        manifest.get("arms") != ["aligned"]
        or manifest.get("fit_seeds") != list(FIT_SEEDS)
        or meta.get("fit_seeds") != list(FIT_SEEDS)
        or manifest.get("epochs") != j273.DEFAULT_EPOCHS
        or meta.get("epochs") != j273.DEFAULT_EPOCHS
        or manifest.get("batch_size") != j273.DEFAULT_BATCH_SIZE
        or meta.get("batch_size") != j273.DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(j273.DEFAULT_LR)
        or float(meta.get("lr", -1.0)) != float(j273.DEFAULT_LR)
        or manifest.get("frozen") is not True
        or manifest.get("num_train_examples") != j280.TOTAL_TRAIN_EPISODES
    ):
        raise ValueError(f"Training schedule mismatch in {arm}")

    expected_ckpt_keys = ["authored"] + list(FIT_KEYS)
    ckpts = manifest.get("checkpoints", {})
    meta_ckpts = meta.get("checkpoints", {})
    if set(ckpts.keys()) != set(expected_ckpt_keys) or set(meta_ckpts.keys()) != set(expected_ckpt_keys):
        raise ValueError(f"Checkpoint keys mismatch in {arm}")

    loaded: Dict[str, Dict[str, jax.Array]] = {}
    for fit_seed in FIT_SEEDS:
        key = f"aligned_s{fit_seed}"
        entry = ckpts[key]
        ckpt_path = arm_dir / entry["path"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
        params = j267.load_params_npz(ckpt_path)
        j272.validate_params(params)
        fp = j272.param_fingerprint(params)
        if fp != entry["fingerprint"] or fp != meta_ckpts[key]:
            raise ValueError(f"Fingerprint mismatch for {arm}/{key}")

        fit = manifest["fits"][key]
        if (
            fit["fit_seed"] != fit_seed
            or fit["arm"] != "aligned"
            or entry["arm"] != "aligned"
            or fit["final_fingerprint"] != fp
            or not fit["frozen_rows_byte_equal"]
            or len(fit["history"]) != j273.DEFAULT_EPOCHS
        ):
            raise ValueError(f"Inconsistent fit record for {arm}/{key}")

        init_params = j273.init_arm_params(fit_seed, "aligned")
        init_fp = fit["initial_fingerprint"]
        if init_fp != baseline_init_fps[fit_seed]:
            raise ValueError(f"Initial fingerprint mismatch vs baseline for {arm}/{key}")
        if not j273.verify_frozen_rows_byte_equal(init_params, params, "aligned"):
            raise ValueError(f"Frozen comparison rows corrupted for {arm}/{key}")

        loaded[key] = params
    return loaded


def load_verified(
    output_dir: Path,
    baseline_dir: Path,
) -> Dict[str, Dict[str, Dict[str, jax.Array]]]:
    """Load and verify baseline, train0, and train1 checkpoints (no authored).

    Returns ``{"baseline": {...}, "train0": {...}, "train1": {...}}`` where each
    inner dict maps ``aligned_s2501``..``aligned_s2503`` to params.
    """
    output_dir = Path(output_dir)
    baseline_dir = Path(baseline_dir)

    baseline_all = j280.load_frozen(baseline_dir)
    baseline = {k: baseline_all[k] for k in FIT_KEYS}

    # Compare recorded training starts. Reinitializing twice on CPU only
    # verifies CPU determinism and can differ slightly from the GPU run.
    source = json.loads((baseline_dir / "manifest.json").read_text())
    baseline_init_fps = {
        s: source["fits"][f"aligned_s{s}"]["initial_fingerprint"]
        for s in FIT_SEEDS
    }

    base_batch = j280.joint_batch()
    base_hash = j280.batch_hash(base_batch)

    result: Dict[str, Dict[str, Dict[str, jax.Array]]] = {"baseline": baseline}
    for arm in FIT_ARMS:
        arm_batch = build_arm_batch(base_batch, ARM_SIDES[arm])
        expected_arm_hash = j280.batch_hash(arm_batch)
        result[arm] = _verify_and_load_arm(
            output_dir / arm,
            arm,
            base_hash,
            expected_arm_hash,
            baseline_init_fps,
        )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J286-gap-transfer fit CLI")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh output directory for train0 and train1 fits",
    )
    args = parser.parse_args(argv)
    run_fits(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
