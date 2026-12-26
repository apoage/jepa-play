"""J280-joint-route: One cell chooses routes and keeps prior stopping.

Prepends a single route-independent tag root (-1, vector e1, edge 0 to old root)
to J279 ``preview_worlds`` so legacy ``SAVE`` and preview ``INSPECT_0`` are
unambiguous under the J260 restricted observation view.

API:
    - ``tagged(world) -> BranchWorld``
    - ``TaggedPolicy(fixed_side=None, reset_at_fork=False)``
    - ``joint_batch() -> j264.TrainingBatch``
    - ``batch_hash(batch) -> str``
    - ``run_joint_fit(data_dir) -> dict``
    - ``load_frozen(data_dir) -> dict[str, dict[str, jax.Array]]``

CLI (fit only, refuses overwrite):
    python -m experiments.joint_route --data-dir .data/j280/first
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import control_traces as j264
from experiments import learned_choice as j267
from experiments import preview_worlds as j279
from experiments import written_controller as j261
from jepa_play import recurrent as j272

EXPERIMENT_ID: str = "J280-joint-route"
TAG_ROOT_ID: int = -1
PREVIEW_TRAIN_SEED: int = 2401
PREVIEW_TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
PREVIEW_TRAIN_QUARTETS_PER_DELAY: int = 192
PREVIEW_TRAIN_EPISODES: int = len(PREVIEW_TRAIN_DELAYS) * PREVIEW_TRAIN_QUARTETS_PER_DELAY * 4  # 1536
TOTAL_TRAIN_EPISODES: int = j264.NUM_EPISODES + PREVIEW_TRAIN_EPISODES  # 3072

FIT_ARMS: Tuple[str, ...] = ("aligned",)
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)

# Shared fixed tag root vector e1 (index 1) across all routes and delays.
TAG_VEC: np.ndarray = np.zeros(j257.VEC_DIM, dtype=np.float32)
TAG_VEC[1] = np.float32(1.0)
TAG_VEC.setflags(write=False)

# Indices inside J260 pack() output (width 78).
_CUR_SLICE = slice(0, j257.VEC_DIM)
_GOAL_SLICE = slice(j257.VEC_DIM, 2 * j257.VEC_DIM)
_OUTCOME_START = 2 * j257.VEC_DIM + j257.NUM_ACTIONS
_INITIAL_IDX = _OUTCOME_START + j257.OUTCOME_INITIAL


def tagged_budget_for_delay(delay: int) -> int:
    """Exact optimal operation budget for a tagged preview world (delay + 5)."""
    return j279.budget_for_delay(delay) + 1


def tagged(world: j257.BranchWorld) -> j257.BranchWorld:
    """Prepend ONE new root (-1) with vector e1 and edge 0 to ``world.root_id``."""
    if TAG_ROOT_ID in world.node_vecs:
        raise ValueError(f"World {world.world_id!r} already contains tag root id {TAG_ROOT_ID}")
    node_vecs = dict(world.node_vecs)
    node_vecs[TAG_ROOT_ID] = TAG_VEC.copy()
    edges = dict(world.edges)
    edges[(TAG_ROOT_ID, 0)] = world.root_id
    return dataclasses.replace(
        world,
        root_id=TAG_ROOT_ID,
        node_vecs=node_vecs,
        edges=edges,
    )


def _is_vec_equal(a: np.ndarray, b: np.ndarray, atol: float = 1e-6) -> bool:
    return bool(np.allclose(a, b, atol=atol, rtol=0.0))


class TaggedPolicy:
    """BranchEnv policy reading J260 restricted ``pack(obs)`` only.

    Protocol:
        - At initial tag root (``TAG_VEC == e1``): issue ``INSPECT_0``.
        - At preview 0: record ``first_matched = (cur == goal)``, issue ``INSPECT_0``.
        - In transit: issue ``INSPECT_0`` until fork landmark (``FORK_VEC == e0``).
        - At fork landmark: choose ``INSPECT_0`` if ``first_matched`` else ``INSPECT_1``
          (or ``fixed_side`` when set; resets ``first_matched`` if ``reset_at_fork``).
        - At leaf: issue ``ANSWER``.
    """

    def __init__(
        self,
        fixed_side: Optional[int] = None,
        *,
        reset_at_fork: bool = False,
    ) -> None:
        if fixed_side is not None and fixed_side not in (0, 1):
            raise ValueError(f"fixed_side must be None, 0, or 1, got {fixed_side!r}")
        self.fixed_side = fixed_side
        self.reset_at_fork = reset_at_fork

    def init_state(self) -> Dict[str, Any]:
        return {"phase": "start", "first_matched": False}

    def step(
        self,
        obs: j257.Observation,
        state: Dict[str, Any],
    ) -> Tuple[int, Dict[str, Any]]:
        packed = j260.pack(obs)
        cur = packed[_CUR_SLICE]
        goal = packed[_GOAL_SLICE]
        is_initial = float(packed[_INITIAL_IDX]) > 0.5
        phase = state["phase"]
        first_matched = bool(state["first_matched"])

        if phase == "leaf":
            return j257.ANSWER, {"phase": "leaf", "first_matched": first_matched}

        if phase == "start" or is_initial:
            return j257.INSPECT_0, {"phase": "preview0", "first_matched": False}

        if phase == "preview0":
            matched = _is_vec_equal(cur, goal)
            return j257.INSPECT_0, {"phase": "transit", "first_matched": matched}

        if _is_vec_equal(cur, j279.FORK_VEC):
            if self.reset_at_fork:
                first_matched = False
            if self.fixed_side is not None:
                action = j257.INSPECT_0 if self.fixed_side == 0 else j257.INSPECT_1
            else:
                action = j257.INSPECT_0 if first_matched else j257.INSPECT_1
            return action, {"phase": "leaf", "first_matched": first_matched}

        return j257.INSPECT_0, {"phase": "transit", "first_matched": first_matched}


def _pack_preview_quartets(
    quartets: Sequence[j279.PreviewQuartet],
    start_group_id: int,
) -> j264.TrainingBatch:
    """Roll out tagged preview quartets in generated/presentation order into a TrainingBatch."""
    num_episodes = sum(len(q.ordered_worlds()) for q in quartets)
    observations = np.zeros((num_episodes, j257.MAX_OPS, j260.PACK_DIM), dtype=np.float32)
    actions = np.zeros((num_episodes, j257.MAX_OPS), dtype=np.int32)
    valid = np.zeros((num_episodes, j257.MAX_OPS), dtype=bool)
    next_observations = np.zeros((num_episodes, j257.MAX_OPS, j260.PACK_DIM), dtype=np.float32)
    predict = np.zeros((num_episodes, j257.MAX_OPS), dtype=bool)
    groups = np.zeros((num_episodes,), dtype=np.int32)

    ep_idx = 0
    group_id = int(start_group_id)

    for quartet in quartets:
        max_ops = tagged_budget_for_delay(quartet.delay)
        if max_ops > j257.MAX_OPS:
            raise ValueError(f"Tagged budget {max_ops} exceeds MAX_OPS={j257.MAX_OPS}")
        for world in quartet.ordered_worlds():
            tw = tagged(world)
            policy = TaggedPolicy()
            result = j260.run_episode_view(
                tw,
                policy,
                view="restricted",
                pair_id=quartet.group_id,
                max_ops=max_ops,
            )
            j257.verify_replay(tw, result.trace, max_ops=max_ops)
            if not result.correct:
                raise RuntimeError(
                    f"TaggedPolicy failed on {tw.world_id} (group={quartet.group_id})"
                )

            trace = result.trace
            n_steps = len(trace.actions)
            if n_steps == 0 or n_steps > j257.MAX_OPS:
                raise RuntimeError(f"Unexpected step count {n_steps} for {tw.world_id}")

            groups[ep_idx] = group_id
            for t in range(n_steps):
                action = int(trace.actions[t])
                if not (0 <= action < j257.NUM_ACTIONS):
                    raise RuntimeError(f"Invalid action {action} in {tw.world_id}")
                observations[ep_idx, t] = j260.pack(trace.observations[t])
                actions[ep_idx, t] = action
                valid[ep_idx, t] = True

                is_last = t == n_steps - 1
                if (
                    (action in j264.PREDICT_ACTIONS)
                    and (not is_last)
                    and (t + 1 < len(trace.observations))
                ):
                    next_observations[ep_idx, t] = j260.pack(trace.observations[t + 1])
                    predict[ep_idx, t] = True

            ep_idx += 1
        group_id += 1

    return j264.TrainingBatch(
        observations=observations,
        actions=actions,
        valid=valid,
        next_observations=next_observations,
        predict=predict,
        groups=groups,
    )


def concat_batches(
    legacy: j264.TrainingBatch,
    preview: j264.TrainingBatch,
) -> j264.TrainingBatch:
    """Concatenate legacy and preview TrainingBatch objects without mutation."""
    return j264.TrainingBatch(
        observations=np.concatenate([legacy.observations, preview.observations], axis=0),
        actions=np.concatenate([legacy.actions, preview.actions], axis=0),
        valid=np.concatenate([legacy.valid, preview.valid], axis=0),
        next_observations=np.concatenate([legacy.next_observations, preview.next_observations], axis=0),
        predict=np.concatenate([legacy.predict, preview.predict], axis=0),
        groups=np.concatenate([legacy.groups, preview.groups], axis=0),
    )


def joint_batch() -> j264.TrainingBatch:
    """Build J280 joint training batch: J264 (seed 1201, 1536) + J279 tagged (seed 2401, d=1,2, 192 each)."""
    legacy = j264.training_batch()
    next_group_id = int(np.max(legacy.groups)) + 1 if legacy.groups.size > 0 else 0

    quartets: List[j279.PreviewQuartet] = []
    for delay in PREVIEW_TRAIN_DELAYS:
        quartets.extend(
            j279.preview_worlds(
                seed=PREVIEW_TRAIN_SEED,
                n=PREVIEW_TRAIN_QUARTETS_PER_DELAY,
                delay=delay,
            )
        )

    preview = _pack_preview_quartets(quartets, start_group_id=next_group_id)
    return concat_batches(legacy, preview)


def batch_hash(batch: j264.TrainingBatch) -> str:
    """Compute a deterministic SHA-256 hash over a TrainingBatch."""
    h = hashlib.sha256()
    for name in ("observations", "actions", "valid", "next_observations", "predict", "groups"):
        arr = np.ascontiguousarray(getattr(batch, name))
        h.update(name.encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _refuse_overwrite(data_dir: Path) -> None:
    if data_dir.exists():
        if not data_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {data_dir}")
        if any(data_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: {data_dir}"
            )


def _save_metadata(
    data_dir: Path,
    manifest: Mapping[str, Any],
    train_batch: j264.TrainingBatch,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "legacy_seed": j264.TRAIN_SEED,
        "legacy_episodes": j264.NUM_EPISODES,
        "preview_seed": PREVIEW_TRAIN_SEED,
        "preview_delays": list(PREVIEW_TRAIN_DELAYS),
        "preview_quartets_per_delay": PREVIEW_TRAIN_QUARTETS_PER_DELAY,
        "preview_episodes": PREVIEW_TRAIN_EPISODES,
        "total_episodes": int(train_batch.observations.shape[0]),
        "batch_hash": batch_hash(train_batch),
        "arms": list(FIT_ARMS),
        "fit_seeds": list(FIT_SEEDS),
        "epochs": j273.DEFAULT_EPOCHS,
        "batch_size": j273.DEFAULT_BATCH_SIZE,
        "lr": float(j273.DEFAULT_LR),
        "checkpoints": {
            k: v["fingerprint"] for k, v in manifest["checkpoints"].items()
        },
        "j273_manifest_experiment": manifest["experiment"],
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "j280_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_joint_fit(
    data_dir: Path,
    *,
    batch: Optional[j264.TrainingBatch] = None,
) -> Dict[str, Any]:
    """Run J273 aligned-only fit on ``joint_batch()`` and save J280 provenance metadata."""
    data_dir = Path(data_dir)
    _refuse_overwrite(data_dir)

    train_batch = joint_batch() if batch is None else batch
    manifest = j273.run_fit(
        data_dir=data_dir,
        batch=train_batch,
        arms=FIT_ARMS,
        fit_seeds=FIT_SEEDS,
        epochs=j273.DEFAULT_EPOCHS,
        batch_size=j273.DEFAULT_BATCH_SIZE,
        lr=j273.DEFAULT_LR,
    )
    return _save_metadata(data_dir, manifest, train_batch)


def load_frozen(data_dir: Path) -> Dict[str, Dict[str, jax.Array]]:
    """Load and verify frozen J280 checkpoints keyed as J273 (including ``authored``)."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    meta_path = data_dir / "j280_metadata.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing J280 metadata: {meta_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if meta.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"Unexpected experiment: {meta.get('experiment')!r}")
    if meta.get("arms") != list(FIT_ARMS) or manifest.get("arms") != list(FIT_ARMS):
        raise ValueError("Arms mismatch in J280 metadata/manifest")
    if meta.get("fit_seeds") != list(FIT_SEEDS) or manifest.get("fit_seeds") != list(FIT_SEEDS):
        raise ValueError("Fit seeds mismatch in J280 metadata/manifest")
    if (
        meta.get("epochs") != j273.DEFAULT_EPOCHS
        or meta.get("batch_size") != j273.DEFAULT_BATCH_SIZE
        or float(meta.get("lr", -1.0)) != float(j273.DEFAULT_LR)
        or manifest.get("epochs") != j273.DEFAULT_EPOCHS
        or manifest.get("batch_size") != j273.DEFAULT_BATCH_SIZE
        or float(manifest.get("lr", -1.0)) != float(j273.DEFAULT_LR)
    ):
        raise ValueError("Training schedule mismatch in J280 metadata/manifest")
    if not isinstance(meta.get("batch_hash"), str) or len(meta["batch_hash"]) != 64:
        raise ValueError("Invalid or missing batch_hash in J280 metadata")

    expected = dict(legacy_seed=j264.TRAIN_SEED, legacy_episodes=j264.NUM_EPISODES,
                    preview_seed=PREVIEW_TRAIN_SEED, preview_delays=list(PREVIEW_TRAIN_DELAYS),
                    preview_quartets_per_delay=PREVIEW_TRAIN_QUARTETS_PER_DELAY,
                    preview_episodes=PREVIEW_TRAIN_EPISODES,
                    total_episodes=j264.NUM_EPISODES + PREVIEW_TRAIN_EPISODES)
    if (any(meta.get(k) != v for k, v in expected.items())
            or manifest.get("frozen") is not True
            or manifest.get("num_train_examples") != expected["total_episodes"]
            or manifest.get("train_seed") != j264.TRAIN_SEED
            or batch_hash(joint_batch()) != meta["batch_hash"]):
        raise ValueError("Training data provenance mismatch")

    expected_keys = ["authored"] + [f"aligned_s{s}" for s in FIT_SEEDS]
    ckpts = manifest.get("checkpoints", {})
    meta_ckpts = meta.get("checkpoints", {})
    if set(ckpts.keys()) != set(expected_keys) or set(meta_ckpts.keys()) != set(expected_keys):
        raise ValueError(f"Checkpoint keys mismatch; expected {expected_keys}")

    authored_ref_fp = j272.param_fingerprint(j261.build_params())
    loaded: Dict[str, Dict[str, jax.Array]] = {}

    for key in expected_keys:
        entry = ckpts[key]
        ckpt_path = data_dir / entry["path"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
        params = j267.load_params_npz(ckpt_path)
        j272.validate_params(params)
        fp = j272.param_fingerprint(params)
        if fp != entry["fingerprint"] or fp != meta_ckpts[key]:
            raise ValueError(f"Fingerprint mismatch for checkpoint {key!r}")

        if key == "authored":
            if fp != authored_ref_fp:
                raise ValueError("Authored checkpoint does not match j261.build_params()")
        else:
            fit_seed = int(entry["fit_seed"])
            fit = manifest["fits"][key]
            if (key != f"aligned_s{fit_seed}" or fit["fit_seed"] != fit_seed
                    or fit["arm"] != "aligned" or entry["arm"] != "aligned"
                    or fit["final_fingerprint"] != fp or not fit["frozen_rows_byte_equal"]
                    or len(fit["history"]) != j273.DEFAULT_EPOCHS):
                raise ValueError("Inconsistent fit history")
            init_params = j273.init_arm_params(fit_seed, "aligned")
            if not j273.verify_frozen_rows_byte_equal(init_params, params, "aligned"):
                raise ValueError(f"Frozen comparison rows corrupted for {key!r}")

        loaded[key] = params

    return loaded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J280-joint-route fit CLI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Output directory for frozen J280 checkpoints and metadata (must not exist / be empty)",
    )
    args = parser.parse_args(argv)
    run_joint_fit(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
