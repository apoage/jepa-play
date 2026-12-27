"""J612-live-fit: Fit a learned (7, 33) read_map on frozen J598 predictive features.

Precomputes base logits and J611 live predictor features on frozen
teacher-forced observations via ``jax.lax.scan`` calling
``live_predictor.features``, then runs 500 full-batch Adam updates (lr=0.05)
on ``read_map`` only using equal valid-step action cross-entropy.

Trains ``normal`` and ``shuffled`` arms independently for each paired
checkpoint:
  - ``rotated_2901`` <-> ``jepa/11.npz``
  - ``rotated_2902`` <-> ``jepa/12.npz``
  - ``rotated_2903`` <-> ``jepa/13.npz``

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.live_prediction_fit --base DIR --predictive DIR --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.contrast_live import load_dense_policy

EXPERIMENT_ID: str = "J612-live-fit"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
PREDICTIVE_SEEDS: Tuple[str, ...] = ("11", "12", "13")
POLICY_TO_PREDICTIVE: Dict[str, str] = dict(zip(EXPECTED_POLICIES, PREDICTIVE_SEEDS))

TRAIN_ARMS: Tuple[str, ...] = ("normal", "shuffled")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(612000, 612064))
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
STEPS: int = 500
LEARNING_RATE: float = 0.05
LOG_STEPS: Tuple[int, ...] = (0, 50, 250, 500)
TRAINABLE_KEYS: Tuple[str, ...] = ("read_map",)
READ_MAP_SHAPE: Tuple[int, int] = (7, 33)


def _get_live_predictor() -> Any:
    from experiments import live_predictor

    return live_predictor


def _get_predictive_eval() -> Any:
    from experiments import predictive_eval

    return predictive_eval


def _get_vector_batch() -> Any:
    from experiments import vector_batch

    return vector_batch


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _assert_finite_tree(tree: Mapping[str, Any], label: str) -> None:
    for key, val in tree.items():
        if not bool(jnp.all(jnp.isfinite(val))):
            raise FloatingPointError(f"Non-finite values in {label}[{key!r}]")


def load_sources(
    base: Path | str,
    predictive: Path | str,
    name: str,
) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array], Dict[str, jax.Array]]:
    """Load paired aligned base policy and frozen predictive checkpoint.

    Returns ``(base_dict, params_dict, target_dict)`` as FP32 JAX array dicts.
    """
    if name not in POLICY_TO_PREDICTIVE:
        raise ValueError(
            f"Unknown policy name {name!r}; expected one of {EXPECTED_POLICIES}"
        )
    base_path = Path(base) / f"{name}.npz"
    pred_seed = POLICY_TO_PREDICTIVE[name]
    pred_path = Path(predictive) / "jepa" / f"{pred_seed}.npz"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Predictive checkpoint not found: {pred_path}")

    base_params = load_dense_policy(base_path)
    predictive_eval = _get_predictive_eval()
    raw_params, raw_target = predictive_eval.load_checkpoint(pred_path)

    params = {str(k): jnp.asarray(v, dtype=jnp.float32) for k, v in raw_params.items()}
    target = {str(k): jnp.asarray(v, dtype=jnp.float32) for k, v in raw_target.items()}
    _assert_finite_tree(params, f"params({pred_path.name})")
    _assert_finite_tree(target, f"target({pred_path.name})")
    return base_params, params, target


def _extract_batch_arrays(
    batch: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(observations, targets, valid_mask)`` as numpy arrays."""

    def _pick(names: Sequence[str]) -> Any:
        if isinstance(batch, Mapping):
            for name in names:
                if name in batch:
                    return batch[name]
        else:
            for name in names:
                if hasattr(batch, name):
                    return getattr(batch, name)
        raise KeyError(f"Batch missing required field; tried {list(names)}")

    obs = np.asarray(_pick(("observations", "obs")), dtype=np.float32)
    targets = np.asarray(_pick(("targets", "actions", "labels")), dtype=np.int32)
    mask = np.asarray(_pick(("valid", "mask", "valid_mask")), dtype=np.float32)

    if obs.ndim != 3:
        raise ValueError(
            f"Expected observations shape (B, T, D), got {obs.shape}"
        )
    if targets.shape != mask.shape:
        raise ValueError(
            f"Targets shape {targets.shape} does not match mask shape {mask.shape}"
        )
    if obs.shape[:2] != targets.shape:
        raise ValueError(
            f"Leading dims of obs {obs.shape[:2]} do not match targets {targets.shape}"
        )
    return obs, targets, mask


def _batch_hash(
    obs: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 hex digest of the training batch."""
    hasher = hashlib.sha256()
    for name, arr in (("observations", obs), ("targets", targets), ("mask", mask)):
        arr_c = np.ascontiguousarray(arr)
        hasher.update(name.encode("utf-8"))
        hasher.update(str(arr_c.shape).encode("utf-8"))
        hasher.update(str(arr_c.dtype).encode("utf-8"))
        hasher.update(arr_c.tobytes())
    return hasher.hexdigest()


def _save_read_map(path: Path, read_map: jax.Array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(read_map, dtype=np.float32)
    if tuple(arr.shape) != READ_MAP_SHAPE:
        raise ValueError(f"Expected read_map shape {READ_MAP_SHAPE}, got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise FloatingPointError(f"Non-finite values in read_map before saving to {path}")
    np.savez(path, read_map=arr)


def _precompute_base_and_features(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    obs_tb: jax.Array,
    *,
    arm: str,
    live_predictor: Any,
) -> Tuple[jax.Array, jax.Array]:
    """Run frozen teacher-forced scan using ``live_predictor.features``."""
    batch_size = obs_tb.shape[1]
    s0 = jnp.asarray(live_predictor.initial_state(base, params), dtype=jnp.float32)
    init_state = jnp.broadcast_to(s0, (batch_size, s0.shape[0]))

    def _scan_body(
        state: jax.Array,
        obs_t: jax.Array,
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
        next_state, base_logits, feat = live_predictor.features(
            base, params, target, obs_t, state, arm=arm
        )
        return next_state, (base_logits, feat)

    _, (base_logits_tb, features_tb) = jax.lax.scan(_scan_body, init_state, obs_tb)
    return base_logits_tb, features_tb


def _train_single_fit(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    obs_bt: jax.Array,
    targets_bt: jax.Array,
    mask_bt: jax.Array,
    *,
    arm: str,
    steps: int,
    learning_rate: float,
    log_steps: Sequence[int],
    live_predictor: Any,
) -> Tuple[jax.Array, Dict[str, Dict[str, float]]]:
    """Train ``read_map`` for one paired checkpoint and arm."""
    trainable: Dict[str, jax.Array] = {
        "read_map": jnp.zeros(READ_MAP_SHAPE, dtype=jnp.float32)
    }

    obs_tb = jnp.swapaxes(obs_bt, 0, 1)
    targets_tb = jnp.swapaxes(targets_bt, 0, 1)
    mask_tb = jnp.swapaxes(mask_bt, 0, 1)
    valid_count = jnp.maximum(jnp.sum(mask_tb), jnp.float32(1.0))

    base_logits_tb, features_tb = _precompute_base_and_features(
        base, params, target, obs_tb, arm=arm, live_predictor=live_predictor
    )
    if not bool(jnp.all(jnp.isfinite(base_logits_tb))):
        raise FloatingPointError(f"Non-finite precomputed base logits for arm={arm}")
    if not bool(jnp.all(jnp.isfinite(features_tb))):
        raise FloatingPointError(f"Non-finite precomputed features for arm={arm}")
    if features_tb.shape[-1] != READ_MAP_SHAPE[1]:
        raise ValueError(
            f"Expected feature dim {READ_MAP_SHAPE[1]}, got {features_tb.shape[-1]}"
        )
    if base_logits_tb.shape[-1] != READ_MAP_SHAPE[0]:
        raise ValueError(
            f"Expected logits dim {READ_MAP_SHAPE[0]}, got {base_logits_tb.shape[-1]}"
        )

    def _loss_and_metrics(
        tr: Mapping[str, jax.Array],
    ) -> Tuple[jax.Array, jax.Array]:
        logits_tb = base_logits_tb + jnp.einsum(
            "tbd,ad->tba", features_tb, tr["read_map"]
        )
        ce_tb = optax.softmax_cross_entropy_with_integer_labels(
            logits_tb, targets_tb
        )
        preds_tb = jnp.argmax(logits_tb, axis=-1)
        correct_tb = (preds_tb == targets_tb).astype(jnp.float32)
        loss = jnp.sum(ce_tb * mask_tb) / valid_count
        acc = jnp.sum(correct_tb * mask_tb) / valid_count
        return loss, acc

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(trainable)

    @jax.jit
    def _eval_step(tr: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array]:
        return _loss_and_metrics(tr)

    @jax.jit
    def _train_step(
        tr: Dict[str, jax.Array],
        state: optax.OptState,
    ) -> Tuple[
        Dict[str, jax.Array],
        optax.OptState,
        jax.Array,
        jax.Array,
        Dict[str, jax.Array],
    ]:
        (loss, acc), grads = jax.value_and_grad(
            _loss_and_metrics, has_aux=True
        )(tr)
        updates, new_state = optimizer.update(grads, state, tr)
        new_tr = optax.apply_updates(tr, updates)
        return new_tr, new_state, loss, acc, grads

    log_set = {int(s) for s in log_steps}
    history: Dict[str, Dict[str, float]] = {}

    loss0, acc0 = _eval_step(trainable)
    loss0_f, acc0_f = float(loss0), float(acc0)
    if not (np.isfinite(loss0_f) and np.isfinite(acc0_f)):
        raise FloatingPointError(
            f"Non-finite initial metric for arm={arm}: loss={loss0_f}, acc={acc0_f}"
        )
    if 0 in log_set:
        history["0"] = {"loss": loss0_f, "valid_acc": acc0_f}

    for step_idx in range(1, int(steps) + 1):
        trainable, opt_state, loss, acc, grads = _train_step(trainable, opt_state)
        loss_f, acc_f = float(loss), float(acc)
        if not (np.isfinite(loss_f) and np.isfinite(acc_f)):
            raise FloatingPointError(
                f"Non-finite metric at step {step_idx} for arm={arm}: "
                f"loss={loss_f}, acc={acc_f}"
            )
        _assert_finite_tree(grads, f"grads[arm={arm},step={step_idx}]")
        _assert_finite_tree(trainable, f"params[arm={arm},step={step_idx}]")
        if step_idx in log_set:
            loss_post, acc_post = _eval_step(trainable)
            loss_post_f, acc_post_f = float(loss_post), float(acc_post)
            if not (np.isfinite(loss_post_f) and np.isfinite(acc_post_f)):
                raise FloatingPointError(
                    f"Non-finite post-update metrics at step {step_idx}"
                )
            history[str(step_idx)] = {"loss": loss_post_f, "valid_acc": acc_post_f}

    return jnp.asarray(trainable["read_map"], dtype=jnp.float32), history


@jax.default_matmul_precision("highest")
def run_fit(
    base_dir: Path | str,
    predictive_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    arms: Sequence[str] = TRAIN_ARMS,
    seeds: Iterable[int] = TRAIN_SEEDS,
    delays: Sequence[int] = TRAIN_DELAYS,
    steps: int = STEPS,
    learning_rate: float = LEARNING_RATE,
    log_steps: Sequence[int] = LOG_STEPS,
) -> Dict[str, Any]:
    """Run J612 live-prediction read_map fitting for all paired checkpoints and arms."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    live_predictor = _get_live_predictor()
    vector_batch = _get_vector_batch()

    seed_list = [int(s) for s in seeds]
    delay_list = [int(d) for d in delays]
    if tuple(delay_list) != tuple(vector_batch.DELAYS):
        raise ValueError("Requested delays do not match the fixed vector_batch grid")

    sources: Dict[
        str, Tuple[Dict[str, jax.Array], Dict[str, jax.Array], Dict[str, jax.Array]]
    ] = {}
    provenance_pairs: Dict[str, Dict[str, str]] = {}
    for name in expected_names:
        name_str = str(name)
        sources[name_str] = load_sources(base_dir, predictive_dir, name_str)
        pred_seed = POLICY_TO_PREDICTIVE[name_str]
        provenance_pairs[name_str] = {
            "base": str(Path(base_dir) / f"{name_str}.npz"),
            "predictive": str(Path(predictive_dir) / "jepa" / f"{pred_seed}.npz"),
        }

    batch = vector_batch.build(seed_list)
    obs_np, targets_np, mask_np = _extract_batch_arrays(batch)
    batch_digest = _batch_hash(obs_np, targets_np, mask_np)

    obs_bt = jnp.asarray(obs_np, dtype=jnp.float32)
    targets_bt = jnp.asarray(targets_np, dtype=jnp.int32)
    mask_bt = jnp.asarray(mask_np, dtype=jnp.float32)

    metrics: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "batch_hash": batch_digest,
        "seeds": seed_list,
        "delays": delay_list,
        "steps": int(steps),
        "learning_rate": float(learning_rate),
        "log_steps": [int(s) for s in log_steps],
        "trainable_keys": list(TRAINABLE_KEYS),
        "read_map_shape": list(READ_MAP_SHAPE),
        "budget": {
            "optimizer": "adam",
            "learning_rate": float(learning_rate),
            "steps_per_fit": int(steps),
            "num_policies": len(expected_names),
            "num_arms": len(arms),
            "total_fits": len(expected_names) * len(arms),
            "trainable_params": READ_MAP_SHAPE[0] * READ_MAP_SHAPE[1],
            "num_train_seeds": len(seed_list),
            "num_episodes": int(obs_np.shape[0]),
            "valid_steps": int(np.sum(mask_np)),
        },
        "provenance": {
            "base_dir": str(base_dir),
            "predictive_dir": str(predictive_dir),
            "pairs": provenance_pairs,
        },
        "arms": {},
    }

    out_path.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        if arm not in TRAIN_ARMS:
            raise ValueError(
                f"Unsupported training arm {arm!r}; expected one of {TRAIN_ARMS}"
            )
        arm_metrics: Dict[str, Any] = {}
        arm_dir = out_path / str(arm)
        for name in expected_names:
            name_str = str(name)
            base_p, pred_p, pred_t = sources[name_str]
            read_map, history = _train_single_fit(
                base_p,
                pred_p,
                pred_t,
                obs_bt,
                targets_bt,
                mask_bt,
                arm=str(arm),
                steps=steps,
                learning_rate=learning_rate,
                log_steps=log_steps,
                live_predictor=live_predictor,
            )
            _save_read_map(arm_dir / f"{name_str}.npz", read_map)
            arm_metrics[name_str] = history
        metrics["arms"][str(arm)] = arm_metrics

    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metrics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.live_prediction_fit",
        description=f"{EXPERIMENT_ID} learned read_map fitting on frozen J611 features.",
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Directory containing aligned rotated_2901..2903.npz checkpoints.",
    )
    parser.add_argument(
        "--predictive",
        type=Path,
        required=True,
        help="Directory containing jepa/{11,12,13}.npz checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for {normal,shuffled}/rotated_290*.npz and metrics.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    metrics = run_fit(args.base, args.predictive, out_dir=args.out)
    print(
        f"wrote {EXPERIMENT_ID} fits to {args.out} "
        f"(batch_hash={metrics['batch_hash'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
