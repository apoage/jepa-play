"""J589-read-fit: Fit a learned (7, 33) read_map on frozen J584 learned-write.

Precomputes base logits and supplied read features on frozen teacher-forced
observations via ``read_cell.step`` (with zero ``read_map``) and
``read_cell.features``, then runs 500 full-batch Adam updates (lr=0.05) on
``read_map`` only using equal valid-step action cross-entropy.

Trains ``normal`` and ``shuffled`` arms independently for each frozen J584
normal checkpoint (``rotated_2901..2903``).

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.read_fit --fit path/normal --out FIT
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

EXPERIMENT_ID: str = "J589-read-fit"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TRAIN_ARMS: Tuple[str, ...] = ("normal", "shuffled")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(588000, 588064))
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
STEPS: int = 500
LEARNING_RATE: float = 0.05
LOG_STEPS: Tuple[int, ...] = (0, 50, 250, 500)
TRAINABLE_KEYS: Tuple[str, ...] = ("read_map",)
READ_MAP_SHAPE: Tuple[int, int] = (7, 33)


def _get_read_cell() -> Any:
    from experiments import read_cell

    return read_cell


def _get_write_live() -> Any:
    from experiments import write_live

    return write_live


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


def _load_source_policies(
    fit_dir: Path | str,
    *,
    expected_names: Sequence[str],
    write_live: Any,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load frozen J584 normal checkpoints from ``path/normal`` or ``path``."""
    fit_path = Path(fit_dir)
    if (
        fit_path.is_dir()
        and expected_names
        and (fit_path / f"{expected_names[0]}.npz").is_file()
    ):
        return {
            str(name): write_live.load_policy(fit_path / f"{name}.npz")
            for name in expected_names
        }
    return write_live.load_fit_policies(
        fit_path, kind="normal", expected_names=expected_names
    )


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


def _assert_finite_tree(tree: Mapping[str, jax.Array], label: str) -> None:
    for key, val in tree.items():
        if not bool(jnp.all(jnp.isfinite(val))):
            raise FloatingPointError(f"Non-finite values in {label}[{key!r}]")


def _assert_frozen_exact(
    before: Mapping[str, jax.Array],
    after: Mapping[str, jax.Array],
    *,
    trainable_keys: Sequence[str] = TRAINABLE_KEYS,
) -> None:
    trainable_set = set(trainable_keys)
    for key, before_val in before.items():
        if key in trainable_set:
            continue
        if key not in after:
            raise AssertionError(f"Frozen key {key!r} missing after training")
        b_np = np.asarray(before_val)
        a_np = np.asarray(after[key])
        if b_np.shape != a_np.shape or b_np.dtype != a_np.dtype:
            raise AssertionError(
                f"Frozen key {key!r} metadata changed: "
                f"{b_np.shape}/{b_np.dtype} -> {a_np.shape}/{a_np.dtype}"
            )
        if not np.array_equal(b_np, a_np):
            raise AssertionError(f"Frozen key {key!r} changed during training")


def _save_npz(path: Path, params: Mapping[str, jax.Array]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        str(k): np.asarray(v, dtype=np.float32) for k, v in sorted(params.items())
    }
    np.savez(path, **arrays)


def _precompute_base_and_features(
    init_params: Mapping[str, jax.Array],
    obs_tb: jax.Array,
    *,
    arm: str,
    read_cell: Any,
) -> Tuple[jax.Array, jax.Array]:
    """Run frozen teacher-forced scan with zero ``read_map`` to collect base logits & features."""
    batch_size = obs_tb.shape[1]
    h0 = init_params["h0"]
    init_state = jnp.broadcast_to(h0, (batch_size, h0.shape[0]))

    def _scan_body(
        state: jax.Array,
        obs_t: jax.Array,
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
        out = read_cell.step(init_params, obs_t, state, arm=arm)
        feat_t = read_cell.features(out.state, obs_t, arm=arm)
        return out.state, (out.logits, feat_t)

    _, (base_logits_tb, features_tb) = jax.lax.scan(_scan_body, init_state, obs_tb)
    return base_logits_tb, features_tb


def _train_single_fit(
    base_params: Mapping[str, jax.Array],
    obs_bt: jax.Array,
    targets_bt: jax.Array,
    mask_bt: jax.Array,
    *,
    arm: str,
    steps: int,
    learning_rate: float,
    log_steps: Sequence[int],
    read_cell: Any,
) -> Tuple[Dict[str, jax.Array], Dict[str, Dict[str, float]]]:
    """Train ``read_map`` for one frozen J584 policy and arm."""
    init_params = dict(read_cell.init(base_params))
    read_cell.validate(init_params)

    if "read_map" not in init_params:
        raise KeyError("read_cell.init missing trainable key 'read_map'")
    if tuple(init_params["read_map"].shape) != READ_MAP_SHAPE:
        raise ValueError(
            f"Expected read_map shape {READ_MAP_SHAPE}, "
            f"got {tuple(init_params['read_map'].shape)}"
        )

    frozen_params: Dict[str, jax.Array] = {
        k: jnp.asarray(v, dtype=jnp.float32)
        for k, v in init_params.items()
        if k not in TRAINABLE_KEYS
    }
    zero_params = dict(frozen_params)
    zero_params["read_map"] = jnp.zeros(READ_MAP_SHAPE, dtype=jnp.float32)
    trainable: Dict[str, jax.Array] = {
        "read_map": jnp.asarray(init_params["read_map"], dtype=jnp.float32)
    }

    obs_tb = jnp.swapaxes(obs_bt, 0, 1)
    targets_tb = jnp.swapaxes(targets_bt, 0, 1)
    mask_tb = jnp.swapaxes(mask_bt, 0, 1)
    valid_count = jnp.maximum(jnp.sum(mask_tb), jnp.float32(1.0))

    base_logits_tb, features_tb = _precompute_base_and_features(
        zero_params, obs_tb, arm=arm, read_cell=read_cell
    )
    if not bool(jnp.all(jnp.isfinite(base_logits_tb))):
        raise FloatingPointError(f"Non-finite precomputed base logits for arm={arm}")
    if not bool(jnp.all(jnp.isfinite(features_tb))):
        raise FloatingPointError(f"Non-finite precomputed features for arm={arm}")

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
    loss0_f = float(loss0)
    acc0_f = float(acc0)
    if not (np.isfinite(loss0_f) and np.isfinite(acc0_f)):
        raise FloatingPointError(
            f"Non-finite initial metric for arm={arm}: loss={loss0_f}, acc={acc0_f}"
        )
    if 0 in log_set:
        history["0"] = {"loss": loss0_f, "valid_acc": acc0_f}

    for step_idx in range(1, int(steps) + 1):
        trainable, opt_state, loss, acc, grads = _train_step(trainable, opt_state)
        loss_f = float(loss)
        acc_f = float(acc)
        if not (np.isfinite(loss_f) and np.isfinite(acc_f)):
            raise FloatingPointError(
                f"Non-finite metric at step {step_idx} for arm={arm}: "
                f"loss={loss_f}, acc={acc_f}"
            )
        _assert_finite_tree(grads, f"grads[arm={arm},step={step_idx}]")
        _assert_finite_tree(trainable, f"params[arm={arm},step={step_idx}]")
        if step_idx in log_set:
            # Record post-update metrics.
            loss_post, acc_post = _eval_step(trainable)
            loss_post_f, acc_post_f = float(loss_post), float(acc_post)
            if not (np.isfinite(loss_post_f) and np.isfinite(acc_post_f)):
                raise FloatingPointError(
                    f"Non-finite post-update metrics at step {step_idx}"
                )
            history[str(step_idx)] = {"loss": loss_post_f, "valid_acc": acc_post_f}

    final_params: Dict[str, jax.Array] = dict(frozen_params)
    final_params["read_map"] = jnp.asarray(trainable["read_map"], dtype=jnp.float32)

    read_cell.validate(final_params)
    _assert_frozen_exact(init_params, final_params)

    return final_params, history


@jax.default_matmul_precision("highest")
def run_fit(
    fit_dir: Path | str,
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
    """Run J589 learned-read fitting for all policies and arms."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    write_live = _get_write_live()
    read_cell = _get_read_cell()
    vector_batch = _get_vector_batch()

    raw_policies = _load_source_policies(
        fit_dir, expected_names=expected_names, write_live=write_live
    )

    seed_list = [int(s) for s in seeds]
    delay_list = [int(d) for d in delays]
    if tuple(delay_list) != tuple(vector_batch.DELAYS):
        raise ValueError("Requested delays do not match the fixed vector_batch grid")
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
            final_params, history = _train_single_fit(
                raw_policies[str(name)],
                obs_bt,
                targets_bt,
                mask_bt,
                arm=str(arm),
                steps=steps,
                learning_rate=learning_rate,
                log_steps=log_steps,
                read_cell=read_cell,
            )
            _save_npz(arm_dir / f"{name}.npz", final_params)
            arm_metrics[str(name)] = history
        metrics["arms"][str(arm)] = arm_metrics

    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metrics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.read_fit",
        description=f"{EXPERIMENT_ID} learned read_map fitting.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory containing frozen J584 normal rotated_2901..2903.npz checkpoints.",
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
    metrics = run_fit(args.fit, out_dir=args.out)
    print(
        f"wrote {EXPERIMENT_ID} fits to {args.out} "
        f"(batch_hash={metrics['batch_hash'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
