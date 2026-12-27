"""J572-vector-fit: Supervised delayed-goal reveal fit comparing dense, vector, and scramble cells.

Compares three arms (``dense``, ``vector``, ``scramble``) initialized from J500
``rotated_2901..2903`` checkpoints loaded via ``reverse_fit.load_all`` and
adapted through ``experiments.vector_cell.init(params, arm)``.

All arms share the same full-batch training data from
``experiments.vector_batch.build()`` (lazy import), BPTT via ``jax.lax.scan``
from broadcast ``params["h0"]``, FP32 highest matmul precision, Adam(0.001),
500 steps, ``h0`` clipped to ``[-1, 1]``, and frozen canonical comparison rows
via ``memory_fit.mask_grads``.

Loss is mean cross-entropy over valid steps only (no auxiliary loss).

API:
    - ``run_fit(fit_dir, out_dir, *, batch=None, steps=500, lr=0.001, log_steps=(0, 100, 500))``
    - CLI: ``python -m experiments.vector_fit --fit FIT --out OUT``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J572-vector-fit"
ARMS: Tuple[str, ...] = ("dense", "vector", "scramble")
DEFAULT_LR: float = 0.001
DEFAULT_STEPS: int = 500
LOG_STEPS: Tuple[int, ...] = (0, 100, 500)
STATE_DIM: int = 32
EXPECTED_ROWS: int = 1536
EXPECTED_TIME_STEPS: int = 9
OBS_DIM: int = 78


def _get_reverse_fit():
    from experiments import reverse_fit

    return reverse_fit


def _get_memory_fit():
    from experiments import memory_fit

    return memory_fit


def _get_vector_cell():
    from experiments import vector_cell

    return vector_cell


def _get_vector_batch():
    from experiments import vector_batch

    return vector_batch


def batch_hash(batch: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash over batch arrays."""
    h = hashlib.sha256()
    for key in ("obs", "actions", "valid"):
        arr = np.asarray(batch[key])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def scan_policy(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    *,
    arm: str,
    step_fn=None,
) -> Tuple[jax.Array, jax.Array]:
    """Scan ``vector_cell.step`` over ``obs`` of shape ``[B, T, 78]``.

    Returns ``(states, logits)`` with shapes ``[B, T, 32]`` and ``[B, T, 7]``.
    """
    if step_fn is None:
        step_fn = _get_vector_cell().step

    batch_size = obs.shape[0]
    init_state = jnp.broadcast_to(params["h0"], (batch_size, STATE_DIM))

    def body(state: jax.Array, obs_t: jax.Array):
        out = step_fn(params, obs_t, state, arm=arm)
        return out.state, (out.state, out.logits)

    _, (states_t, logits_t) = jax.lax.scan(
        body, init_state, jnp.swapaxes(obs, 0, 1)
    )
    states = jnp.swapaxes(states_t, 0, 1)
    logits = jnp.swapaxes(logits_t, 0, 1)
    return states, logits


def compute_loss(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    *,
    arm: str,
    step_fn=None,
) -> Tuple[jax.Array, jax.Array]:
    """Compute valid-step mean cross-entropy loss and valid-step accuracy."""
    with jax.default_matmul_precision("highest"):
        _states, logits = scan_policy(params, obs, arm=arm, step_fn=step_fn)
        valid_f = valid.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(valid_f), 1.0)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
        ce_loss = jnp.sum(ce_per_step * valid_f) / denom
        preds = jnp.argmax(logits, axis=-1)
        valid_acc = jnp.sum((preds == actions).astype(jnp.float32) * valid_f) / denom
    return ce_loss, valid_acc


def make_train_step(
    opt: optax.GradientTransformation,
    *,
    arm: str,
    mask_grads_fn=None,
    step_fn=None,
):
    """Build a JIT-compiled update step reusable across fits for one arm."""
    if mask_grads_fn is None:
        mask_grads_fn = _get_memory_fit().mask_grads
    if step_fn is None:
        step_fn = _get_vector_cell().step

    def loss_fn(params, obs, actions, valid):
        return compute_loss(params, obs, actions, valid, arm=arm, step_fn=step_fn)

    @jax.jit
    def train_step(params, opt_state, obs, actions, valid):
        (loss, valid_acc), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, obs, actions, valid
        )
        grads = mask_grads_fn(grads)
        updates, new_opt_state = opt.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        new_params["h0"] = jnp.clip(new_params["h0"], -1.0, 1.0)
        return new_params, new_opt_state, loss, valid_acc

    return train_step


def make_eval_fn(*, arm: str, step_fn=None):
    """Build a JIT-compiled evaluation function reusable across fits for one arm."""
    if step_fn is None:
        step_fn = _get_vector_cell().step

    @jax.jit
    def eval_fn(params, obs, actions, valid):
        return compute_loss(params, obs, actions, valid, arm=arm, step_fn=step_fn)

    return eval_fn


def _check_finite_params(params: Mapping[str, jax.Array], *, label: str) -> None:
    for key, val in params.items():
        if not bool(np.all(np.isfinite(np.asarray(val)))):
            raise ValueError(f"Non-finite parameter {key!r} in {label}")


def _check_frozen_rows(
    initial_params: Mapping[str, jax.Array],
    final_params: Mapping[str, jax.Array],
    *,
    label: str,
) -> None:
    for key in ("w1", "b1"):
        init_row = np.asarray(initial_params[key][:64])
        final_row = np.asarray(final_params[key][:64])
        if not np.array_equal(init_row, final_row):
            raise ValueError(f"Frozen canonical rows changed for {key!r} in {label}")


def _save_flat_params(path: Path, params: Mapping[str, jax.Array]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {path}")
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    np.savez(path, **arrays)


def run_fit(
    fit_dir: Path,
    out_dir: Path,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    steps: int = DEFAULT_STEPS,
    lr: float = DEFAULT_LR,
    log_steps: Sequence[int] = LOG_STEPS,
) -> Dict[str, Any]:
    """Run dense, vector, and scramble arms across all checkpoints from ``fit_dir``."""
    fit_dir = Path(fit_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    vector_cell = _get_vector_cell()
    checkpoints = _get_reverse_fit().load_all(fit_dir)
    train_batch = _get_vector_batch().build() if batch is None else batch
    b_hash = batch_hash(train_batch)

    obs = jnp.asarray(train_batch["obs"], dtype=jnp.float32)
    actions = jnp.asarray(train_batch["actions"], dtype=jnp.int32)
    valid = jnp.asarray(train_batch["valid"], dtype=jnp.bool_)

    log_set = {int(s) for s in log_steps}
    metrics_by_arm: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for arm in ARMS:
        opt = optax.adam(lr)
        train_step = make_train_step(opt, arm=arm, step_fn=vector_cell.step)
        eval_fn = make_eval_fn(arm=arm, step_fn=vector_cell.step)
        arm_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}

        for fit_key, base_params in checkpoints.items():
            init_params = vector_cell.init(base_params, arm)
            vector_cell.validate(init_params, arm)
            _check_finite_params(init_params, label=f"{arm}/{fit_key} init")

            params = {
                k: jnp.asarray(v, dtype=jnp.float32) for k, v in init_params.items()
            }
            opt_state = opt.init(params)

            fit_log: Dict[str, Dict[str, float]] = {}
            if 0 in log_set:
                loss_val, acc_val = eval_fn(params, obs, actions, valid)
                fit_log["0"] = {
                    "loss": float(loss_val),
                    "valid_acc": float(acc_val),
                }

            for step in range(1, int(steps) + 1):
                params, opt_state, _loss, _acc = train_step(
                    params, opt_state, obs, actions, valid
                )
                if step in log_set:
                    loss_val, acc_val = eval_fn(params, obs, actions, valid)
                    fit_log[str(step)] = {
                        "loss": float(loss_val),
                        "valid_acc": float(acc_val),
                    }

            _check_finite_params(params, label=f"{arm}/{fit_key} final")
            _check_frozen_rows(init_params, params, label=f"{arm}/{fit_key}")
            vector_cell.validate(params, arm)

            _save_flat_params(out_dir / arm / f"{fit_key}.npz", params)
            arm_metrics[fit_key] = fit_log

        metrics_by_arm[arm] = arm_metrics

    result: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "arms": list(ARMS),
        "batch_hash": b_hash,
        "lr": float(lr),
        "steps": int(steps),
        "log_steps": [int(s) for s in log_steps],
        "metrics": metrics_by_arm,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J572-vector-fit CLI")
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Path to J500 reverse-fit checkpoint directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for trained checkpoints and metrics.json",
    )
    args = parser.parse_args(argv)
    run_fit(args.fit, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
