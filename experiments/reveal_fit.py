"""J556-reveal-fit: Supervised delayed-goal reveal fit with predictive auxiliary vs detached.

Compares two arms (``joint`` and ``detached``) initialized from J500
``rotated_2901..2903`` checkpoints loaded via ``reverse_fit.load_all``.

Both arms share the same full-batch training data from
``experiments.reveal_batch.build()`` (lazy import), aligned
``jepa_play.policy_step.step``, FP32 highest matmul precision, Adam(0.001),
500 steps, and frozen canonical comparison rows via ``memory_fit.mask_grads``.

Loss is mean CE over valid steps plus mean squared L2 (sum over 32 coordinates
per example) of a zero-init 32x32 linear head (no bias) predicting the preview0
minus preview1 contrast from the state AFTER t=3. Target is always
stop-gradiented; ``detached`` additionally stops gradient at the head input.
The auxiliary head is discarded after training.

API:
    - ``run_fit(fit_dir, out_dir, *, batch=None, steps=500, lr=0.001, log_steps=(0, 100, 500))``
    - CLI: ``python -m experiments.reveal_fit --fit FIT --out OUT``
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

from jepa_play import policy_step

EXPERIMENT_ID: str = "J556-reveal-fit"
ARMS: Tuple[str, ...] = ("joint", "detached")
DEFAULT_LR: float = 0.001
DEFAULT_STEPS: int = 500
LOG_STEPS: Tuple[int, ...] = (0, 100, 500)
STATE_DIM: int = 32
STATE_STEP: int = 3  # State AFTER t=3 (0-indexed)
FORK_STEP: int = 4   # Fork decision at t=4 (0-indexed)


def _get_reverse_fit():
    from experiments import reverse_fit

    return reverse_fit


def _get_memory_fit():
    from experiments import memory_fit

    return memory_fit


def _get_reveal_batch():
    from experiments import reveal_batch

    return reveal_batch


def batch_hash(batch: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash over batch arrays."""
    h = hashlib.sha256()
    for key in ("obs", "actions", "valid", "target"):
        arr = np.asarray(batch[key])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def scan_policy(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Scan aligned policy_step over ``obs`` of shape ``[B, T, 78]``.

    Returns ``(states, logits)`` with shapes ``[B, T, 32]`` and ``[B, T, 7]``.
    """
    batch_size = obs.shape[0]
    init_state = jnp.broadcast_to(params["h0"], (batch_size, STATE_DIM))

    def body(state: jax.Array, obs_t: jax.Array):
        out = policy_step.step(params, obs_t, state, aligned=True)
        return out.state, (out.state, out.logits)

    # Scan along time axis (axis 1 -> axis 0)
    _, (states_t, logits_t) = jax.lax.scan(
        body, init_state, jnp.swapaxes(obs, 0, 1)
    )
    states = jnp.swapaxes(states_t, 0, 1)
    logits = jnp.swapaxes(logits_t, 0, 1)
    return states, logits


def compute_loss(
    params: Mapping[str, jax.Array],
    head_w: jax.Array,
    obs: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    target: jax.Array,
    *,
    detach_head_input: bool,
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array, jax.Array]]:
    """Compute CE + auxiliary contrast MSE loss and fork accuracy."""
    with jax.default_matmul_precision("highest"):
        states, logits = scan_policy(params, obs)
        valid_f = valid.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)

        h3 = states[:, STATE_STEP, :]
        if detach_head_input:
            h3 = jax.lax.stop_gradient(h3)
        pred = h3 @ head_w
        tgt = jax.lax.stop_gradient(target)
        aux_loss = jnp.mean(jnp.sum((pred - tgt) ** 2, axis=-1))

        total_loss = ce_loss + aux_loss
        fork_pred = jnp.argmax(logits[:, FORK_STEP, :], axis=-1)
        fork_acc = jnp.mean((fork_pred == actions[:, FORK_STEP]).astype(jnp.float32))
    return total_loss, (ce_loss, aux_loss, fork_acc)


def make_train_step(
    opt: optax.GradientTransformation,
    *,
    detach_head_input: bool,
    mask_grads_fn=None,
):
    """Build a JIT-compiled update step reusable across fits."""
    if mask_grads_fn is None:
        mask_grads_fn = _get_memory_fit().mask_grads

    def loss_fn(params, head_w, obs, actions, valid, target):
        return compute_loss(
            params,
            head_w,
            obs,
            actions,
            valid,
            target,
            detach_head_input=detach_head_input,
        )

    @jax.jit
    def step_fn(params, head_w, opt_state, obs, actions, valid, target):
        (total_loss, (ce_loss, aux_loss, fork_acc)), (grads_p, grads_h) = (
            jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
                params, head_w, obs, actions, valid, target
            )
        )
        grads_p = mask_grads_fn(grads_p)
        updates, new_opt_state = opt.update(
            (grads_p, grads_h), opt_state, (params, head_w)
        )
        new_params, new_head_w = optax.apply_updates((params, head_w), updates)
        new_params["h0"] = jnp.clip(new_params["h0"], -1.0, 1.0)
        return new_params, new_head_w, new_opt_state, total_loss, ce_loss, aux_loss, fork_acc

    return step_fn


def make_eval_fn(*, detach_head_input: bool):
    """Build a JIT-compiled evaluation function reusable across fits."""

    @jax.jit
    def eval_fn(params, head_w, obs, actions, valid, target):
        return compute_loss(
            params,
            head_w,
            obs,
            actions,
            valid,
            target,
            detach_head_input=detach_head_input,
        )

    return eval_fn


def _save_flat_params(path: Path, params: Mapping[str, jax.Array]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    """Run joint and detached arms across all checkpoints from ``fit_dir``."""
    fit_dir = Path(fit_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    checkpoints = _get_reverse_fit().load_all(fit_dir)
    train_batch = _get_reveal_batch().build() if batch is None else batch
    b_hash = batch_hash(train_batch)

    obs = jnp.asarray(train_batch["obs"], dtype=jnp.float32)
    actions = jnp.asarray(train_batch["actions"], dtype=jnp.int32)
    valid = jnp.asarray(train_batch["valid"], dtype=jnp.bool_)
    target = jnp.asarray(train_batch["target"], dtype=jnp.float32)

    log_set = {int(s) for s in log_steps}
    metrics_by_arm: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for arm in ARMS:
        detach = arm == "detached"
        opt = optax.adam(lr)
        step_fn = make_train_step(opt, detach_head_input=detach)
        eval_fn = make_eval_fn(detach_head_input=detach)
        arm_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}

        for fit_key, init_params in checkpoints.items():
            params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in init_params.items()}
            head_w = jnp.zeros((STATE_DIM, STATE_DIM), dtype=jnp.float32)
            opt_state = opt.init((params, head_w))

            fit_log: Dict[str, Dict[str, float]] = {}
            if 0 in log_set:
                total_loss, (ce_loss, aux_loss, fork_acc) = eval_fn(
                    params, head_w, obs, actions, valid, target
                )
                fit_log["0"] = {
                    "loss": float(total_loss),
                    "ce": float(ce_loss),
                    "aux": float(aux_loss),
                    "fork_acc": float(fork_acc),
                }

            for step in range(1, int(steps) + 1):
                params, head_w, opt_state, total_loss, ce_loss, aux_loss, fork_acc = step_fn(
                    params, head_w, opt_state, obs, actions, valid, target
                )
                if step in log_set:
                    total_loss, (ce_loss, aux_loss, fork_acc) = eval_fn(
                        params, head_w, obs, actions, valid, target
                    )
                    fit_log[str(step)] = {
                        "loss": float(total_loss),
                        "ce": float(ce_loss),
                        "aux": float(aux_loss),
                        "fork_acc": float(fork_acc),
                    }

            _save_flat_params(out_dir / arm / f"{fit_key}.npz", params)
            arm_metrics[fit_key] = fit_log

        metrics_by_arm[arm] = arm_metrics

    result: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "batch_hash": b_hash,
        "lr": float(lr),
        "steps": int(steps),
        "log_steps": [int(s) for s in log_steps],
        "metrics": metrics_by_arm,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J556-reveal-fit CLI")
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
