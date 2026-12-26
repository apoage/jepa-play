"""J265-fit-control: Matched recurrent imitation + optional next-state prediction API.

Pure loss and fit functions for the unchanged J259 15,694-parameter FP32 cell
on J264 training demonstrations (seed 1201). No evaluation, no weight files,
and no edits to existing modules.
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.control_traces import TrainingBatch, training_batch
from experiments.recurrent_policy import (
    NUM_ACTIONS,
    STATE_DIM,
    TOTAL_PARAMS as POLICY_TOTAL_PARAMS,
    _glorot_uniform,
    init_params as init_recurrent_params,
    step as policy_step,
)
from experiments.written_controller import build_params as build_authored_params

VEC_DIM = 32
AUX_IN_DIM = STATE_DIM + NUM_ACTIONS  # 38
AUX_PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    "w_aux": (VEC_DIM, AUX_IN_DIM),
    "b_aux": (VEC_DIM,),
}
AUX_TOTAL_PARAMS = sum(int(np.prod(shape)) for shape in AUX_PARAM_SHAPES.values())  # 1248

DEFAULT_FIT_SEED = 1301
DEFAULT_EPOCHS = 16
DEFAULT_BATCH_SIZE = 64
DEFAULT_BATCHES_PER_EPOCH = 24
DEFAULT_LR = 0.003

VALID_ARMS = ("joint", "detached")
VALID_INITS = ("glorot", "orthogonal", "authored")


def init_policy_params(seed: int, init_kind: str = "glorot") -> dict[str, jax.Array]:
    """Initialize J259 policy parameters using glorot, orthogonal, or J261 authored weights."""
    if init_kind not in VALID_INITS:
        raise ValueError(f"Unsupported init_kind: {init_kind!r}; expected one of {VALID_INITS}")
    if init_kind == "authored":
        return build_authored_params()
    policy_key_seed = int(seed)
    return init_recurrent_params(policy_key_seed, kind=init_kind)


def init_aux_params(seed: int) -> dict[str, jax.Array]:
    """Initialize training-only auxiliary affine predictor with a key independent of policy."""
    root_key = jax.random.PRNGKey(int(seed))
    _, aux_key = jax.random.split(root_key, 2)
    aux_w_key = jax.random.fold_in(aux_key, 1)
    return {
        "w_aux": _glorot_uniform(aux_w_key, AUX_PARAM_SHAPES["w_aux"]),
        "b_aux": jnp.zeros(AUX_PARAM_SHAPES["b_aux"], dtype=jnp.float32),
    }


def scan_policy(
    policy_params: Mapping[str, jax.Array],
    observations: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Recurrently scan J259 policy from h0 over observations [B, T, 78].

    No teacher action is passed into the policy.
    Returns (states [B, T, 32], logits [B, T, 6]).
    """
    batch_size = observations.shape[0]
    h0 = jnp.broadcast_to(policy_params["h0"], (batch_size, STATE_DIM))
    obs_time_major = jnp.swapaxes(observations, 0, 1)

    def _scan_fn(state: jax.Array, obs_t: jax.Array):
        out = policy_step(policy_params, obs_t, state)
        return out.state, (out.state, out.logits)

    _, (states_tm, logits_tm) = jax.lax.scan(_scan_fn, h0, obs_time_major)
    return jnp.swapaxes(states_tm, 0, 1), jnp.swapaxes(logits_tm, 0, 1)


def aux_predict(
    aux_params: Mapping[str, jax.Array],
    states: jax.Array,
    teacher_actions: jax.Array,
    *,
    detach_state: bool,
) -> jax.Array:
    """Affine map from post-update state [..., 32] + teacher action one-hot [..., 6] to [..., 32]."""
    state_in = jax.lax.stop_gradient(states) if detach_state else states
    action_oh = jax.nn.one_hot(teacher_actions, NUM_ACTIONS, dtype=jnp.float32)
    x = jnp.concatenate([state_in, action_oh], axis=-1)
    return x @ aux_params["w_aux"].T + aux_params["b_aux"]


def compute_losses(
    policy_params: Mapping[str, jax.Array],
    aux_params: Mapping[str, jax.Array],
    observations: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    next_observations: jax.Array,
    predict: jax.Array,
    *,
    arm: str = "joint",
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute masked imitation CE and auxiliary next-state SSE losses.

    In ``arm="joint"``, prediction loss weight is 1.0 and flows into both policy and aux head.
    In ``arm="detached"``, the same aux head is trained with weight 1.0 on stop-gradient states
    so it does not touch policy gradients.
    """
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {VALID_ARMS}")

    with jax.default_matmul_precision("highest"):
        states, logits = scan_policy(policy_params, observations)

        valid_f = valid.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)

        target_next = jax.lax.stop_gradient(next_observations[..., :VEC_DIM])
        pred_next = aux_predict(
            aux_params,
            states,
            actions,
            detach_state=(arm == "detached"),
        )
        sse_per_step = jnp.sum((pred_next - target_next) ** 2, axis=-1)
        predict_f = predict.astype(jnp.float32)
        pred_loss = jnp.sum(sse_per_step * predict_f) / jnp.maximum(jnp.sum(predict_f), 1.0)

        total_loss = ce_loss + pred_loss

    aux = {
        "loss": total_loss,
        "ce_loss": ce_loss,
        "pred_loss": pred_loss,
        "logits": logits,
    }
    return total_loss, aux


def epoch_shuffles(
    fit_seed: int,
    epochs: int,
    num_examples: int,
) -> list[np.ndarray]:
    """Generate identical per-epoch permutations across arms for a given fit seed."""
    rng = np.random.default_rng(int(fit_seed))
    return [rng.permutation(num_examples) for _ in range(epochs)]


def fit_control(
    *,
    arm: str = "joint",
    init_kind: str = "glorot",
    fit_seed: int = DEFAULT_FIT_SEED,
    batch: TrainingBatch | None = None,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> dict[str, Any]:
    """Run matched-budget Adam training and return final params + per-epoch losses.

    No weight files are written. Use ``arm="joint"`` or ``arm="detached"``.
    """
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {VALID_ARMS}")
    if init_kind not in VALID_INITS:
        raise ValueError(f"Unsupported init_kind: {init_kind!r}; expected one of {VALID_INITS}")

    data = training_batch() if batch is None else batch
    num_examples = int(data.observations.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size

    policy_params = init_policy_params(fit_seed, init_kind=init_kind)
    aux_params = init_aux_params(fit_seed)
    all_params = {"policy": policy_params, "aux": aux_params}

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(all_params)

    def _loss_fn(params, obs_b, act_b, val_b, nxt_b, pred_b):
        return compute_losses(
            params["policy"],
            params["aux"],
            obs_b,
            act_b,
            val_b,
            nxt_b,
            pred_b,
            arm=arm,
        )

    @jax.jit
    def _train_step(params, state, obs_b, act_b, val_b, nxt_b, pred_b):
        (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
            params, obs_b, act_b, val_b, nxt_b, pred_b
        )
        updates, new_state = optimizer.update(grads, state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_state, aux["loss"], aux["ce_loss"], aux["pred_loss"]

    perms = epoch_shuffles(fit_seed, epochs, num_examples)
    history: list[dict[str, float]] = []

    for epoch_idx, perm in enumerate(perms):
        ep_loss = 0.0
        ep_ce = 0.0
        ep_pred = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            all_params, opt_state, l_val, ce_val, pred_val = _train_step(
                all_params,
                opt_state,
                jnp.asarray(data.observations[sl], dtype=jnp.float32),
                jnp.asarray(data.actions[sl], dtype=jnp.int32),
                jnp.asarray(data.valid[sl], dtype=bool),
                jnp.asarray(data.next_observations[sl], dtype=jnp.float32),
                jnp.asarray(data.predict[sl], dtype=bool),
            )
            ep_loss += float(l_val)
            ep_ce += float(ce_val)
            ep_pred += float(pred_val)
        history.append(
            {
                "epoch": float(epoch_idx),
                "loss": ep_loss / batches_per_epoch,
                "ce_loss": ep_ce / batches_per_epoch,
                "pred_loss": ep_pred / batches_per_epoch,
            }
        )

    return {
        "policy_params": all_params["policy"],
        "aux_params": all_params["aux"],
        "history": history,
        "arm": arm,
        "init_kind": init_kind,
        "fit_seed": int(fit_seed),
        "policy_total_params": POLICY_TOTAL_PARAMS,
        "aux_total_params": AUX_TOTAL_PARAMS,
    }
