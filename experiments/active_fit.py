"""J529 active-control input-slot adapter fit on a frozen aligned recurrent policy.

Trains ONLY ``w1[64:, 68:70]`` (48 weights) via ``optax.adam(0.03)`` using
full-batch mean softmax cross-entropy on the last valid step's 7-class logits
for right-padded variable-length sequences (lengths 1..5).
All other parameters, including the canonical J273 aligned rows ``w1[:64, :]``
and ``b1[:64]``, remain frozen. No loaders or task labels live here.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import optax

from jepa_play import policy_step, read_action, recurrent

MAX_STEPS = 5
NUM_CLASSES = 7
SLOT_START = 68
SLOT_END = 70
TRAIN_ROW_START = policy_step.ALIGNED_ROWS  # 64
LEARNING_RATE = 0.03


def _validate_x(x: jax.Array) -> jax.Array:
    x_arr = jnp.asarray(x, dtype=jnp.float32)
    if (
        x_arr.ndim != 3
        or x_arr.shape[1] != MAX_STEPS
        or x_arr.shape[2] != recurrent.OBS_DIM
    ):
        raise ValueError(
            f"Expected x with shape (N, {MAX_STEPS}, {recurrent.OBS_DIM}), "
            f"got {tuple(x_arr.shape)}"
        )
    if x_arr.shape[0] < 1:
        raise ValueError("Expected x batch size N >= 1")
    if not bool(jnp.all(jnp.isfinite(x_arr))):
        raise ValueError("Input x contains non-finite values")
    return x_arr


def _validate_lengths(lengths: jax.Array, batch_size: int) -> jax.Array:
    len_arr = jnp.asarray(lengths)
    if len_arr.ndim != 1 or len_arr.shape[0] != batch_size:
        raise ValueError(
            f"Expected lengths with shape ({batch_size},), got {tuple(len_arr.shape)}"
        )
    if not jnp.issubdtype(len_arr.dtype, jnp.integer):
        raise ValueError(f"Expected integer lengths, got dtype {len_arr.dtype}")
    if not bool(jnp.all((len_arr >= 1) & (len_arr <= MAX_STEPS))):
        raise ValueError(f"Sequence lengths must be in [1, {MAX_STEPS}]")
    return len_arr.astype(jnp.int32)


def _validate_y(y: jax.Array, batch_size: int) -> jax.Array:
    y_arr = jnp.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] != batch_size:
        raise ValueError(
            f"Expected y with shape ({batch_size},), got {tuple(y_arr.shape)}"
        )
    if not jnp.issubdtype(y_arr.dtype, jnp.integer):
        raise ValueError(f"Expected integer class labels y, got dtype {y_arr.dtype}")
    if not bool(jnp.all((y_arr >= 0) & (y_arr < NUM_CLASSES))):
        raise ValueError(f"Target labels y must be in [0, {NUM_CLASSES - 1}]")
    return y_arr.astype(jnp.int32)




def _logits_impl(
    params: Mapping[str, jax.Array],
    x: jax.Array,
    lengths: jax.Array,
) -> jax.Array:
    batch_size = x.shape[0]
    state = jnp.broadcast_to(params["h0"][None, :], (batch_size, recurrent.STATE_DIM))
    step_logits = []
    for t in range(MAX_STEPS):
        out = policy_step.step(params, x[:, t, :], state, aligned=True)
        state = out.state
        step_logits.append(out.logits)
    all_logits = jnp.stack(step_logits, axis=1)  # (N, 5, 7)
    idx = jnp.arange(batch_size)
    return all_logits[idx, lengths - 1, :]


def logits(
    params: Mapping[str, jax.Array],
    x: jax.Array,
    lengths: jax.Array,
) -> jax.Array:
    """Compute 7-class logits at the last valid step for right-padded sequences."""
    policy_step.validate_alignment(params)
    read_action.validate_params(params)
    x_arr = _validate_x(x)
    len_arr = _validate_lengths(lengths, x_arr.shape[0])
    out = _logits_impl(params, x_arr, len_arr)
    if not bool(jnp.all(jnp.isfinite(out))):
        raise ValueError("Computed logits contain non-finite values")
    return out


def fit(
    params: Mapping[str, jax.Array],
    x: jax.Array,
    lengths: jax.Array,
    y: jax.Array,
    *,
    steps: int = 1000,
) -> dict[str, jax.Array]:
    """Fit ONLY ``w1[64:, 68:70]`` (48 weights) via ``optax.adam(0.03)``.

    Returns a new parameter dict without mutating ``params``.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError(f"Expected non-negative int steps, got {steps!r}")

    policy_step.validate_alignment(params)
    read_action.validate_params(params)
    x_arr = _validate_x(x)
    len_arr = _validate_lengths(lengths, x_arr.shape[0])
    y_arr = _validate_y(y, x_arr.shape[0])

    frozen = {k: jnp.asarray(v) for k, v in params.items()}
    w1_base = frozen["w1"]
    patch_init = w1_base[TRAIN_ROW_START:, SLOT_START:SLOT_END]

    optimizer = optax.adam(LEARNING_RATE)
    opt_state_init = optimizer.init(patch_init)

    def _loss(patch: jax.Array) -> jax.Array:
        w1 = w1_base.at[TRAIN_ROW_START:, SLOT_START:SLOT_END].set(patch)
        p = {**frozen, "w1": w1}
        lg = _logits_impl(p, x_arr, len_arr)
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(lg, y_arr))

    loss_and_grad = jax.value_and_grad(_loss)

    @jax.jit
    def _run(patch0: jax.Array, opt_state0: optax.OptState) -> jax.Array:
        def _body(carry, _):
            patch, opt_state = carry
            _, grad = loss_and_grad(patch)
            updates, opt_state = optimizer.update(grad, opt_state, patch)
            patch = optax.apply_updates(patch, updates)
            return (patch, opt_state), None

        (patch_final, _), _ = jax.lax.scan(_body, (patch0, opt_state0), None, length=steps)
        return patch_final

    patch_final = _run(patch_init, opt_state_init)
    if not bool(jnp.all(jnp.isfinite(patch_final))):
        raise ValueError("Fitted patch w1[64:, 68:70] contains non-finite values")

    new_params = dict(frozen)
    new_params["w1"] = w1_base.at[TRAIN_ROW_START:, SLOT_START:SLOT_END].set(patch_final)

    read_action.validate_params(new_params)
    final_logits = _logits_impl(new_params, x_arr, len_arr)
    if not bool(jnp.all(jnp.isfinite(final_logits))):
        raise ValueError("Final logits after fit contain non-finite values")
    return new_params
