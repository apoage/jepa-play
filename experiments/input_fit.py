"""J519 input-slot adapter fit on a frozen aligned recurrent policy.

Trains ONLY ``w1[64:, 66:68]`` (48 weights) via ``optax.adam(0.03)`` using
full-batch mean softmax cross-entropy on the final (5th-step) 7-class logits.
All other parameters, including the canonical J273 aligned rows ``w1[:64, :]``
and ``b1[:64]``, remain frozen. No loaders or task labels live here.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import optax

from jepa_play import policy_step, recurrent

NUM_STEPS = 5
NUM_CLASSES = 7
SLOT_START = 66
SLOT_END = 68
TRAIN_ROW_START = policy_step.ALIGNED_ROWS  # 64
LEARNING_RATE = 0.03


def _validate_x(x: jax.Array) -> jax.Array:
    x_arr = jnp.asarray(x, dtype=jnp.float32)
    if x_arr.ndim != 3 or x_arr.shape[1] != NUM_STEPS or x_arr.shape[2] != recurrent.OBS_DIM:
        raise ValueError(
            f"Expected x with shape (N, {NUM_STEPS}, {recurrent.OBS_DIM}), "
            f"got {tuple(x_arr.shape)}"
        )
    if x_arr.shape[0] < 1:
        raise ValueError("Expected x batch size N >= 1")
    if not bool(jnp.all(jnp.isfinite(x_arr))):
        raise ValueError("Input x contains non-finite values")
    return x_arr


def _validate_y(y: jax.Array, batch_size: int) -> jax.Array:
    y_arr = jnp.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] != batch_size:
        raise ValueError(f"Expected y with shape ({batch_size},), got {tuple(y_arr.shape)}")
    if not jnp.issubdtype(y_arr.dtype, jnp.integer):
        raise ValueError(f"Expected integer class labels y, got dtype {y_arr.dtype}")
    if not bool(jnp.all((y_arr >= 0) & (y_arr < NUM_CLASSES))):
        raise ValueError(f"Target labels y must be in [0, {NUM_CLASSES - 1}]")
    return y_arr.astype(jnp.int32)


def _validate_h0(params: Mapping[str, jax.Array]) -> jax.Array:
    if "h0" not in params:
        raise ValueError("Missing required parameter 'h0'")
    h0 = jnp.asarray(params["h0"])
    if h0.dtype != jnp.float32:
        raise ValueError(f"Parameter 'h0' dtype {h0.dtype} != float32")
    if tuple(h0.shape) != (recurrent.STATE_DIM,):
        raise ValueError(
            f"Parameter 'h0' shape {tuple(h0.shape)} != ({recurrent.STATE_DIM},)"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError("Parameter 'h0' contains non-finite values")
    return h0


def _logits_impl(
    params: Mapping[str, jax.Array],
    x: jax.Array,
    *,
    reset: bool = False,
) -> jax.Array:
    batch_size = x.shape[0]
    h0_batch = jnp.broadcast_to(params["h0"][None, :], (batch_size, recurrent.STATE_DIM))
    state = h0_batch
    for t in range(NUM_STEPS):
        if reset and t == NUM_STEPS - 1:
            state = h0_batch
        out = policy_step.step(params, x[:, t, :], state, aligned=True)
        state = out.state
    return out.logits


def logits(
    params: Mapping[str, jax.Array],
    x: jax.Array,
    *,
    reset: bool = False,
) -> jax.Array:
    """Compute final 7-class logits after 5 aligned steps with no action feedback.

    If ``reset=True``, replaces the recurrent state with ``params['h0']``
    immediately before the fifth frame (index 4).
    """
    policy_step.validate_alignment(params)
    _validate_h0(params)
    x_arr = _validate_x(x)
    out = _logits_impl(params, x_arr, reset=reset)
    if not bool(jnp.all(jnp.isfinite(out))):
        raise ValueError("Computed logits contain non-finite values")
    return out


def fit(
    params: Mapping[str, jax.Array],
    x: jax.Array,
    y: jax.Array,
    *,
    steps: int = 1000,
) -> dict[str, jax.Array]:
    """Fit ONLY ``w1[64:, 66:68]`` (48 weights) via ``optax.adam(0.03)``.

    Returns a new parameter dict without mutating ``params``.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError(f"Expected non-negative int steps, got {steps!r}")

    policy_step.validate_alignment(params)
    _validate_h0(params)
    x_arr = _validate_x(x)
    y_arr = _validate_y(y, x_arr.shape[0])

    frozen = {k: jnp.asarray(v) for k, v in params.items()}
    w1_base = frozen["w1"]
    patch_init = w1_base[TRAIN_ROW_START:, SLOT_START:SLOT_END]

    optimizer = optax.adam(LEARNING_RATE)
    opt_state_init = optimizer.init(patch_init)

    def _loss(patch: jax.Array) -> jax.Array:
        w1 = w1_base.at[TRAIN_ROW_START:, SLOT_START:SLOT_END].set(patch)
        p = {**frozen, "w1": w1}
        lg = _logits_impl(p, x_arr, reset=False)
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
        raise ValueError("Fitted patch w1[64:, 66:68] contains non-finite values")

    new_params = dict(frozen)
    new_params["w1"] = w1_base.at[TRAIN_ROW_START:, SLOT_START:SLOT_END].set(patch_final)

    final_logits = _logits_impl(new_params, x_arr, reset=False)
    if not bool(jnp.all(jnp.isfinite(final_logits))):
        raise ValueError("Final logits after fit contain non-finite values")
    return new_params
