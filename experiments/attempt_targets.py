"""J403-attempt-targets: Vectorized causal attempt-history targets and loss.

Implements ``targets`` and ``loss`` for Gate B recurrent working memory with
two supervised auxiliary-target arms:

- ``identity``: ``[seen1, seen2]``
- ``count``: thermometer ``[seen1 | seen2, seen1 & seen2]``

Both arms encode ``False -> -1.0`` and ``True -> +1.0`` in FP32 on post-step
state coordinates ``h[0:2]`` across valid frames strictly after the first SAVE
action (``0``) through the final valid frame inclusive. Inspection actions
(``1`` and ``2``) are accumulated strictly after that first SAVE and strictly
before the current action, never cleared on restore, and never leaked from
padding (``~valid``).

No sibling modules are imported at module load time (lazy imports only).
"""

from __future__ import annotations

from typing import Mapping, Tuple

import jax
import jax.numpy as jnp

EXPERIMENT_ID: str = "J403-attempt-targets"
ARMS: Tuple[str, ...] = ("identity", "count")
SAVE_ACTION: int = 0
INSPECT_ACTIONS: Tuple[int, int] = (1, 2)
AUX_WEIGHT: float = 1.0
TARGET_DIM: int = 2


def _get_chain_stability():
    from experiments import chain_stability

    return chain_stability


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def targets(
    actions: jax.Array,
    valid: jax.Array,
    arm: str,
) -> Tuple[jax.Array, jax.Array]:
    """Compute causal attempt-history targets and selection mask.

    Args:
        actions: int array ``[B, T]`` of action ids.
        valid: bool array ``[B, T]`` marking non-padding steps.
        arm: ``"identity"`` or ``"count"``.

    Returns:
        ``(values, mask)`` where ``values`` is float32 ``[B, T, 2]`` encoded as
        ``-1.0`` (False) / ``+1.0`` (True) on masked steps (and ``0.0`` where
        ``~mask``), and ``mask`` is bool ``[B, T]``.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    actions_arr = jnp.asarray(actions, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    batch_size = actions_arr.shape[0]
    zeros_col = jnp.zeros((batch_size, 1), dtype=jnp.int32)

    # Track whether SAVE (0) occurred on a valid step strictly before step t.
    is_save = valid_arr & (actions_arr == SAVE_ACTION)
    cum_save = jnp.cumsum(is_save.astype(jnp.int32), axis=1)
    has_saved_before = jnp.concatenate([zeros_col, cum_save[:, :-1]], axis=1) > 0

    mask = has_saved_before & valid_arr

    # Accumulate distinct inspection actions 1 and 2 strictly after the first
    # SAVE and strictly before the current action. Never clear on restore.
    insp1_after = has_saved_before & valid_arr & (actions_arr == INSPECT_ACTIONS[0])
    insp2_after = has_saved_before & valid_arr & (actions_arr == INSPECT_ACTIONS[1])

    cum1 = jnp.cumsum(insp1_after.astype(jnp.int32), axis=1)
    cum2 = jnp.cumsum(insp2_after.astype(jnp.int32), axis=1)

    seen1 = jnp.concatenate([zeros_col, cum1[:, :-1]], axis=1) > 0
    seen2 = jnp.concatenate([zeros_col, cum2[:, :-1]], axis=1) > 0

    if arm == "identity":
        c0 = seen1
        c1 = seen2
    else:
        c0 = seen1 | seen2
        c1 = seen1 & seen2

    raw = jnp.stack([c0, c1], axis=-1)
    encoded = jnp.where(raw, 1.0, -1.0).astype(jnp.float32)
    values = jnp.where(mask[:, :, None], encoded, jnp.float32(0.0))
    return values, mask


def loss(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    reset: jax.Array,
    keys: jax.Array,
    *,
    arm: str,
) -> jax.Array:
    """Compute scalar J391 stable loss + 1.0 * MSE on ``h[0:2]`` over target mask.

    Uses archived ``experiments.chain_stability.loss(..., arm="stable")`` and
    ``experiments.chain_fit.scan_policy(..., arm="carry")``.
    JIT-safe; when no steps are masked, adds exact ``0.0`` with no NaNs.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    chain_stability = _get_chain_stability()
    chain_fit = _get_chain_fit()

    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    actions_arr = jnp.asarray(actions, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    reset_arr = jnp.asarray(reset, dtype=jnp.bool_)

    base_loss = chain_stability.loss(
        params, obs_arr, actions_arr, valid_arr, reset_arr, keys, arm="stable"
    )
    target_vals, target_mask = targets(actions_arr, valid_arr, arm)

    with jax.default_matmul_precision("highest"):
        states, _ = chain_fit.scan_policy(params, obs_arr, reset_arr, arm="carry")
        h01 = states[:, :, :TARGET_DIM]
        sq_err = (h01 - target_vals) ** 2
        mask_f = target_mask.astype(jnp.float32)
        denom = jnp.sum(mask_f) * jnp.float32(TARGET_DIM)
        aux_loss = jnp.where(
            denom > 0.0,
            jnp.sum(sq_err * mask_f[:, :, None]) / jnp.maximum(denom, 1.0),
            jnp.float32(0.0),
        )

    return base_loss + jnp.float32(AUX_WEIGHT) * aux_loss
