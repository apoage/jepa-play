"""J391-stability-loss: Targeted neutral-step stability loss for Gate B recurrent control.

Implements ``selection_mask`` and ``loss`` for three arms using
``experiments.chain_fit.scan_policy(..., arm="carry")`` (lazy import for
mock testing):

- ``plain``: standard valid-step mean cross-entropy.
- ``weighted``: valid-step cross-entropy weighted 2.0 on selected second
  consecutive neutral steps and 1.0 elsewhere, normalized by sum of weights.
- ``stable``: standard valid-step mean cross-entropy plus ``1.0 *`` mean over
  selected frames and state coordinates of squared post-step state change from
  the prior step, with gradients flowing through both sides.

Selected steps are determined solely from training keys ``(i, d1, d2, s1, m1,
s2, m2)`` and ``valid``:
- E1 second consecutive neutral: ``t = 3`` when ``d1 == 2``
- E2 second consecutive neutral: ``t = d1 + 4 + 3`` when ``d2 == 2``
- Never padding (always ANDed with ``valid``).
"""

from __future__ import annotations

from typing import Mapping, Tuple

import jax
import jax.numpy as jnp
import optax

EXPERIMENT_ID: str = "J391-stability-loss"
ARMS: Tuple[str, ...] = ("plain", "weighted", "stable")
STABILITY_WEIGHT: float = 1.0
NEUTRAL_CE_WEIGHT: float = 2.0


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def selection_mask(keys: jax.Array, valid: jax.Array) -> jax.Array:
    """Return JAX bool ``[B, T]`` selecting the second consecutive neutral in d=2 episodes.

    Args:
        keys: int array ``[B, 7]`` with columns ``(i, d1, d2, s1, m1, s2, m2)``.
        valid: bool array ``[B, T]`` marking non-padding steps.

    Returns:
        bool array ``[B, T]`` marking ``t=3`` if ``d1==2`` and ``t=d1+7`` if
        ``d2==2``, masked by ``valid``.
    """
    keys_arr = jnp.asarray(keys, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    t_len = valid_arr.shape[1]

    d1 = keys_arr[:, 1]
    d2 = keys_arr[:, 2]
    t_idx = jnp.arange(t_len, dtype=jnp.int32)[None, :]

    e1_mask = (d1[:, None] == 2) & (t_idx == 3)
    e2_mask = (d2[:, None] == 2) & (t_idx == (d1[:, None] + 7))

    return (e1_mask | e2_mask) & valid_arr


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
    """Compute scalar loss for ``plain``, ``weighted``, or ``stable`` using carry scan.

    JIT-safe. When no frames are selected, ``weighted`` reduces to ``plain``
    and ``stable`` adds exact zero with no NaNs.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    chain_fit = _get_chain_fit()
    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    actions_arr = jnp.asarray(actions, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    reset_arr = jnp.asarray(reset, dtype=jnp.bool_)

    with jax.default_matmul_precision("highest"):
        states, logits = chain_fit.scan_policy(params, obs_arr, reset_arr, arm="carry")
        valid_f = valid_arr.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions_arr)

        if arm == "plain":
            return jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)

        mask = selection_mask(keys, valid_arr)

        if arm == "weighted":
            weights = valid_f * jnp.where(mask, NEUTRAL_CE_WEIGHT, 1.0)
            return jnp.sum(ce_per_step * weights) / jnp.maximum(jnp.sum(weights), 1.0)

        # arm == "stable"
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)
        mask_f = mask.astype(jnp.float32)
        # Difference from prior post-step state; gradients flow through both sides.
        zeros_t0 = jnp.zeros_like(states[:, :1, :])
        diffs = jnp.concatenate([zeros_t0, states[:, 1:, :] - states[:, :-1, :]], axis=1)
        sq_diffs = diffs * diffs
        denom = jnp.sum(mask_f) * jnp.asarray(states.shape[-1], dtype=jnp.float32)
        stab_loss = jnp.where(
            denom > 0.0,
            jnp.sum(sq_diffs * mask_f[:, :, None]) / jnp.maximum(denom, 1.0),
            0.0,
        )
        return ce_loss + STABILITY_WEIGHT * stab_loss
