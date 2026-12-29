"""Causal predictive write-gate adapter for a frozen inspect_core GRU policy (J899).

For #164 frozen inspect_core policy params (6 actions, start prev id = 6,
ADVANCE = 0). Scores each tick using only obs[..., :31] (no sign channel),
and feeds sign-only observations (zeros except channel 31) to the frozen core.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import inspect_core
from jepa_play import predictive

START_PREV = 6
ADVANCE_ACTION = 0


def init() -> dict[str, jax.Array]:
    """Initialize flat gate parameter dict with float32 scalar w=0, b=0."""
    return {
        "w": jnp.array(0.0, dtype=jnp.float32),
        "b": jnp.array(0.0, dtype=jnp.float32),
    }


def logits(g: dict[str, jax.Array], obs: jax.Array) -> jax.Array:
    """Compute write-gate logits from non-sign channels obs[..., :31]."""
    key_sum = jnp.sum(obs[..., :31], axis=-1)
    return g["w"] * key_sum + g["b"]


def _sign_only(obs_t: jax.Array) -> jax.Array:
    """Zero out channels :31, preserving only the sign channel (index 31)."""
    return jnp.zeros_like(obs_t).at[..., 31:].set(obs_t[..., 31:])


def prefix(
    policy: dict[str, jax.Array],
    g: dict[str, jax.Array],
    obs: jax.Array,
    mode: str = "hard",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run causal gated prefix over obs [B, 4, 32] float32.

    Args:
        policy: frozen inspect_core policy params (6 actions, start prev 6).
        g: gate dict with scalar float32 'w' and 'b'.
        obs: [B, 4, 32] float32 observations.
        mode: one of 'hard', 'authored', 'all'.

    Returns:
        (h [B, width], prev [B] int32, actions [B, 4] int32, writes [B, 4] bool).
    """
    if mode not in ("hard", "authored", "all"):
        raise ValueError(f"Unknown mode: {mode!r}; expected 'hard', 'authored', or 'all'")

    b = obs.shape[0]
    width = policy["gru_w_hh"].shape[0]
    h0 = jnp.zeros((b, width), dtype=jnp.float32)
    prev0 = jnp.full((b,), START_PREV, dtype=jnp.int32)

    def body(
        carry: tuple[jax.Array, jax.Array],
        obs_t: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        h, prev = carry
        sign_obs = _sign_only(obs_t)
        h2, act_logits = inspect_core.step(policy, h, sign_obs, prev)
        action = jnp.argmax(act_logits, axis=-1).astype(jnp.int32)

        if mode == "hard":
            write = logits(g, obs_t) > 0.0
        elif mode == "authored":
            write = jnp.sum(obs_t[..., :31], axis=-1) > 0.5
        else:  # "all"
            write = jnp.ones((b,), dtype=jnp.bool_)

        h_next = jnp.where(write[:, None], h2, h)
        prev_next = jnp.where(write, action, prev)
        return (h_next, prev_next), (action, write)

    (h_final, prev_final), (actions_t, writes_t) = jax.lax.scan(
        body,
        (h0, prev0),
        jnp.swapaxes(obs, 0, 1),
    )
    actions = jnp.swapaxes(actions_t, 0, 1)
    writes = jnp.swapaxes(writes_t, 0, 1)
    return h_final, prev_final, actions, writes


def clean_state(policy: dict[str, jax.Array], signs: jax.Array) -> jax.Array:
    """Return stopped hidden state after 2 signs using prev ids 6 then 0.

    Args:
        policy: frozen inspect_core policy params.
        signs: [B, 2] float32 sign values.

    Returns:
        h [B, width] float32 hidden state after the two sign steps.
    """
    b = signs.shape[0]
    width = policy["gru_w_hh"].shape[0]
    obs_dim = policy["prev_emb"].shape[-1]
    h = jnp.zeros((b, width), dtype=jnp.float32)

    x0 = jnp.zeros((b, obs_dim), dtype=jnp.float32).at[:, 31].set(signs[:, 0])
    h, _ = inspect_core.step(policy, h, x0, jnp.full((b,), START_PREV, dtype=jnp.int32))

    x1 = jnp.zeros((b, obs_dim), dtype=jnp.float32).at[:, 31].set(signs[:, 1])
    h, _ = inspect_core.step(policy, h, x1, jnp.full((b,), ADVANCE_ACTION, dtype=jnp.int32))
    return jax.lax.stop_gradient(h)


def soft_state(
    policy: dict[str, jax.Array],
    g: dict[str, jax.Array],
    obs: jax.Array,
) -> jax.Array:
    """Differentiable soft-gated scan for training only.

    Blends hidden state h and previous-action embedding toward the candidate
    state and ADVANCE (0) embedding with alpha = sigmoid(logits(g, obs)).
    """
    b = obs.shape[0]
    width = policy["gru_w_hh"].shape[0]
    h0 = jnp.zeros((b, width), dtype=jnp.float32)
    prev_emb0 = jnp.broadcast_to(
        policy["prev_emb"][START_PREV], (b, policy["prev_emb"].shape[-1])
    )
    adv_emb = jnp.broadcast_to(
        policy["prev_emb"][ADVANCE_ACTION], (b, policy["prev_emb"].shape[-1])
    )

    def body(
        carry: tuple[jax.Array, jax.Array],
        obs_t: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        h, prev_emb = carry
        sign_obs = _sign_only(obs_t)
        enc = predictive.encode(policy, sign_obs) + prev_emb
        h_cand = predictive._gru_step(policy, h, enc)
        alpha = jax.nn.sigmoid(logits(g, obs_t))
        h_next = h + alpha[:, None] * (h_cand - h)
        prev_emb_next = prev_emb + alpha[:, None] * (adv_emb - prev_emb)
        return (h_next, prev_emb_next), None

    (h_final, _), _ = jax.lax.scan(
        body,
        (h0, prev_emb0),
        jnp.swapaxes(obs, 0, 1),
    )
    return h_final
