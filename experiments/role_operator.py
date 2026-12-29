"""Shared action-conditioned latent transport operator (J867).

A teacher-free recurrent latent operator with explicit actor slots, action flags,
and a shared pairwise message scorer supplying fixed softmax routing weights.
No permutation is hardcoded in the learned arms.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import optax

from jepa_play import predictive
from jepa_play.sigreg import sigreg

OBS_DIM = predictive.OBS_DIM
SCORER_IN = 3
SCORER_HIDDEN = 16
ENCODER_KEYS = predictive.ENCODER_KEYS
SCORER_KEYS = ("w1", "b1", "w2", "b2")
SIGREG_WEIGHT = 0.1
SIGREG_DIRECTIONS = 32
INV_SQRT_DIM = 1.0 / math.sqrt(float(OBS_DIM))


def _glorot(key: jax.Array, shape: tuple[int, ...], fan_in: int, fan_out: int) -> jax.Array:
    limit = jnp.sqrt(6.0 / float(fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit, dtype=jnp.float32)


def init(key: jax.Array) -> dict[str, jax.Array]:
    """Initialize flat dict with predictive encoder keys and shared message scorer."""
    k_enc, k_w1, k_w2 = jax.random.split(key, 3)
    full_pred = predictive.init(k_enc)
    params = {k: full_pred[k] for k in ENCODER_KEYS}
    params["w1"] = _glorot(k_w1, (SCORER_IN, SCORER_HIDDEN), SCORER_IN, SCORER_HIDDEN)
    params["b1"] = jnp.zeros((SCORER_HIDDEN,), dtype=jnp.float32)
    params["w2"] = _glorot(k_w2, (SCORER_HIDDEN,), SCORER_HIDDEN, 1)
    params["b2"] = jnp.array(0.0, dtype=jnp.float32)
    return params


def initial_ema(params: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Return an encoder-only copy of params for the EMA target encoder."""
    return {k: params[k] for k in ENCODER_KEYS}


def routing(params: dict[str, jax.Array], flags: jax.Array) -> jax.Array:
    """Compute [B, N, N] routing weights (softmax over sender j).

    Inputs to the shared tanh MLP are [receiver i flag, sender j flag, i == j].
    """
    f = jnp.asarray(flags, dtype=jnp.float32)
    b, n = f.shape
    recv = jnp.broadcast_to(f[:, :, None], (b, n, n))
    send = jnp.broadcast_to(f[:, None, :], (b, n, n))
    self_mask = jnp.broadcast_to(jnp.eye(n, dtype=jnp.float32)[None, :, :], (b, n, n))
    feats = jnp.stack([recv, send, self_mask], axis=-1)  # [B, N, N, 3]
    hidden = jnp.tanh(feats @ params["w1"] + params["b1"])  # [B, N, N, 16]
    logits = hidden @ params["w2"] + params["b2"]  # [B, N, N]
    return jax.nn.softmax(logits, axis=-1)


def step(params: dict[str, jax.Array], z: jax.Array, flags: jax.Array) -> jax.Array:
    """Transport latent states z [B, N, 32] using routing weights [B, N, N]."""
    weights = routing(params, flags)
    return jnp.einsum("bij,bjd->bid", weights, z)


def loss(
    params: dict[str, jax.Array],
    ema: dict[str, jax.Array],
    x: jax.Array,
    flags: jax.Array,
    future: jax.Array,
    key: jax.Array,
    arm: str,
) -> jax.Array:
    """Compute scalar one-exchange loss for arm in {'jepa', 'shuffled', 'supervised'}."""
    z_online = predictive.encode(params, x)  # [B, N, 32]
    if arm == "jepa":
        pred = step(params, z_online, flags)
        tgt = jax.lax.stop_gradient(predictive.encode(ema, future))
        mse = jnp.mean((pred - tgt) ** 2)
        reg = sigreg(z_online.reshape(-1, OBS_DIM), key, directions=SIGREG_DIRECTIONS)
        return mse + SIGREG_WEIGHT * reg
    if arm == "shuffled":
        perm = jax.random.permutation(jax.random.fold_in(key, 1), flags.shape[0])
        flags_shuf = flags[perm]
        pred = step(params, z_online, flags_shuf)
        tgt = jax.lax.stop_gradient(predictive.encode(ema, future))
        mse = jnp.mean((pred - tgt) ** 2)
        reg = sigreg(z_online.reshape(-1, OBS_DIM), key, directions=SIGREG_DIRECTIONS)
        return mse + SIGREG_WEIGHT * reg
    if arm == "supervised":
        pred = step(params, z_online, flags)  # [B, N, 32]
        logits = jnp.einsum("bid,bjd->bij", pred, z_online) * INV_SQRT_DIM  # [B, N, N]
        raw_sim = jnp.einsum("bid,bjd->bij", future, x)  # [B, N, N]
        targets = jnp.argmax(raw_sim, axis=-1)  # [B, N]
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, targets))
    raise ValueError(f"Unknown arm: {arm!r}; expected 'jepa', 'shuffled', or 'supervised'")
