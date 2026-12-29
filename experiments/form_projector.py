"""Cross-form linear projector (J743) for pooled unit-vector views."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

OUT_DIM = 32
ARMS = ("paired", "shuffled", "supervised", "random")
LEARNING_RATE = 0.001
COV_WEIGHT = 10.0
TEMPERATURE = 0.1
_NORM_EPS = 1e-12


def _safe_unit_normalize(x: jax.Array) -> jax.Array:
    """Unit-normalize along the last axis with finite gradients at zero."""
    norm_sq = jnp.sum(x * x, axis=-1, keepdims=True)
    return x / jnp.sqrt(norm_sq + _NORM_EPS)


def project(weights: jax.Array, x: jax.Array) -> jax.Array:
    """Row-center and unit-normalize x, multiply by weights, and unit-normalize."""
    w = jnp.asarray(weights, dtype=jnp.float32)
    arr = jnp.asarray(x, dtype=jnp.float32)
    if w.ndim != 2:
        raise ValueError(f"weights must be 2D (D, {OUT_DIM}), got shape {w.shape}")
    if arr.ndim != 2:
        raise ValueError(f"x must be 2D (N, D), got shape {arr.shape}")
    if arr.shape[1] != w.shape[0]:
        raise ValueError(
            f"dimension mismatch: x has D={arr.shape[1]}, weights has D={w.shape[0]}"
        )
    centered = arr - jnp.mean(arr, axis=-1, keepdims=True)
    normed = _safe_unit_normalize(centered)
    return _safe_unit_normalize(normed @ w)


def _cov_loss(z: jax.Array) -> jax.Array:
    """MSE between OUT_DIM * centered population covariance and identity."""
    centered = z - jnp.mean(z, axis=0, keepdims=True)
    cov = (centered.T @ centered) / z.shape[0]
    target = jnp.eye(z.shape[1], dtype=z.dtype)
    return jnp.mean((z.shape[1] * cov - target) ** 2)


def loss_fn(
    weights: jax.Array,
    a: jax.Array,
    b: jax.Array,
    arm: str,
) -> jax.Array:
    """Compute the objective for the requested training arm."""
    if arm not in ("paired", "shuffled", "supervised"):
        raise ValueError(f"invalid loss arm {arm!r}; expected paired, shuffled, or supervised")
    za = project(weights, a)
    zb = project(weights, b)
    if arm == "shuffled":
        zb = jnp.roll(zb, shift=1, axis=0)
    if arm in ("paired", "shuffled"):
        align = jnp.mean((za - zb) ** 2)
    else:
        logits = (za @ zb.T) / TEMPERATURE
        idx = jnp.arange(za.shape[0])
        loss_ab = -jnp.mean(jax.nn.log_softmax(logits, axis=-1)[idx, idx])
        loss_ba = -jnp.mean(jax.nn.log_softmax(logits.T, axis=-1)[idx, idx])
        align = 0.5 * (loss_ab + loss_ba)
    return align + COV_WEIGHT * _cov_loss(jnp.concatenate([za, zb], axis=0))


def fit(
    a: jax.Array,
    b: jax.Array,
    arm: str,
    seed: int,
    steps: int = 256,
) -> tuple[jax.Array, list[float]]:
    """Fit a (D, 32) projector with full-batch Adam and no extra parameters."""
    if arm not in ARMS:
        raise ValueError(f"invalid arm {arm!r}; expected one of {ARMS}")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")

    arr_a = jnp.asarray(a, dtype=jnp.float32)
    arr_b = jnp.asarray(b, dtype=jnp.float32)
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(
            f"a and b must be 2D (N, D), got {arr_a.shape} and {arr_b.shape}"
        )
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"shape mismatch: a has {arr_a.shape}, b has {arr_b.shape}")
    if arr_a.shape[0] == 0 or arr_a.shape[1] == 0:
        raise ValueError(f"a and b must be non-empty, got shape {arr_a.shape}")

    d = arr_a.shape[1]
    key = jax.random.PRNGKey(seed)
    weights = jax.random.normal(key, (d, OUT_DIM), dtype=jnp.float32) / jnp.sqrt(
        jnp.float32(d)
    )

    if arm == "random" or steps == 0:
        return weights, []

    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(weights)

    def _step(carry, _):
        w, state = carry
        val, grads = jax.value_and_grad(loss_fn)(w, arr_a, arr_b, arm)
        updates, state = optimizer.update(grads, state, w)
        w = optax.apply_updates(w, updates)
        return (w, state), val

    (weights, _), losses = jax.lax.scan(_step, (weights, opt_state), None, length=steps)
    return weights, losses.tolist()
