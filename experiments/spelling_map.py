"""Spelling-only byte n-gram encoding and offline 24x32 map builders (J550)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import jax
import jax.numpy as jnp

FEATURE_DIM = 32
RANK = 12
DEPLOY_ROWS = 24
RIDGE_ALPHA = 0.1
TARGET_FROB = float(RANK) ** 0.5
MAP_NAMES = (
    "teacher",
    "shuffled",
    "matched",
    "gaussian",
    "orthogonal",
    "authored",
    "spelling",
)


def encode(names: Sequence[str]) -> jax.Array:
    """Encode names using only casefolded UTF-8 byte n-grams (n=1,2,3)."""
    rows = []
    for name in names:
        data = f"^{name.casefold()}$".encode("utf-8")
        vec = [0.0] * FEATURE_DIM
        length = len(data)
        for n in (1, 2, 3):
            for start in range(length - n + 1):
                gram = data[start : start + n]
                digest = hashlib.blake2s(gram).digest()
                idx = digest[0] % FEATURE_DIM
                sign = 1.0 if digest[1] % 2 == 0 else -1.0
                vec[idx] += sign
        rows.append(vec)
    arr = jnp.asarray(rows, dtype=jnp.float32)
    if arr.shape[0] == 0:
        return arr.reshape((0, FEATURE_DIM))
    norms = jnp.linalg.norm(arr, axis=1, keepdims=True)
    return arr / jnp.maximum(norms, jnp.float32(1e-12))


def _ridge_map(xtrain: jax.Array, target: jax.Array, alpha: float = RIDGE_ALPHA) -> jax.Array:
    d_x = xtrain.shape[1]
    xtx = jnp.matmul(xtrain.T, xtrain, precision=jax.lax.Precision.HIGHEST)
    xtt = jnp.matmul(xtrain.T, target, precision=jax.lax.Precision.HIGHEST)
    reg = jnp.float32(alpha) * jnp.eye(d_x, dtype=jnp.float32)
    return jnp.linalg.solve(xtx + reg, xtt).T


def _scale_and_stack(w: jax.Array) -> jax.Array:
    frob = jnp.linalg.norm(w)
    w_scaled = w * (jnp.sqrt(jnp.float32(RANK)) / jnp.maximum(frob, jnp.float32(1e-12)))
    return jnp.concatenate([w_scaled, -w_scaled], axis=0)


def maps(xtrain: jax.Array, y: jax.Array, seed: int) -> dict[str, jax.Array]:
    """Build 7 label-free 24x32 signed-row maps from training X and teacher Y.

    Key split order matches the J550 protocol:
    0: train pair permutation (reserved for caller)
    1: T shuffle
    2: random target (matched singular values)
    3: Gaussian map
    4: orthogonal map
    """
    x_f32 = jnp.asarray(xtrain, dtype=jnp.float32)
    y_f32 = jnp.asarray(y, dtype=jnp.float32)
    if x_f32.ndim != 2 or x_f32.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected xtrain shape (N, {FEATURE_DIM}), got {x_f32.shape}")
    if y_f32.ndim != 2 or y_f32.shape[0] != x_f32.shape[0]:
        raise ValueError(f"Expected y shape ({x_f32.shape[0]}, D), got {y_f32.shape}")

    _, key_shuffle, key_matched, key_gaussian, key_orthogonal = jax.random.split(
        jax.random.PRNGKey(int(seed)), 5
    )

    y_norms = jnp.linalg.norm(y_f32, axis=1, keepdims=True)
    y_norm = y_f32 / jnp.maximum(y_norms, jnp.float32(1e-12))
    y_centered = y_norm - jnp.mean(y_norm, axis=0, keepdims=True)
    u, s, _ = jnp.linalg.svd(y_centered, full_matrices=False)
    u_k = u[:, :RANK]
    s_k = s[:RANK]
    t = u_k * s_k[None, :]

    w_teacher = _ridge_map(x_f32, t)

    perm = jax.random.permutation(key_shuffle, t.shape[0])
    w_shuffled = _ridge_map(x_f32, t[perm])

    g = jax.random.normal(key_matched, t.shape, dtype=jnp.float32)
    g = g - jnp.mean(g, axis=0, keepdims=True)
    q_matched, _ = jnp.linalg.qr(g, mode="reduced")
    t_matched = q_matched * s_k[None, :]
    w_matched = _ridge_map(x_f32, t_matched)

    w_gaussian = jax.random.normal(key_gaussian, (RANK, FEATURE_DIM), dtype=jnp.float32)

    a_orth = jax.random.normal(key_orthogonal, (FEATURE_DIM, RANK), dtype=jnp.float32)
    q_orth, _ = jnp.linalg.qr(a_orth, mode="reduced")
    w_orthogonal = q_orth.T

    i_idx = jnp.arange(RANK, dtype=jnp.float32)[:, None]
    j_idx = jnp.arange(FEATURE_DIM, dtype=jnp.float32)[None, :]
    w_authored = jnp.cos(jnp.pi * (j_idx + jnp.float32(0.5)) * i_idx / jnp.float32(FEATURE_DIM))

    _, _, vt_x = jnp.linalg.svd(x_f32, full_matrices=False)
    w_spelling = vt_x[:RANK, :]

    raw_maps = {
        "teacher": w_teacher,
        "shuffled": w_shuffled,
        "matched": w_matched,
        "gaussian": w_gaussian,
        "orthogonal": w_orthogonal,
        "authored": w_authored,
        "spelling": w_spelling,
    }
    return {name: _scale_and_stack(w) for name, w in raw_maps.items()}
