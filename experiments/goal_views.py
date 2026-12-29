"""Pure NumPy synthetic paired and missing object references for Idea 09."""

from __future__ import annotations

import numpy as np


def _unit_gaussian(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    vecs = rng.standard_normal(shape, dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.maximum(norms, 1e-12)


def make(
    seed: int = 896000,
    batch: int = 512,
    n: int = 4,
    d: int = 384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic paired and missing object reference views.

    Returns:
        x: float32 array of shape [batch, n, d], independent unit Gaussian object names.
        q: float32 array of shape [batch, n, d], unit role references.
        labels: int32 array of shape [batch, n], permuted target indices in [0, n-1],
            with at most one entry per row (probability 1/2) replaced by n (unknown).
    """
    if batch < 1 or n < 1 or d < 2:
        raise ValueError("Expected batch >= 1, n >= 1, d >= 2.")

    rng = np.random.default_rng(seed)

    # Independent unit Gaussian object names.
    x = _unit_gaussian(rng, (batch, n, d))

    # Random per-row permutation for goal positions.
    labels = np.empty((batch, n), dtype=np.int32)
    matched_x = np.empty((batch, n, d), dtype=np.float64)
    for b in range(batch):
        perm = rng.permutation(n).astype(np.int32)
        labels[b] = perm
        matched_x[b] = x[b, perm]

    # Sample independent cosine similarities rho ~ Uniform[0.35, 1.0].
    rho = rng.uniform(0.35, 1.0, size=(batch, n, 1))

    # Sample independent random direction, orthogonalize against matched_x, normalize.
    raw_dir = rng.standard_normal((batch, n, d), dtype=np.float64)
    proj = np.sum(raw_dir * matched_x, axis=-1, keepdims=True) * matched_x
    orth = raw_dir - proj
    orth_norms = np.linalg.norm(orth, axis=-1, keepdims=True)
    orth = orth / np.maximum(orth_norms, 1e-12)

    q = rho * matched_x + np.sqrt(np.maximum(1.0 - rho * rho, 0.0)) * orth
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)

    # With probability 1/2 per row, replace one random target with an unrelated
    # unit Gaussian vector and mark its label as n (unknown).
    missing_mask = rng.random(batch) < 0.5
    missing_rows = np.flatnonzero(missing_mask)
    if missing_rows.size > 0:
        missing_pos = rng.integers(0, n, size=missing_rows.size)
        unrelated = _unit_gaussian(rng, (missing_rows.size, d))
        q[missing_rows, missing_pos] = unrelated
        labels[missing_rows, missing_pos] = np.int32(n)

    return x.astype(np.float32), q.astype(np.float32), labels
