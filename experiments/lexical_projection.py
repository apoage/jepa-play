"""Train-only 32D lexical projection prototype (J544).

Pure helper module: no scoring, no real data reads at import time.
Follows the J544 protocol:
- First spelling only from ``pieces[name][0]``.
- Exclude test pairs sharing any first-spelling token with any non-dash
  training name across all four columns.
- Retain equal-length (capital, adjective) pairs by token count.
- Mean-center on training rows only, thin SVD on training rows only,
  leading 32 right singular vectors in FP32 with ``Precision.HIGHEST``.
"""

import jax
import jax.numpy as jnp

RANK = 32
TRAIN_ROWS = 80
TEST_ROWS = 50
EXPECTED_DISJOINT = 50
EXPECTED_RETAINED = 25


def select(pieces, train, test):
    """Return the 25 disjoint, equal-length test rows under the J544 protocol."""
    if len(train) != 40 or len(test) != 55:
        raise ValueError("expected 40 training and 55 evaluation groups")
    train_tokens = {
        tok
        for row in train
        for name in row[:4]
        if name != "-"
        for tok in pieces[name][0]
    }
    disjoint = [
        row
        for row in test
        if not (set(pieces[row[1]][0]) & train_tokens)
        and not (set(pieces[row[2]][0]) & train_tokens)
    ]
    assert len(disjoint) == EXPECTED_DISJOINT, (
        f"Expected {EXPECTED_DISJOINT} disjoint test rows, got {len(disjoint)}"
    )
    retained = [
        row for row in disjoint if len(pieces[row[1]][0]) == len(pieces[row[2]][0])
    ]
    assert len(retained) == EXPECTED_RETAINED, (
        f"Expected {EXPECTED_RETAINED} retained equal-length test rows, got {len(retained)}"
    )
    return retained


def project(train, test):
    """Center on train mean, fit thin SVD on train only, project into 32D.

    Args:
        train: Array of shape ``(80, D)``, flattened interleaved ``cap, adj``.
        test: Array of shape ``(50, D)``, flattened interleaved ``cap, adj``.

    Returns:
        Tuple ``(centered, projected, singular)`` with shapes
        ``(130, D)``, ``(130, 32)``, and ``(32,)`` in ``float32``.
    """
    train_x = jnp.asarray(train, dtype=jnp.float32)
    test_x = jnp.asarray(test, dtype=jnp.float32)
    if train_x.ndim != 2 or test_x.ndim != 2:
        raise ValueError("train and test must be 2D arrays")
    if train_x.shape[0] != TRAIN_ROWS or test_x.shape[0] != TEST_ROWS:
        raise ValueError(
            f"Expected shapes ({TRAIN_ROWS}, D) and ({TEST_ROWS}, D), "
            f"got {train_x.shape} and {test_x.shape}"
        )
    if train_x.shape[1] != test_x.shape[1]:
        raise ValueError("train and test must have the same feature dimension")
    if train_x.shape[1] < RANK:
        raise ValueError(f"Feature dimension D must be >= {RANK}, got {train_x.shape[1]}")

    mean = jnp.mean(train_x, axis=0, keepdims=True)
    train_centered = train_x - mean
    test_centered = test_x - mean

    _, s, vt = jnp.linalg.svd(train_centered, full_matrices=False)
    singular = s[:RANK]
    basis = vt[:RANK]

    centered = jnp.concatenate([train_centered, test_centered], axis=0)
    projected = jnp.matmul(centered, basis.T, precision=jax.lax.Precision.HIGHEST)
    return centered, projected, singular
