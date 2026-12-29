"""Minimal balanced two-key verification world (J826 scaffold).

Implements the J808 latent disagreement-driven verification diagnostic using
pure NumPy. Each episode presents two candidates with unit-sign primary and
secondary values, equal primary magnitudes (|primary| == 1), and exactly one
candidate whose secondary disagrees with its primary.

Input features per candidate: ``[batch, 2, 3]``
  0: signed previous disagreement history ``d in {-1, +1}``
  1: signed public change bit ``c in {-1, +1}`` (shared across both candidates)
  2: primary sign ``p in {-1, +1}`` (independent per candidate)

Separate action outcomes per candidate: ``[batch, 2, 2]``
  0: primary sign ``p in {-1, +1}``
  1: secondary sign ``s = p * (d * c) in {-1, +1}``

No target flags are included in ``inputs``. Forecasts must still earn their
place against a direct policy; this module is a diagnostic scaffold only.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SEED = 826


def make(
    seed: int = DEFAULT_SEED,
    n: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a balanced two-key verification batch.

    Returns
    -------
    inputs : np.ndarray, shape (n, 2, 3), dtype float32
        Per-candidate ``[prev_disagreement, change_bit, primary_sign]``.
    outcomes : np.ndarray, shape (n, 2, 2), dtype float32
        Per-candidate ``[primary_sign, secondary_sign]``.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    rng = np.random.default_rng(seed)

    inputs = np.empty((n, 2, 3), dtype=np.float32)
    outcomes = np.empty((n, 2, 2), dtype=np.float32)

    if n == 0:
        return inputs, outcomes

    # Random candidate order: assign prior disagreement (-1, +1) or (+1, -1)
    first_d = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n)
    d = np.stack([first_d, -first_d], axis=1)

    # Public change bit shared across both candidates in each episode
    change = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n)
    c = np.stack([change, change], axis=1)

    # Independent primary signs for each candidate
    p = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, 2))

    # Secondary agrees when d * c == +1, conflicts when d * c == -1.
    # Because d[:, 0] == -d[:, 1], exactly one candidate conflicts.
    s = p * (d * c)

    inputs[:, :, 0] = d
    inputs[:, :, 1] = c
    inputs[:, :, 2] = p

    outcomes[:, :, 0] = p
    outcomes[:, :, 1] = s

    return inputs, outcomes


def paired_flip(
    inputs: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a paired batch with the public change bit flipped.

    Preserves primary signs and prior disagreement history while flipping
    which candidate has the conflicting secondary.
    """
    flipped_inputs = inputs.copy()
    flipped_inputs[:, :, 1] = -flipped_inputs[:, :, 1]

    flipped_outcomes = outcomes.copy()
    # Flipping change flips agreement/conflict for every candidate.
    flipped_outcomes[:, :, 1] = -flipped_outcomes[:, :, 1]

    return flipped_inputs, flipped_outcomes


def sample_key_vectors(
    seed: int = DEFAULT_SEED,
    n: int = 256,
    dim: int = 32,
) -> np.ndarray:
    """Sample arbitrary novel unit-norm key vectors (n, 2, dim)."""
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal((n, 2, dim)).astype(np.float32)
    norms = np.linalg.norm(keys, axis=-1, keepdims=True)
    return keys / np.maximum(norms, np.float32(1e-8))


def conflict_index(outcomes: np.ndarray) -> np.ndarray:
    """Index (0 or 1) of the candidate whose secondary conflicts with primary."""
    agrees = outcomes[:, :, 0] * outcomes[:, :, 1]
    return np.argmin(agrees, axis=1)


def fixed_position_baseline(inputs: np.ndarray, position: int = 0) -> np.ndarray:
    """Always pick a fixed candidate position (chance by construction)."""
    if position not in (0, 1):
        raise ValueError(f"position must be 0 or 1, got {position}")
    return np.full(inputs.shape[0], position, dtype=np.int64)


def raw_sign_baseline(inputs: np.ndarray) -> np.ndarray:
    """Pick using raw primary sign only (chance by construction)."""
    primary = inputs[:, :, 2]
    return np.argmax(primary, axis=1).astype(np.int64)


def hand_xor_ceiling(inputs: np.ndarray) -> np.ndarray:
    """Hand-authored XOR ceiling: pick candidate where d * c == -1."""
    score = inputs[:, :, 0] * inputs[:, :, 1]
    return np.argmin(score, axis=1).astype(np.int64)
