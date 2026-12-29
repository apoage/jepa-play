"""Synthetic paired training data for Idea 09: predict a clean controller state
from a cluttered 4-tick stream.

Explicit paired targets are for training only. There is no fixed correlation
between distractor ticks and target signs.
"""

from __future__ import annotations

import numpy as np


def make(
    seed: int = 900000,
    batch: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic paired batch of cluttered 4-tick streams.

    Returns:
        obs: float32 array of shape [batch, 4, 32]. First 31 channels are
            elementwise key * query (query is A); last channel is +/-1 sign.
        signs: float32 array of shape [batch, 2] containing the two relevant
            (A-tick) signs in stream order.
        correct: bool array of shape [batch, 4] marking the A-tick write mask
            (either ABAB -> [T, F, T, F] or BABA -> [F, T, F, T]).
    """
    if batch < 0:
        raise ValueError(f"batch must be non-negative, got {batch}")

    rng = np.random.default_rng(seed)
    query = rng.standard_normal((batch, 31)).astype(np.float32)
    distractor = rng.standard_normal((batch, 31)).astype(np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    distractor /= np.linalg.norm(distractor, axis=1, keepdims=True)

    # Fair coin per row: True => ABAB, False => BABA.
    starts_with_a = rng.random(batch) < 0.5
    correct = np.empty((batch, 4), dtype=bool)
    correct[:, 0] = starts_with_a
    correct[:, 1] = ~starts_with_a
    correct[:, 2] = starts_with_a
    correct[:, 3] = ~starts_with_a

    # i.i.d. fair +/-1 signs per tick (no fixed distractor-sign correlation).
    tick_signs = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float32),
        size=(batch, 4),
    )

    obs = np.empty((batch, 4, 32), dtype=np.float32)
    aa = query * query
    ba = distractor * query
    obs[:, :, :31] = np.where(correct[:, :, None], aa[:, None, :], ba[:, None, :])
    obs[:, :, 31] = tick_signs

    signs = tick_signs[correct].reshape(batch, 2).astype(np.float32, copy=False)
    return obs, signs, correct
