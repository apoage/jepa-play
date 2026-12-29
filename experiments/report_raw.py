"""Raw history query and key observations without a supplied dot product (J909).

NumPy only. Provides raw (query, keys, observed) inputs aligned with
report_train.make and keyed_history.prefix so elementwise products
`keys * query[:, None, :]` reproduce the exact observation channels.
"""

from __future__ import annotations

import numpy as np

from experiments import keyed_history

KEY_DIM = keyed_history.KEY_DIM  # 31
PREFIX_STEPS = keyed_history.PREFIX_STEPS  # 4


def make(
    seed: int = 900000,
    batch: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic paired batch of raw 4-tick streams.

    Aligned precisely to report_train.make RNG order, dtype, and unit geometry.

    Returns:
        query: float32 array of shape [batch, 31].
        keys: float32 array of shape [batch, 4, 31]. Each tick holds the
            unit-norm query key on A-ticks and unit-norm distractor key on B-ticks.
        observed: float32 array of shape [batch, 4] of +/-1 signs for all ticks.
        clean: float32 array of shape [batch, 2] of the two A-tick signs in order.
        mask: bool array of shape [batch, 4] marking A-ticks (ABAB or BABA).
    """
    if batch < 0:
        raise ValueError(f"batch must be non-negative, got {batch}")

    rng = np.random.default_rng(seed)
    query = rng.standard_normal((batch, KEY_DIM)).astype(np.float32)
    distractor = rng.standard_normal((batch, KEY_DIM)).astype(np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    distractor /= np.linalg.norm(distractor, axis=1, keepdims=True)

    # Fair coin per row: True => ABAB, False => BABA.
    starts_with_a = rng.random(batch) < 0.5
    mask = np.empty((batch, PREFIX_STEPS), dtype=bool)
    mask[:, 0] = starts_with_a
    mask[:, 1] = ~starts_with_a
    mask[:, 2] = starts_with_a
    mask[:, 3] = ~starts_with_a

    # i.i.d. fair +/-1 signs per tick (no fixed distractor-sign correlation).
    observed = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float32),
        size=(batch, PREFIX_STEPS),
    )

    keys = np.where(mask[:, :, None], query[:, None, :], distractor[:, None, :]).astype(
        np.float32, copy=False
    )
    clean = observed[mask].reshape(batch, 2).astype(np.float32, copy=False)
    return query, keys, observed, clean, mask


def held(
    batch: dict[str, np.ndarray],
    sign: int,
    distractor: tuple[int, int],
    layout: str,
    control: str = "normal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build raw 4-tick held-out query/keys/observed matching keyed_history.prefix.

    Cue and distractor keys are reconstructed via the original generator in
    keyed_history. Supports 'normal', 'swap', and 'erase' controls.

    Returns:
        query: float32 array of shape [N, 31].
        keys: float32 array of shape [N, 4, 31].
        observed: float32 array of shape [N, 4].
    """
    mode = batch.get("mode")
    if mode not in keyed_history.PREFIX_MODES:
        raise ValueError(
            f"batch mode must be one of {keyed_history.PREFIX_MODES}, got {mode!r}"
        )

    s = keyed_history._validate_sign(sign, "sign")

    if not isinstance(distractor, tuple) or len(distractor) != 2:
        raise ValueError(
            f"distractor must be a tuple of two +/-1 ints, got {distractor!r}"
        )
    d0 = keyed_history._validate_sign(distractor[0], "distractor[0]")
    d1 = keyed_history._validate_sign(distractor[1], "distractor[1]")

    if (
        not isinstance(layout, str)
        or len(layout) != PREFIX_STEPS
        or sorted(layout) != ["A", "A", "B", "B"]
    ):
        raise ValueError(f"layout must be a permutation of 'AABB', got {layout!r}")

    if control not in keyed_history.CONTROLS:
        raise ValueError(
            f"control must be one of {keyed_history.CONTROLS}, got {control!r}"
        )

    cue = np.asarray(batch["cue"], dtype=np.float32)
    seeds = np.asarray(batch["seed"], dtype=np.int64)
    n = int(cue.shape[0])
    if cue.shape != (n, KEY_DIM):
        raise ValueError(
            f"batch['cue'] must have shape ({n}, {KEY_DIM}), got {cue.shape}"
        )
    if seeds.shape != (n,):
        raise ValueError(f"batch['seed'] must have shape ({n},), got {seeds.shape}")

    a_reports = (float(s), float(s if mode == "clean" else -s))
    b_reports = (float(d0), float(d1))

    key_a = cue  # [N, 31]
    key_cache: dict[int, np.ndarray] = {}
    key_b = np.empty((n, KEY_DIM), dtype=np.float32)
    for i in range(n):
        sd = int(seeds[i])
        k = key_cache.get(sd)
        if k is None:
            k = keyed_history._unit_normal_key(sd)
            key_cache[sd] = k
        key_b[i] = k

    if control == "swap":
        assigned_a, assigned_b = key_b, key_a
    elif control == "erase":
        zeros = np.zeros((n, KEY_DIM), dtype=np.float32)
        assigned_a, assigned_b = zeros, zeros
    else:
        assigned_a, assigned_b = key_a, key_b

    keys = np.zeros((n, PREFIX_STEPS, KEY_DIM), dtype=np.float32)
    observed = np.zeros((n, PREFIX_STEPS), dtype=np.float32)
    a_idx = 0
    b_idx = 0
    for t, ch in enumerate(layout):
        if ch == "A":
            keys[:, t, :] = assigned_a
            observed[:, t] = a_reports[a_idx]
            a_idx += 1
        else:
            keys[:, t, :] = assigned_b
            observed[:, t] = b_reports[b_idx]
            b_idx += 1
    return cue, keys, observed
