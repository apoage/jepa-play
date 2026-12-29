"""Source-history selective-inspection traces for J839.

API:
  - traces(seeds, intervention=False) -> dict of stacked 14-tick NumPy arrays
    with the same keys as corroborate.expert for JAX inspect_core.fit.
"""

from __future__ import annotations

import numpy as np

from experiments import corroborate, inspect_missing

OBS_DIM = corroborate.OBS_DIM
KEY_DIM = corroborate.KEY_DIM
BODY_STEPS = corroborate.MAX_STEPS
PREFIX_STEPS = 2
TOTAL_STEPS = BODY_STEPS + PREFIX_STEPS  # 14

GAPS = (1, 2)
ADVANCE = corroborate.ADVANCE
START_PREV = corroborate.START_PREV  # 6

LEGACY_CORROBORATE_MODES = corroborate.MODES[:7]
LEGACY_MISSING_MODES = ("first", "second")
HISTORY_MODES = ("clean", "first_ok", "first_void")
AUDIT_SIGNS = (-1, 1)


def _pad_end(trace: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pad a 12-tick trace at the end to 14 ticks."""
    n = int(trace["x"].shape[0])
    out = {
        "x": np.zeros((n, TOTAL_STEPS, OBS_DIM), dtype=np.float32),
        "prev": np.full((n, TOTAL_STEPS), START_PREV, dtype=np.int32),
        "actions": np.zeros((n, TOTAL_STEPS), dtype=np.int32),
        "mask": np.zeros((n, TOTAL_STEPS), dtype=bool),
        "future": np.zeros((n, TOTAL_STEPS, OBS_DIM), dtype=np.float32),
        "predict_mask": np.zeros((n, TOTAL_STEPS), dtype=bool),
    }
    out["x"][:, :BODY_STEPS] = trace["x"]
    out["prev"][:, :BODY_STEPS] = trace["prev"]
    out["actions"][:, :BODY_STEPS] = trace["actions"]
    out["mask"][:, :BODY_STEPS] = trace["mask"]
    out["future"][:, :BODY_STEPS] = trace["future"]
    out["predict_mask"][:, :BODY_STEPS] = trace["predict_mask"]
    return out


def _normalize_replies(arr: np.ndarray) -> np.ndarray:
    """Normalize nonzero last-coordinate replies to unit signs, preserving keys and zeros."""
    out = np.array(arr, dtype=np.float32, copy=True)
    out[..., KEY_DIM] = np.sign(out[..., KEY_DIM])
    return out


def _prepend_history(
    body: dict[str, np.ndarray],
    audit_sign: int,
    provisional: bool,
    intervention: bool,
) -> dict[str, np.ndarray]:
    """Prepend two mandatory ADVANCE audit ticks to a normalized body trace."""
    body_x = _normalize_replies(body["x"])
    body_future = _normalize_replies(body["future"])
    n = int(body_x.shape[0])

    s1 = float(audit_sign)
    s2 = -s1 if provisional else s1

    out = {
        "x": np.zeros((n, TOTAL_STEPS, OBS_DIM), dtype=np.float32),
        "prev": np.full((n, TOTAL_STEPS), START_PREV, dtype=np.int32),
        "actions": np.zeros((n, TOTAL_STEPS), dtype=np.int32),
        "mask": np.zeros((n, TOTAL_STEPS), dtype=bool),
        "future": np.zeros((n, TOTAL_STEPS, OBS_DIM), dtype=np.float32),
        "predict_mask": np.zeros((n, TOTAL_STEPS), dtype=bool),
    }

    # Prefix tick 0: observe first audit sign, prev = START_PREV (6), action = ADVANCE (0).
    out["x"][:, 0, KEY_DIM] = s1
    out["prev"][:, 0] = START_PREV
    out["actions"][:, 0] = ADVANCE
    out["mask"][:, 0] = not intervention
    out["future"][:, 0, KEY_DIM] = s2
    out["predict_mask"][:, 0] = True

    # Prefix tick 1: observe second audit sign, prev = ADVANCE (0), action = ADVANCE (0).
    out["x"][:, 1, KEY_DIM] = s2
    out["prev"][:, 1] = ADVANCE
    out["actions"][:, 1] = ADVANCE
    out["mask"][:, 1] = not intervention
    out["future"][:, 1, :] = body_x[:, 0, :]
    out["predict_mask"][:, 1] = True

    # Shifted body ticks 2..13; body first prev is 0 (ADVANCE).
    out["x"][:, PREFIX_STEPS:, :] = body_x
    out["prev"][:, PREFIX_STEPS:] = body["prev"]
    out["prev"][:, PREFIX_STEPS] = ADVANCE
    out["actions"][:, PREFIX_STEPS:] = body["actions"]
    out["mask"][:, PREFIX_STEPS:] = body["mask"]
    out["future"][:, PREFIX_STEPS:, :] = body_future
    out["predict_mask"][:, PREFIX_STEPS:] = body["predict_mask"]
    return out


def traces(seeds, intervention: bool = False) -> dict[str, np.ndarray]:
    """Return stacked 14-tick traces matching corroborate.expert keys.

    Proportions per (seed, gap in (1, 2), lead, a, b):
      - 7 legacy corroborate modes (corroborate.MODES[:7]), padded at end
      - 2 legacy inspect_missing modes ('first', 'second'), START 5->6, padded at end
      - 6 history modes: ('clean', 'first_ok', 'first_void') x audit_sign in (-1, +1)
    """
    parts: list[dict[str, np.ndarray]] = []

    for mode in LEGACY_CORROBORATE_MODES:
        batch = corroborate.build(seeds, GAPS, mode=mode)
        parts.append(_pad_end(corroborate.expert(batch, intervention=intervention)))

    for mode in LEGACY_MISSING_MODES:
        batch = inspect_missing.build(seeds, GAPS, mode=mode)
        tr = inspect_missing.expert(batch, intervention=intervention)
        tr["prev"] = np.where(tr["prev"] == inspect_missing.START_PREV, START_PREV, tr["prev"])
        parts.append(_pad_end(tr))

    for mode in HISTORY_MODES:
        batch = corroborate.build(seeds, GAPS, mode=mode)
        body = corroborate.expert(batch, intervention=intervention)
        provisional = mode != "clean"
        for sign in AUDIT_SIGNS:
            parts.append(_prepend_history(body, sign, provisional=provisional, intervention=intervention))

    keys = ("x", "prev", "actions", "mask", "future", "predict_mask")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
