"""Query-dependent keyed source-history traces for J863.

API:
  - prefix(batch, sign, distractor, layout, control="normal") -> float32 [N, 4, 32]
  - traces(seeds, intervention=False) -> dict of stacked 16-tick NumPy arrays
    with the same keys as audit_traces.traces.
"""

from __future__ import annotations

import numpy as np

from experiments import audit_traces, corroborate

OBS_DIM = corroborate.OBS_DIM
KEY_DIM = corroborate.KEY_DIM
BODY_STEPS = corroborate.MAX_STEPS  # 12
OLD_PREFIX_STEPS = 2
OLD_TOTAL_STEPS = BODY_STEPS + OLD_PREFIX_STEPS  # 14
PREFIX_STEPS = 4
TOTAL_STEPS = BODY_STEPS + PREFIX_STEPS  # 16

GAPS = (1, 2)
ADVANCE = corroborate.ADVANCE  # 0
START_PREV = corroborate.START_PREV  # 6

LEGACY_CORROBORATE_MODES = corroborate.MODES[:7]
LEGACY_MISSING_MODES = ("first", "second")
HISTORY_MODES = ("clean", "first_ok", "first_void")
PREFIX_MODES = ("clean", "first_ok", "first_void", "first_flip")
AUDIT_SIGNS = (-1, 1)
KEYED_LAYOUTS = ("ABAB", "BABA")
CONTROLS = ("normal", "swap", "erase")


def _unit_normal_key(seed: int) -> np.ndarray:
    """Deterministic unit-norm Gaussian key for distractor B."""
    rng = np.random.default_rng(int(seed) + 987000)
    v = rng.standard_normal(KEY_DIM)
    norm = float(np.linalg.norm(v))
    while norm == 0.0:
        v = rng.standard_normal(KEY_DIM)
        norm = float(np.linalg.norm(v))
    return (v / norm).astype(np.float32)


def _distractor_pair(seed: int) -> tuple[int, int]:
    s = int(seed)
    return ((-1, 1)[s % 2], (-1, 1)[(s // 2) % 2])


def _validate_sign(val, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be -1 or 1, got {val!r}")
    if val not in (-1, 1):
        raise ValueError(f"{name} must be -1 or 1, got {val!r}")
    return int(val)


def prefix(
    batch: dict[str, np.ndarray],
    sign: int,
    distractor: tuple[int, int],
    layout: str,
    control: str = "normal",
) -> np.ndarray:
    """Build 4-tick keyed report prefix of shape [N, 4, 32] float32.

    Each tick encodes (report_key * batch["cue"]) in the first 31 entries
    and the report sign in the last entry.
    """
    mode = batch.get("mode")
    if mode not in PREFIX_MODES:
        raise ValueError(f"batch mode must be one of {PREFIX_MODES}, got {mode!r}")

    s = _validate_sign(sign, "sign")

    if not isinstance(distractor, tuple) or len(distractor) != 2:
        raise ValueError(f"distractor must be a tuple of two +/-1 ints, got {distractor!r}")
    d0 = _validate_sign(distractor[0], "distractor[0]")
    d1 = _validate_sign(distractor[1], "distractor[1]")

    if not isinstance(layout, str) or len(layout) != 4 or sorted(layout) != ["A", "A", "B", "B"]:
        raise ValueError(f"layout must be a permutation of 'AABB', got {layout!r}")

    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")

    cue = np.asarray(batch["cue"], dtype=np.float32)
    seeds = np.asarray(batch["seed"], dtype=np.int64)
    n = int(cue.shape[0])
    if cue.shape != (n, KEY_DIM):
        raise ValueError(f"batch['cue'] must have shape ({n}, {KEY_DIM}), got {cue.shape}")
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
            k = _unit_normal_key(sd)
            key_cache[sd] = k
        key_b[i] = k

    if control == "swap":
        assigned_a, assigned_b = key_b, key_a
    elif control == "erase":
        zeros = np.zeros((n, KEY_DIM), dtype=np.float32)
        assigned_a, assigned_b = zeros, zeros
    else:
        assigned_a, assigned_b = key_a, key_b

    out = np.zeros((n, PREFIX_STEPS, OBS_DIM), dtype=np.float32)
    a_idx = 0
    b_idx = 0
    for t, ch in enumerate(layout):
        if ch == "A":
            out[:, t, :KEY_DIM] = assigned_a * cue
            out[:, t, KEY_DIM] = a_reports[a_idx]
            a_idx += 1
        else:
            out[:, t, :KEY_DIM] = assigned_b * cue
            out[:, t, KEY_DIM] = b_reports[b_idx]
            b_idx += 1
    return out


def _empty_trace(n: int) -> dict[str, np.ndarray]:
    return {
        "x": np.zeros((n, TOTAL_STEPS, OBS_DIM), dtype=np.float32),
        "prev": np.full((n, TOTAL_STEPS), START_PREV, dtype=np.int32),
        "actions": np.zeros((n, TOTAL_STEPS), dtype=np.int32),
        "mask": np.zeros((n, TOTAL_STEPS), dtype=bool),
        "future": np.zeros((n, TOTAL_STEPS, OBS_DIM), dtype=np.float32),
        "predict_mask": np.zeros((n, TOTAL_STEPS), dtype=bool),
    }


def _pad_end_to_16(trace: dict[str, np.ndarray], src_steps: int) -> dict[str, np.ndarray]:
    """Pad a src_steps-tick trace on the right to TOTAL_STEPS (16) ticks."""
    n = int(trace["x"].shape[0])
    out = _empty_trace(n)
    out["x"][:, :src_steps] = trace["x"]
    out["prev"][:, :src_steps] = trace["prev"]
    out["actions"][:, :src_steps] = trace["actions"]
    out["mask"][:, :src_steps] = trace["mask"]
    out["future"][:, :src_steps] = trace["future"]
    out["predict_mask"][:, :src_steps] = trace["predict_mask"]
    return out


def _prepend_keyed_history(
    batch: dict[str, np.ndarray],
    body: dict[str, np.ndarray],
    sign: int,
    layout: str,
    intervention: bool,
) -> dict[str, np.ndarray]:
    """Prepend 4-tick keyed prefix to a normalized 12-tick body trace."""
    body_x = audit_traces._normalize_replies(body["x"])
    body_future = audit_traces._normalize_replies(body["future"])
    n = int(body_x.shape[0])
    seeds = np.asarray(batch["seed"], dtype=np.int64)

    pref = np.empty((n, PREFIX_STEPS, OBS_DIM), dtype=np.float32)
    unique_seeds = np.unique(seeds)
    for sd in unique_seeds:
        sd_int = int(sd)
        pair = _distractor_pair(sd_int)
        idx = np.flatnonzero(seeds == sd)
        sub_batch = {
            "mode": batch["mode"],
            "cue": batch["cue"][idx],
            "seed": batch["seed"][idx],
        }
        pref[idx] = prefix(sub_batch, sign, pair, layout, control="normal")

    out = _empty_trace(n)
    out["x"][:, :PREFIX_STEPS, :] = pref
    out["prev"][:, 0] = START_PREV
    out["prev"][:, 1:PREFIX_STEPS] = ADVANCE
    out["actions"][:, :PREFIX_STEPS] = ADVANCE
    out["mask"][:, :PREFIX_STEPS] = not intervention
    out["future"][:, : PREFIX_STEPS - 1, :] = pref[:, 1:, :]
    out["future"][:, PREFIX_STEPS - 1, :] = body_x[:, 0, :]
    out["predict_mask"][:, :PREFIX_STEPS] = True

    out["x"][:, PREFIX_STEPS:, :] = body_x
    out["prev"][:, PREFIX_STEPS:] = body["prev"]
    out["prev"][:, PREFIX_STEPS] = ADVANCE
    out["actions"][:, PREFIX_STEPS:] = body["actions"]
    out["mask"][:, PREFIX_STEPS:] = body["mask"]
    out["future"][:, PREFIX_STEPS:, :] = body_future
    out["predict_mask"][:, PREFIX_STEPS:] = body["predict_mask"]
    return out


def traces(seeds, intervention: bool = False) -> dict[str, np.ndarray]:
    """Return stacked 16-tick traces matching audit_traces.traces keys.

    Per (seed, gap in (1, 2), lead, a, b):
      - 15 old traces from audit_traces (7 corroborate + 2 inspect_missing + 6 history),
        zero-padded on the right (prev padded with START_PREV=6) to 16 ticks.
      - 12 new keyed-history traces:
        ('clean', 'first_ok', 'first_void') x sign in (-1, +1) x layout in ('ABAB', 'BABA').
    """
    seeds = tuple(seeds)
    parts = [_pad_end_to_16(audit_traces.traces(seeds, intervention), OLD_TOTAL_STEPS)]

    for mode in HISTORY_MODES:
        batch = corroborate.build(seeds, GAPS, mode=mode)
        body = corroborate.expert(batch, intervention=intervention)
        for sign in AUDIT_SIGNS:
            for layout in KEYED_LAYOUTS:
                parts.append(_prepend_keyed_history(batch, body, sign, layout, intervention=intervention))

    keys = ("x", "prev", "actions", "mask", "future", "predict_mask")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
