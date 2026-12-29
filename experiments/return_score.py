"""Independent causal return prediction scorer (J753).

Pure-numpy evaluation of supplied predictions and targets against J751 return-world
datasets. No JAX, no training code, no learner access to order/slot/future.
"""

from __future__ import annotations

import numpy as np

SAVE = 0
INSPECT_0 = 1
INSPECT_1 = 2

REQUIRED_KEYS = (
    "x",
    "actions",
    "mask",
    "current",
    "future",
    "seed",
    "delay",
    "order",
    "slot",
)

EXPECTED_PAIRINGS = ((0, 0), (0, 1), (1, 0), (1, 1))
FEAT_DIM = 32


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity; zero vector yields 0.0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    norm_a = np.linalg.norm(a, axis=-1)
    norm_b = np.linalg.norm(b, axis=-1)
    denom = norm_a * norm_b
    dot = np.sum(a * b, axis=-1)
    out = np.zeros_like(dot, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = dot[valid] / denom[valid]
    return out


def _effective_rank(vectors: np.ndarray) -> float:
    """Entropy effective covariance rank; returns 0.0 for collapsed/identical rows."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] <= 1:
        return 0.0
    centered = x - np.mean(x, axis=0, keepdims=True)
    if np.allclose(centered, 0.0, atol=1e-12, rtol=0.0):
        return 0.0
    s = np.linalg.svd(centered, compute_uv=False)
    eigs = s * s
    total = float(np.sum(eigs))
    if not np.isfinite(total) or total <= 0.0:
        return 0.0
    probs = eigs / total
    probs = probs[probs > 0.0]
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def _validate_inputs(
    data: dict[str, np.ndarray],
    predictions: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int, int, int], int]]:
    """Validate keys, shapes, finiteness, and pairing invariants."""
    if not isinstance(data, dict):
        raise ValueError("data must be a dict")
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"data missing required keys: {missing}")

    x = np.asarray(data["x"])
    actions = np.asarray(data["actions"])
    mask = np.asarray(data["mask"], dtype=bool)
    current = np.asarray(data["current"])
    future = np.asarray(data["future"])
    seed = np.asarray(data["seed"])
    delay = np.asarray(data["delay"])
    order = np.asarray(data["order"])
    slot = np.asarray(data["slot"])
    preds = np.asarray(predictions, dtype=np.float64)
    targs = np.asarray(targets, dtype=np.float64)

    n = x.shape[0]
    if n == 0:
        raise ValueError("dataset must be non-empty")

    if x.ndim != 3 or x.shape[2] != FEAT_DIM:
        raise ValueError(f"x must have shape [N, T, {FEAT_DIM}], got {x.shape}")
    t = x.shape[1]
    if actions.shape != (n, t):
        raise ValueError(f"actions must have shape {(n, t)}, got {actions.shape}")
    if mask.shape != (n, t):
        raise ValueError(f"mask must have shape {(n, t)}, got {mask.shape}")
    if current.shape != (n, FEAT_DIM):
        raise ValueError(f"current must have shape {(n, FEAT_DIM)}, got {current.shape}")
    if future.shape != (n, 2, FEAT_DIM):
        raise ValueError(f"future must have shape {(n, 2, FEAT_DIM)}, got {future.shape}")
    for name, arr in (("seed", seed), ("delay", delay), ("order", order), ("slot", slot)):
        if arr.shape != (n,):
            raise ValueError(f"{name} must have shape {(n,)}, got {arr.shape}")

    if preds.shape != (n, 2, FEAT_DIM):
        raise ValueError(f"predictions must have shape {(n, 2, FEAT_DIM)}, got {preds.shape}")
    if targs.shape != (n, 2, FEAT_DIM):
        raise ValueError(f"targets must have shape {(n, 2, FEAT_DIM)}, got {targs.shape}")

    for name, arr in (
        ("x", x),
        ("current", current),
        ("future", future),
        ("predictions", preds),
        ("targets", targs),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")

    # Build unique index map and check duplicates / valid order, slot
    index_map: dict[tuple[int, int, int, int], int] = {}
    groups_by_seed_delay: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for i in range(n):
        s_i = int(seed[i])
        d_i = int(delay[i])
        o_i = int(order[i])
        sl_i = int(slot[i])
        if o_i not in (0, 1) or sl_i not in (0, 1):
            raise ValueError(f"row {i}: order and slot must be in {{0, 1}}, got ({o_i}, {sl_i})")
        key = (s_i, d_i, o_i, sl_i)
        if key in index_map:
            raise ValueError(f"duplicate row for (seed, delay, order, slot)={key}")
        index_map[key] = i
        groups_by_seed_delay.setdefault((s_i, d_i), set()).add((o_i, sl_i))

    expected_set = set(EXPECTED_PAIRINGS)
    for sd, pairs in groups_by_seed_delay.items():
        if pairs != expected_set:
            raise ValueError(f"incomplete pairing for (seed, delay)={sd}: got {sorted(pairs)}")

    # Raw SAVE outcome equals current
    for i in range(n):
        if not np.allclose(future[i, 0], current[i], atol=1e-6, rtol=1e-6):
            raise ValueError(f"row {i}: raw future SAVE (index 0) does not equal current")

    # Check paired invariants across opposite slots for same (seed, delay, order)
    for (s_i, d_i) in groups_by_seed_delay:
        for o_i in (0, 1):
            i0 = index_map[(s_i, d_i, o_i, 0)]
            i1 = index_map[(s_i, d_i, o_i, 1)]
            if not np.array_equal(x[i0], x[i1]):
                raise ValueError(f"paired x mismatch for {(s_i, d_i, o_i)}")
            if not np.array_equal(current[i0], current[i1]):
                raise ValueError(f"paired current mismatch for {(s_i, d_i, o_i)}")
            if not np.array_equal(mask[i0], mask[i1]):
                raise ValueError(f"paired mask mismatch for {(s_i, d_i, o_i)}")

            diff_idx = np.flatnonzero(actions[i0] != actions[i1])
            if diff_idx.size == 0:
                raise ValueError(f"paired actions identical for {(s_i, d_i, o_i)}")
            for t_idx in diff_idx:
                pair = {int(actions[i0, t_idx]), int(actions[i1, t_idx])}
                if pair != {SAVE, INSPECT_1}:
                    raise ValueError(
                        f"paired actions differ on non-SAVE/INSPECT_1 at t={t_idx} for {(s_i, d_i, o_i)}: {pair}"
                    )

            if diff_idx.size != 2 or not mask[i0, diff_idx].all():
                raise ValueError("Expected exactly two unmasked command differences")
            for i in (i0, i1):
                if set(actions[i, diff_idx]) != {SAVE, INSPECT_1}:
                    raise ValueError("Expected one SAVE and one dead-edge command")

            if np.array_equal(future[i0, 1], future[i1, 1]):
                raise ValueError(f"paired raw RETURN future must differ for {(s_i, d_i, o_i)}")

    return preds, targs, index_map


def score(
    data: dict[str, np.ndarray],
    predictions: np.ndarray,
    targets: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Score causal return predictions grouped by delay.

    Returns a JSON-safe dict keyed by string delay with fields:
    groups, total, accuracy, margin, rank, prediction_rank, save_cosine.
    """
    preds, targs, index_map = _validate_inputs(data, predictions, targets)

    delays = sorted({int(d) for d in np.asarray(data["delay"])})
    delay_arr = np.asarray(data["delay"], dtype=np.int64)
    seeds_by_delay: dict[int, list[int]] = {d: [] for d in delays}
    seen_seeds: dict[int, set[int]] = {d: set() for d in delays}
    for (s_i, d_i, _o_i, _sl_i) in index_map:
        if s_i not in seen_seeds[d_i]:
            seen_seeds[d_i].add(s_i)
            seeds_by_delay[d_i].append(s_i)

    result: dict[str, dict[str, float | int]] = {}
    for d in delays:
        d_mask = delay_arr == d
        d_seeds = sorted(seeds_by_delay[d])
        groups_won = 0
        margins: list[float] = []
        return_cosines: list[float] = []
        save_cosines: list[float] = []

        for s in d_seeds:
            all_strict_pos = True
            for o in (0, 1):
                i0 = index_map[(s, d, o, 0)]
                i1 = index_map[(s, d, o, 1)]

                cos_0_own = float(_cosine_similarity(preds[i0, 1], targs[i0, 1]))
                cos_0_alt = float(_cosine_similarity(preds[i0, 1], targs[i1, 1]))
                m0 = cos_0_own - cos_0_alt

                cos_1_own = float(_cosine_similarity(preds[i1, 1], targs[i1, 1]))
                cos_1_alt = float(_cosine_similarity(preds[i1, 1], targs[i0, 1]))
                m1 = cos_1_own - cos_1_alt

                margins.extend((m0, m1))
                return_cosines.extend((cos_0_own, cos_1_own))
                if m0 <= 0.0 or m1 <= 0.0:
                    all_strict_pos = False

                save_cosines.append(float(_cosine_similarity(preds[i0, 0], targs[i0, 0])))
                save_cosines.append(float(_cosine_similarity(preds[i1, 0], targs[i1, 0])))

            if all_strict_pos:
                groups_won += 1

        total = len(d_seeds)
        result[str(d)] = {
            "groups": int(groups_won),
            "total": int(total),
            "accuracy": float(groups_won / total) if total > 0 else 0.0,
            "margin": float(np.mean(margins)) if margins else 0.0,
            "rank": float(_effective_rank(targs[d_mask, 1, :])),
            "prediction_rank": float(_effective_rank(preds[d_mask, 1, :])),
            "return_cosine": float(np.mean(return_cosines)),
            "save_cosine": float(np.mean(save_cosines)) if save_cosines else 0.0,
        }

    return result


def decision(scores):
    """Apply the two separate held-out thresholds to every fit and delay."""
    discrimination, fidelity = [], []
    for seed in (11, 12, 13):
        for delay in ("1", "2", "3"):
            key = f"{seed}/{delay}"
            row = scores[f"jepa-{seed}"][delay]
            controls = [scores[f"{arm}-{seed}"][delay] for arm in ("erased", "shuffled")]
            for cell in [row, *controls, scores[f"supervised-{seed}"][delay], scores["copy"][delay]]:
                if cell["total"] != 64 or not np.isfinite(list(cell.values())).all():
                    raise ValueError(f"Incomplete or nonfinite panel at {key}")
            if scores["copy"][delay]["groups"] != 64:
                raise ValueError("Copy control failed")
            if not (row["groups"] >= 58 and row["margin"] >= .15
                    and min(row["rank"], row["prediction_rank"]) >= 8
                    and row["save_cosine"] > 0
                    and all(row["groups"] - c["groups"] >= 20 for c in controls)):
                discrimination.append(key)
            if row["return_cosine"] < .90:
                fidelity.append(key)
    return dict(discrimination_pass=not discrimination, discrimination_failures=discrimination,
                fidelity_pass=not discrimination and not fidelity, low_return_cosine=fidelity)
