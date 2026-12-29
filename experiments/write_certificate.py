"""Analytical write-gate certificate for action-conditioned convex state updates.

Evaluates a conservative (exact-arithmetic) upper bound on the Euclidean distance
between the scanned state ``z`` and the exact latest ``SAVE`` vector ``x*``, under
the assumption that every input vector satisfies ``||x_t||_2 <= 1``.

This is an analytical diagnostic for generalization; it does not replace an
empirical gate or act as a runtime filter.

Recurrence
----------
Starting from ``z_0 = 0``, for each valid step ``t`` (where ``mask[i, t]`` is True):

    g_t = sigmoid(logits[actions[i, t]])
    z   = (1 - g_t) * z + g_t * x_t

Invalid (padded) steps leave ``z`` unchanged.

Derivation
----------
Unrolling the recurrence over the valid steps ``k = 1, ..., K`` gives:

    z = c_0 * 0 + sum_{k=1..K} c_k * x_k

with non-negative coefficients summing to 1 in exact arithmetic:

    c_0 = prod_{j=1..K} (1 - g_j)
    c_k = g_k * prod_{j=k+1..K} (1 - g_j)

Let ``k*`` be the last valid ``SAVE`` step and ``x* = x_{k*}``. Then:

    z - x* = (c_{k*} - 1) * x* + c_0 * 0 + sum_{k != k*, k >= 1} c_k * x_k

By the triangle inequality and ``||x_k||_2 <= 1`` (with ``||0||_2 = 0``):

    ||z - x*||_2 <= (1 - c_{k*}) + sum_{k != k*, k >= 1} c_k
                  = 2 * (1 - c_{k*}) - c_0

Certification of the fixed 0.01 decision rule
---------------------------------------------
Suppose canonical vectors are distinct and pairwise separated by ``> 0.02`` in
Euclidean distance, and ``bound < 0.01`` for a trajectory. Then:
- For the true latest ``SAVE`` vector ``x*``: ``||z - x*||_2 <= bound < 0.01``,
  so the fixed readout returns ``RETURN``.
- For any other canonical vector ``q != x*``: by the reverse triangle inequality,
  ``||z - q||_2 >= ||x* - q||_2 - ||z - x*||_2 > 0.02 - 0.01 = 0.01``,
  so the fixed readout abstains.

Thus the fixed 0.01 decision is certified regardless of the geometry of the
vectors, as long as pairwise separation exceeds ``0.02`` and ``||x_t||_2 <= 1``.

Floating-point limitations
--------------------------
The derivation above holds in exact real arithmetic. In IEEE-754 ``float64``:
- ``sigmoid(u)`` may saturate to ``0.0`` or ``1.0`` for large ``|u|``.
- ``1.0 - g`` and products over many steps can suffer rounding error or underflow.
- The equivalence ``(1 - c_{k*}) + sum_{k != k*, k >= 1} c_k == 2(1 - c_{k*}) - c_0``
  holds only up to floating-point rounding.
For borderline cases very close to ``0.01``, interval/arbitrary-precision
arithmetic should be used.
"""

from __future__ import annotations

import numpy as np

from experiments.branch_env import SAVE

DECISION_THRESHOLD: float = 0.01
MIN_SEPARATION: float = 0.02


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid in float64."""
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64, dtype=np.float64)
    pos = x64 >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    exp_x = np.exp(x64[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def scan_state(
    logits: np.ndarray,
    x: np.ndarray,
    actions: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Scan ``z = (1 - g) * z + g * x`` over valid steps in float64."""
    gates = _stable_sigmoid(logits)
    x64 = np.asarray(x, dtype=np.float64)
    act = np.asarray(actions, dtype=np.int64)
    msk = np.asarray(mask, dtype=bool)
    n, t_max, dim = x64.shape
    z = np.zeros((n, dim), dtype=np.float64)
    for t in range(t_max):
        valid = msk[:, t]
        if not np.any(valid):
            continue
        g = gates[act[valid, t]][:, None]
        z[valid] = (1.0 - g) * z[valid] + g * x64[valid, t]
    return z


def bound(
    logits: np.ndarray,
    actions: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Return conservative upper bound ``[N]`` (float64) on ``||z - x_last_save||_2``.

    Parameters
    ----------
    logits:
        Array of shape ``[6]`` containing action-conditioned write-gate logits.
    actions:
        Integer array of shape ``[N, T]`` with action indices in ``0..5``.
    mask:
        Boolean array of shape ``[N, T]`` indicating valid (non-padded) steps.

    Raises
    ------
    ValueError
        If inputs have invalid shapes, out-of-range actions, or if any row has
        no valid ``SAVE`` action.
    """
    logits64 = np.asarray(logits, dtype=np.float64)
    if logits64.shape != (6,):
        raise ValueError(f"logits must have shape (6,), got {logits64.shape}")

    act = np.asarray(actions, dtype=np.int64)
    msk = np.asarray(mask, dtype=bool)
    if act.ndim != 2:
        raise ValueError(f"actions must be 2D [N, T], got shape {act.shape}")
    if msk.shape != act.shape:
        raise ValueError(
            f"mask shape {msk.shape} must match actions shape {act.shape}"
        )

    n, t_max = act.shape
    if n > 0 and t_max > 0:
        valid_acts = act[msk]
        if valid_acts.size > 0 and (
            np.any(valid_acts < 0) or np.any(valid_acts >= 6)
        ):
            raise ValueError("valid actions must be in range [0, 5]")

    gates = _stable_sigmoid(logits64)
    out = np.empty((n,), dtype=np.float64)

    for i in range(n):
        c_last = 0.0
        c_rem = 0.0
        seen_save = False
        for t in range(t_max):
            if not msk[i, t]:
                continue
            a = int(act[i, t])
            g = float(gates[a])
            one_minus_g = 1.0 - g
            if a == SAVE:
                c_rem = (c_rem + c_last) * one_minus_g
                c_last = g
                seen_save = True
            else:
                c_rem = c_rem * one_minus_g + g
                c_last *= one_minus_g
        if not seen_save:
            raise ValueError(f"row {i} has no valid SAVE action")
        out[i] = (1.0 - c_last) + c_rem

    return out
