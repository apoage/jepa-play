"""J491-budget-view: Experimental pure budget-view encoder.

Audits the 78-float FP32 packed observation produced by ``branch_clock.pack``
and ``feedback_batch.encode``:
  - ``0..31``:  ``current_vec`` (32)
  - ``32..63``: ``goal_vec`` (32)
  - ``64..69``: ``last_action`` (6; zeroed by ``restrict_observation``;
                slots 66/67 carry executed ``INSPECT_0`` / ``INSPECT_1``
                feedback in ``feedback_batch.encode(..., arm="feedback")``)
  - ``70..76``: ``last_outcome`` (7; ``OUTCOME_RESTORED`` folded to ``OUTCOME_SAVED``)
  - ``77``:     ``remaining_frac`` (1; always zeroed by ``restrict_observation``)

Provides a pure experimental ``encode(obs, previous_action, remaining) -> [78]``
that writes the actual remaining operation count (including the current step,
a positive integer scaled by ``/ 16``) into slot ``77`` without overwriting
any non-zero evidence.

No live wiring, no training, no scoring.
"""

from __future__ import annotations

import numpy as np

from experiments import feedback_batch

EXPERIMENT_ID: str = "J491-budget-view"
PACK_DIM: int = 78
BUDGET_SLOT: int = 77
BUDGET_SCALE: float = 16.0


def encode(
    obs: np.ndarray,
    previous_action: int | None,
    remaining: int,
) -> np.ndarray:
    """Return a fresh FP32 ``[78]`` observation with remaining budget in slot 77.

    Args:
        obs: Packed ``[78]`` FP32 observation (e.g. from ``branch_clock.pack``).
        previous_action: Previously executed action id, or ``None`` at ``t=0``.
        remaining: Positive integer count of remaining operations including
            the current step. Scaled by ``/ 16.0`` into ``BUDGET_SLOT`` (77).

    Raises:
        ValueError: If ``remaining`` is not a positive ``int`` (excluding ``bool``),
            or if ``obs[BUDGET_SLOT]`` is non-zero (refuses to overwrite evidence).
    """
    if isinstance(remaining, bool) or not isinstance(remaining, (int, np.integer)):
        raise ValueError(
            f"remaining must be a positive int, got {type(remaining).__name__}: {remaining!r}"
        )
    rem_int = int(remaining)
    if rem_int <= 0:
        raise ValueError(f"remaining must be positive (> 0), got {rem_int}")

    out = feedback_batch.encode(obs, previous_action, "feedback")
    if float(out[BUDGET_SLOT]) != 0.0:
        raise ValueError(
            f"Refusing to overwrite non-zero slot {BUDGET_SLOT}: {out[BUDGET_SLOT]!r}"
        )
    out[BUDGET_SLOT] = np.float32(rem_int) / np.float32(BUDGET_SCALE)
    return out
