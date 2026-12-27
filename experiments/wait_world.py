"""Wait-augmented action-conditioned predictive world dataset builder (J663).

Provides ``make_world(condition)`` returning a lightweight world module/object
with ``.build(seeds, delays, layouts)`` delegating to ``experiments.mixed_world.build``.

Conditions:
- ``"base"``: unchanged ``mixed_world.build`` output.
- ``"train"``: on ``layout == 0`` and ``delay == 2`` only, append 2 active repeats
  of the final neutral vector immediately after the active sequence; other rows
  (including ``delay == 1``) are zero-padded and masked ``False``.
- ``"repeat"``: on ``delay == 3`` (both layouts), append 8 active repeats of the
  final neutral vector; ``delay == 1`` rows are zero-padded and masked ``False``.
- ``"varied"``: on ``delay == 3`` (both layouts), append 8 active vectors cycling
  the final two valid neutral vectors starting with the penultimate vector;
  same shape and active mask as ``"repeat"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from experiments import mixed_world

VALID_CONDITIONS = ("train", "base", "repeat", "varied")
TRAIN_APPEND_STEPS: int = 2
EVAL_APPEND_STEPS: int = 8


def _augment_sequences(
    x_base: np.ndarray,
    mask_base: np.ndarray,
    delay: np.ndarray,
    layout: np.ndarray,
    condition: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return newly allocated ``(x, mask)`` augmented for ``condition``."""
    n, seq_len, vec_dim = x_base.shape
    if condition == "base":
        return x_base.copy(), mask_base.copy()

    if condition == "train":
        append_steps = TRAIN_APPEND_STEPS
    elif condition in ("repeat", "varied"):
        append_steps = EVAL_APPEND_STEPS
    else:
        raise ValueError(
            f"Unknown condition {condition!r}; expected one of {VALID_CONDITIONS}"
        )

    out_len = seq_len + append_steps
    x_out = np.zeros((n, out_len, vec_dim), dtype=x_base.dtype)
    mask_out = np.zeros((n, out_len), dtype=bool)
    x_out[:, :seq_len, :] = x_base
    mask_out[:, :seq_len] = mask_base

    for i in range(n):
        active_len = int(np.sum(mask_base[i]))
        if active_len == 0:
            continue

        if condition == "train":
            if int(layout[i]) != 0 or int(delay[i]) != 2:
                continue
            final_vec = x_base[i, active_len - 1]
            for k in range(append_steps):
                x_out[i, active_len + k] = final_vec
                mask_out[i, active_len + k] = True
        elif condition == "repeat":
            if int(delay[i]) != 3:
                continue
            final_vec = x_base[i, active_len - 1]
            for k in range(append_steps):
                x_out[i, active_len + k] = final_vec
                mask_out[i, active_len + k] = True
        elif condition == "varied":
            if int(delay[i]) != 3:
                continue
            if active_len < 2:
                raise ValueError(
                    f"varied condition requires at least 2 active vectors, got {active_len}"
                )
            penultimate_vec = x_base[i, active_len - 2]
            final_vec = x_base[i, active_len - 1]
            pair = (penultimate_vec, final_vec)
            for k in range(append_steps):
                x_out[i, active_len + k] = pair[k % 2]
                mask_out[i, active_len + k] = True

    return x_out, mask_out


@dataclass(frozen=True)
class WaitWorld:
    """World adapter exposing ``.build(seeds, delays, layouts)`` for a condition."""

    condition: str

    def build(
        self,
        seeds: Sequence[int],
        delays: Sequence[int],
        layouts: Sequence[int],
    ) -> Dict[str, np.ndarray]:
        """Build the dataset for this wait condition without mutating ``mixed_world`` output."""
        base = mixed_world.build(seeds, delays, layouts)
        x_out, mask_out = _augment_sequences(
            base["x"],
            base["mask"],
            base["delay"],
            base["layout"],
            self.condition,
        )
        return {
            "x": x_out,
            "mask": mask_out,
            "future": base["future"].copy(),
            "goals": base["goals"].copy(),
            "labels": base["labels"].copy(),
            "seed": base["seed"].copy(),
            "delay": base["delay"].copy(),
            "layout": base["layout"].copy(),
            "order": base["order"].copy(),
        }


def make_world(condition: str) -> WaitWorld:
    """Create a ``WaitWorld`` for one of ``('train', 'base', 'repeat', 'varied')``."""
    if condition not in VALID_CONDITIONS:
        raise ValueError(
            f"Unknown condition {condition!r}; expected one of {VALID_CONDITIONS}"
        )
    return WaitWorld(condition=condition)
