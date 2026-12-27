"""Extended waiting-observation mixed predictive world dataset builder (J658).

Calls ``experiments.mixed_world.build`` and extends ``delay == 3`` rows (both
layouts) by appending eight active copies of the last valid neutral
observation. All other delays (including ``delay == 1``) remain unchanged with
zero right-padding to length 14. The ``delay`` metadata keeps its base delay
label (``3`` for extended rows). No ``future``, ``goals``, or ``labels`` arrays
are read when constructing the padding.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from experiments import mixed_world, predictive_world

EXTRA_WAIT_STEPS: int = 8
TARGET_BASE_DELAY: int = 3
EXTENDED_SEQ_LEN: int = predictive_world.MAX_SEQ_LEN + EXTRA_WAIT_STEPS


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    layouts: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Build the extended mixed predictive dataset compatible with ``mixed_world.build``."""
    base = mixed_world.build(seeds, delays, layouts)

    base_x = base["x"]
    base_mask = base["mask"]
    base_delay = base["delay"]

    n, base_len, vec_dim = base_x.shape
    ext_len = base_len + EXTRA_WAIT_STEPS

    x_ext = np.zeros((n, ext_len, vec_dim), dtype=base_x.dtype)
    mask_ext = np.zeros((n, ext_len), dtype=bool)
    x_ext[:, :base_len, :] = base_x
    mask_ext[:, :base_len] = base_mask

    for i in range(n):
        if int(base_delay[i]) == TARGET_BASE_DELAY:
            valid_indices = np.flatnonzero(base_mask[i])
            if valid_indices.size == 0:
                raise ValueError(f"Row {i} has no valid observations in mask")
            last_idx = int(valid_indices[-1])
            last_vec = base_x[i, last_idx]
            start = last_idx + 1
            end = start + EXTRA_WAIT_STEPS
            if end > ext_len:
                raise ValueError(
                    f"Extended sequence end {end} exceeds allocated length {ext_len}"
                )
            x_ext[i, start:end, :] = last_vec
            mask_ext[i, start:end] = True

    return {
        "x": x_ext,
        "mask": mask_ext,
        "future": base["future"].copy(),
        "goals": base["goals"].copy(),
        "labels": base["labels"].copy(),
        "seed": base["seed"].copy(),
        "delay": base["delay"].copy(),
        "layout": base["layout"].copy(),
        "order": base["order"].copy(),
    }
