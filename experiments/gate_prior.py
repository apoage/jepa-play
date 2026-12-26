"""J318 gate-prior initialization for the 15,727-parameter read_action cell.

DEV construction only. Directly authored initial conditions with no routing
logic, labels, cue mapping, phase tags, training loops, or claims of learned
retention.

Arms
----
All arms start from ``memory_fit.init_memory_params(seed)`` (FP32):
- ``"aligned"``: unchanged baseline (``bz[:4] = 0.0``, Glorot ``wz[:4, :]``).
- ``"neutral"``: ``wz[:4, :] = 0.0``, ``bz[:4] = 0.0`` (``sigmoid(0) = 0.5``).
- ``"closed"``:  ``wz[:4, :] = 0.0``, ``bz[:4] = -3.0`` (``sigmoid(-3) ≈ 0.04743``).
- ``"open"``:    ``wz[:4, :] = 0.0``, ``bz[:4] = +3.0`` (``sigmoid(+3) ≈ 0.95257``).

Note on gate fractions and saturation
-------------------------------------
For ``neutral``, ``closed``, and ``open``, zeroing ``wz[:4, :]`` fixes the
initial update-gate fraction ``z[:4] = sigmoid(bz[:4])`` regardless of
observation or state. At ``bz = -3.0`` (``closed``), ``z ≈ 0.0474`` and
``sigmoid'(-3) = z(1 - z) ≈ 0.0452``, so the cell strongly retains ``h[:4]``
but resists rapid writes until gradient updates open ``wz`` or shift ``bz``.
At ``bz = +3.0`` (``open``), ``z ≈ 0.9526`` and ``sigmoid'(+3) ≈ 0.0452``,
so new candidates overwrite ``h[:4]`` rapidly while early gate gradients are
likewise attenuated by sigmoid saturation. Both ``±3.0`` share the exact same
derivative magnitude ``z(1 - z)`` by symmetry, isolating initial openness from
removing input weights (``neutral``) and from the unzeroed baseline
(``aligned``).
"""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp

from experiments import memory_fit
from jepa_play import read_action

ARMS = ("aligned", "neutral", "closed", "open")

GATE_SLICE = slice(0, 4)

GATE_BIAS_BY_ARM: Dict[str, float] = {
    "neutral": 0.0,
    "closed": -3.0,
    "open": 3.0,
}


def initialize(seed: int, arm: str) -> Dict[str, jax.Array]:
    """Return FP32 ``read_action`` parameters for ``arm`` at ``seed``.

    Pure function: no side effects, no shared mutable buffers, no change to
    parameter shapes, dtypes, names, or trainability.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    base = memory_fit.init_memory_params(int(seed))
    params: Dict[str, jax.Array] = {
        k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in base.items()
    }

    if arm != "aligned":
        bias_val = jnp.float32(GATE_BIAS_BY_ARM[arm])
        params["wz"] = params["wz"].at[GATE_SLICE, :].set(0.0)
        params["bz"] = params["bz"].at[GATE_SLICE].set(bias_val)

    read_action.validate_params(params)
    return params
