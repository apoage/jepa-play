"""J377-branch-rearm: Internal reopening modification for the J261 branch controller.

Adds one hidden ReLU row (row 77) to the written J261 controller
(``experiments.written_controller.build_params``) upgraded to the 7-action
``jepa_play.read_action`` schema:

    u[77] = ReLU(old S_ABSTAIN + old S_MATCH + 1)

and wires it into ``wh`` candidate weights:

    wh[S_SAVE, 77]    = +40.0
    wh[S_B0_DEEP, 77] = -40.0
    wh[S_B1_DEEP, 77] = -40.0
    wh[S_ABSTAIN, 77] = -40.0

All other weights, biases, and ``h0`` are unchanged. When ``edited=False``,
returns the unmodified upgraded J261 parameters.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import written_controller as wc
from jepa_play import read_action

EXPERIMENT_ID = "J377-branch-rearm"

# Reopening hidden unit and state wiring
U_REARM = 77
REARM_STATE_WEIGHT = 1.0
REARM_BIAS = 1.0
REARM_SAVE_WEIGHT = 40.0
REARM_SUPPRESS_WEIGHT = -40.0
SUPPRESSED_STATES = (wc.S_B0_DEEP, wc.S_B1_DEEP, wc.S_ABSTAIN)


def build(edited: bool = True) -> dict[str, jax.Array]:
    """Return upgraded ``read_action`` FP32 parameters for J261 (optionally rearmed).

    Args:
        edited: If ``True`` (default), add hidden row 77 and its ``wh`` links.
            If ``False``, return the unmodified upgraded J261 parameters.
    """
    base = read_action.upgrade(wc.build_params())
    if not edited:
        read_action.validate_params(base)
        return base

    w1 = base["w1"]
    b1 = base["b1"]
    wh = base["wh"]

    # u[77] = ReLU(old S_ABSTAIN + old S_MATCH + 1)
    w1 = w1.at[U_REARM, wc.OBS_DIM + wc.S_ABSTAIN].set(jnp.float32(REARM_STATE_WEIGHT))
    w1 = w1.at[U_REARM, wc.OBS_DIM + wc.S_MATCH].set(jnp.float32(REARM_STATE_WEIGHT))
    b1 = b1.at[U_REARM].set(jnp.float32(REARM_BIAS))

    # +40 into S_SAVE candidate; -40 into S_B0_DEEP, S_B1_DEEP, S_ABSTAIN candidates
    wh = wh.at[wc.S_SAVE, U_REARM].set(jnp.float32(REARM_SAVE_WEIGHT))
    for state_idx in SUPPRESSED_STATES:
        wh = wh.at[state_idx, U_REARM].set(jnp.float32(REARM_SUPPRESS_WEIGHT))

    params = dict(base)
    params["w1"] = w1
    params["b1"] = b1
    params["wh"] = wh
    read_action.validate_params(params)
    return params
