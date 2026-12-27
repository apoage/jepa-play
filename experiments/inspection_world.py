"""Adaptive costly-inspection world (J527).

Four hidden independent uniform bits (16 orders including constants) crossed
with a price revealed at t=0. The agent may:
  - INSPECT_0 (1): pay 1/100 to reveal the next bit (legal only while t < 4).
  - ABSTAIN (5): end immediately for 0 minus accumulated inspection costs.
  - READ (6): end immediately for (sum(bits) / 4) - price minus accumulated costs.

Any illegal action ends the episode immediately with utility -1 - spent costs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np

INSPECT_0 = 1
ABSTAIN = 5
READ = 6

N_BITS = 4
INSPECT_COST = Fraction(1, 100)
FRAME_DIM = 78
SLOT_LAST = 68
SLOT_PRICE = 69



def frame(last: int | None, price: float) -> np.ndarray:
    """Build a (78,) float32 observation vector.

    slot 69 holds ``price``.
    slot 68 holds +1 if ``last == 1``, -1 if ``last == 0``, or 0 if ``last is None``.
    All other entries are zero.
    """
    obs = np.zeros((FRAME_DIM,), dtype=np.float32)
    obs[SLOT_PRICE] = np.float32(price)
    if last is None:
        obs[SLOT_LAST] = np.float32(0.0)
    elif last == 1:
        obs[SLOT_LAST] = np.float32(1.0)
    elif last == 0:
        obs[SLOT_LAST] = np.float32(-1.0)
    else:
        raise ValueError(f"last must be 0, 1, or None; got {last!r}")
    return obs


def play(
    bits: Sequence[int],
    price: float,
    choose: Callable[[np.ndarray], Any],
) -> dict[str, Any]:
    """Run one episode with a stateful ``choose(obs) -> action`` callable.

    No teacher or extra information is passed to ``choose``.
    Returns a JSON-safe dict with keys: actions, depth, utility, illegal.
    """
    if len(bits) != N_BITS:
        raise ValueError(f"expected {N_BITS} bits, got {len(bits)}")
    for b in bits:
        if b not in (0, 1):
            raise ValueError(f"bits must be 0 or 1; got {b!r}")

    price_f = float(price)
    cost_f = float(INSPECT_COST)
    actions: list[int] = []
    depth = 0
    spent = 0.0
    last: int | None = None

    while True:
        obs = frame(last, price_f)
        action = int(np.asarray(choose(obs)).item())
        actions.append(action)

        if action == INSPECT_0:
            if depth >= N_BITS:
                return {
                    "actions": actions,
                    "depth": depth,
                    "utility": float(-1.0 - spent),
                    "illegal": True,
                }
            last = int(bits[depth])
            depth += 1
            spent += cost_f
        elif action == ABSTAIN:
            return {
                "actions": actions,
                "depth": depth,
                "utility": float(0.0 - spent),
                "illegal": False,
            }
        elif action == READ:
            pos_frac = sum(int(b) for b in bits) / float(N_BITS)
            return {
                "actions": actions,
                "depth": depth,
                "utility": float((pos_frac - price_f) - spent),
                "illegal": False,
            }
        else:
            return {
                "actions": actions,
                "depth": depth,
                "utility": float(-1.0 - spent),
                "illegal": True,
            }
