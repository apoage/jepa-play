"""Diagnostic evidence-history observation generator (J517).

Constructs controlled FP32 observation sequences of shape ``(5, 78)`` for
deciding whether to pay for a read after observing four binary tokens from a
complete bag. Contains no payoff, label, or scorer code.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from jepa_play import read_action

SEQ_LEN: int = 5
OBS_DIM: int = read_action.OBS_DIM  # 78
EVIDENCE_SLOT: int = 66
PRICE_SLOT: int = 67
DEV_SEED: int = 516

TRAIN_PRICES: tuple[float, ...] = (3.0 / 8.0, 5.0 / 8.0)
HELD_PRICES: tuple[float, ...] = (5.0 / 16.0, 11.0 / 16.0)

Case = tuple[tuple[int, int, int, int], float]

_VALID_SPLITS = ("train", "unseen_order", "unseen_price")


def _all_non_equal_orders() -> list[tuple[int, int, int, int]]:
    return [
        bits
        for bits in itertools.product((0, 1), repeat=4)
        if not (bits[0] == bits[1] == bits[2] == bits[3])
    ]


def _validate_bits(bits: tuple[int, ...]) -> None:
    if not isinstance(bits, tuple) or len(bits) != 4:
        raise ValueError(f"bits must be a tuple of 4 ints, got {bits!r}")
    for b in bits:
        if type(b) is not int or b not in (0, 1):
            raise ValueError(f"Each bit must be a Python int 0 or 1, got {b!r}")


def _validate_price(price: float) -> float:
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise ValueError(f"price must be a float, got {price!r}")
    value = float(price)
    if not math.isfinite(value):
        raise ValueError(f"price must be finite, got {price!r}")
    return value


def cases(split: str) -> list[Case]:
    """Return lexicographically sorted ``(bits, price)`` cases for ``split``.

    Supported splits:
    - ``"train"``: non-all-equal orders with ``bits[0] == bits[3]`` and train
      prices (``3/8``, ``5/8``).
    - ``"unseen_order"``: non-all-equal orders with ``bits[0] != bits[3]`` and
      train prices (``3/8``, ``5/8``).
    - ``"unseen_price"``: all 14 non-all-equal orders and held prices
      (``5/16``, ``11/16``).
    """
    orders = _all_non_equal_orders()
    if split == "train":
        selected_orders = [b for b in orders if b[0] == b[3]]
        selected_prices = TRAIN_PRICES
    elif split == "unseen_order":
        selected_orders = [b for b in orders if b[0] != b[3]]
        selected_prices = TRAIN_PRICES
    elif split == "unseen_price":
        selected_orders = orders
        selected_prices = HELD_PRICES
    else:
        raise ValueError(
            f"Unknown split {split!r}; expected one of {_VALID_SPLITS}"
        )

    result: list[Case] = [
        (bits, float(price))
        for bits in selected_orders
        for price in selected_prices
    ]
    result.sort()
    return result


def frames(bits: tuple[int, int, int, int], price: float) -> np.ndarray:
    """Return FP32 array of shape ``(5, 78)`` encoding four tokens and price.

    Frames ``0..3`` carry only slot 66 set to ``+1.0`` (for bit ``1``) or
    ``-1.0`` (for bit ``0``). Frame ``4`` carries only slot 67 set to ``price``.
    All other entries are zero.
    """
    _validate_bits(bits)
    price_f = _validate_price(price)

    out = np.zeros((SEQ_LEN, OBS_DIM), dtype=np.float32)
    for t, bit in enumerate(bits):
        out[t, EVIDENCE_SLOT] = np.float32(1.0 if bit == 1 else -1.0)
    out[4, PRICE_SLOT] = np.float32(price_f)
    return out
