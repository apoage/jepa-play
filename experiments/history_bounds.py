"""Analytical history-dependence bounds for the four-token read/abstain probe."""

from collections import defaultdict
import math


def _validate_cases(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list of (bits, price) pairs")
    seen = set()
    validated = []
    for item in cases:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each case must be a (bits, price) 2-tuple")
        bits, price = item
        if not isinstance(bits, tuple) or len(bits) != 4:
            raise ValueError("bits must be a tuple of four Python ints (0 or 1)")
        for b in bits:
            if type(b) is not int or b not in (0, 1):
                raise ValueError("each bit must be Python int 0 or 1")
        if type(price) is not float or not math.isfinite(price):
            raise ValueError("price must be a finite Python float")
        key = (bits, price)
        if key in seen:
            raise ValueError(f"duplicate case: {key}")
        seen.add(key)
        validated.append(key)
    return validated


def _read_expected_utility(bits, price):
    """Explicitly enumerate the four uniform outcomes after READ."""
    return sum((float(b) - price) for b in bits) / 4.0


def _grouped_mean_regret(read_eus, keys, optimal_total):
    groups = defaultdict(float)
    for eu, key in zip(read_eus, keys):
        groups[key] += eu
    rule_total = sum(max(0.0, group_read_eu) for group_read_eu in groups.values())
    return (optimal_total - rule_total) / float(len(read_eus))


def bounds(cases):
    """Return mean regret vs optimal for exact count and restricted rules."""
    validated = _validate_cases(cases)
    read_eus = [_read_expected_utility(bits, price) for bits, price in validated]
    optimal_total = sum(max(0.0, eu) for eu in read_eus)

    key_fns = {
        "count": lambda bits, price: (sum(bits), price),
        "last_frame": lambda bits, price: price,
        "price": lambda bits, price: price,
        "last_token_price": lambda bits, price: (bits[-1], price),
        "history": lambda bits, price: bits,
    }
    return {
        name: _grouped_mean_regret(
            read_eus,
            [fn(bits, price) for bits, price in validated],
            optimal_total,
        )
        for name, fn in key_fns.items()
    }
