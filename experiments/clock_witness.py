"""Post hoc clock-witness attribution for active inspection policies.

Compares a frozen 16-bag policy trace at a single price against the exact
nonanticipating legality/utility checks and finds same-depth, same-last-bit
witness pairs where the policy chooses different next actions.
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
from typing import Any

INSPECT = 1
ABSTAIN = 5
READ = 6

INSPECT_COST = Fraction(1, 100)
N_BITS = 4
ALL_BAGS: tuple[tuple[int, ...], ...] = tuple(
    itertools.product((0, 1), repeat=N_BITS)
)
REQUIRED_KEYS = frozenset({"bits", "price", "actions", "depth", "utility", "illegal"})


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_exact_price(value: Any) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError(f"Invalid price type: {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite price: {value!r}")
    return Fraction(value)


def _validate_and_score_record(record: Any, expected_price: Fraction | None) -> tuple[
    tuple[int, ...],
    Fraction,
    list[int],
    int,
    bool,
    Fraction,
]:
    if not isinstance(record, dict):
        raise ValueError("Each record must be a dict.")
    missing = REQUIRED_KEYS - record.keys()
    if missing:
        raise ValueError(f"Record missing required keys: {sorted(missing)}")

    bits_raw = record["bits"]
    if not isinstance(bits_raw, list) or len(bits_raw) != N_BITS:
        raise ValueError(f"bits must be a list of {N_BITS} ints.")
    if not all(_is_strict_int(b) and b in (0, 1) for b in bits_raw):
        raise ValueError("Each bit must be int 0 or 1 (not bool).")
    bits = tuple(bits_raw)

    price = _to_exact_price(record["price"])
    if expected_price is not None and price != expected_price:
        raise ValueError(f"Mixed prices in records: {price} != {expected_price}")

    actions = record["actions"]
    if not isinstance(actions, list) or len(actions) == 0:
        raise ValueError("actions must be a non-empty list of ints.")
    if not all(_is_strict_int(a) for a in actions):
        raise ValueError("Each action must be an int (not bool).")

    depth = record["depth"]
    if not _is_strict_int(depth) or not (0 <= depth <= N_BITS):
        raise ValueError(f"depth must be an int in 0..{N_BITS}.")

    illegal_flag = record["illegal"]
    if not isinstance(illegal_flag, bool):
        raise ValueError("illegal must be a bool.")

    utility_raw = record["utility"]
    if isinstance(utility_raw, bool) or not isinstance(utility_raw, (int, float, Fraction)):
        raise ValueError("utility must be a numeric value.")
    if isinstance(utility_raw, float) and not math.isfinite(utility_raw):
        raise ValueError("utility must be finite.")

    # Replay actions to determine true depth, legality, and exact utility.
    d = 0
    is_illegal = False
    for idx, action in enumerate(actions):
        is_last = idx == len(actions) - 1
        if not is_last:
            if action != INSPECT or d >= N_BITS:
                raise ValueError("Corrupt record: episode continues after terminal or illegal action.")
            d += 1
        else:
            if action == INSPECT:
                if d < N_BITS:
                    raise ValueError("Truncated episode after legal inspection")
                is_illegal = True
            elif action == ABSTAIN:
                is_illegal = False
            elif action == READ:
                is_illegal = False
            else:
                is_illegal = True

    if depth != d:
        raise ValueError(f"Reported depth {depth} does not match replayed depth {d}.")
    if illegal_flag != is_illegal:
        raise ValueError(
            f"Reported illegal={illegal_flag} does not match replayed illegal={is_illegal}."
        )

    cost = d * INSPECT_COST
    if is_illegal:
        exact_utility = Fraction(-1) - cost
    elif actions[-1] == ABSTAIN:
        exact_utility = -cost
    else:  # READ
        exact_utility = Fraction(sum(bits), N_BITS) - price - cost

    if not math.isclose(float(utility_raw), float(exact_utility), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Reported utility {utility_raw} does not match exact utility {float(exact_utility)}."
        )

    return bits, price, actions, d, is_illegal, exact_utility


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate 16 single-price records and return exact mean, illegal count, and witness.

    Returns a dict with keys:
      - ``mean``: exact ``Fraction`` mean utility across all 16 episodes (including illegal).
      - ``illegal``: ``int`` count of illegal episodes.
      - ``witness``: ``None`` or a tuple ``(prefix_a, prefix_b)`` of two distinct
        observed bit prefixes (tuples of ints) from legal episodes that share the
        same depth and latest bit yet take different actions.
    """
    if not isinstance(records, list) or len(records) != len(ALL_BAGS):
        raise ValueError(f"Expected a list of exactly {len(ALL_BAGS)} records.")

    expected_price: Fraction | None = None
    seen_bags: set[tuple[int, ...]] = set()
    prefix_action: dict[tuple[int, ...], int] = {}
    legal_frame_actions: dict[tuple[int, int | None], dict[tuple[int, ...], int]] = {}

    utilities: list[Fraction] = []
    illegal_count = 0

    for record in records:
        bits, price, actions, _d, is_illegal, exact_utility = _validate_and_score_record(
            record, expected_price
        )
        expected_price = price
        if bits in seen_bags:
            raise ValueError(f"Duplicate bag in records: {bits}")
        seen_bags.add(bits)

        for t, action in enumerate(actions):
            prefix = bits[:t]
            prev = prefix_action.get(prefix)
            if prev is not None and prev != action:
                raise ValueError(
                    f"Nonanticipation violation at prefix {prefix}: {prev} vs {action}."
                )
            prefix_action[prefix] = action

            if not is_illegal:
                frame = None if t == 0 else prefix[-1]
                key = (t, frame)
                legal_frame_actions.setdefault(key, {})[prefix] = action

        utilities.append(exact_utility)
        if is_illegal:
            illegal_count += 1

    if seen_bags != set(ALL_BAGS):
        raise ValueError("Records do not exhaust all 16 binary 4-bit bags.")

    witness: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    for key in sorted(legal_frame_actions, key=lambda k: (k[0], -1 if k[1] is None else k[1])):
        by_prefix = legal_frame_actions[key]
        actions_seen = set(by_prefix.values())
        if len(actions_seen) > 1:
            sorted_prefixes = sorted(by_prefix.keys())
            first_prefix = sorted_prefixes[0]
            first_action = by_prefix[first_prefix]
            for other_prefix in sorted_prefixes[1:]:
                if by_prefix[other_prefix] != first_action:
                    witness = (first_prefix, other_prefix)
                    break
            if witness is not None:
                break

    mean_utility = sum(utilities, Fraction(0)) / Fraction(len(ALL_BAGS))
    return {
        "mean": mean_utility,
        "illegal": illegal_count,
        "witness": witness,
    }


def best_clock_rule(price: Fraction) -> tuple[Fraction, dict[tuple[int, int | None], int]]:
    """Enumerate all 3^7 * 2^2 = 8748 legal clock+last-bit policies at one price.

    Returns ``(best_mean_utility, best_table)``.
    """
    price = Fraction(price)
    states: list[tuple[int, int | None]] = [
        (0, None),
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
        (3, 0),
        (3, 1),
        (4, 0),
        (4, 1),
    ]
    choices = [
        (INSPECT, ABSTAIN, READ) if d < N_BITS else (ABSTAIN, READ)
        for d, _ in states
    ]

    best_mean: Fraction | None = None
    best_table: dict[tuple[int, int | None], int] = {}

    for combo in itertools.product(*choices):
        table = dict(zip(states, combo))
        total = Fraction(0)
        for bits in ALL_BAGS:
            d = 0
            while True:
                frame = None if d == 0 else bits[d - 1]
                action = table[(d, frame)]
                if action == INSPECT:
                    d += 1
                elif action == ABSTAIN:
                    total -= d * INSPECT_COST
                    break
                else:  # READ
                    total += Fraction(sum(bits), N_BITS) - price - d * INSPECT_COST
                    break
        mean = total / Fraction(len(ALL_BAGS))
        if best_mean is None or mean > best_mean:
            best_mean = mean
            best_table = table

    assert best_mean is not None
    return best_mean, best_table
