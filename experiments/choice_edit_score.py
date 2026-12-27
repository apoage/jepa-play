"""J473-choice-edit-score: Independent archive replay and scorer for additive choice edits.

Evaluates whether one action choice (branch side or lookup availability) can be
changed while preserving the other by adding an FP32 recurrent state difference
measured in a matched donor pair.

All sibling ``experiments.*`` imports are lazy except the copied J470 helper.

CLI:
    python -m experiments.choice_edit_score --rows PATH --out NEW.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import state_carry_score as scs

EXPERIMENT_ID: str = "J473-choice-edit-score"
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
SEEDS: Tuple[int, ...] = tuple(range(472000, 472016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("offline_gap", "clean")
AXES: Tuple[str, ...] = ("side", "availability")
ARMS: Tuple[str, ...] = (
    "natural",
    "side_plus",
    "side_minus",
    "side_whole",
    "availability_plus",
    "availability_minus",
    "availability_whole",
)
EDIT_ARMS: Tuple[str, ...] = (
    "side_plus",
    "side_minus",
    "side_whole",
    "availability_plus",
    "availability_minus",
    "availability_whole",
)

DONOR_SEED_OFFSET: int = scs.DONOR_SEED_OFFSET
PREFIX_LEN: int = scs.PREFIX_LEN
STATE_DIM: int = scs.STATE_DIM
PACK_DIM: int = scs.PACK_DIM
INSPECT_0: int = scs.INSPECT_0
INSPECT_1: int = scs.INSPECT_1
ABSTAIN: int = scs.ABSTAIN
READ: int = scs.READ

EXPECTED_ROW_FIELDS: Tuple[str, ...] = (
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "arm",
    "actions",
    "inputs",
    "receiver",
    "source",
    "destination",
    "used",
    "source_actions",
    "destination_actions",
)
EXPECTED_ROW_FIELD_SET: frozenset[str] = frozenset(EXPECTED_ROW_FIELDS)

# Predeclared gate thresholds.
GATE_NATURAL_ACC_MIN: float = 0.95
GATE_PLUS_ACC_MIN: float = 0.95
GATE_GAIN_OVER_CONTROL_MIN: float = 0.20
GATE_PAIRED_ACC_MIN: float = 0.95

RowKey = Tuple[str, int, int, int, int, str, str]
SpecKey = Tuple[int, int, int, int, str]


def winning_side(order: int, goal: int) -> int:
    """Return winning branch side (0 or 1) from preview order and goal."""
    return int(order) ^ int(goal)


def availability_bit(mode: str) -> int:
    """Return availability bit (1 for clean, 0 for offline_gap)."""
    if mode not in MODES:
        raise ValueError(f"Invalid mode: {mode!r}")
    return int(mode == "clean")


def mode_from_bit(avail: int) -> str:
    """Return mode string from availability bit."""
    return "clean" if int(avail) == 1 else "offline_gap"


def arm_axis_and_op(arm: str) -> Tuple[Optional[str], str]:
    """Return ``(axis, op)`` for an arm name."""
    if arm == "natural":
        return None, "natural"
    if arm not in EDIT_ARMS:
        raise ValueError(f"Invalid arm: {arm!r}")
    axis, op = arm.split("_", 1)
    return axis, op


def target_bits(order: int, goal: int, mode: str, arm: str) -> Tuple[int, int]:
    """Return ``(target_b, target_a)`` for the given recipient and arm."""
    b = winning_side(order, goal)
    a = availability_bit(mode)
    axis, _ = arm_axis_and_op(arm)
    if axis == "side":
        return 1 - b, a
    if axis == "availability":
        return b, 1 - a
    return b, a


def donor_pair_specs(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    axis: str,
) -> Tuple[SpecKey, SpecKey]:
    """Return ``(source_spec, destination_spec)`` for a matched donor pair."""
    if axis not in AXES:
        raise ValueError(f"Invalid axis: {axis!r}")
    b = winning_side(order, goal)
    a = availability_bit(mode)
    donor_seed = int(seed) + DONOR_SEED_OFFSET
    donor_delay = int(delay)
    donor_goal = 1 - int(goal)

    if axis == "side":
        src_b, src_a = b, 1 - a
    else:
        src_b, src_a = 1 - b, a

    dst_b, dst_a = 1 - b, 1 - a

    src_spec: SpecKey = (donor_seed, donor_delay, src_b ^ donor_goal, donor_goal, mode_from_bit(src_a))
    dst_spec: SpecKey = (donor_seed, donor_delay, dst_b ^ donor_goal, donor_goal, mode_from_bit(dst_a))
    return src_spec, dst_spec


def expected_actions(delay: int, target_b: int, target_a: int) -> List[int]:
    """Return exact expected action sequence through the gap request."""
    return [INSPECT_0] * (PREFIX_LEN + int(delay)) + [INSPECT_0 + int(target_b), INSPECT_0, ABSTAIN + int(target_a)]


def _compute_expected_used(
    arm: str,
    receiver: Optional[np.ndarray],
    source: Optional[np.ndarray],
    destination: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Compute exact FP32 injected state for an arm, or None if a required prefix failed."""
    if receiver is None:
        return None
    if arm == "natural":
        return np.asarray(receiver, dtype=np.float32)
    if source is None or destination is None:
        return None
    _, op = arm_axis_and_op(arm)
    delta = np.float32(1.0) * (np.asarray(destination, dtype=np.float32) - np.asarray(source, dtype=np.float32))
    if op == "plus":
        return np.asarray(receiver, dtype=np.float32) + delta
    if op == "minus":
        return np.asarray(receiver, dtype=np.float32) - delta
    if op == "whole":
        return np.asarray(destination, dtype=np.float32)
    raise ValueError(f"Unsupported op: {op!r}")


def _is_strict_int(value: Any) -> bool:
    return scs._is_strict_int(value)


def _is_finite_float_list(value: Any, length: int = STATE_DIM) -> bool:
    if not isinstance(value, list) or len(value) != length:
        return False
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False
        if not math.isfinite(float(item)):
            return False
    return True


def _to_f32_or_none(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.ascontiguousarray(np.asarray(value, dtype=np.float32))
    if arr.shape != (STATE_DIM,) or not np.isfinite(arr).all():
        raise ValueError("State vector must be 32 finite float32 values")
    return arr


def _validate_row_schema(row: Any, line_no: int) -> None:
    if not isinstance(row, dict):
        raise ValueError(f"Line {line_no}: row must be a JSON object")
    keys = set(row.keys())
    if keys != EXPECTED_ROW_FIELD_SET:
        missing = sorted(EXPECTED_ROW_FIELD_SET - keys)
        extra = sorted(keys - EXPECTED_ROW_FIELD_SET)
        raise ValueError(f"Line {line_no}: field mismatch missing={missing} extra={extra}")

    if not isinstance(row["policy"], str):
        raise ValueError(f"Line {line_no}: policy must be str")
    for field in ("seed", "delay", "order", "goal"):
        if not _is_strict_int(row[field]):
            raise ValueError(f"Line {line_no}: {field} must be int")
    if row["mode"] not in MODES:
        raise ValueError(f"Line {line_no}: invalid mode {row['mode']!r}")
    if row["arm"] not in ARMS:
        raise ValueError(f"Line {line_no}: invalid arm {row['arm']!r}")

    actions = row["actions"]
    inputs = row["inputs"]
    if not isinstance(actions, list) or not all(_is_strict_int(a) and 0 <= a < 7 for a in actions):
        raise ValueError(f"Line {line_no}: actions must be list[int]")
    if not isinstance(inputs, list) or not all(scs._is_hex64(h) for h in inputs):
        raise ValueError(f"Line {line_no}: inputs must be list[sha256 hex]")
    if len(actions) != len(inputs):
        raise ValueError(f"Line {line_no}: actions/inputs length mismatch ({len(actions)} != {len(inputs)})")

    for field in ("source_actions", "destination_actions"):
        seq = row[field]
        if not isinstance(seq, list) or not all(_is_strict_int(a) and 0 <= a < 7 for a in seq):
            raise ValueError(f"Line {line_no}: {field} must be list[int]")

    for field in ("receiver", "source", "destination", "used"):
        val = row[field]
        if val is not None and not _is_finite_float_list(val, STATE_DIM):
            raise ValueError(f"Line {line_no}: {field} must be list of {STATE_DIM} finite floats or null")


def _validate_prefix(actions: Sequence[int], state: Optional[np.ndarray], label: str, line_no: int) -> bool:
    if len(actions) < 1 or len(actions) > PREFIX_LEN:
        raise ValueError(f"Line {line_no}: invalid {label}_actions length {len(actions)}")
    ok = scs._is_valid_prefix(actions)
    if ok:
        if state is None:
            raise ValueError(f"Line {line_no}: valid {label} prefix must have non-null state")
    else:
        if actions[-1] == INSPECT_0:
            raise ValueError(f"Line {line_no}: truncated {label} prefix")
        if state is not None:
            raise ValueError(f"Line {line_no}: invalid {label} prefix must have null state")
        for i, a in enumerate(actions[:-1]):
            if a != INSPECT_0:
                raise ValueError(f"Line {line_no}: {label} did not truncate at first mismatch index {i}")
    return ok


def _validate_grammar_and_algebra(
    row: Mapping[str, Any],
    line_no: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    delay = row["delay"]
    actions = row["actions"]
    arm = row["arm"]

    receiver = _to_f32_or_none(row["receiver"])
    source = _to_f32_or_none(row["source"])
    destination = _to_f32_or_none(row["destination"])
    used = _to_f32_or_none(row["used"])

    # Receiver prefix check.
    gap_idx = scs._gap_index(delay)
    if len(actions) < 1 or len(actions) > gap_idx + 1:
        raise ValueError(f"Line {line_no}: invalid actions length {len(actions)}")

    r_ok = scs._is_valid_prefix(actions[:PREFIX_LEN])
    if r_ok:
        if receiver is None:
            raise ValueError(f"Line {line_no}: valid receiver prefix must have non-null receiver state")
    else:
        if actions[-1] == INSPECT_0:
            raise ValueError(f"Line {line_no}: truncated receiver prefix")
        if receiver is not None:
            raise ValueError(f"Line {line_no}: invalid receiver prefix must have null receiver state")
        if len(actions) > PREFIX_LEN:
            raise ValueError(f"Line {line_no}: invalid receiver prefix must stop within {PREFIX_LEN} actions")
        for i, a in enumerate(actions[:-1]):
            if a != INSPECT_0:
                raise ValueError(f"Line {line_no}: receiver did not truncate at first prefix mismatch index {i}")

    # Donor prefix checks.
    if arm == "natural":
        if row["source_actions"] != [] or row["destination_actions"] != []:
            raise ValueError(f"Line {line_no}: donor action lists must be [] for arm=natural")
        if source is not None or destination is not None:
            raise ValueError(f"Line {line_no}: source/destination must be null for arm=natural")
    else:
        _validate_prefix(row["source_actions"], source, "source", line_no)
        _validate_prefix(row["destination_actions"], destination, "destination", line_no)

    # Exact FP32 algebra replay.
    expected_used = _compute_expected_used(arm, receiver, source, destination)
    if expected_used is None:
        if used is not None:
            raise ValueError(f"Line {line_no}: expected null used state for failed prefix")
    else:
        if used is None:
            raise ValueError(f"Line {line_no}: expected non-null used state for arm={arm}")
        if not np.isfinite(expected_used).all():
            raise ValueError(f"Line {line_no}: non-finite expected used state")
        if not np.array_equal(used, expected_used):
            raise ValueError(f"Line {line_no}: used state does not match exact FP32 algebra for arm={arm}")

    # Grammar truncation check after prefix.
    if used is None:
        if len(actions) != len(actions[:PREFIX_LEN]):
            raise ValueError(f"Line {line_no}: row with null used state must stop at prefix")
        return receiver, source, destination, used

    last = len(actions) - 1
    if last < gap_idx and actions[-1] in scs._allowed_actions_at(last, delay):
        raise ValueError(f"Line {line_no}: premature end of valid route")
    for t in range(PREFIX_LEN, len(actions)):
        if t == gap_idx:
            break
        allowed = scs._allowed_actions_at(t, delay)
        if actions[t] not in allowed and t != len(actions) - 1:
            raise ValueError(
                f"Line {line_no}: did not truncate at grammar departure t={t} action={actions[t]}"
            )

    return receiver, source, destination, used


def _score_against_bits(actions: Sequence[int], delay: int, target_b: int, target_a: int) -> Dict[str, bool]:
    exp = expected_actions(delay, target_b, target_a)
    fork_idx = scs._fork_index(delay)
    gap_idx = scs._gap_index(delay)
    branch_ok = len(actions) > fork_idx and actions[fork_idx] == (INSPECT_0 + target_b)
    lookup_ok = len(actions) > gap_idx and actions[gap_idx] == (ABSTAIN + target_a)
    joint_ok = list(actions) == exp
    return {"branch": branch_ok, "lookup": lookup_ok, "joint": joint_ok}


def score_archive(
    rows_path: Path | str,
    *,
    policies: Sequence[str] = POLICIES,
    seeds: Sequence[int] = SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
    arms: Sequence[str] = ARMS,
    make_world_fn: Optional[Callable[..., Any]] = None,
    env_cls: Optional[Callable[..., Any]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Validate and score a JSONL archive produced by the choice-edit protocol."""
    mw = scs._get_memory_world() if (make_world_fn is None or env_cls is None) else None
    make_world_f = mw.make_world if make_world_fn is None else make_world_fn
    env_c = mw.MemoryEnv if env_cls is None else env_cls
    encode_f = scs._get_feedback_batch().encode if encode_fn is None else encode_fn

    rows_path = Path(rows_path)
    expected_keys: set[RowKey] = {
        (p, int(s), int(d), int(o), int(g), m, a)
        for p in policies
        for s in seeds
        for d in delays
        for o in orders
        for g in goals
        for m in modes
        for a in arms
    }

    by_key: Dict[RowKey, Dict[str, Any]] = {}
    parsed_states: Dict[RowKey, Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = {}

    with rows_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            _validate_row_schema(row, line_no)
            r_vec, s_vec, d_vec, u_vec = _validate_grammar_and_algebra(row, line_no)

            recomputed = scs._recompute_receiver_inputs(
                row, make_world_fn=make_world_f, env_cls=env_c, encode_fn=encode_f
            )
            if row["inputs"] != recomputed:
                raise ValueError(f"Line {line_no}: receiver input hashes do not match replay")

            key: RowKey = (
                row["policy"],
                row["seed"],
                row["delay"],
                row["order"],
                row["goal"],
                row["mode"],
                row["arm"],
            )
            if key in by_key:
                raise ValueError(f"Line {line_no}: duplicate row key {key}")
            by_key[key] = row
            parsed_states[key] = (r_vec, s_vec, d_vec, u_vec)

    got_keys = set(by_key.keys())
    if got_keys != expected_keys:
        missing = len(expected_keys - got_keys)
        extra = len(got_keys - expected_keys)
        raise ValueError(
            f"Grid mismatch: expected={len(expected_keys)} got={len(got_keys)} missing={missing} extra={extra}"
        )

    # Cross-row consistency checks.
    receiver_consistency: Dict[Tuple[str, SpecKey], Optional[str]] = {}
    donor_consistency: Dict[Tuple[str, SpecKey], Tuple[Tuple[int, ...], Optional[str]]] = {}
    state_input_action: Dict[Tuple[str, str, Tuple[str, ...]], int] = {}

    for key, row in by_key.items():
        p, s, d, o, g, m, a = key
        r_vec, s_vec, d_vec, u_vec = parsed_states[key]
        r_hash = scs.sha256_f32(r_vec) if r_vec is not None else None
        s_hash = scs.sha256_f32(s_vec) if s_vec is not None else None
        d_hash = scs.sha256_f32(d_vec) if d_vec is not None else None
        u_hash = scs.sha256_f32(u_vec) if u_vec is not None else None

        r_spec: SpecKey = (s, d, o, g, m)
        if (p, r_spec) in receiver_consistency:
            if receiver_consistency[(p, r_spec)] != r_hash:
                raise ValueError(f"Inconsistent receiver state for {(p, r_spec)}")
        else:
            receiver_consistency[(p, r_spec)] = r_hash

        if a != "natural":
            axis, _ = arm_axis_and_op(a)
            assert axis is not None
            src_spec, dst_spec = donor_pair_specs(s, d, o, g, m, axis)
            src_val = (tuple(row["source_actions"]), s_hash)
            dst_val = (tuple(row["destination_actions"]), d_hash)
            if (p, src_spec) in donor_consistency:
                if donor_consistency[(p, src_spec)] != src_val:
                    raise ValueError(f"Inconsistent source donor record for {(p, src_spec)}")
            else:
                donor_consistency[(p, src_spec)] = src_val

            if (p, dst_spec) in donor_consistency:
                if donor_consistency[(p, dst_spec)] != dst_val:
                    raise ValueError(f"Inconsistent destination donor record for {(p, dst_spec)}")
            else:
                donor_consistency[(p, dst_spec)] = dst_val

        # Deterministic action check when (policy, used_state, inputs[PREFIX_LEN:t+1]) match.
        if u_hash is not None:
            for t in range(PREFIX_LEN, len(row["actions"])):
                sig = (p, u_hash, tuple(row["inputs"][PREFIX_LEN : t + 1]))
                act = row["actions"][t]
                if sig in state_input_action:
                    if state_input_action[sig] != act:
                        raise ValueError(
                            f"Non-deterministic action for same (policy, used_state, inputs) at t={t}"
                        )
                else:
                    state_input_action[sig] = act

    # Cross-arm prefix and shared-path input consistency against natural.
    for p in policies:
        for s in seeds:
            for d in delays:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            ref = by_key[(p, s, d, o, g, m, "natural")]
                            ref_u = parsed_states[(p, s, d, o, g, m, "natural")][3]
                            for a in arms:
                                cur = by_key[(p, s, d, o, g, m, a)]
                                cur_u = parsed_states[(p, s, d, o, g, m, a)][3]
                                if ref["actions"][:PREFIX_LEN] != cur["actions"][:PREFIX_LEN]:
                                    raise ValueError("Receiver prefix action mismatch")
                                min_pref = min(len(ref["inputs"]), len(cur["inputs"]), PREFIX_LEN)
                                if ref["inputs"][:min_pref] != cur["inputs"][:min_pref]:
                                    raise ValueError(
                                        f"Prefix input mismatch across arms for {(p, s, d, o, g, m, a)}"
                                    )
                                if ref_u is not None and cur_u is not None:
                                    k = 0
                                    while k < min(len(ref["actions"]), len(cur["actions"])):
                                        if ref["inputs"][k] != cur["inputs"][k]:
                                            raise ValueError(
                                                f"Input mismatch on shared path for {(p, s, d, o, g, m, a)} at t={k}"
                                            )
                                        if ref["actions"][k] != cur["actions"][k]:
                                            break
                                        k += 1

    # Summary & gates per (policy, delay).
    summary: Dict[str, Any] = {}
    all_gates_pass = True

    for p in policies:
        summary[p] = {}
        for d in delays:
            n_recipients = len(seeds) * len(orders) * len(goals) * len(modes)
            nat_branch = 0
            nat_lookup = 0
            nat_joint = 0
            per_arm: Dict[str, Dict[str, Any]] = {
                a: {"count": 0, "branch": 0, "lookup": 0, "joint": 0} for a in arms
            }
            nat_vs_axis_target: Dict[str, int] = {axis: 0 for axis in AXES}

            for s in seeds:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            nat_row = by_key[(p, s, d, o, g, m, "natural")]
                            nb, na = target_bits(o, g, m, "natural")
                            nat_sc = _score_against_bits(nat_row["actions"], d, nb, na)
                            nat_branch += int(nat_sc["branch"])
                            nat_lookup += int(nat_sc["lookup"])
                            nat_joint += int(nat_sc["joint"])
                            per_arm["natural"]["count"] += 1
                            per_arm["natural"]["branch"] += int(nat_sc["branch"])
                            per_arm["natural"]["lookup"] += int(nat_sc["lookup"])
                            per_arm["natural"]["joint"] += int(nat_sc["joint"])

                            for axis in AXES:
                                tb, ta = target_bits(o, g, m, f"{axis}_plus")
                                nat_t_sc = _score_against_bits(nat_row["actions"], d, tb, ta)
                                nat_vs_axis_target[axis] += int(nat_t_sc["joint"])
                                for op in ("plus", "minus", "whole"):
                                    arm = f"{axis}_{op}"
                                    row = by_key[(p, s, d, o, g, m, arm)]
                                    sc = _score_against_bits(row["actions"], d, tb, ta)
                                    per_arm[arm]["count"] += 1
                                    per_arm[arm]["branch"] += int(sc["branch"])
                                    per_arm[arm]["lookup"] += int(sc["lookup"])
                                    per_arm[arm]["joint"] += int(sc["joint"])

            # Each donor prefix is shared by all arms of this fit and delay.
            # Charge it once here, never to the arm that happened to run first.
            for arm, counts in per_arm.items():
                traces = [by_key[(p, s, d, o, g, m, arm)]["actions"]
                          for s in seeds for o in orders for g in goals for m in modes]
                counts["receiver_decisions"] = sum(map(len, traces))
                counts["read_requests"] = sum(t[-1] == READ for t in traces)
            shared = sum(len(actions) for (policy, spec), (actions, _) in donor_consistency.items()
                         if policy == p and spec[1] == d)

            # Paired success editing in both directions at fixed other choice, goal, and seed.
            axis_summary: Dict[str, Any] = {}
            axes_pass = True
            nat_acc = nat_joint / n_recipients if n_recipients else 0.0

            for axis in AXES:
                paired_ok = 0
                paired_total = 0
                if axis == "side":
                    # Flip b (order 0 vs 1) at fixed (seed, delay, goal, mode).
                    for s in seeds:
                        for g in goals:
                            for m in modes:
                                if 0 in orders and 1 in orders:
                                    paired_total += 1
                                    r0 = by_key[(p, s, d, 0, g, m, "side_plus")]
                                    r1 = by_key[(p, s, d, 1, g, m, "side_plus")]
                                    tb0, ta0 = target_bits(0, g, m, "side_plus")
                                    tb1, ta1 = target_bits(1, g, m, "side_plus")
                                    ok0 = _score_against_bits(r0["actions"], d, tb0, ta0)["joint"]
                                    ok1 = _score_against_bits(r1["actions"], d, tb1, ta1)["joint"]
                                    if ok0 and ok1:
                                        paired_ok += 1
                else:
                    # Flip a (offline_gap vs clean) at fixed (seed, delay, order, goal).
                    for s in seeds:
                        for o in orders:
                            for g in goals:
                                if "offline_gap" in modes and "clean" in modes:
                                    paired_total += 1
                                    r0 = by_key[(p, s, d, o, g, "offline_gap", "availability_plus")]
                                    r1 = by_key[(p, s, d, o, g, "clean", "availability_plus")]
                                    tb0, ta0 = target_bits(o, g, "offline_gap", "availability_plus")
                                    tb1, ta1 = target_bits(o, g, "clean", "availability_plus")
                                    ok0 = _score_against_bits(r0["actions"], d, tb0, ta0)["joint"]
                                    ok1 = _score_against_bits(r1["actions"], d, tb1, ta1)["joint"]
                                    if ok0 and ok1:
                                        paired_ok += 1

                plus_joint = per_arm[f"{axis}_plus"]["joint"]
                minus_joint = per_arm[f"{axis}_minus"]["joint"]
                whole_joint = per_arm[f"{axis}_whole"]["joint"]
                nat_target_joint = nat_vs_axis_target[axis]

                plus_acc = plus_joint / n_recipients if n_recipients else 0.0
                minus_acc = minus_joint / n_recipients if n_recipients else 0.0
                whole_acc = whole_joint / n_recipients if n_recipients else 0.0
                nat_target_acc = nat_target_joint / n_recipients if n_recipients else 0.0
                paired_acc = paired_ok / paired_total if paired_total else 0.0

                gain_vs_natural = plus_acc - nat_target_acc
                gain_vs_minus = plus_acc - minus_acc
                gain_vs_whole = plus_acc - whole_acc

                axis_gates = {
                    "plus_ge_95pct": plus_acc >= GATE_PLUS_ACC_MIN,
                    "gain_vs_natural_ge_20pp": gain_vs_natural >= GATE_GAIN_OVER_CONTROL_MIN,
                    "gain_vs_minus_ge_20pp": gain_vs_minus >= GATE_GAIN_OVER_CONTROL_MIN,
                    "gain_vs_whole_ge_20pp": gain_vs_whole >= GATE_GAIN_OVER_CONTROL_MIN,
                    "paired_ge_95pct": paired_acc >= GATE_PAIRED_ACC_MIN,
                }
                axis_gates["pass"] = all(axis_gates.values())
                if not axis_gates["pass"]:
                    axes_pass = False

                axis_summary[axis] = {
                    "plus": {**per_arm[f"{axis}_plus"], "acc": plus_acc},
                    "minus": {**per_arm[f"{axis}_minus"], "acc": minus_acc},
                    "whole": {**per_arm[f"{axis}_whole"], "acc": whole_acc},
                    "natural_rescored": {"joint": nat_target_joint, "acc": nat_target_acc},
                    "paired": {"ok": paired_ok, "total": paired_total, "acc": paired_acc},
                    "gains": {
                        "vs_natural": gain_vs_natural,
                        "vs_minus": gain_vs_minus,
                        "vs_whole": gain_vs_whole,
                    },
                    "gates": axis_gates,
                }

            gates = {
                "natural_acc_ge_95pct": nat_acc >= GATE_NATURAL_ACC_MIN,
                "side_pass": axis_summary["side"]["gates"]["pass"],
                "availability_pass": axis_summary["availability"]["gates"]["pass"],
            }
            gates["pass"] = gates["natural_acc_ge_95pct"] and axes_pass
            if not gates["pass"]:
                all_gates_pass = False

            summary[p][str(d)] = {
                "recipients": n_recipients,
                "costs": {
                    "receiver_decisions": sum(a["receiver_decisions"] for a in per_arm.values()),
                    "read_requests": sum(a["read_requests"] for a in per_arm.values()),
                    "cached_donor_decisions": shared,
                    "executed_reads": 0,
                    "scans": 0,
                },
                "natural": {
                    "branch": nat_branch,
                    "lookup": nat_lookup,
                    "joint": nat_joint,
                    "acc": nat_acc,
                },
                "axes": axis_summary,
                "per_arm": per_arm,
                "gates": gates,
            }

    return {
        "experiment": EXPERIMENT_ID,
        "rows_total": len(by_key),
        "costs": {
            "receiver_decisions": sum(len(r["actions"]) for r in by_key.values()),
            "cached_donor_decisions": sum(len(v[0]) for v in donor_consistency.values()),
            "read_requests": sum(r["actions"][-1] == READ for r in by_key.values()),
            "executed_reads": 0,
            "scans": 0,
        },
        "all_gates_pass": all_gates_pass,
        "summary": summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score a J473 choice-edit JSONL archive.")
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL archive path.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON summary path (new file).")
    args = parser.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"Output path already exists: {args.out}")

    result = score_archive(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
