"""J470-state-carry-score: Independent archive replay and scorer for state-carry swaps.

Evaluates whether recurrent 32-dim state carries a reusable choice of branch
AND later lookup decision between unrelated MemoryWorld environments.

All sibling ``experiments.*`` imports are lazy.

CLI:
    python -m experiments.state_carry_score --rows PATH --out NEW.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J470-state-carry-score"
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
SEEDS: Tuple[int, ...] = tuple(range(469000, 469016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("offline_gap", "clean")
ARMS: Tuple[str, ...] = ("natural", "h0", "same", "side", "availability", "both")
DONOR_ARMS: Tuple[str, ...] = ("same", "side", "availability", "both")

DONOR_SEED_OFFSET: int = 1000
PREFIX_LEN: int = 3
STATE_DIM: int = 32
PACK_DIM: int = 78
FEEDBACK_ARM: str = "feedback"
VARIANT: str = "aligned"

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
    "receiver_state",
    "donor_actions",
    "donor_state",
    "used_state",
)
EXPECTED_ROW_FIELD_SET: frozenset[str] = frozenset(EXPECTED_ROW_FIELDS)

# Gate thresholds (decided before scoring).
GATE_QUARTET_COMPLETE_MIN: float = 0.95
GATE_NATURAL_ACC_MIN: float = 0.95
GATE_GAIN_OVER_H0_MIN: float = 0.20

INSPECT_0: int = 1
INSPECT_1: int = 2
ABSTAIN: int = 5
READ: int = 6

RowKey = Tuple[str, int, int, int, int, str, str]
RecipientKey = Tuple[str, int, int, int, int, str]
SpecKey = Tuple[int, int, int, int, str]


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def sha256_f32(arr: np.ndarray) -> str:
    """Return SHA256 hex digest of contiguous float32 bytes."""
    contiguous = np.ascontiguousarray(arr, dtype=np.float32)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def winning_side(order: int, goal: int) -> int:
    """Return winning branch side (0 or 1) from preview order and goal."""
    return int(order) ^ int(goal)


def donor_spec(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    arm: str,
) -> SpecKey:
    """Return ``(donor_seed, delay, donor_order, donor_goal, donor_mode)``."""
    if arm not in DONOR_ARMS:
        raise ValueError(f"Not a donor arm: {arm!r}")
    if mode not in MODES:
        raise ValueError(f"Invalid mode: {mode!r}")

    donor_seed = int(seed) + DONOR_SEED_OFFSET
    donor_delay = int(delay)
    donor_goal = 1 - int(goal)
    r_side = winning_side(order, goal)
    flip_side = arm in ("side", "both")
    d_side = (1 - r_side) if flip_side else r_side
    donor_order = d_side ^ donor_goal
    flip_mode = arm in ("availability", "both")
    if flip_mode:
        donor_mode = "clean" if mode == "offline_gap" else "offline_gap"
    else:
        donor_mode = mode
    return (donor_seed, donor_delay, donor_order, donor_goal, donor_mode)


def target_spec(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    arm: str,
) -> SpecKey:
    """Return the target world spec whose decisions are scored for this arm."""
    if arm in ("natural", "h0"):
        return (int(seed), int(delay), int(order), int(goal), mode)
    return donor_spec(seed, delay, order, goal, mode, arm)


def expected_actions(delay: int, side: int, mode: str) -> List[int]:
    """Return the exact expected action sequence through the gap request."""
    if mode not in MODES:
        raise ValueError(f"Invalid mode: {mode!r}")
    lookup = READ if mode == "clean" else ABSTAIN
    return [INSPECT_0] * (PREFIX_LEN + int(delay)) + [INSPECT_0 + int(side), INSPECT_0, lookup]


def _allowed_actions_at(t: int, delay: int) -> Tuple[int, ...]:
    """Return allowable actions under the common grammar at step ``t``."""
    d = int(delay)
    if t < PREFIX_LEN + d:
        return (INSPECT_0,)
    if t == PREFIX_LEN + d:
        return (INSPECT_0, INSPECT_1)
    if t == PREFIX_LEN + d + 1:
        return (INSPECT_0,)
    if t == PREFIX_LEN + d + 2:
        # Gap decision is logged without executing; any valid action ends the trace.
        return ()
    raise ValueError(f"Step {t} exceeds gap index {PREFIX_LEN + d + 2} for delay={d}")


def _gap_index(delay: int) -> int:
    return PREFIX_LEN + int(delay) + 2


def _fork_index(delay: int) -> int:
    return PREFIX_LEN + int(delay)


def _is_valid_prefix(actions: Sequence[int]) -> bool:
    return len(actions) == PREFIX_LEN and all(int(a) == INSPECT_0 for a in actions)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value)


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
    if not isinstance(inputs, list) or not all(_is_hex64(h) for h in inputs):
        raise ValueError(f"Line {line_no}: inputs must be list[sha256 hex]")
    if len(actions) != len(inputs):
        raise ValueError(f"Line {line_no}: actions/inputs length mismatch ({len(actions)} != {len(inputs)})")

    donor_actions = row["donor_actions"]
    if not isinstance(donor_actions, list) or not all(_is_strict_int(a) and 0 <= a < 7 for a in donor_actions):
        raise ValueError(f"Line {line_no}: donor_actions must be list[int]")

    for field in ("receiver_state", "donor_state", "used_state"):
        val = row[field]
        if val is not None and not _is_hex64(val):
            raise ValueError(f"Line {line_no}: {field} must be sha256 hex or null")


def _recompute_receiver_inputs(
    row: Mapping[str, Any],
    *,
    make_world_fn: Callable[..., Any],
    env_cls: Callable[..., Any],
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
) -> List[str]:
    """Recompute expected receiver encoded-input SHA256 hashes for logged actions."""
    world = make_world_fn(
        row["seed"], row["delay"], row["order"], row["goal"], row["mode"]
    )
    env = env_cls(world)
    raw_obs = env.reset()
    prev_action: Optional[int] = None
    hashes: List[str] = []
    actions = row["actions"]
    for idx, action in enumerate(actions):
        enc = encode_fn(raw_obs, prev_action, FEEDBACK_ARM)
        hashes.append(sha256_f32(enc))
        if idx < len(actions) - 1:
            raw_obs, _, _ = env.step(int(action))
            prev_action = int(action)
    return hashes


def _validate_grammar(row: Mapping[str, Any], line_no: int) -> None:
    """Validate prefix, grammar truncation, and state-hash binding for one row."""
    delay = row["delay"]
    actions = row["actions"]
    arm = row["arm"]
    r_state = row["receiver_state"]
    d_actions = row["donor_actions"]
    d_state = row["donor_state"]
    u_state = row["used_state"]

    # Prefix check on receiver.
    if len(actions) < 1 or len(actions) > _gap_index(delay) + 1:
        raise ValueError(f"Line {line_no}: invalid actions length {len(actions)}")

    r_ok = _is_valid_prefix(actions[:PREFIX_LEN])
    if r_ok:
        if r_state is None:
            raise ValueError(f"Line {line_no}: valid receiver prefix must have non-null receiver_state")
    else:
        if actions[-1] == INSPECT_0:
            raise ValueError("Truncated receiver prefix")
        if r_state is not None:
            raise ValueError(f"Line {line_no}: invalid receiver prefix must have null receiver_state")
        if len(actions) > PREFIX_LEN:
            raise ValueError(f"Line {line_no}: invalid receiver prefix must stop within {PREFIX_LEN} actions")
        for i, a in enumerate(actions[:-1]):
            if a != INSPECT_0:
                raise ValueError(f"Line {line_no}: receiver did not truncate at first prefix mismatch index {i}")

    # Donor prefix check.
    if arm in ("natural", "h0"):
        if d_actions != []:
            raise ValueError(f"Line {line_no}: donor_actions must be [] for arm={arm}")
        if d_state is not None:
            raise ValueError(f"Line {line_no}: donor_state must be null for arm={arm}")
    else:
        if len(d_actions) < 1 or len(d_actions) > PREFIX_LEN:
            raise ValueError(f"Line {line_no}: invalid donor_actions length {len(d_actions)}")
        d_ok = _is_valid_prefix(d_actions)
        if d_ok and d_state is None:
            raise ValueError(f"Line {line_no}: valid donor prefix must have non-null donor_state")
        if not d_ok:
            if d_actions[-1] == INSPECT_0:
                raise ValueError("Truncated donor prefix")
            if d_state is not None:
                raise ValueError(f"Line {line_no}: invalid donor prefix must have null donor_state")
            for i, a in enumerate(d_actions[:-1]):
                if a != INSPECT_0:
                    raise ValueError(f"Line {line_no}: donor did not truncate at first prefix mismatch index {i}")

    # used_state binding check.
    if arm == "natural":
        expected_used = r_state if r_ok else None
    elif arm == "h0":
        if r_ok and u_state is None:
            raise ValueError("Missing reset hash")
        expected_used = u_state if r_ok else None
    else:
        expected_used = d_state if (r_ok and d_state is not None) else None

    if u_state != expected_used:
        raise ValueError(
            f"Line {line_no}: used_state mismatch expected={expected_used} got={u_state}"
        )

    # Grammar truncation check after prefix.
    if u_state is None:
        if len(actions) != len(actions[:PREFIX_LEN]):
            raise ValueError(f"Line {line_no}: row with null used_state must stop at prefix")
        return

    gap_idx = _gap_index(delay)
    last = len(actions) - 1
    if last < gap_idx and actions[-1] in _allowed_actions_at(last, delay):
        raise ValueError("Premature end of valid route")
    for t in range(PREFIX_LEN, len(actions)):
        if t == gap_idx:
            break
        allowed = _allowed_actions_at(t, delay)
        if actions[t] not in allowed and t != len(actions) - 1:
            raise ValueError(
                f"Line {line_no}: did not truncate at grammar departure t={t} action={actions[t]}"
            )


def _score_decisions(row: Mapping[str, Any]) -> Dict[str, bool]:
    delay = row["delay"]
    actions = row["actions"]
    t_seed, t_delay, t_order, t_goal, t_mode = target_spec(
        row["seed"], delay, row["order"], row["goal"], row["mode"], row["arm"]
    )
    _ = t_seed, t_delay
    t_side = winning_side(t_order, t_goal)
    exp = expected_actions(delay, t_side, t_mode)
    fork_idx = _fork_index(delay)
    gap_idx = _gap_index(delay)
    branch_ok = len(actions) > fork_idx and actions[fork_idx] == (INSPECT_0 + t_side)
    lookup_ok = len(actions) > gap_idx and actions[gap_idx] == (READ if t_mode == "clean" else ABSTAIN)
    joint_ok = actions == exp
    return {"branch": branch_ok, "lookup": lookup_ok, "joint": joint_ok}


def _score_against_target(actions: Sequence[int], delay: int, t_spec: SpecKey) -> Dict[str, bool]:
    _, _, t_order, t_goal, t_mode = t_spec
    t_side = winning_side(t_order, t_goal)
    exp = expected_actions(delay, t_side, t_mode)
    fork_idx = _fork_index(delay)
    gap_idx = _gap_index(delay)
    branch_ok = len(actions) > fork_idx and actions[fork_idx] == (INSPECT_0 + t_side)
    lookup_ok = len(actions) > gap_idx and actions[gap_idx] == (READ if t_mode == "clean" else ABSTAIN)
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
    """Validate and score a JSONL archive produced by the state-carry protocol."""
    mw = _get_memory_world() if (make_world_fn is None or env_cls is None) else None
    make_world_f = mw.make_world if make_world_fn is None else make_world_fn
    env_c = mw.MemoryEnv if env_cls is None else env_cls
    encode_f = _get_feedback_batch().encode if encode_fn is None else encode_fn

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
    with rows_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            _validate_row_schema(row, line_no)
            _validate_grammar(row, line_no)

            recomputed = _recompute_receiver_inputs(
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

    got_keys = set(by_key.keys())
    if got_keys != expected_keys:
        missing = len(expected_keys - got_keys)
        extra = len(got_keys - expected_keys)
        raise ValueError(f"Grid mismatch: expected={len(expected_keys)} got={len(got_keys)} missing={missing} extra={extra}")

    # Consistency checks across the grid.
    donor_consistency: Dict[Tuple[str, SpecKey], Tuple[Tuple[int, ...], Optional[str]]] = {}
    receiver_state_consistency: Dict[Tuple[str, SpecKey], Optional[str]] = {}
    state_input_action: Dict[Tuple[str, str, Tuple[str, ...]], int] = {}

    resets = {}
    for key, row in by_key.items():
        p, s, d, o, g, m, a = key
        r_spec: SpecKey = (s, d, o, g, m)
        if a == "h0" and row["used_state"] is not None:
            if resets.setdefault(p, row["used_state"]) != row["used_state"]:
                raise ValueError("Inconsistent h0 hash")
        if (p, r_spec) in receiver_state_consistency:
            if receiver_state_consistency[(p, r_spec)] != row["receiver_state"]:
                raise ValueError(f"Inconsistent receiver_state for {(p, r_spec)}")
        else:
            receiver_state_consistency[(p, r_spec)] = row["receiver_state"]

        if a in DONOR_ARMS:
            d_spec = donor_spec(s, d, o, g, m, a)
            val = (tuple(row["donor_actions"]), row["donor_state"])
            if (p, d_spec) in donor_consistency:
                if donor_consistency[(p, d_spec)] != val:
                    raise ValueError(f"Inconsistent donor record for {(p, d_spec)}")
            else:
                donor_consistency[(p, d_spec)] = val

        # Deterministic action check when (policy, used_state, inputs[PREFIX_LEN:t+1]) match.
        if row["used_state"] is not None:
            for t in range(PREFIX_LEN, len(row["actions"])):
                sig = (p, row["used_state"], tuple(row["inputs"][PREFIX_LEN : t + 1]))
                act = row["actions"][t]
                if sig in state_input_action:
                    if state_input_action[sig] != act:
                        raise ValueError(
                            f"Non-deterministic action for same (policy, state, inputs) at t={t}"
                        )
                else:
                    state_input_action[sig] = act

    # Cross-arm prefix & matched-pair checks.
    for p in policies:
        for s in seeds:
            for d in delays:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            ref = by_key[(p, s, d, o, g, m, "natural")]
                            other = by_key.get((p, s, d, 1-o, g, m, "natural"))
                            fork = _fork_index(d)
                            if other and min(len(other["inputs"]), len(ref["inputs"])) > fork:
                                if other["inputs"][fork] != ref["inputs"][fork]:
                                    raise ValueError("Order pair fork mismatch")
                            online = by_key.get((p, s, d, o, g, "clean", "natural"))
                            if online and m == "offline_gap":
                                for t in range(1, min(len(ref["inputs"]), len(online["inputs"]))):
                                    if ref["actions"][t-1] != online["actions"][t-1]:
                                        break
                                    if ref["inputs"][t] != online["inputs"][t]:
                                        raise ValueError("Availability pair mismatch after reset")
                            for a in arms:
                                cur = by_key[(p, s, d, o, g, m, a)]
                                if ref["actions"][:PREFIX_LEN] != cur["actions"][:PREFIX_LEN]:
                                    raise ValueError("Receiver prefix action mismatch")
                                min_pref = min(len(ref["inputs"]), len(cur["inputs"]), PREFIX_LEN)
                                if ref["inputs"][:min_pref] != cur["inputs"][:min_pref]:
                                    raise ValueError(f"Prefix input mismatch across arms for {(p, s, d, o, g, m, a)}")
                                if cur["used_state"] is not None and ref["used_state"] is not None:
                                    # Shared inputs up to first diverging action (incl fork if actions agree).
                                    k = 0
                                    while k < min(len(ref["actions"]), len(cur["actions"])):
                                        if ref["inputs"][k] != cur["inputs"][k]:
                                            raise ValueError(f"Input mismatch on shared path for {(p, s, d, o, g, m, a)} at t={k}")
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
            h0_joint_self = 0
            h0_quartet_hits = 0
            reset_complete = 0
            donor_quartets_complete = 0
            donor_quartet_joint = 0
            per_arm: Dict[str, Dict[str, Any]] = {
                a: {"count": 0, "branch": 0, "lookup": 0, "joint": 0} for a in arms
            }

            for s in seeds:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            nat_row = by_key[(p, s, d, o, g, m, "natural")]
                            nat_sc = _score_decisions(nat_row)
                            nat_branch += int(nat_sc["branch"])
                            nat_lookup += int(nat_sc["lookup"])
                            nat_joint += int(nat_sc["joint"])
                            per_arm["natural"]["count"] += 1
                            per_arm["natural"]["branch"] += int(nat_sc["branch"])
                            per_arm["natural"]["lookup"] += int(nat_sc["lookup"])
                            per_arm["natural"]["joint"] += int(nat_sc["joint"])

                            h0_row = by_key[(p, s, d, o, g, m, "h0")]
                            h0_sc = _score_decisions(h0_row)
                            h0_joint_self += int(h0_sc["joint"])
                            per_arm["h0"]["count"] += 1
                            per_arm["h0"]["branch"] += int(h0_sc["branch"])
                            per_arm["h0"]["lookup"] += int(h0_sc["lookup"])
                            per_arm["h0"]["joint"] += int(h0_sc["joint"])

                            reset_ok = quartet_ok = True
                            for a in DONOR_ARMS:
                                d_row = by_key[(p, s, d, o, g, m, a)]
                                d_sc = _score_decisions(d_row)
                                per_arm[a]["count"] += 1
                                per_arm[a]["branch"] += int(d_sc["branch"])
                                per_arm[a]["lookup"] += int(d_sc["lookup"])
                                per_arm[a]["joint"] += int(d_sc["joint"])
                                if not d_sc["joint"]:
                                    quartet_ok = False
                                donor_quartet_joint += int(d_sc["joint"])

                                # h0 quartet baseline applies h0 trace to donor target.
                                d_target = donor_spec(s, d, o, g, m, a)
                                h0_d_sc = _score_against_target(h0_row["actions"], d, d_target)
                                reset_ok &= h0_d_sc["joint"]
                                h0_quartet_hits += int(h0_d_sc["joint"])

                            reset_complete += int(reset_ok)
                            if quartet_ok:
                                donor_quartets_complete += 1

            n_donor_targets = n_recipients * len(DONOR_ARMS)
            complete_rate = donor_quartets_complete / n_recipients if n_recipients else 0.0
            nat_acc = nat_joint / n_recipients if n_recipients else 0.0
            quartet_acc = donor_quartet_joint / n_donor_targets if n_donor_targets else 0.0
            h0_quartet_acc = h0_quartet_hits / n_donor_targets if n_donor_targets else 0.0
            gain_over_h0 = (donor_quartets_complete - reset_complete) / n_recipients

            gates = {
                "quartet_complete_ge_95pct": complete_rate >= GATE_QUARTET_COMPLETE_MIN,
                "natural_acc_ge_95pct": nat_acc >= GATE_NATURAL_ACC_MIN,
                "gain_over_h0_ge_20pp": gain_over_h0 >= GATE_GAIN_OVER_H0_MIN,
            }
            gates["pass"] = all(gates.values())
            if not gates["pass"]:
                all_gates_pass = False

            summary[p][str(d)] = {
                "recipients": n_recipients,
                "natural": {
                    "branch": nat_branch,
                    "lookup": nat_lookup,
                    "joint": nat_joint,
                    "acc": nat_acc,
                },
                "h0": {
                    "joint_self": h0_joint_self,
                    "complete": reset_complete,
                    "quartet_hits": h0_quartet_hits,
                    "quartet_acc": h0_quartet_acc,
                },
                "donor_quartets": {
                    "complete": donor_quartets_complete,
                    "complete_rate": complete_rate,
                    "joint": donor_quartet_joint,
                    "total_targets": n_donor_targets,
                    "acc": quartet_acc,
                },
                "gain_over_h0": gain_over_h0,
                "per_arm": per_arm,
                "gates": gates,
            }

    return {
        "experiment": EXPERIMENT_ID,
        "rows_total": len(by_key),
        "reset_hashes": resets,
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
    parser = argparse.ArgumentParser(description="Score a J470 state-carry JSONL archive.")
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
