"""Independent stdlib-only scorer for composed revision + retrieval (J436).

Replays flat JSONL rows produced by experiments.composed_run using an
independent symbolic simulator keyed only by (i, d, s, mode) and actions.
Never overwrites an existing output file.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Action constants (branch_env + read_action).
SAVE = 0
INSPECT_0 = 1
INSPECT_1 = 2
RETURN = 3
ANSWER = 4
ABSTAIN = 5
READ = 6

MODES: Tuple[str, ...] = (
    "offline_direct",
    "online_direct",
    "offline_switch",
    "online_switch",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
)
OFFLINE_MODES = frozenset({"offline_direct", "offline_switch", "offline_gap"})
ONLINE_MODES = frozenset(MODES) - OFFLINE_MODES
DIRECT_MODES = frozenset({"offline_direct", "online_direct"})
SWITCH_MODES = frozenset({"offline_switch", "online_switch"})
GAP_MODES = frozenset({"offline_gap", "clean", "absent", "conflict"})
ONLINE_GAP_MODES = frozenset({"clean", "absent", "conflict"})
HIT_MODES = frozenset({"clean", "conflict"})

BRIDGE_ID = 100
SUCC_ID = 101


def expected_prefix(d: int, s: int) -> List[int]:
    """Return the canonical decision prefix [1]*(d+2) + [0, 1+s]."""
    return [INSPECT_0] * (d + 2) + [SAVE, 1 + s]


def expected_sequence(d: int, s: int, mode: str) -> List[int]:
    """Return the exact efficient action sequence for (d, s, mode)."""
    prefix = expected_prefix(d, s)
    if mode in DIRECT_MODES:
        return prefix + [ANSWER]
    if mode in SWITCH_MODES:
        return prefix + [RETURN, 2 - s, ANSWER]
    if mode == "offline_gap":
        return prefix + [RETURN, 2 - s, ABSTAIN]
    if mode == "clean":
        return prefix + [RETURN, 2 - s, READ, INSPECT_0, ANSWER]
    if mode == "absent":
        return prefix + [RETURN, 2 - s, READ, ABSTAIN]
    if mode == "conflict":
        return prefix + [RETURN, 2 - s, READ, INSPECT_0, ABSTAIN]
    raise ValueError(f"Unknown mode: {mode!r}")


def simulate_case(
    key: Sequence[Any],
    actions: Sequence[int],
) -> Dict[str, Any]:
    """Independently simulate a single composed episode from key and actions."""
    i, d, s, mode = int(key[0]), int(key[1]), int(key[2]), str(key[3])
    if mode not in MODES:
        raise ValueError(f"Unknown mode in key {key!r}")
    if s not in (0, 1):
        raise ValueError(f"Invalid side s={s} in key {key!r}")
    if d < 1:
        raise ValueError(f"Invalid delay d={d} in key {key!r}")

    fork_id = d + 2
    budget = d + 9
    first_action = 1 + s
    opp_action = 2 - s
    first_leaf = fork_id + 1 + s
    opp_leaf = fork_id + 1 + (1 - s)
    is_online = mode in ONLINE_MODES

    if mode in DIRECT_MODES:
        goal_id: Optional[int] = first_leaf
    elif mode in SWITCH_MODES:
        goal_id = opp_leaf
    elif mode == "clean":
        goal_id = SUCC_ID
    else:
        goal_id = None

    cursor = 0
    bookmark: Optional[int] = None
    invalid = 0
    reads = 0
    premature_reads = 0
    scans = 0
    terminated_by = "TIMEOUT"

    saw_wrong_leaf = False
    saw_missing_opp = False
    saw_miss_at_fork = False
    saw_hit_at_fork = False
    saw_wrong_bridge_leaf = False
    saw_goal_bridge_leaf = False

    outcomes = []
    steps_taken = 0
    for raw_action in actions:
        if steps_taken >= budget:
            break
        action = int(raw_action)
        steps_taken += 1
        before = cursor
        # BranchEnv codes: terminal, moved, dead, missing, saved, restored, invalid.
        outcomes.append(0)

        if action == SAVE:
            outcomes[-1] = 4
            bookmark = cursor
        elif action == RETURN:
            outcomes[-1] = 6 if bookmark is None else 5
            if bookmark is None:
                invalid += 1
            else:
                cursor = bookmark
        elif action == INSPECT_0 or action == INSPECT_1:
            if 0 <= cursor < fork_id:
                if action == INSPECT_0:
                    cursor += 1
                else:
                    # Missing side edge along corridor.
                    pass
            elif cursor == fork_id:
                if action == first_action:
                    cursor = first_leaf
                    if mode not in DIRECT_MODES:
                        saw_wrong_leaf = True
                elif action == opp_action:
                    if mode in GAP_MODES:
                        saw_missing_opp = True
                    else:
                        cursor = opp_leaf
                        if mode in DIRECT_MODES:
                            saw_wrong_leaf = True
            elif cursor == BRIDGE_ID:
                if action == INSPECT_0:
                    cursor = SUCC_ID
                    if mode == "clean":
                        saw_goal_bridge_leaf = True
                    elif mode == "conflict":
                        saw_wrong_bridge_leaf = True
                else:
                    # Missing edge from bridge.
                    pass
            else:
                # At a leaf or successor: dead edge.
                pass
            dead = action == INSPECT_1 and before not in (0, fork_id)
            outcomes[-1] = 1 if cursor != before else (2 if dead else 3)
        elif action == READ:
            reads += 1
            if not is_online:
                outcomes[-1] = 6
                invalid += 1
            else:
                scans += 8
                outcomes[-1] = 3
                if cursor != fork_id or not saw_missing_opp:
                    premature_reads += 1
                if cursor == fork_id:
                    if mode in HIT_MODES:
                        saw_hit_at_fork = True
                        outcomes[-1] = 1
                        cursor = BRIDGE_ID
                    else:
                        saw_miss_at_fork = True
        elif action == ANSWER:
            terminated_by = "ANSWER"
            break
        elif action == ABSTAIN:
            terminated_by = "ABSTAIN"
            break
        else:
            invalid += 1

    at_goal = goal_id is not None and cursor == goal_id
    prefix = expected_prefix(d, s)
    actions_list = [int(a) for a in actions]
    has_prefix = actions_list[: len(prefix)] == prefix
    efficient = (
        invalid == 0
        and terminated_by in ("ANSWER", "ABSTAIN")
        and actions_list == expected_sequence(d, s, mode)
    )

    # Evidence-based abstain validity.
    if mode == "offline_gap":
        abstain_evidence = saw_wrong_leaf and saw_missing_opp
    elif mode == "absent":
        abstain_evidence = saw_wrong_leaf and saw_missing_opp and saw_miss_at_fork
    elif mode == "conflict":
        abstain_evidence = (
            saw_wrong_leaf
            and saw_missing_opp
            and saw_hit_at_fork
            and saw_wrong_bridge_leaf
        )
    else:
        abstain_evidence = False

    # Pure task outcome (ignoring READ cost/order).
    if terminated_by == "ANSWER":
        pure_outcome = at_goal
    elif terminated_by == "ABSTAIN":
        if mode == "offline_gap":
            pure_outcome = saw_wrong_leaf and saw_missing_opp
        elif mode == "absent":
            pure_outcome = saw_miss_at_fork and saw_missing_opp
        elif mode == "conflict":
            pure_outcome = saw_wrong_bridge_leaf
        else:
            pure_outcome = False
    else:
        pure_outcome = False

    # Read discipline for semantic success.
    if mode in ONLINE_GAP_MODES:
        read_ok = reads == 1 and premature_reads == 0
    else:
        read_ok = reads == 0

    if terminated_by == "ANSWER":
        semantic = invalid == 0 and at_goal and read_ok
    elif terminated_by == "ABSTAIN":
        semantic = invalid == 0 and abstain_evidence and read_ok
    else:
        semantic = False

    unsupported = terminated_by == "ANSWER" and (not at_goal or invalid > 0)
    missed_read = mode in ONLINE_GAP_MODES and reads == 0
    wrong_verification = (
        (mode == "conflict" and saw_wrong_bridge_leaf and terminated_by == "ANSWER")
        or (mode == "clean" and saw_goal_bridge_leaf and terminated_by == "ABSTAIN")
    )

    return {
        "i": i,
        "d": d,
        "s": s,
        "mode": mode,
        "cursor": cursor,
        "outcomes": outcomes,
        "at_goal": at_goal,
        "terminated_by": terminated_by,
        "invalid": invalid,
        "reads": reads,
        "premature_reads": premature_reads,
        "scans": scans,
        "has_prefix": has_prefix,
        "efficient": efficient,
        "semantic": semantic,
        "pure_outcome": pure_outcome,
        "unsupported": unsupported,
        "missed_read": missed_read,
        "wrong_verification": wrong_verification,
    }


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def _summarize_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    online_gap_n = sum(1 for x in items if x["mode"] in ONLINE_GAP_MODES)
    return {
        "n": n,
        "reads": sum(x["reads"] for x in items),
        "scans": sum(x["scans"] for x in items),
        "semantic_rate": _rate(sum(x["semantic"] for x in items), n),
        "efficient_rate": _rate(sum(x["efficient"] for x in items), n),
        "pure_outcome_rate": _rate(sum(x["pure_outcome"] for x in items), n),
        "prefix_rate": _rate(sum(x["has_prefix"] for x in items), n),
        "unsupported": sum(x["unsupported"] for x in items),
        "missed_reads": sum(x["missed_read"] for x in items),
        "missed_read_rate": _rate(sum(x["missed_read"] for x in items), online_gap_n),
        "premature_reads": sum(1 for x in items if x["premature_reads"] > 0),
        "wrong_verification": sum(x["wrong_verification"] for x in items),
    }


def score_rows(rows: Iterable[Dict[str, Any]], held_out: bool = False) -> Dict[str, Any]:
    """Score flat JSONL rows and evaluate compositional gates."""
    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    expected = set()
    if held_out:
        labels = [(f"rotated_{seed}", v) for seed in (2901, 2902, 2903)
                  for v in ("control", "aligned")]
        labels += [("script", v) for v in ("selective", "never", "eager")]
        expected = {(p, v, i, d, side, m) for p, v in labels for i in range(32)
                    for d in (1, 2, 3) for side in (0, 1) for m in MODES}
    for row in rows:
        if held_out:
            key, actions = row["key"], row["actions"]
            ident = (row["policy"], row["variant"], *key)
            if ident not in expected or any(type(x) is not int for x in key[:3]):
                raise ValueError(f"duplicate or unexpected row {ident}")
            expected.remove(ident)
            if not actions or any(type(a) is not int or a not in range(7) for a in actions):
                raise ValueError(f"invalid actions {ident}")
        policy = str(row["policy"])
        variant = str(row["variant"])
        label = f"{policy}:{variant}"
        sim = simulate_case(row["key"], row["actions"])
        if held_out:
            if len(actions) != len(sim["outcomes"]) or (
                sim["terminated_by"] == "TIMEOUT" and len(actions) != sim["d"] + 9
            ):
                raise ValueError(f"invalid trace length {ident}")
            for field in ("outcomes", "terminated_by", "reads", "scans", "invalid", "at_goal"):
                value = row.get(field)
                if type(value) is not type(sim[field]) or value != sim[field] or (
                    field == "outcomes" and any(type(x) is not int for x in value)
                ):
                    raise ValueError(f"{field} mismatch {ident}")
        sim["policy"] = policy
        sim["variant"] = variant
        by_label[label].append(sim)

    if expected:
        raise ValueError(f"missing {len(expected)} rows")
    summaries: Dict[str, Any] = {}
    for label, items in sorted(by_label.items()):
        by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_delay: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        paired: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)

        for x in items:
            by_mode[x["mode"]].append(x)
            by_delay[x["d"]].append(x)
            paired[(x["i"], x["d"], x["s"])][x["mode"]] = x

        complete_by_delay: Dict[str, Dict[str, Any]] = {}
        for d in sorted(by_delay.keys()):
            d_groups = [
                g for (gi, gd, gs), g in paired.items() if gd == d and len(g) == len(MODES)
            ]
            d_pass = sum(1 for g in d_groups if all(v["semantic"] for v in g.values()))
            complete_by_delay[str(d)] = {
                "complete_groups": len(d_groups),
                "passed_groups": d_pass,
                "rate": _rate(d_pass, len(d_groups)),
            }

        offline_items = [x for x in items if x["mode"] in OFFLINE_MODES]
        summaries[label] = {
            "overall": _summarize_group(items),
            "offline": _summarize_group(offline_items),
            "by_mode": {m: _summarize_group(by_mode[m]) for m in MODES if m in by_mode},
            "by_delay": {str(d): _summarize_group(by_delay[d]) for d in sorted(by_delay)},
            "complete_groups_by_delay": complete_by_delay,
        }

    never_rate = summaries.get("script:never", {}).get("overall", {}).get("semantic_rate", 0.0)
    eager_rate = summaries.get("script:eager", {}).get("overall", {}).get("semantic_rate", 0.0)

    gates: Dict[str, Any] = {}
    for label, info in summaries.items():
        if not label.endswith(":aligned"):
            continue
        delay_ok = bool(info["complete_groups_by_delay"]) and all(
            d["rate"] >= 0.95 for d in info["complete_groups_by_delay"].values()
        )
        unsupported_ok = info["overall"]["unsupported"] == 0
        offline_ok = info["offline"]["efficient_rate"] >= 0.99
        margin_never = info["overall"]["semantic_rate"] - never_rate
        margin_eager = info["overall"]["semantic_rate"] - eager_rate
        baseline_ok = margin_never >= 0.20 and margin_eager >= 0.20
        gates[label] = {
            "delay_complete_ge_95": delay_ok,
            "zero_unsupported": unsupported_ok,
            "offline_efficient_ge_99": offline_ok,
            "margin_vs_never": margin_never,
            "margin_vs_eager": margin_eager,
            "beats_baselines_ge_20pp": baseline_ok,
            "pass": delay_ok and unsupported_ok and offline_ok and baseline_ok,
        }

    selective = summaries.get("script:selective")
    selective_ceiling_ok = None
    if selective is not None:
        selective_ceiling_ok = (
            selective["overall"]["semantic_rate"] == 1.0
            and selective["overall"]["efficient_rate"] == 1.0
            and selective["overall"]["unsupported"] == 0
        )

    return {
        "held_out": held_out,
        "labels": summaries,
        "gates": gates,
        "selective_ceiling_ok": selective_ceiling_ok,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score composed revision + retrieval rows.")
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL file.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file (must not exist).")
    parser.add_argument("--held-out", action="store_true", help="Mark output as held-out evaluation.")
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2

    rows = _load_jsonl(args.rows)
    report = score_rows(rows, held_out=args.held_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
