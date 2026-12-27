"""Independent scorer for J460-cross-score causal diagnostic.

Validates the 576-row ``deep_hit`` archive produced by ``experiments.tail_cross``,
re-executes actions to terminal on ``MemoryEnv``, checks ``x`` parity and original
first-index argmax actions, and evaluates per-fit attribution gates without pooling.
Never overwrites an existing output file.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import composed_score, feedback_transfer, hidden_tail, memory_world

HELD_OUT_SEED: int = 459000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
CELL_KEYS: Tuple[str, ...] = ("h1x1", "h2x2", "h1x2", "h2x1", "h0x2")
NUM_ACTIONS: int = 7
INSPECT_0: int = composed_score.INSPECT_0
MIN_MISSES_FOR_ATTRIBUTION: int = 32
EXPECTED_ROW_KEYS = frozenset({"policy", "key", "actions", "outcomes", "cells"})


def _argmax_first(values: Sequence[float]) -> int:
    best_idx = 0
    best_val = values[0]
    for idx in range(1, len(values)):
        if values[idx] > best_val:
            best_val = values[idx]
            best_idx = idx
    return best_idx


def _inspect_0_margin(values: Sequence[float]) -> float:
    best_other = max(values[a] for a in range(NUM_ACTIONS) if a != INSPECT_0)
    return float(values[INSPECT_0] - best_other)


def _eligible_prefix(d: int, s: int) -> List[int]:
    return composed_score.expected_sequence(d, s, "clean")[:-1] + [INSPECT_0]


def _validate_cells(cells: Any, ident: Any) -> Dict[str, List[float]]:
    if not isinstance(cells, dict):
        raise ValueError(f"cells must be a dict for eligible row {ident}")
    if set(cells.keys()) != set(CELL_KEYS):
        raise ValueError(
            f"cells keys mismatch for {ident}: got {sorted(cells.keys())}, "
            f"expected {sorted(CELL_KEYS)}"
        )
    out: Dict[str, List[float]] = {}
    for ck in CELL_KEYS:
        vals = cells[ck]
        if not isinstance(vals, list) or len(vals) != NUM_ACTIONS:
            raise ValueError(
                f"cell {ck!r} must be a list of {NUM_ACTIONS} numbers for {ident}"
            )
        parsed: List[float] = []
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"non-numeric logit in cell {ck!r} for {ident}: {v!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"non-finite logit in cell {ck!r} for {ident}: {v!r}")
            parsed.append(fv)
        out[ck] = parsed
    return out


def _replay_and_verify(
    world: Any,
    actions: Sequence[int],
    outcomes: Sequence[int],
    d: int,
    s: int,
    cells: Any,
    ident: Any,
) -> Dict[str, Any]:
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"actions must be a non-empty list for {ident}")
    if any(type(a) is not int or a not in range(NUM_ACTIONS) for a in actions):
        raise ValueError(f"invalid action value for {ident}")
    if not isinstance(outcomes, list) or len(outcomes) != len(actions):
        raise ValueError(f"outcomes length mismatch for {ident}")
    if any(type(o) is not int for o in outcomes):
        raise ValueError(f"outcomes must be ints for {ident}")

    env = memory_world.MemoryEnv(world)
    obs = feedback_transfer.encode_feedback(env.reset(), None, "feedback")
    t = d + 8
    x1: Optional[np.ndarray] = None
    x2: Optional[np.ndarray] = None

    done = False
    for step_idx, action in enumerate(actions):
        if done:
            raise ValueError(f"extra action after terminal at step {step_idx} for {ident}")
        if step_idx == t:
            x1 = np.asarray(obs, dtype=np.float32).copy()
        elif step_idx == t + 1:
            x2 = np.asarray(obs, dtype=np.float32).copy()
        raw_obs, outcome, done = env.step(action)
        if int(outcome) != outcomes[step_idx]:
            raise ValueError(
                f"outcome mismatch at step {step_idx} for {ident}: "
                f"got {outcomes[step_idx]}, expected {int(outcome)}"
            )
        obs = feedback_transfer.encode_feedback(raw_obs, action, "feedback")

    if not done:
        raise ValueError(f"truncated non-terminal episode for {ident}")

    prefix = _eligible_prefix(d, s)
    eligible = actions[: len(prefix)] == prefix

    if not eligible:
        if cells is not None:
            raise ValueError(f"cells must be null for ineligible row {ident}")
        return {
            "eligible": False,
            "is_miss": False,
            "t": t,
            "action_t": actions[t] if t < len(actions) else None,
            "action_t1": actions[t + 1] if (t + 1) < len(actions) else None,
            "cells": None,
            "cell_actions": None,
            "cell_margins": None,
        }

    if x1 is None or x2 is None:
        raise ValueError(f"eligible row missing t or t+1 observation for {ident}")
    if x1[32:].tobytes() != x2[32:].tobytes():
        raise ValueError(f"x1[32:] != x2[32:] parity violation for {ident}")
    if np.array_equal(x1[:32], x2[:32]):
        raise ValueError(f"x1[:32] == x2[:32] current vector unchanged for {ident}")

    parsed_cells = _validate_cells(cells, ident)
    if _argmax_first(parsed_cells["h1x1"]) != actions[t]:
        raise ValueError(
            f"h1x1 argmax mismatch at t={t} for {ident}: "
            f"got {_argmax_first(parsed_cells['h1x1'])}, expected {actions[t]}"
        )
    if _argmax_first(parsed_cells["h2x2"]) != actions[t + 1]:
        raise ValueError(
            f"h2x2 argmax mismatch at t+1={t+1} for {ident}: "
            f"got {_argmax_first(parsed_cells['h2x2'])}, expected {actions[t + 1]}"
        )

    cell_actions = {ck: _argmax_first(parsed_cells[ck]) for ck in CELL_KEYS}
    cell_margins = {ck: _inspect_0_margin(parsed_cells[ck]) for ck in CELL_KEYS}

    return {
        "eligible": True,
        "is_miss": actions[t + 1] != INSPECT_0,
        "t": t,
        "action_t": actions[t],
        "action_t1": actions[t + 1],
        "cells": parsed_cells,
        "cell_actions": cell_actions,
        "cell_margins": cell_margins,
    }


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def _summarize_subset(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    inspect_0_rates: Dict[str, float] = {}
    inspect_0_counts: Dict[str, int] = {}
    action_counts: Dict[str, Dict[str, int]] = {}
    median_margins: Dict[str, Optional[float]] = {}

    for ck in CELL_KEYS:
        acts = [item["cell_actions"][ck] for item in items]
        cnt = sum(1 for a in acts if a == INSPECT_0)
        inspect_0_counts[ck] = cnt
        inspect_0_rates[ck] = _rate(cnt, n)
        c = Counter(acts)
        action_counts[ck] = {str(a): c.get(a, 0) for a in range(NUM_ACTIONS)}
        margins = [item["cell_margins"][ck] for item in items]
        median_margins[ck] = float(statistics.median(margins)) if margins else None

    return {
        "n": n,
        "inspect_0_counts": inspect_0_counts,
        "inspect_0_rates": inspect_0_rates,
        "action_counts": action_counts,
        "median_inspect_0_margin": median_margins,
    }


def _attribution_verdict(n_misses: int, rec_h1x2: float, rec_h2x1: float) -> str:
    if n_misses < MIN_MISSES_FOR_ATTRIBUTION:
        return "inconclusive"
    if rec_h1x2 >= 0.80 and rec_h2x1 <= 0.20:
        return "state_dominated"
    if rec_h2x1 >= 0.80 and rec_h1x2 <= 0.20:
        return "vector_dominated"
    return "mixed"


def _build_worlds_map(
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Tuple[int, ...] = HELD_OUT_DELAYS,
) -> Dict[Tuple[int, int, int, str], Any]:
    return {
        key: world
        for key, world in hidden_tail.cases(seed, n, delays)
        if key[3] == "deep_hit"
    }


def score_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    held_out: bool = False,
    worlds_map: Optional[Mapping[Tuple[int, int, int, str], Any]] = None,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
) -> Dict[str, Any]:
    """Validate and score J460 cross-score JSONL rows."""
    if worlds_map is None:
        worlds_map = _build_worlds_map()

    expected: set[Tuple[Any, ...]] = set()
    if held_out:
        expected = {
            (p, i, d, s, "deep_hit")
            for p in expected_policies
            for (i, d, s, m) in worlds_map.keys()
            if m == "deep_hit"
        }

    seen: set[Tuple[Any, ...]] = set()
    by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row must be a JSON object")
        if set(row.keys()) != EXPECTED_ROW_KEYS:
            raise ValueError(
                f"unexpected row keys: got {sorted(row.keys())}, "
                f"expected {sorted(EXPECTED_ROW_KEYS)}"
            )
        policy = row["policy"]
        key = row["key"]
        if not isinstance(policy, str):
            raise ValueError(f"policy must be a string, got {policy!r}")
        if (
            not isinstance(key, list)
            or len(key) != 4
            or any(type(x) is not int for x in key[:3])
            or key[3] != "deep_hit"
        ):
            raise ValueError(f"invalid key: {key!r}")

        case_key = (key[0], key[1], key[2], key[3])
        ident = (policy, *case_key)
        if ident in seen:
            raise ValueError(f"duplicate row {ident}")
        seen.add(ident)

        if held_out:
            if ident not in expected:
                raise ValueError(f"unexpected row {ident}")
            expected.remove(ident)

        if case_key not in worlds_map:
            raise ValueError(f"unknown world key {case_key}")

        rec = _replay_and_verify(
            world=worlds_map[case_key],
            actions=row["actions"],
            outcomes=row["outcomes"],
            d=case_key[1],
            s=case_key[2],
            cells=row["cells"],
            ident=ident,
        )
        by_policy[policy].append(rec)

    if expected:
        raise ValueError(f"missing {len(expected)} expected rows")

    per_fit: Dict[str, Any] = {}
    all_eligible: List[Dict[str, Any]] = []
    all_misses: List[Dict[str, Any]] = []
    total_rows = 0
    total_ineligible = 0

    for policy in sorted(by_policy.keys()):
        recs = by_policy[policy]
        eligible = [r for r in recs if r["eligible"]]
        misses = [r for r in eligible if r["is_miss"]]
        ineligible_n = len(recs) - len(eligible)
        total_rows += len(recs)
        total_ineligible += ineligible_n
        all_eligible.extend(eligible)
        all_misses.extend(misses)

        miss_summary = _summarize_subset(misses)
        elig_summary = _summarize_subset(eligible)
        verdict = _attribution_verdict(
            miss_summary["n"],
            miss_summary["inspect_0_rates"]["h1x2"],
            miss_summary["inspect_0_rates"]["h2x1"],
        )

        first_counts = Counter(r["action_t"] for r in recs if r["action_t"] is not None)
        second_counts = Counter(r["action_t1"] for r in recs if r["action_t1"] is not None)

        per_fit[policy] = {
            "n_total": len(recs),
            "n_eligible": len(eligible),
            "n_ineligible": ineligible_n,
            "n_misses": len(misses),
            "verdict": verdict,
            "eligible": elig_summary,
            "misses": miss_summary,
            "first_decision_counts": {str(a): first_counts.get(a, 0) for a in range(NUM_ACTIONS)},
            "second_decision_counts": {str(a): second_counts.get(a, 0) for a in range(NUM_ACTIONS)},
        }

    informative_verdicts = [
        info["verdict"]
        for p, info in per_fit.items()
        if p in expected_policies and info["verdict"] != "inconclusive"
    ]
    if informative_verdicts and len(set(informative_verdicts)) == 1:
        agreed = informative_verdicts[0]
        next_priority = agreed
    else:
        agreed = None
        next_priority = "direct_evidence_intervention"

    return {
        "held_out": held_out,
        "min_misses_for_attribution": MIN_MISSES_FOR_ATTRIBUTION,
        "total_rows": total_rows,
        "total_eligible": len(all_eligible),
        "total_ineligible": total_ineligible,
        "total_misses": len(all_misses),
        "per_fit": per_fit,
        "aggregate_eligible": _summarize_subset(all_eligible),
        "aggregate_misses": _summarize_subset(all_misses),
        "agreed_verdict": agreed,
        "next_priority": next_priority,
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
    parser = argparse.ArgumentParser(description="Score J460 cross-score JSONL rows.")
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL file.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file (must not exist).")
    parser.add_argument("--held-out", action="store_true", help="Require exact 576-row held-out grid.")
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
