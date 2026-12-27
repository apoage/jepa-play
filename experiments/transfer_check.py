"""Independent scorer for J442 observation-feedback transfer check.

Reuses experiments.composed_score's independent symbolic simulator and strict
held-out validation by remapping variant pairs (feedback/hidden and
feedback/flipped) to (aligned/control) for validation only. Never reports J436
gates as current. Never overwrites an existing output file.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from experiments.composed_score import (
    MODES,
    ONLINE_GAP_MODES,
    READ,
    RETURN,
    _load_jsonl,
    _rate,
    expected_prefix,
    score_rows as composed_score_rows,
)

POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
ARMS: Tuple[str, ...] = ("hidden", "feedback", "flipped")
SCRIPTS: Tuple[str, ...] = ("selective", "never", "eager")


def canonical_gap_read_prefix(d: int, s: int) -> List[int]:
    """Return canonical online-gap prefix through the correct fork READ."""
    return expected_prefix(d, s) + [RETURN, 2 - s, READ]


def has_canonical_gap_read(key: Sequence[Any], actions: Sequence[int]) -> bool:
    """True iff an online-gap episode executes the canonical prefix through READ."""
    _, d, s, mode = int(key[0]), int(key[1]), int(key[2]), str(key[3])
    if mode not in ONLINE_GAP_MODES:
        return False
    target = canonical_gap_read_prefix(d, s)
    return [int(a) for a in actions[: len(target)]] == target


def _remap_pair(
    rows: Sequence[Dict[str, Any]],
    aligned_arm: str,
    control_arm: str,
) -> List[Dict[str, Any]]:
    remapped: List[Dict[str, Any]] = []
    for row in rows:
        if row["policy"] == "script":
            remapped.append(row)
        elif row["variant"] == aligned_arm:
            r = dict(row)
            r["variant"] = "aligned"
            remapped.append(r)
        elif row["variant"] == control_arm:
            r = dict(row)
            r["variant"] = "control"
            remapped.append(r)
    return remapped


def _online_gap_summary(
    by_mode: Dict[str, Dict[str, Any]],
    gap_read_hits: int,
    gap_total: int,
) -> Dict[str, Any]:
    modes = [by_mode[m] for m in MODES if m in ONLINE_GAP_MODES and m in by_mode]
    n = sum(m["n"] for m in modes)
    sem_num = sum(round(m["semantic_rate"] * m["n"]) for m in modes)
    eff_num = sum(round(m["efficient_rate"] * m["n"]) for m in modes)
    pure_num = sum(round(m["pure_outcome_rate"] * m["n"]) for m in modes)
    missed = sum(m["missed_reads"] for m in modes)
    return {
        "n": n,
        "reads": sum(m["reads"] for m in modes),
        "scans": sum(m["scans"] for m in modes),
        "semantic_rate": _rate(sem_num, n),
        "efficient_rate": _rate(eff_num, n),
        "pure_outcome_rate": _rate(pure_num, n),
        "unsupported": sum(m["unsupported"] for m in modes),
        "missed_reads": missed,
        "missed_read_rate": _rate(missed, n),
        "premature_reads": sum(m["premature_reads"] for m in modes),
        "wrong_verification": sum(m["wrong_verification"] for m in modes),
        "canonical_gap_read_count": gap_read_hits,
        "canonical_gap_read_rate": _rate(gap_read_hits, gap_total),
    }


def _validate_held_out_identities(rows: Sequence[Dict[str, Any]]) -> None:
    labels = [(p, v) for p in POLICIES for v in ARMS]
    labels += [("script", v) for v in SCRIPTS]
    expected = {
        (p, v, i, d, side, m)
        for p, v in labels
        for i in range(32)
        for d in (1, 2, 3)
        for side in (0, 1)
        for m in MODES
    }
    for row in rows:
        key = row["key"]
        ident = (row["policy"], row["variant"], *key)
        if ident not in expected or any(type(x) is not int for x in key[:3]):
            raise ValueError(f"duplicate or unexpected row {ident}")
        expected.remove(ident)
    if expected:
        raise ValueError(f"missing {len(expected)} rows")


def score_rows(rows: Iterable[Dict[str, Any]], held_out: bool = False) -> Dict[str, Any]:
    """Score J441 transfer-check JSONL rows and evaluate predeclared gates."""
    rows_list = list(rows)

    if held_out:
        _validate_held_out_identities(rows_list)
        pair_hidden = composed_score_rows(
            _remap_pair(rows_list, "feedback", "hidden"), held_out=True
        )
        pair_flipped = composed_score_rows(
            _remap_pair(rows_list, "feedback", "flipped"), held_out=True
        )
        summaries: Dict[str, Any] = {}
        for p in POLICIES:
            summaries[f"{p}:feedback"] = pair_hidden["labels"][f"{p}:aligned"]
            summaries[f"{p}:hidden"] = pair_hidden["labels"][f"{p}:control"]
            summaries[f"{p}:flipped"] = pair_flipped["labels"][f"{p}:control"]
        for s in SCRIPTS:
            summaries[f"script:{s}"] = pair_hidden["labels"][f"script:{s}"]
        selective_ceiling_ok = pair_hidden["selective_ceiling_ok"]
    else:
        raw = composed_score_rows(rows_list, held_out=False)
        summaries = dict(raw["labels"])
        selective_ceiling_ok = raw["selective_ceiling_ok"]

    gap_read_hits: Dict[str, int] = defaultdict(int)
    gap_total: Dict[str, int] = defaultdict(int)
    for row in rows_list:
        label = f"{row['policy']}:{row['variant']}"
        if str(row["key"][3]) in ONLINE_GAP_MODES:
            gap_total[label] += 1
            if has_canonical_gap_read(row["key"], row["actions"]):
                gap_read_hits[label] += 1

    for label, info in summaries.items():
        info["online_gap"] = _online_gap_summary(
            info["by_mode"], gap_read_hits[label], gap_total[label]
        )

    gates: Dict[str, Any] = {}
    policies_seen = sorted(
        {
            label.rsplit(":", 1)[0]
            for label in summaries
            if label.endswith(":feedback") and not label.startswith("script:")
        }
    )
    for policy in policies_seen:
        fb = summaries[f"{policy}:feedback"]
        hid = summaries.get(f"{policy}:hidden")
        flip = summaries.get(f"{policy}:flipped")

        delay_ok = bool(fb["complete_groups_by_delay"]) and all(
            d["rate"] >= 0.95 for d in fb["complete_groups_by_delay"].values()
        )
        offline_ok = fb["offline"]["efficient_rate"] >= 0.99
        unsupported_ok = fb["overall"]["unsupported"] == 0

        fb_sem = fb["online_gap"]["semantic_rate"]
        hid_sem = hid["online_gap"]["semantic_rate"] if hid is not None else 0.0
        flip_sem = flip["online_gap"]["semantic_rate"] if flip is not None else 0.0
        gain_hid = fb_sem - hid_sem
        gain_flip = fb_sem - flip_sem
        gain_ok = (
            hid is not None
            and flip is not None
            and gain_hid >= 0.20
            and gain_flip >= 0.20
        )

        fb_read = fb["online_gap"]["canonical_gap_read_rate"]
        hid_read = hid["online_gap"]["canonical_gap_read_rate"] if hid is not None else 0.0
        flip_read = flip["online_gap"]["canonical_gap_read_rate"] if flip is not None else 0.0
        read_gain_hid = fb_read - hid_read
        read_gain_flip = fb_read - flip_read
        partial_read_ok = (
            hid is not None
            and flip is not None
            and read_gain_hid >= 0.20
            and read_gain_flip >= 0.20
        )

        gates[policy] = {
            "delay_complete_ge_95": delay_ok,
            "offline_exact_ge_99": offline_ok,
            "offline_control_lost": not offline_ok,
            "zero_unsupported": unsupported_ok,
            "online_gap_semantic_gain_vs_hidden": gain_hid,
            "online_gap_semantic_gain_vs_flipped": gain_flip,
            "online_gap_gain_ge_20pp": gain_ok,
            "pass": delay_ok and offline_ok and unsupported_ok and gain_ok,
            "canonical_gap_read_gain_vs_hidden": read_gain_hid,
            "canonical_gap_read_gain_vs_flipped": read_gain_flip,
            "partial_read_effect_ge_20pp": partial_read_ok,
        }

    return {
        "held_out": held_out,
        "labels": summaries,
        "gates": gates,
        "selective_ceiling_ok": selective_ceiling_ok,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J442 feedback transfer-check rows.")
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL file.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file (must not exist).")
    parser.add_argument("--held-out", action="store_true", help="Enable strict held-out validation.")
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
