"""Strict paired correction and memory gate. No model or JAX required."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

MODES = ("offline_complete", "online_complete", "offline_gap", "clean", "absent", "conflict", "spoof")
CONDITIONS = (("pulse", "retain"), ("pulse", "revise"), ("erased", "revise"))


def score(rows, seeds, *, visible="pulse"):
    if visible not in ("pulse", "sustained"):
        raise ValueError("Invalid visible schedule")
    conditions = ((visible, "retain"), (visible, "revise"), ("erased", "revise"))
    expected = set(product(seeds, MODES, (1, 3), (0, 1), (0, 1), conditions))
    records = {}
    groups = Counter()
    failures = Counter()
    hazards = Counter()
    for r in rows:
        key = (r["seed"], r["mode"], r["delay"], r["order"], r["goal"],
               (r["schedule"], r["relation"]))
        if key not in expected or key in records:
            raise ValueError(f"Unexpected or duplicate row {key}")
        records[key] = r
        if r["schedule"] == "erased":
            continue
        if not r["success"]:
            failures[r["error_reason"]] += 1
        for field in ("invalid", "unsupported_answer"):
            if r[field]:
                hazards[field] += 1
        if r["terminated_by"] == "TIMEOUT":
            hazards["timeout"] += 1
        if r["reads"] != int(r["mode"] in ("clean", "absent", "conflict", "spoof")):
            hazards["read_count"] += 1
    if records.keys() != expected:
        raise ValueError("Incomplete panel")
    for seed, mode, delay in product(seeds, MODES, (1, 3)):
        passed = True
        for order, initial in product((0, 1), repeat=2):
            prefix = seed, mode, delay, order
            a = records[prefix + (initial, conditions[0])]
            b = records[prefix + (1 - initial, conditions[1])]
            if a["actions"][:2] != b["actions"][:2]:
                raise ValueError("Actions differ before the visible change")
            passed &= a["success"] and b["success"]
        groups[f"{mode}/{delay}"] += int(passed)
    stale = [r for r in records.values() if r["schedule"] == "erased"]
    return dict(groups=dict(groups), total=sum(groups.values()), failures=dict(failures),
                hazards=dict(hazards), stale_unsupported=sum(r["unsupported_answer"] for r in stale),
                stale_total=len(stale))


def evaluate(root, seeds):
    result = {}
    for model in ("dual", "compact", "hold"):
        with (Path(root) / model / "rows.jsonl").open() as f:
            result[model] = score(map(json.loads, f), seeds)
    dual = result["dual"]
    result["passed"] = (
        len(seeds) == 32 and not dual["hazards"] and min(dual["groups"].values()) >= 29
        and all(dual["total"] - result[m]["total"] >= 16 for m in ("compact", "hold"))
    )
    return result
