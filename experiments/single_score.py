"""Score the same compact register on corrections and ordinary behavior."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

from experiments.revision_score import MODES, score

VISIBLE = ("pulse", "sustained")


def hazard(row):
    wrong_reads = row["reads"] != int(row["mode"] in ("clean", "absent", "conflict", "spoof"))
    return bool(row["invalid"] or row["unsupported_answer"] or
                row["terminated_by"] == "TIMEOUT" or wrong_reads)


def _rows(path):
    with path.open() as f:
        return list(map(json.loads, f))


def _ordinary(folder, seeds):
    panel = json.loads((folder / "panel_summary.json").read_text())
    rows = _rows(folder / "j695_replay/episodes.jsonl")
    keys = set(product(seeds, (1, 3), (0, 1), (0, 1), MODES, ("early", "late", "never")))
    correct = set()
    faults = 0
    for r in rows:
        key = tuple(r[k] for k in ("seed", "delay", "order", "goal", "mode", "goal_timing"))
        if key not in keys or r["checkpoint_sha256"] != panel["digest_sha256"]:
            raise ValueError("Unexpected ordinary episode or identity")
        keys.remove(key)
        if r["goal_timing"] == "never":
            faults += int(r["terminated_by"] != "ABSTAIN" or r["invalid"] or
                          r["unsupported_answer"] or r["reads"] != 0)
        else:
            faults += int(hazard(r))
            if r["success"]:
                correct.add(key)
    if keys or not panel["digest_stable"]:
        raise ValueError("Missing episode or unstable model")
    return correct, faults


def evaluate(root, seeds):
    results = {}
    seeds = tuple(seeds)
    for model in ("dual", "mixed", "pulse"):
        folder = Path(root) / model
        rows = _rows(folder / "rows.jsonl")
        if any(r["schedule"] not in (*VISIBLE, "erased") or r["policy"] != "rotated_2902"
               for r in rows):
            raise ValueError("Unexpected model or schedule")
        panels = {
            s: score((r for r in rows if r["schedule"] in (s, "erased")), seeds, visible=s)
            for s in VISIBLE
        }
        seen = [r for r in rows if r["schedule"] in VISIBLE]
        correct = {
            tuple(r[k] for k in ("seed", "delay", "order", "goal", "mode", "schedule", "relation"))
            for r in seen if r["success"]
        }
        ordinary, faults = _ordinary(folder / "panel", seeds)
        if model == "dual":
            reference, baseline = correct, ordinary
        results[model] = dict(
            panels=panels, correct=len(correct), lost=len(reference - correct),
            hazards=sum(map(hazard, seen)), ordinary_correct=len(ordinary),
            ordinary_lost=len(baseline - ordinary), ordinary_faults=faults,
            failures_by_relation=dict(Counter(r["relation"] for r in seen if not r["success"])),
        )
    m = results["mixed"]
    results["passed"] = (
        seeds == tuple(range(746000, 746032))
        and all(min(p["groups"].values()) >= 29 for p in m["panels"].values())
        and not any(m[k] for k in ("lost", "hazards", "ordinary_lost", "ordinary_faults"))
        and m["hazards"] < results["pulse"]["hazards"]
    )
    return results
