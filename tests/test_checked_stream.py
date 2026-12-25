"""Tests for experiments/checked_stream.py (J28)."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import checked_stream as cs
from experiments import live_expression
from jepa_play import navigator as nav
from tools.ro02_harvest import cues

ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_system():
    return live_expression.fit_system(seed=23, visual_seed=25, tile_size=16)


def test_both_checked_memory_direction_and_unsupported():
    facts = [["CountryA", "CapA", "AdjA"]]
    table = {
        "CountryA": np.array([1.0, 0.0], dtype=np.float32),
        "AdjA": np.array([1.0, 0.0], dtype=np.float32),
    }
    direction = jnp.array([1.0, 0.0], dtype=jnp.float32)
    threshold = 0.5
    prompt_vecs = {
        cues.prompt("CountryA", "CapA", "capital"): np.array([1.0, 0.0], dtype=np.float32),
    }
    mem = cs.BothCheckedMemory(facts, table, prompt_vecs, direction, threshold, "capital")
    # Supported capital accepted in both directions
    assert mem.lookup(0, "CountryA") == "CapA"
    assert mem.lookup(1, "CapA") == "CountryA"
    # Mutual top-1 adjective accepted in both directions
    assert mem.lookup(2, "CountryA") == "AdjA"
    assert mem.lookup(3, "AdjA") == "CountryA"

    # Unsupported (no prompt vector) refuses in both directions
    mem_uns = cs.BothCheckedMemory(facts, table, {}, direction, threshold, "capital")
    assert mem_uns.lookup(0, "CountryA") is None
    assert mem_uns.lookup(1, "CapA") is None


def test_run_arm_store_stops_on_refusal_and_matches_visual_ids():
    system = _make_dummy_system()
    queries = [
        {
            "country": "UnknownLand",
            "src": 0,
            "dst": 2,
            "pair": "0->2",
            "two_hop": True,
            "is_supported": True,
            "affected": True,
            "source": "UnknownLand",
            "exemplar": "Germany",
            "truth": "German",
        }
    ]
    res = cs.run_arm_store(system, lambda a, e: None, None, None, queries, set())
    rec = res["records"][0]
    assert rec["answer"] is None
    assert rec["outcome"] == "abstain"
    assert res["summary"]["visual_ids_match"] is True
    assert res["summary"]["incorrect_edges"] == 0
    assert res["summary"]["segments"] == res["summary"]["tiles"] >= 1


def test_saved_report_recount_and_compactness():
    json_path = ROOT / "notes/results/checked-stream.json"
    assert json_path.exists(), "run experiments.checked_stream first"
    assert json_path.stat().st_size < 1_000_000, "JSON must be < 1MB"

    report = json.loads(json_path.read_text())
    assert report["seed"] == 28
    assert report["nav_seed"] == 23
    assert report["visual_seed"] == 25
    assert report["teacher"] == "off"

    # Independent recount of gates from saved summaries
    recomputed = cs.check_gates(report["summaries"])
    assert recomputed == report["gates"]

    # Recount per-arm/store aggregates directly from saved traces
    for arm in cs.ARMS:
        for st in cs.STORES:
            recs = report["traces"][arm][st]
            s = report["summaries"][arm][st]
            assert len(recs) == 330
            assert sum(r["outcome"] == "correct" for r in recs) == s["correct"]
            assert sum(r["outcome"] == "abstain" for r in recs) == s["abstain"]
            assert sum(r["outcome"] == "wrong" for r in recs) == s["wrong"]
            bad = sum(
                1
                for r in recs
                for c in r["calls"]
                if (not c[3]) and (c[2] is not None) and (c[4] is False)
            )
            assert bad == s["incorrect_edges"]


def test_replay_claims_and_refusal_policy():
    from itertools import permutations
    from tools.ro02_probe.fresh import FRESH

    report = json.loads((ROOT / "notes/results/checked-stream.json").read_text())
    labels = {row[0]: row for row in map(str.split, FRESH)}
    atlas = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    memory = nav.Memory([r[:3] for r in labels.values()])
    perm = np.random.default_rng(23).permutation(4).tolist()
    for arm, stores in report["traces"].items():
        for store, rows in stores.items():
            summary = report["summaries"][arm][store]
            expected = [(c, s, d) for c, _, _ in atlas for s, d in permutations(range(3), 2)]
            mismatch = 0
            for i, (row, (c, src, dst)) in enumerate(zip(rows, expected, strict=True)):
                original = labels[c]
                rival = original[3]
                swapped = store in ("capital_only", "both") and rival != "-"
                rotated = store in ("adjective_only", "both")
                affected = (swapped and 1 in (src, dst)) or (rotated and 2 in (src, dst))
                source = rival if swapped and src == 1 else original[src]
                assert row["affected"] == affected
                assert (row["qid"], row["country"], row["pair"]) == (i, c, f"{src}->{dst}")
                assert row["source"] == source and row["truth"] == original[dst]
                assert 1 <= len(row["calls"]) <= 2
                current = source
                for op, key, value, unknown, valid in row["calls"]:
                    assert key == current and current is not None
                    assert unknown == (value is None)
                    if unknown:
                        assert valid is None
                    else:
                        action = perm.index(op)
                        assert valid == (memory.lookup(action, key) == value)
                        if arm == "checked":
                            assert valid
                    current = value
                assert row["answer"] == current
                mismatch += int(current is not None and current != original[dst])
                if current is None:
                    assert row["outcome"] == "abstain"
                else:
                    ok = not affected and current == original[dst]
                    assert row["outcome"] == ("correct" if ok else "wrong")
                    if arm == "checked":
                        assert ok
            assert mismatch == summary["string_mismatches"]
            assert sum(len(r["calls"]) for r in rows) == summary["segments"] == summary["tiles"]
            assert summary["visual_ids_match"]
    t = report["traces"]
    good = lambda r: r["outcome"] == "correct"
    clean = t["checked"]["clean"]
    assert sum(map(good, clean)) >= 215
    assert sum(good(r) and r["pair"] in {"1->2", "2->1"} for r in clean) >= 55
    for st, role in (("capital_only", 2), ("adjective_only", 1)):
        sub = [r for r in t["checked"][st] if r["pair"] in {f"0->{role}", f"{role}->0"}]
        assert len(sub) == 110 and sum(map(good, sub)) >= 75
    assert sum(map(good, t["j22_only"]["clean"])) == 283
    assert sum(r["outcome"] == "wrong" for r in t["j22_only"]["capital_only"]) >= 150
    assert report["gates"]["passed"]
