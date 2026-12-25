from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from experiments import coherent_store as c102
from experiments import reciprocal_store as r101
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/coherent-store.json"


def test_synthetic_mutual_top1_ties_missing_ambiguous() -> None:
    inverse_map = {1: 2, 2: 1}
    # A->X (aligned), B->Y (tie with Z), C->W (missing vec), D->V (ambiguous key).
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Gamma", "Delta"], "action": 1},
        {"pair": ["Miss", "End"], "action": 1},
        {"pair": ["Ambig", "Tail"], "action": 1},
    ]
    by_key = {
        nav.key("Alpha"): np.array([1.0, 0.0], dtype=np.float64),
        nav.key("Beta"): np.array([1.0, 0.0], dtype=np.float64),
        nav.key("Gamma"): np.array([0.0, 1.0], dtype=np.float64),
        nav.key("Delta"): np.array([0.0, 1.0], dtype=np.float64),
        nav.key("End"): np.array([0.7071067811865475, 0.7071067811865475], dtype=np.float64),
        nav.key("Tail"): np.array([0.7071067811865475, 0.7071067811865475], dtype=np.float64),
    }
    collisions = {nav.key("Ambig"): ["Ambig", "ambig"]}

    raw, _, _ = r101.compile_reciprocal_store(decisions, inverse_map)
    coh = c102.precompute_action_coherence(raw, inverse_map, [1], by_key, collisions)

    # Because End and Tail are tied, Alpha's row has all finite values and unique max Beta,
    # wait: End and Tail have dot ~0.707 < 1.0, so Alpha->Beta IS strict top-1!
    # But Gamma->Delta also has unique max 1.0.
    # For Alpha->Beta backward: column Beta has Miss=None, so strict top-1 abstains!
    assert (1, nav.key("Alpha"), nav.key("Beta")) in coh["forward_eligible"]
    assert (1, nav.key("Alpha"), nav.key("Beta")) not in coh["mutual_eligible"]
    assert (1, nav.key("Miss"), nav.key("End")) not in coh["forward_eligible"]
    assert (1, nav.key("Ambig"), nav.key("Tail")) not in coh["forward_eligible"]


def test_synthetic_tie_abstains_and_order_invariant() -> None:
    inverse_map = {1: 2, 2: 1}
    decisions = [
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
    ]
    # Exact tie for S1 between D1 and D2.
    by_key = {
        nav.key("S1"): np.array([1.0, 0.0], dtype=np.float64),
        nav.key("S2"): np.array([0.0, 1.0], dtype=np.float64),
        nav.key("D1"): np.array([0.7071067811865475, 0.7071067811865475], dtype=np.float64),
        nav.key("D2"): np.array([0.7071067811865475, 0.7071067811865475], dtype=np.float64),
    }
    raw_fwd, _, _ = r101.compile_reciprocal_store(decisions, inverse_map)
    raw_rev, _, _ = r101.compile_reciprocal_store(list(reversed(decisions)), inverse_map)
    coh_fwd = c102.precompute_action_coherence(raw_fwd, inverse_map, [1], by_key, {})
    coh_rev = c102.precompute_action_coherence(raw_rev, inverse_map, [1], by_key, {})

    assert coh_fwd["forward_eligible"] == set()
    assert coh_fwd["mutual_eligible"] == set()
    assert coh_fwd["forward_eligible"] == coh_rev["forward_eligible"]
    assert coh_fwd["mutual_eligible"] == coh_rev["mutual_eligible"]


def test_synthetic_no_rewriting_on_swap() -> None:
    inverse_map = {1: 2, 2: 1}
    decisions = [
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
        {"pair": ["S3", "D3"], "action": 1},
    ]
    by_key = {
        nav.key("S1"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D1"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("S2"): np.array([0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("D2"): np.array([0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("S3"): np.array([0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("D3"): np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    suite = c102.evaluate_coherent_suite(decisions, inverse_map, [1], by_key, {})
    assert suite["summary"]["clean_pri_retained"] == 3
    assert suite["summary"]["swaps"] == 3
    assert suite["summary"]["raw_false_retained"] == 6
    assert suite["summary"]["pri_false_retained"] == 0
    assert suite["summary"]["pri_unrelated_parity_worlds"] == 3
    assert suite["summary"]["all_order_invariant"] is True


def test_reconstruct_saved_j102_from_j98_without_data() -> None:
    raw = JSON_PATH.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < c102.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/" not in raw

    _audit(json.loads(raw))


def test_corrupt_evidence_rejected():
    import pytest
    for mutation in ("ties", "flags", "swaps"):
        data = json.loads(JSON_PATH.read_text())
        if mutation == "ties":
            data["coherence"]["1"]["sim_matrix"] = [[0.] * 44 for _ in range(44)]
        elif mutation == "flags":
            data["clean_decisions"]["primary"][0] ^= 1
        else:
            data["swaps"][0][5] += 1
        with pytest.raises(AssertionError):
            _audit(data)


def _audit(report):
    baseline = json.loads(JSON_PATH.with_name("outer-agreement.json").read_text())
    accepted = [r for r in baseline["records"] if r["outer_veto_action"] is not None]
    links = [dict(id=i, action=r["outer_veto_action"], pair=r["pair"])
             for i, r in enumerate(accepted)]
    assert links == report["clean_links"] and len(links) == 83
    inv = dict(zip(report["topology"]["hub_actions"], report["topology"]["leaf_inverses"], strict=True))
    arms = ["raw_j101", "forward_only", "primary"]
    flags = {arm: [False] * 83 for arm in arms}
    swaps = []

    def best(row):
        assert np.isfinite(row).all()
        return int(np.argmax(row)) if list(row).count(max(row)) == 1 else None

    for a in sorted(inv):
        ids = [r["id"] for r in links if r["action"] == a]
        src = {i: nav.key(links[i]["pair"][0]) for i in ids}
        dst = {i: nav.key(links[i]["pair"][1]) for i in ids}
        c = report["coherence"][str(a)]
        assert c["sources"] == sorted(set(src.values()))
        assert c["dests"] == sorted(set(dst.values()))
        m = np.asarray(c["sim_matrix"])
        assert m.shape == (len(ids), len(ids))
        f, b = [best(row) for row in m], [best(col) for col in m.T]
        assert f == c["fwd_top1"] and b == c["bwd_top1"]
        x = {name: k for k, name in enumerate(c["sources"])}
        y = {name: k for k, name in enumerate(c["dests"])}

        def world(order, mapping):
            stores = [{}, {}, {}]
            for i in order:
                s, d = src[i], dst[mapping.get(i, i)]
                forward = f[x[s]] == y[d]
                for store, keep in zip(stores, (True, forward, forward and b[y[d]] == x[s])):
                    if keep:
                        store[a, s] = d
                        store[inv[a], d] = s
            return stores

        clean = world(ids, {})
        assert clean == world(reversed(ids), {})
        for arm, store in zip(arms, clean):
            for i in ids:
                flags[arm][i] = (a, src[i]) in store
        rows = []
        for i, j in itertools.combinations(ids, 2):
            change = {i: j, j: i}
            stores = world(ids, change)
            assert stores == world(reversed(ids), change)
            counts = []
            for base, store in zip(clean, stores):
                counts.append(sum(store.get((a, src[k])) == dst[v] and
                                  store.get((inv[a], dst[v])) == src[k]
                                  for k, v in change.items()))
                for k in ids:
                    if k not in change:
                        for key in ((a, src[k]), (inv[a], dst[k])):
                            assert base.get(key) == store.get(key)
            rows.append([a, i, j, *counts, 1, 1])
        swaps.extend(rows)
        sub = report["by_action"][str(a)]
        assert sub["clean_links"] == len(ids)
        assert sub["swaps"] == len(rows) == sub["false_opportunities"] // 2
        for k, name in enumerate(("raw", "fwd", "pri")):
            assert sub[f"clean_{name}_retained"] == len(clean[k]) // 2
            assert sub[f"{name}_false_retained"] == sum(r[3+k] for r in rows)

    assert flags == report["clean_decisions"]
    for arm in arms[1:]:
        assert report["clean_refusals"][arm] == [r for r in links if not flags[arm][r["id"]]]
    assert swaps == report["swaps"] and len(swaps) == 1687
    s = report["summary"]
    for k, name in enumerate(("raw", "fwd", "pri")):
        assert s[f"clean_{name}_retained"] == sum(flags[arms[k]])
        assert s[f"{name}_false_retained"] == sum(r[3+k] for r in swaps)
    assert s["accepted_links"] == 83 and s["swaps"] == 1687 and s["false_opportunities"] == 3374
    assert s["fwd_unrelated_parity_worlds"] == s["pri_unrelated_parity_worlds"] == 1687
    assert s["all_order_invariant"] is True
    gates = dict(primary_clean_retained_ge_60=s["clean_pri_retained"] >= 60,
                 primary_zero_swapped_false=s["pri_false_retained"] == 0,
                 primary_exact_unrelated_parity=True, order_invariant=True,
                 raw_j101_retains_all_3374_false=s["raw_false_retained"] == 3374)
    assert report["gates"] == dict(gates, passed=all(gates.values()))
