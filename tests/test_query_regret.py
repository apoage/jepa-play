"""CPU tests for J218 query-regret retrospective diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import coordinate_queries as j216
from experiments import query_regret as j218
from experiments import query_scorer as j217


def test_child_signature_token_and_split_signature_invariance() -> None:
    # Any pure child maps to the single PURE constant regardless of multiplicity or plan ID.
    assert j218.child_signature_token([0]) == "PURE"
    assert j218.child_signature_token([5, 5, 5]) == "PURE"
    assert j218.child_signature_token([7, 7, 7, 7]) == "PURE"

    # Mixed children map to sorted plan multiplicity tuples, invariant to plan ID relabeling.
    assert j218.child_signature_token([1, 2, 2]) == (1, 2)
    assert j218.child_signature_token([9, 3, 9]) == (1, 2)

    # Split signature is unordered pair.
    s1 = j218.split_signature([1, 1], [2, 3, 3])
    s2 = j218.split_signature([4, 4, 5], [9, 9])
    assert s1 == s2 == ("PURE", (1, 2))


def _make_synthetic_group():
    # 4 observations with distinct plans so root splits into 2+2.
    obs = [
        (0, 0, 0, 0),  # bit0=0, bit1=0
        (1, 0, 0, 0),  # bit0=1, bit1=0
        (2, 0, 0, 0),  # bit0=0, bit1=1
        (3, 0, 0, 0),  # bit0=1, bit1=1
    ]
    plans = [0, 0, 1, 1]
    return obs, plans


def test_synthetic_decomposition_and_tampering() -> None:
    obs, plans = _make_synthetic_group()
    memo, _ = j218.compute_exact_dp_values(obs, plans)
    full_mask = (1 << len(plans)) - 1
    dp_total = memo[full_mask]
    assert dp_total == 4  # bit1 separates plans in 1 step for all 4 items

    # Build a valid decision trace where scorer picks q=0 (suboptimal, same-sig as nothing better)
    # q=0 splits [0,2] vs [1,3], both mixed (1,1). q=1 splits [0,1] vs [2,3], both PURE.
    decisions = [
        {
            "indices": [0, 1, 2, 3],
            "chosen_q": 0,
            "candidates": [[0, 0.2], [1, 0.5]],
        },
        {
            "indices": [0, 2],
            "chosen_q": 1,
            "candidates": [[1, 0.0]],
        },
        {
            "indices": [1, 3],
            "chosen_q": 1,
            "candidates": [[1, 0.0]],
        },
    ]
    scorer_tree = {
        "q": 0,
        "indices": [0, 1, 2, 3],
        "0": {"q": 1, "indices": [0, 2], "0": {"plan": 0, "indices": [0]}, "1": {"plan": 1, "indices": [2]}},
        "1": {"q": 1, "indices": [1, 3], "0": {"plan": 0, "indices": [1]}, "1": {"plan": 1, "indices": [3]}},
    }
    entropy_tree = j217.build_entropy_tree(obs, plans)
    cases = []
    for pos in range(4):
        oracle = j216.make_bit_oracle(obs[pos])
        sp, sr, st = j216.execute_coordinate_tree(scorer_tree, oracle)
        ep, er, et = j216.execute_coordinate_tree(entropy_tree, oracle)
        cases.append({
            "pos": pos,
            "scorer_plan": sp,
            "scorer_resolved": sr,
            "scorer_transcript": st,
            "entropy_plan": ep,
            "entropy_resolved": er,
            "entropy_transcript": et,
        })

    res = j218.analyze_group_decisions(obs, plans, decisions, cases, expected_dp_total=dp_total)
    assert res["telescopes"] is True
    assert res["signature_score_invariant"] is True
    assert res["excess"] == 4
    assert res["signature_ranking_cost"] == 4
    assert res["within_sig_tie_cost"] == 0
    assert res["entropy_local_delta_sum"] == 0

    for score in (.9, -.1, float("inf"), float("nan")):
        bad = json.loads(json.dumps(decisions))
        bad[0]["candidates"][0][1] = score
        with pytest.raises(ValueError, match="score"):
            j218.analyze_group_decisions(obs, plans, bad, cases, expected_dp_total=dp_total)
    for partial in (cases[:-1], [cases[1], *cases[1:]], cases + cases[:1]):
        with pytest.raises(ValueError, match="coverage"):
            j218.analyze_group_decisions(obs, plans, decisions, partial, expected_dp_total=dp_total)
    for indices in ([0, 0, 2], [-1, 2], [0, 4]):
        bad = json.loads(json.dumps(decisions))
        bad[1]["indices"] = indices
        with pytest.raises(ValueError, match="indices"):
            j218.analyze_group_decisions(obs, plans, bad, cases, expected_dp_total=dp_total)
    # Duplicate bit 0 as bit 2. Identical splits must have identical scores.
    duplicate = [(x + 4*(x % 2), 0, 0, 0) for x, *_ in obs]
    bad = json.loads(json.dumps(decisions))
    bad[0]["candidates"].append([2, .3])
    with pytest.raises(ValueError, match="signature score"):
        j218.analyze_group_decisions(duplicate, plans, bad, cases, expected_dp_total=dp_total)

    # Tampered transcript bit must raise.
    bad_cases = json.loads(json.dumps(cases))
    bad_cases[0]["scorer_transcript"][0]["a"] ^= 1
    with pytest.raises(ValueError, match="transcript bit mismatch"):
        j218.analyze_group_decisions(obs, plans, decisions, bad_cases, expected_dp_total=dp_total)

    # Tampered DP total must raise.
    with pytest.raises(ValueError, match="DP total mismatch"):
        j218.analyze_group_decisions(obs, plans, decisions, cases, expected_dp_total=dp_total + 1)

    # Tampered candidate list (missing legal q) must raise.
    bad_decisions = json.loads(json.dumps(decisions))
    bad_decisions[0]["candidates"] = [[0, 0.2]]
    with pytest.raises(ValueError, match="candidate list mismatch"):
        j218.analyze_group_decisions(obs, plans, bad_decisions, cases, expected_dp_total=dp_total)


def test_persisted_query_regret_reports_valid() -> None:
    results_dir = Path(__file__).resolve().parent.parent / "notes" / "results"
    regret_path = results_dir / "query-regret.json"
    payload = json.loads(regret_path.read_text(encoding="utf-8"))
    assert payload["all_valid"] is True
    assert payload["all_telescoped"] is True
    assert payload["all_signature_score_invariant"] is True
    assert set(payload["reports"].keys()) == {"primary", "repeat"}
    for rep in payload["reports"].values():
        assert len(rep["seeds"]) == 3
        for s in rep["seeds"]:
            agg = s["aggregate"]
            assert s["excess"] == agg["total_delta"]
            assert agg["total_delta"] == agg["within_sig_tie_cost"] + agg["signature_ranking_cost"]


def test_independent_persisted_costs():
    import hashlib
    import math
    from collections import Counter
    from functools import lru_cache
    import numpy as np

    root = Path(__file__).resolve().parents[1] / "notes/results"
    payload = json.loads((root / "query-regret.json").read_text())
    inputs = json.loads((root / "fresh-stops.json").read_text())["seed_records"]
    for report in payload["reports"].values():
        raw = (root / report["report_file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == report["report_sha256"]
        for rec, source, saved in zip(inputs, json.loads(raw)["seeds"], report["seeds"], strict=True):
            seed = rec["seed"]
            bins = j216.reconstruct_clean_bins(seed, rec)
            ids = np.argmin(rec["arms"]["honest"]["pred_sq_dists"], axis=1)
            groups = np.random.default_rng(seed*1000+41).permutation(512).reshape(64, 8)
            total = rank = local = first = 0
            for rows, group, prior in zip(groups, saved["groups"], source["groups"], strict=True):
                plans = ids[rows].tolist()
                bits = np.unpackbits(bins[rows].astype("uint8"), axis=1, bitorder="little")
                yes = [frozenset(np.flatnonzero(col)) for col in bits.T]

                def splits(active):
                    for q, match in enumerate(yes):
                        a, b = active & match, active - match
                        if a and b:
                            yield q, a, b

                @lru_cache(None)
                def value(active):
                    if len({plans[i] for i in active}) == 1:
                        return 0
                    return len(active) + min(value(a)+value(b) for _, a, b in splits(active))

                def token(active):
                    counts = sorted(Counter(plans[i] for i in active).values())
                    return tuple(counts) if len(counts) > 1 else ()

                def entropy(active):
                    return sum(n*math.log2(len(active)/n) for n in token(active))

                opt = value(frozenset(range(8)))
                assert group["dp_total"] == opt
                cost = 0
                choices = {tuple(d["indices"]): d["chosen_q"] for d in prior["decisions"]}
                assert len(choices) == len(group["nodes"])
                for node in group["nodes"]:
                    active = frozenset(node["indices"])
                    chosen = choices.pop(tuple(sorted(active)))
                    assert chosen == node["chosen_q"]
                    delta, signature, ent = {}, {}, {}
                    for q, a, b in splits(active):
                        delta[q] = len(active)+value(a)+value(b)-value(active)
                        signature[q] = sorted((token(a), token(b)))
                        ent[q] = round(entropy(a)+entropy(b), 10)
                    best, alt = min((delta[q], q) for q in delta if signature[q] == signature[chosen])
                    e = min(ent, key=ent.get)
                    assert (node["best_same_sig_delta"], node["best_same_sig_q"]) == (best, alt)
                    assert (node["entropy_q"], node["entropy_local_delta"]) == (e, delta[e])
                    assert node["chosen_delta"] == delta[chosen]
                    assert node["within_sig_tie_cost"] == delta[chosen]-best
                    rank += best
                    local += delta[e]
                    cost += delta[chosen]
                    if len(active) == 8:
                        first += delta[chosen]
                assert not choices
                assert cost == sum(c["scorer_reads"] for c in prior["cases"])-opt
                total += cost
                value.cache_clear()
            assert total == saved["excess"]
            assert first == saved["root"]["total_delta"]
            assert rank == saved["aggregate"]["signature_ranking_cost"]
            assert local == saved["aggregate"]["entropy_local_delta_sum"]
            assert saved["gate_pass"] == (total > 0 and 4*rank >= 3*total and 4*local <= total)
        assert report["all_seeds_pass"] == all(s["gate_pass"] for s in report["seeds"])
    assert payload["overall_pass"] == all(r["all_seeds_pass"] for r in payload["reports"].values())


@pytest.mark.parametrize("key", ["seed", "g"])
def test_order_coverage(key):
    for ids in ([0], [0, 0], [0, 1, 2], [1, 0]):
        with pytest.raises(ValueError, match="coverage"):
            j218._require_order([{key: i} for i in ids], key, range(2))
