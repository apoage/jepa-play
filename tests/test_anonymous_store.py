from __future__ import annotations

import json
from itertools import permutations
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS
from pathlib import Path

import numpy as np

from experiments import action_support as a93
from experiments import anonymous_store as a100
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/anonymous-store.json"


def test_compile_inverse_refusal_and_conflict() -> None:
    inverse_map = {1: 2, 2: 1, 3: 0, 0: 3}
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Gamma", "Delta"], "action": None},  # refusal
        {"pair": ["Eps", "Zeta"], "action": 3},
        {"pair": ["Eps", "Eta"], "action": 3},  # conflict on (3, "eps")
    ]
    store, active_spellings, stats = a100.compile_anonymous_store(decisions, inverse_map)

    # Non-conflicting link compiled bidirectionally.
    assert store[(1, nav.key("Alpha"))] == "Beta"
    assert store[(2, nav.key("Beta"))] == "Alpha"

    # Refusal omitted completely.
    assert all(k[1] not in {nav.key("Gamma"), nav.key("Delta")} for k in store)

    # Conflicting forward key rejected; neither Zeta nor Eta served under (3, "eps").
    assert (3, nav.key("Eps")) not in store
    assert stats["conflict_count"] == 1
    assert stats["refused_decisions"] == 1
    assert stats["accepted_decisions"] == 3
    assert stats["compiled_forward_links"] == 1
    assert "Gamma" not in active_spellings
    assert "Delta" not in active_spellings


def test_compile_order_invariant() -> None:
    inverse_map = {1: 2, 2: 1, 3: 0, 0: 3}
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Alpha", "Gamma"], "action": 3},
        {"pair": ["Delta", "Eps"], "action": None},
    ]
    store_a, spellings_a, stats_a = a100.compile_anonymous_store(decisions, inverse_map)
    store_b, spellings_b, stats_b = a100.compile_anonymous_store(list(reversed(decisions)), inverse_map)

    assert store_a == store_b
    assert spellings_a == spellings_b
    assert stats_a["compiled_entries"] == stats_b["compiled_entries"]
    assert stats_a["compiled_forward_links"] == stats_b["compiled_forward_links"]
    assert stats_a["compiled_inverse_links"] == stats_b["compiled_inverse_links"]


def test_swap_branch_actions_preserves_refusals() -> None:
    decisions = [
        {"pair": ["A", "B"], "action": 1},
        {"pair": ["C", "D"], "action": 3},
        {"pair": ["E", "F"], "action": None},
    ]
    swapped = a100.swap_branch_actions_in_decisions(decisions, 1, 3)
    assert [d["action"] for d in swapped] == [3, 1, None]


    inverse = {1: 2, 2: 1, 3: 0, 0: 3}
    primary, _, _ = a100.compile_anonymous_store(decisions, inverse)
    branch_swap = {1: 3, 3: 1, 2: 0, 0: 2}
    assert len(primary) == 4
    for ids in permutations(range(4)):
        relabeled = [dict(d, action=None if d["action"] is None else ids[d["action"]])
                     for d in decisions]
        inv = {ids[k]: ids[v] for k, v in inverse.items()}
        clean, _, _ = a100.compile_anonymous_store(relabeled, inv)
        control, _, _ = a100.compile_swapped_store(relabeled, inv, ids[1], ids[3])
        assert clean == {(ids[a], x): y for (a, x), y in primary.items()}
        assert control == {(ids[branch_swap[a]], x): y for (a, x), y in primary.items()}


def test_build_support_and_adapters_from_compiled_keys() -> None:
    inverse_map = {1: 2, 2: 1, 3: 0, 0: 3}
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Alpha", "Gamma"], "action": 3},
    ]
    store, active_spellings, _stats = a100.compile_anonymous_store(decisions, inverse_map)
    action_candidates = {
        1: frozenset({0}),
        2: frozenset({1}),
        3: frozenset({0}),
        0: frozenset({2}),
    }
    mask, vecs, basis, infer_stats = a100.build_support_and_adapters(
        store,
        active_spellings,
        action_candidates,
        n_states=3,
        n_actions=4,
    )
    assert mask[nav.key("Alpha")] == (1 << 1) | (1 << 3)
    assert mask[nav.key("Beta")] == (1 << 2)
    assert mask[nav.key("Gamma")] == (1 << 0)
    assert np.array_equal(vecs["Alpha"], basis[0])
    assert np.array_equal(vecs["Beta"], basis[1])
    assert np.array_equal(vecs["Gamma"], basis[2])
    assert infer_stats["inferred"] == 3


def test_reconstruct_json_summaries_and_gates() -> None:
    raw = JSON_PATH.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < a100.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/" not in raw

    report = json.loads(raw)
    cases = report["cases"]
    schema = report["case_schema"]
    assert schema[0] == "qid"
    assert schema[3] == "outcome"

    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = json.loads((ROOT / "notes/results/atlas-facts.json").read_text(encoding="utf-8"))
    expected = set()
    for suite, triples in (("local", local), ("external", atlas)):
        for i, triple in enumerate(triples):
            ex = local[(i + 1) % 40] if suite == "local" else local[0]
            for src, dst in permutations(range(3), 2):
                expected.add((suite, src, dst, triple[src], ex[dst], triple[dst]))
    external = {item for item in expected if item[0] == "external"}
    assert len(expected) == 570 and len(external) == 330

    # Reconstruct summaries independently from per-case rows.
    for arm_name, rows in cases.items():
        identities = external if arm_name == "primary_empty" else expected
        assert len(rows) == len(identities)
        assert {(r[1], *r[2], *r[16:19]) for r in rows} == identities
        for qid, row in enumerate(rows, 570 - len(rows)):
            assert row[0] == qid
            assert row[6] == row[7] + row[8]
            assert row[11] == row[12] > 0
            answer = row[19]
            assert row[3] == ("abstain" if answer is None else
                              "correct" if nav.key(answer) == nav.key(row[18]) else "wrong")
        s = report["summary"][arm_name]
        local_rows = [r for r in rows if r[1] == "local"]
        ext_rows = [r for r in rows if r[1] == "external"]
        two_hop_rows = [r for r in ext_rows if tuple(r[2]) in a93.TWO_HOP]

        assert len(rows) == s["total"]
        assert len(local_rows) == s["local_total"]
        assert sum(1 for r in local_rows if r[3] == "correct") == s["local_correct"]
        assert sum(r[6] for r in local_rows) == s["local_external_calls"]
        assert len(ext_rows) == s["external_total"]
        assert sum(1 for r in ext_rows if r[3] == "correct") == s["external_correct"]
        assert sum(1 for r in ext_rows if r[3] == "abstain") == s["external_abstain"]
        assert sum(1 for r in ext_rows if r[3] == "wrong") == s["external_wrong"]
        assert len(two_hop_rows) == s["external_two_hop_total"]
        assert sum(1 for r in two_hop_rows if r[3] == "correct") == s["external_two_hop_correct"]
        assert sum(r[4] for r in rows) == s["mask_checks"]
        assert sum(r[5] for r in rows) == s["bypasses"]
        assert sum(r[6] for r in rows) == s["store_calls"]
        assert sum(r[7] for r in rows) == s["store_hits"]
        assert sum(r[8] for r in rows) == s["store_misses"]
        assert sum(r[9] for r in rows) == s["returned_facts"]
        assert sum(r[10] for r in rows) == s["bad_intermediate"]
        assert all(r[13] == 1 for r in rows) == s["visuals_all_ok"]

    # Check identical case identities across primary_clean and swapped_clean.
    p_rows = cases["primary_clean"]
    s_rows = cases["swapped_clean"]
    assert len(p_rows) == len(s_rows) == 570
    for pr, sr in zip(p_rows, s_rows, strict=True):
        assert (pr[0], pr[1], pr[2], pr[16], pr[17], pr[18]) == (
            sr[0], sr[1], sr[2], sr[16], sr[17], sr[18]
        )

    # Check gates independently.
    ps = report["summary"]["primary_clean"]
    es = report["summary"]["primary_empty"]
    ss = report["summary"]["swapped_clean"]
    cp = report["compilation"]["primary"]
    recomputed_gates = {
        "primary_local_240": ps["local_correct"] == 240 and ps["local_external_calls"] == 0,
        "primary_ext_ge_225": ps["external_correct"] >= 225,
        "primary_two_hop_ge_60": ps["external_two_hop_correct"] >= 60,
        "no_wrong_or_bad_intermediate": (
            ps["external_wrong"] == 0
            and ps["bad_intermediate"] == 0
            and es["external_wrong"] == 0
            and es["bad_intermediate"] == 0
        ),
        "empty_all_330_abstain_no_facts": (
            es["external_abstain"] == 330 and es["returned_facts"] == 0
        ),
        "visuals_complete_ordered_all_arms": all(
            v["visuals_all_ok"] for v in report["summary"].values()
        ),
        "primary_beats_swapped_by_100": (ps["external_correct"] - ss["external_correct"]) >= 100,
        "links_compiled_83_bidirectional": (
            cp["compiled_forward_links"] == 83 and cp["compiled_inverse_links"] == 83
        ),
    }
    recomputed_gates["passed"] = all(recomputed_gates.values())
    assert recomputed_gates == report["gates"]
