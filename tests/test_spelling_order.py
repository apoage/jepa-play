"""Tests for J115 spelling_order (local suffix prior and mandatory JSON checks)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from experiments import checked_reads as cr
from experiments import long_first as lf
from experiments import spelling_order as so
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS


ROOT = Path(__file__).resolve().parents[1]
J115_JSON = ROOT / "notes/results/spelling-order.json"
J111_JSON = cr.OUT_JSON_PATH
J114_JSON = lf.OUT_JSON_PATH


def test_word_suffixes_and_short_words() -> None:
    assert so.word_suffixes("France") == [(1, "e"), (2, "ce"), (3, "nce")]
    assert so.word_suffixes("al") == [(1, "l"), (2, "al")]
    assert so.word_suffixes("x") == [(1, "x")]
    assert so.word_suffixes("") == []


def test_synthetic_scoring_ties_and_arbitrary_state_ids() -> None:
    """Synthetic scoring, exact tie-breaking, and arbitrary state numbering."""
    class _FakeSystem:
        def __init__(self, mapping: dict[str, int]) -> None:
            self._map = mapping
            self.local_vocab = set(mapping.keys())

        def estimate_local(self, word: str) -> int | None:
            return self._map.get(word)

    # Arbitrary non-contiguous state IDs (missing state = 99)
    mapping = {
        "alpha": 7,
        "beta": 7,
        "gamma": 12,
        "delta": 12,
        "ignored": 99,
    }
    sys_fake = _FakeSystem(mapping)
    idx, calls = so.build_local_suffix_index(sys_fake, missing_state=99)
    assert calls == 5
    assert sorted(idx.keys()) == [7, 12]
    assert idx[7]["n_words"] == 2
    assert idx[12]["n_words"] == 2

    # Word "pata" shares suffix "a" (2/2) and "ta" (1/2) with state 7 ("beta")
    # and "a" (2/2) and "ta" (1/2) with state 12 ("delta"). Exact tie = 1.5!
    assert so.score_state_by_suffix("pata", 7, idx) == 1.5
    assert so.score_state_by_suffix("pata", 12, idx) == 1.5

    # Plans with equal score break ties by (length, action_tuple, state_id).
    plans_by_goal = {
        5: [
            (2, (1, 0), 12),
            (1, (2,), 12),
            (1, (0,), 7),
            (1, (2,), 7),
        ]
    }
    ordered, scores = so.order_plans_by_spelling("pata", plans_by_goal, idx)
    assert scores[7] == scores[12] == 1.5
    assert ordered[5] == [
        (1, (0,), 7),
        (1, (2,), 7),
        (1, (2,), 12),
        (2, (1, 0), 12),
    ]

    # Word "gamma" matches state 12 strongly (1+1+1)/2 = 1.5 vs state 7 (1/2 + 0 + 0) = 0.5
    ordered2, scores2 = so.order_plans_by_spelling("gamma", plans_by_goal, idx)
    assert scores2[12] > scores2[7]
    assert ordered2[5][0] == (1, (2,), 12)
    assert ordered2[5][1] == (2, (1, 0), 12)
    assert ordered2[5][2] == (1, (0,), 7)
    assert ordered2[5][3] == (1, (2,), 7)


def _independent_suffix_score(
    word: str,
    state_words: list[str],
) -> float:
    kw = nav.key(word)
    n = len(state_words)
    if n == 0:
        return 0.0
    total = 0.0
    for k in (1, 2, 3):
        if k > len(kw):
            continue
        suf = kw[-k:]
        cnt = sum(1 for w in state_words if len(nav.key(w)) >= k and nav.key(w)[-k:] == suf)
        total += cnt / n
    return total


def test_mandatory_json_identities_replay_costs_and_gates() -> None:
    assert J115_JSON.exists(), "Missing notes/results/spelling-order.json"
    raw = J115_JSON.read_bytes()
    assert len(raw) <= so.MAX_JSON_BYTES
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    rep = json.loads(text)
    g = rep["gates"]
    assert g["exact_match_j111_j114"] is True
    assert g["no_bad_fact"] is True
    assert g["visuals_complete_ordered"] is True
    assert g["total_calls_le_909"] is True
    assert g["max_calls_per_request_le_5"] is True
    assert g["passed"] is True

    rows = rep["cases"]["clean_spelling_order"]
    assert len(rows) == 330

    j111 = json.loads(J111_JSON.read_text(encoding="utf-8"))
    j114 = json.loads(J114_JSON.read_text(encoding="utf-8"))
    r111_list = j111["cases"]["clean_checked"]
    r114_list = j114["cases"]["clean_long_first"]
    assert len(r111_list) == 330
    assert len(r114_list) == 330

    # Independently reconstruct familiar words per role from PAIRS/DEMONYMS.
    countries = [p.split()[0] for p in PAIRS]
    capitals = [p.split()[1] for p in PAIRS]
    demonyms = list(DEMONYMS)
    words_by_role = {0: countries, 1: capitals, 2: demonyms}
    assert len(countries) == len(capitals) == len(demonyms) == 40

    # Resolve anonymous state numbering from independent J106 local cases.
    prior = json.loads(J115_JSON.with_name("blind-reads.json").read_text())
    states = {}
    for ref in prior["cases"]["primary_clean"]:
        if ref[1] == "local":
            role = ref[2][0]
            assert ref[19] in words_by_role[role]
            assert states.setdefault(role, ref[23]) == ref[23]
    assert len(set(states.values())) == 3
    evidence = json.loads(J115_JSON.with_name("outer-agreement.json").read_text())
    cap, city_back, adj, adj_back = evidence["scorer_only"]["trusted_perm"]
    inverse = {cap: city_back, city_back: cap, adj: adj_back, adj_back: adj}
    paths = {(0, 1): [cap], (0, 2): [adj], (1, 0): [city_back], (2, 0): [adj_back],
             (1, 2): [city_back, adj], (2, 1): [adj_back, cap]}
    store = {}
    for record in evidence["records"]:
        action = record["outer_veto_action"]
        if action is not None:
            x, y = record["pair"]
            store[action, x] = y
            store[inverse[action], y] = x
    assert len(store) == 166

    total_reader = 0
    total_verify = 0
    total_calls = 0
    direct_calls = 0
    two_hop_calls = 0
    tie_count = 0
    total_facts = 0
    bad_inter = 0

    for row, r111, r114 in zip(rows, r111_list, r114_list, strict=True):
        # Identity check vs J111 and J114
        ident = (row[0], row[1], row[13], row[14], row[15])
        assert ident == (r111[0], r111[1], r111[13], r111[14], r111[15])
        assert ident == (r114[0], r114[1], r114[15], r114[16], r114[17])

        # Exact answers, emitted facts, and text/tile digests
        assert row[16] == r111[16]
        assert row[16] == r114[18]
        assert row[6] == r111[6]
        assert row[19] == r114[19]
        assert row[11] == r111[11]
        assert row[12] == r111[12]
        assert row[7] == 0
        assert row[10] is True

        # Replay underlying call count from trace (each entry is one base call,
        # plus one verify call if status in ok/mismatch/missing_back).
        trace = row[20]
        base_calls = len(trace)
        verify_calls = sum(1 for t in trace if t[3] in ("ok", "mismatch", "missing_back"))
        assert row[3] == base_calls
        assert row[4] == verify_calls
        assert row[5] == base_calls + verify_calls
        assert row[5] <= 5

        total_reader += row[3]
        total_verify += row[4]
        total_calls += row[5]
        total_facts += row[6]
        bad_inter += row[7]
        if row[17]:
            tie_count += 1
        if tuple(row[1]) in ((1, 2), (2, 1)):
            two_hop_calls += row[5]
        else:
            direct_calls += row[5]

        plans = []
        for (role, goal), actions in paths.items():
            if goal == row[1][1]:
                score = _independent_suffix_score(row[13], words_by_role[role])
                plans.append([len(actions), actions, states[role], round(score, 6)])
        plans.sort(key=lambda plan: (-plan[3], *plan[:3]))
        assert row[18] == plans
        assert row[17] == (plans[0][3] == plans[1][3])
        replay, facts = [], []
        answer = None
        for _, actions, _, _ in plans:
            entity = row[13]
            for action in actions:
                result = store.get((action, entity))
                if result is None:
                    replay.append([action, entity, None, "miss", None, None])
                    break
                back = inverse[action]
                assert store[back, result] == entity
                replay.append([action, entity, result, "ok", back, entity])
                facts.append([action, entity, result])
                entity = result
            else:
                answer = entity
            if facts:
                break
        assert trace == replay and row[19] == facts and row[16] == answer
        assert row[6] == len(facts) and row[8] == row[9] > 0
        assert row[2] == ("abstain" if answer is None else "correct" if answer == row[15] else "wrong")

    s = rep["summary"]["clean_spelling_order"]
    assert s["total"] == 330
    assert s["correct"] == 240
    assert s["abstain"] == 90
    assert s["wrong"] == 0
    assert s["reader_calls"] == total_reader
    assert s["verify_calls"] == total_verify
    assert s["total_calls"] == total_calls == 880
    assert s["direct_calls"] == direct_calls == 472
    assert s["two_hop_calls"] == two_hop_calls == 408
    assert s["tie_count"] == tie_count == 46
    assert s["returned_facts"] == total_facts == 323
    assert s["bad_intermediate"] == bad_inter == 0
    assert s["visuals_all_ok"] is True
    assert s["max_calls_per_request"] <= 5

    outcomes = Counter(r[2] for r in rows)
    for outcome in ("correct", "abstain", "wrong"):
        assert s[outcome] == outcomes[outcome]
    assert s["max_calls_per_request"] == max(r[5] for r in rows)
    assert s["direct_count"] == sum(0 in r[1] for r in rows)
    assert s["two_hop_count"] == len(rows) - s["direct_count"]
    assert s["verify_pass"] == total_verify == total_facts
    assert s["verify_missing"] == s["verify_mismatch"] == s["verify_no_inverse"] == 0
    gates = dict(exact_match_j111_j114=True, no_bad_fact=not bad_inter and not outcomes["wrong"],
                 visuals_complete_ordered=all(r[10] for r in rows), total_calls_le_909=total_calls <= 909,
                 max_calls_per_request_le_5=max(r[5] for r in rows) <= 5)
    assert g == dict(gates, passed=all(gates.values()))
