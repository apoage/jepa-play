"""Tests for J137 neighbor-vote selective choice (no .data required)."""
from __future__ import annotations

import numpy as np

from experiments import neighbor_vote as nv
from jepa_play import navigator as nav


def _unit(v: list[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


def _make_pool(items: list[tuple[str, int, list[float]]]) -> tuple[list[dict], dict[str, int], dict[str, np.ndarray]]:
    by_key: dict[str, np.ndarray] = {}
    word_to_state: dict[str, int] = {}
    pool: list[dict] = []
    for word, sid, vec in items:
        k = nav.key(word)
        u = _unit(vec)
        by_key[k] = u
        word_to_state[k] = sid
        pool.append({"word": word, "key": k, "state_id": sid, "vec": u})
    return pool, word_to_state, by_key


def test_nearest_ranking_and_unanimous_accept() -> None:
    pool, w2s, by_key = _make_pool([
        ("alpha", 1, [1.0, 0.0]),
        ("beta", 1, [0.99, 0.1]),
        ("gamma", 1, [0.98, 0.2]),
        ("delta", 2, [0.0, 1.0]),
    ])
    by_key[nav.key("query")] = _unit([1.0, 0.05])
    out = nv.select_for_prompt(
        exemplar="query",
        menu=["delta", "alpha"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    assert out["status"] == "chosen"
    assert out["selected_idx"] == 1
    assert out["selected_word"] == "alpha"
    assert out["neighbor_state"] == 1
    assert out["centroid_only_idx"] == 1
    assert out["neighbors_only_idx"] == 1
    assert [r["word"] for r in out["top4"]] == ["alpha", "beta", "gamma", "delta"]


def test_tie_across_rank_3_4_defers() -> None:
    pool, w2s, by_key = _make_pool([
        ("a", 1, [1.0, 0.0]),
        ("b", 1, [1.0, 0.0]),
        ("c", 1, [0.0, 1.0]),
        ("d", 2, [0.0, 1.0]),
    ])
    by_key[nav.key("q")] = _unit([1.0, 0.0])
    out = nv.select_for_prompt(
        exemplar="q",
        menu=["a", "d"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    assert out["neighbor_status"] == "tie_rank_3_4"
    assert out["selected_idx"] is None
    assert out["neighbors_only_idx"] is None
    # Key tie-break ordering places 'c' before 'd'
    assert [r["key"] for r in out["top4"]] == ["a", "b", "c", "d"]


def test_missing_and_ambiguous_vector_defer() -> None:
    pool, w2s, by_key = _make_pool([
        ("a", 1, [1.0, 0.0]),
        ("b", 1, [0.99, 0.1]),
        ("c", 1, [0.98, 0.2]),
        ("d", 2, [0.0, 1.0]),
    ])
    miss = nv.select_for_prompt(
        exemplar="missing_word",
        menu=["a", "d"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    assert miss["status"] == "missing_vector"
    assert miss["selected_idx"] is None

    amb = nv.select_for_prompt(
        exemplar="ambig",
        menu=["a", "d"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={nav.key("ambig"): ["Ambig", "ambig"]},
    )
    assert amb["status"] == "ambiguous_vector"
    assert amb["selected_idx"] is None


def test_disagreement_neighbor_and_centroid() -> None:
    pool, w2s, by_key = _make_pool([
        ("a", 1, [1.0, 0.0]),
        ("b", 1, [0.99, 0.1]),
        ("c", 2, [0.98, 0.2]),
        ("d", 0, [0.0, 1.0]),
    ])
    by_key[nav.key("q")] = _unit([1.0, 0.0])
    out = nv.select_for_prompt(
        exemplar="q",
        menu=["a", "c"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    assert out["status"] == "disagreement"
    assert out["selected_idx"] is None

    # Unanimous neighbors (state 1) vs centroid winner (state 2)
    pool2, w2s2, by_key2 = _make_pool([
        ("a", 1, [1.0, 0.0]),
        ("b", 1, [0.99, 0.1]),
        ("c", 1, [0.98, 0.2]),
        ("d", 2, [0.0, 1.0]),
    ])
    by_key2[nav.key("q")] = _unit([1.0, 0.0])
    out2 = nv.select_for_prompt(
        exemplar="q",
        menu=["a", "d"],
        scores={"0": 0.1, "1": 0.2, "2": 0.9},
        local_pool=pool2,
        pool_complete=True,
        word_to_state=w2s2,
        by_key=by_key2,
        collisions={},
    )
    assert out2["status"] == "neighbor_centroid_disagree"
    assert out2["selected_idx"] is None
    assert out2["neighbors_only_idx"] == 0
    assert out2["centroid_only_idx"] == 1


def test_off_menu_reversal_and_order_invariance() -> None:
    pool, w2s, by_key = _make_pool([
        ("a", 1, [1.0, 0.0]),
        ("b", 1, [0.99, 0.1]),
        ("c", 1, [0.98, 0.2]),
        ("d", 2, [0.0, 1.0]),
        ("e", 0, [-1.0, 0.0]),
    ])
    by_key[nav.key("q")] = _unit([1.0, 0.0])
    off = nv.select_for_prompt(
        exemplar="q",
        menu=["d", "e"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    assert off["status"] == "off_menu"
    assert off["selected_idx"] is None

    fwd = nv.select_for_prompt(
        exemplar="q",
        menu=["d", "a"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=pool,
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    rev = nv.select_for_prompt(
        exemplar="q",
        menu=["a", "d"],
        scores={"0": 0.1, "1": 0.9, "2": 0.2},
        local_pool=list(reversed(pool)),
        pool_complete=True,
        word_to_state=w2s,
        by_key=by_key,
        collisions={},
    )
    assert fwd["selected_word"] == rev["selected_word"] == "a"
    assert fwd["top4"] == rev["top4"]


def test_saved_decisions_against_j135_and_j133():
    import json
    from collections import Counter
    from pathlib import Path

    def saved(name):
        path = Path(__file__).resolve().parents[1] / "notes/results" / (name + ".json")
        return json.loads(path.read_text())

    report = saved("neighbor-vote")
    base = saved("auto-choice")
    prompts = saved("example-menu")
    truth = {r[0]: r for r in prompts["cooperative_menu_cases"] if r[19]}
    silent = {r[0]: r for r in prompts["no_reply_cases"] if r[19]}
    recovered = {q for q in truth if truth[q][8] and not silent[q][8]}
    assert len(recovered) == 24
    states = {nav.key(r["word"]): r["state_id"] for r in base["local_loo"]}
    assert len(states) == 120
    rows = report["choices"]
    assert len(rows) == len(truth) == 46
    assert {r["qid"] for r in rows} == truth.keys() == silent.keys()
    for r, ref in zip(rows, base["external_predictions"], strict=True):
        for k in ("qid", "exemplar", "scores", "menu"):
            assert r[k] == ref[k]
        menu = r["menu"]
        assert menu == silent[r["qid"]][15] == truth[r["qid"]][15]
        top = r["top4"]
        assert len(top) == len({t["key"] for t in top}) == 4
        assert top == sorted(top, key=lambda t: (-t["similarity"], t["key"]))
        for t in top:
            assert nav.key(t["word"]) == t["key"]
            assert states[t["key"]] == t["state_id"]
        votes = {t["state_id"] for t in top[:3]}
        neighbor = next(iter(votes)) if len(votes) == 1 and top[2]["similarity"] > top[3]["similarity"] else None
        scores = ref["scores"]
        winners = [int(k) for k, s in scores.items() if s == max(scores.values())]
        centroid = winners[0] if len(winners) == 1 else None
        assert (r["neighbor_state"], r["centroid_state"]) == (neighbor, centroid)
        for prefix, state in (("neighbors_only", neighbor), ("centroid_only", centroid),
                              ("selected", neighbor if neighbor == centroid else None)):
            options = [i for i, w in enumerate(menu) if states[nav.key(w)] == state]
            idx = options[0] if len(options) == 1 else None
            assert r[prefix + "_idx"] == idx
            assert r[prefix + "_word"] == (None if idx is None else menu[idx])
        assert r["selected_word"] == r["reversed_word"]
        assert r["status"] == ("chosen" if r["selected_idx"] is not None else "disagreement")
    assert report["status_counts"] == Counter(r["status"] for r in rows)
    assert report["reversed_spelling_parity"] == "46/46"
    for arm in ("centroid_only", "neighbors_only", "primary"):
        field = "selected_idx" if arm == "primary" else arm + "_idx"
        chosen = [r for r in rows if r[field] is not None]
        hits = [r for r in chosen if truth[r["qid"]][16] == r[field]]
        assert report["metrics"][arm] == dict(
            automatic=len(chosen), deferred=46-len(chosen), correct=len(hits),
            wrong=len(chosen)-len(hits), recoveries_covered=sum(r["qid"] in recovered for r in hits))
    names = {nav.key(r["exemplar"]) for r in rows}
    selected = {nav.key(r["exemplar"]) for r in chosen}
    wrong = {nav.key(r["exemplar"]) for r in chosen if r not in hits}
    assert report["exemplar_stats"] == dict(
        total_callbacks=46, distinct_exemplars=len(names), repeated_callbacks=46-len(names),
        distinct_any_wrong=len(wrong), distinct_chosen_no_wrong=len(selected-wrong),
        distinct_all_deferred=len(names-selected))
    assert report["local_external_overlap"] == len(names.intersection(states)) == 0
    gates = dict(automatic_ge_23=len(chosen) >= 23, zero_wrong_choices=not wrong,
                 recoveries_covered_ge_12=sum(r["qid"] in recovered for r in hits) >= 12,
                 exact_reversed_spelling_parity=True, no_local_external_exemplar_overlap=True)
    assert report["gates"] == gates and report["passed"] == all(gates.values())
