"""CPU-only unit tests for J167 opposite queries (no .data or checkpoints)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import opposite_queries as oq
from jepa_play.cards.ladder import make_ladder


def test_surface_symmetry():
    fact = ("ball", "left", "star")
    s0 = oq.format_scene_and_pair(fact, 0, 0)
    s1 = oq.format_scene_and_pair(fact, 0, 1)
    assert s0["candidates"] == ["ball", "star"]
    assert s1["candidates"] == ["ball", "star"]
    assert s0["gold"] == [0, 1]
    assert s1["gold"] == [0, 1]
    assert s0["first_mentioned"] == 0
    assert s1["first_mentioned"] == 1
    assert s0["q0"] != s1["q0"]
    assert s0["scene"] != s1["scene"]


def test_ties_all_wrong():
    # Exact tie on q0, clear winner on q1
    sc = [[0.5, 0.5], [0.2, 0.8]]
    ch = oq.decide_scene_from_scores(sc, first_mentioned=0)
    assert ch["independent"] == [-1, 1]
    assert ch["forward_anchor"] == [-1, -1]
    assert ch["reverse_anchor"] == [0, 1]
    assert ch["primary"] == [0, 1]

    # Exact tie on summed cosine (0.6 + 0.4 == 0.4 + 0.6)
    sc_tie = [[0.6, 0.4], [0.6, 0.4]]
    ch_tie = oq.decide_scene_from_scores(sc_tie, first_mentioned=0)
    assert ch_tie["primary"] == [-1, -1]
    assert ch_tie["independent"] == [0, 0]
    assert ch_tie["forward_anchor"] == [0, 1]
    assert ch_tie["reverse_anchor"] == [1, 0]


def test_synthetic_collision_resolution():
    # Independent picks c0 for both (collision), but q1 margin is larger favoring c0
    sc = [[0.52, 0.50], [0.90, 0.10]]
    ch = oq.decide_scene_from_scores(sc, first_mentioned=0)
    assert ch["independent"] == [0, 0]
    assert ch["forward_anchor"] == [0, 1]  # keeps weak q0
    assert ch["reverse_anchor"] == [1, 0]  # keeps strong q1
    assert ch["primary"] == [1, 0]         # maximizes summed cosine


def _summary(rows):
    gold = np.array([r["gold"] for r in rows])
    methods, paired, hits = {}, {}, {}
    for key in ("independent", "primary", "forward_anchor", "reverse_anchor", "first_mentioned"):
        guesses = np.array([r["choices"][key] for r in rows])
        ok = hits[key] = guesses == gold
        both = ok.all(axis=1)
        methods[key] = dict(correct_questions=int(ok.sum()), total_questions=ok.size,
                            question_acc=ok.mean(), both_correct_scenes=int(both.sum()),
                            both_correct_rate=both.mean(), tie_questions=int((guesses == -1).sum()))
    for key, ok in hits.items():
        if key != "primary":
            p = hits["primary"]
            paired[key] = dict(wins=int((p & ~ok).sum()), losses=int((ok & ~p).sum()),
                               net=int(p.sum() - ok.sum()), delta_acc=p.mean() - ok.mean())
    return dict(n_scenes=len(rows), n_questions=gold.size, methods=methods, paired_primary_minus=paired)


def _audit(report):
    assert report["config"] == dict(arm="infonce", thinking=4, seeds=[0, 1, 2], length=72,
                                    chunk_size=256, precision="float32_similarities_scored_in_float64")
    assert report["total_core_calls"] == 39
    pooled = []
    gains = []
    for seed, result in zip(range(3), report["seeds"], strict=True):
        assert result["seed"] == seed
        cards = [c for c in make_ladder(seed) if c["level"] == 2]
        train = [c for c in cards if c["split"] == "train"]
        seen = {w for c in train for w in c["wordings"]}
        held = {w for c in cards if c["split"] == "test_wording" for w in c["wordings"]}
        facts = {c["recipe"][0][0] for c in cards
                 if c["split"] == "test_combination" and c["held_out"] == "pair"}
        assert not seen & held
        assert not {frozenset(f[::2]) for f in facts} & {
            frozenset(c["recipe"][0][0][::2]) for c in train}
        assert result["leakage"] == dict(train_l2_wordings=sorted(seen), test_l2_wordings=sorted(held),
            wordings_disjoint=True, distinct_held_facts=len(facts), held_pairs_in_l2_train=0,
            train_text_matches=0, unknown_tokens=[5200, 5200, 4128][seed], truncated_tokens=0)
        expected = {(a, side, b, w, o) for a, side, b in facts for w in held for o in range(2)}
        rows = result["records"]
        assert result["core_calls"] == (2 * len(rows) + 255) // 256
        for r in rows:
            a, b = r["pair"]
            order = r["surface_order"]
            key = (a, r["axis"], b, r["wording"], order)
            assert key in expected and r["seed"] == seed
            expected.remove(key)
            gold = [int(a > b), int(a < b)]
            assert gold == r["gold"]
            scores = np.asarray(r["scores"], dtype=np.float64)
            assert scores.shape == (2, 2) and np.all(np.abs(scores) <= 1.00001)
            assert np.array_equal(scores, scores.astype(np.float32))
            d, e = scores[:, 0] - scores[:, 1]
            assert d and e and d != e  # no ties on this run
            i, j, k = int(d < 0), int(e < 0), int(d < e)
            assert r["choices"] == dict(independent=[i, j], primary=[k, 1-k],
                forward_anchor=[i, 1-i], reverse_anchor=[1-j, j], first_mentioned=[gold[order]] * 2)
        assert not expected
        assert result["by_wording"] == {str(w): _summary([r for r in rows if r["wording"] == w])
                                       for w in held}
        summary = _summary(rows)
        assert result["summary"] == summary
        gains.append(summary["paired_primary_minus"]["independent"]["net"])
        pooled.extend(rows)
    summary = _summary(pooled)
    assert report["pooled"] == summary
    n = summary["n_questions"]
    counts = {k: m["correct_questions"] for k, m in summary["methods"].items()}
    p = counts["primary"]
    gates = dict(leakage_ok=True, primary_ge_90=10*p >= 9*n,
                 margin_ge_5pp_over_independent=20*(p-counts["independent"]) >= n,
                 above_independent_each_seed=min(gains) > 0,
                 above_both_anchor_controls_pooled=p > max(counts["forward_anchor"], counts["reverse_anchor"]))
    assert report["gate"] == dict(gates, passed=all(gates.values()))


def test_replay_and_tamper_rejection():
    report = json.loads(oq.RESULT_JSON.read_text())
    _audit(report)
    report["seeds"][0]["records"][0]["choices"]["primary"].reverse()
    with pytest.raises(AssertionError):
        _audit(report)
