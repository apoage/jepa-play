"""CPU-only unit tests for J168 clause-order intervention (no .data or checkpoints)."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import clause_order as co
from jepa_play.cards.ladder import ON, OPPOSITE, WORDINGS_2, make_ladder


def test_synthetic_rewrite_all_four_directions():
    for side in ("left", "right", "top", "bottom"):
        opp = OPPOSITE[side]
        scene = f"{ON[side]} is the ball, {ON[opp]} is the star."
        suffix = f"name the thing {ON[side]}."
        text = f"{scene} {suffix}"
        rw, objs, got_suffix = co.rewrite_wording4_question(text)
        expected = f"the ball is {ON[side]}, the star is {ON[opp]}. {suffix}"
        assert rw == expected
        assert objs == ["ball", "star"]
        assert got_suffix == suffix
        assert Counter(re.findall(r"[a-z]+|[^a-z\s]", text)) == Counter(re.findall(r"[a-z]+|[^a-z\s]", rw))
        # Control reverses clauses only
        ctrl = co.reverse_wording4_clauses(text)
        assert ctrl == f"{ON[opp]} is the star, {ON[side]} is the ball. {suffix}"


def _summary(rows):
    gold = np.array([r["gold"] for r in rows])
    variants, paired, hits = {}, {}, {}
    for v in ("baseline", "rewritten", "control"):
        guesses = np.array([r["choices"][v] for r in rows])
        ok = hits[v] = guesses == gold
        both = ok.all(axis=1)
        variants[v] = dict(
            correct_questions=int(ok.sum()),
            total_questions=int(ok.size),
            question_acc=float(ok.mean()),
            both_correct_scenes=int(both.sum()),
            both_correct_rate=float(both.mean()),
            tie_questions=int((guesses == -1).sum()),
        )
    rw = hits["rewritten"]
    for ctrl in ("baseline", "control"):
        ok = hits[ctrl]
        paired[ctrl] = dict(
            wins=int((rw & ~ok).sum()),
            losses=int((~rw & ok).sum()),
            net=int(rw.sum() - ok.sum()),
            delta_acc=float(rw.mean() - ok.mean()),
        )
    return dict(n_scenes=len(rows), n_questions=int(gold.size), variants=variants, paired_rewritten_minus=paired)


def _audit(report, j167):
    assert report["config"] == dict(
        arm="infonce",
        thinking=4,
        seeds=[0, 1],
        wording=4,
        length=72,
        chunk_size=256,
        precision="float32_similarities_scored_in_float64",
    )
    j167_map = {}
    for s in j167["seeds"]:
        if s["seed"] in (0, 1):
            for r in s["records"]:
                if r["wording"] == 4:
                    key = (r["seed"], r["pair"][0], r["pair"][1], r["axis"], r["surface_order"])
                    j167_map[key] = r["choices"]["independent"]

    pooled = []
    total_calls = 0
    for seed, result in zip((0, 1), report["seeds"], strict=True):
        assert result["seed"] == seed
        cards = [c for c in make_ladder(seed) if c["level"] == 2]
        train = [c for c in cards if c["split"] == "train"]
        held_wordings = {w for c in cards if c["split"] == "test_wording" for w in c["wordings"]}
        assert 4 in held_wordings
        facts = {
            c["recipe"][0][0]
            for c in cards
            if c["split"] == "test_combination" and c["held_out"] == "pair"
        }
        assert not {frozenset(f[::2]) for f in facts} & {
            frozenset(c["recipe"][0][0][::2]) for c in train
        }
        expected = {(a, side, b, o) for a, side, b in facts for o in (0, 1)}
        rows = result["records"]
        assert len(rows) == 260
        assert result["core_calls"] == (3 * 2 * len(rows) + 255) // 256
        total_calls += result["core_calls"]
        assert result["leakage"]["held_pairs_in_l2_train"] == 0
        assert result["leakage"]["train_text_matches_baseline"] == 0
        assert result["leakage"]["train_text_matches_rewritten"] == 0
        assert result["leakage"]["train_text_matches_control"] == 0
        assert result["leakage"]["truncated_tokens"] == 0
        assert all(v == 0 for v in result["invariants"].values())

        # Control mapping: baseline[surface_order] choices must match control[1 - surface_order] choices
        by_key = {(r["pair"][0], r["pair"][1], r["axis"], r["surface_order"]): r for r in rows}

        for r in rows:
            a, b = r["pair"]
            ax = r["axis"]
            order = r["surface_order"]
            key = (a, ax, b, order)
            assert key in expected and r["seed"] == seed and r["wording"] == 4
            expected.remove(key)
            gold = [int(a > b), int(a < b)]
            assert r["gold"] == gold

            jkey = (seed, a, b, ax, order)
            assert r["choices"]["baseline"] == j167_map[jkey]

            opp = by_key[(a, b, ax, 1 - order)]
            assert r["choices"]["control"] == opp["choices"]["baseline"]

            for v in ("baseline", "rewritten", "control"):
                sc = np.asarray(r["scores"][v], dtype=np.float64)
                assert sc.shape == (2, 2) and np.all(np.abs(sc) <= 1.00001)
                assert np.array_equal(sc, sc.astype(np.float32))
                c = []
                for q in range(2):
                    if sc[q, 0] > sc[q, 1]:
                        c.append(0)
                    elif sc[q, 1] > sc[q, 0]:
                        c.append(1)
                    else:
                        c.append(-1)
                assert r["choices"][v] == c

        assert not expected
        assert result["summary"] == _summary(rows)
        for ax in ("left", "top"):
            assert result["by_axis"][ax] == _summary([r for r in rows if r["axis"] == ax])
        for so in (0, 1):
            assert result["by_surface"][str(so)] == _summary([r for r in rows if r["surface_order"] == so])
        pooled.extend(rows)

    assert report["total_core_calls"] == total_calls
    assert report["pooled"] == _summary(pooled)
    for ax in ("left", "top"):
        assert report["by_axis"][ax] == _summary([r for r in pooled if r["axis"] == ax])
    for so in (0, 1):
        assert report["by_surface"][str(so)] == _summary([r for r in pooled if r["surface_order"] == so])

    rw_ge_90 = all(s["summary"]["variants"]["rewritten"]["question_acc"] >= 0.90 for s in report["seeds"])
    m_base = all(
        (s["summary"]["variants"]["rewritten"]["question_acc"] - s["summary"]["variants"]["baseline"]["question_acc"]) >= 0.50
        for s in report["seeds"]
    )
    m_ctrl = all(
        (s["summary"]["variants"]["rewritten"]["question_acc"] - s["summary"]["variants"]["control"]["question_acc"]) >= 0.50
        for s in report["seeds"]
    )
    expected_gate = dict(
        j167_coverage_and_baseline_match=True,
        invariants_ok=True,
        leakage_and_truncation_ok=True,
        rewritten_ge_90_each_seed=rw_ge_90,
        margin_ge_50pp_over_baseline_each_seed=m_base,
        margin_ge_50pp_over_control_each_seed=m_ctrl,
    )
    assert report["gate"] == dict(expected_gate, passed=all(expected_gate.values()))


def test_replay_and_tamper_rejection():
    report = json.loads(co.RESULT_JSON.read_text())
    j167 = json.loads(co.J167_JSON.read_text())
    _audit(report, j167)
    tampered = json.loads(co.RESULT_JSON.read_text())
    tampered["seeds"][0]["records"][0]["choices"]["rewritten"][0] ^= 1
    with pytest.raises(AssertionError):
        _audit(tampered, j167)
