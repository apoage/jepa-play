"""CPU-only unit tests for J169 step disagreement (no .data or checkpoints)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import opposite_queries as oq
from experiments import step_disagreement as sd
from jepa_play.cards.ladder import make_ladder


def test_synthetic_ties_and_disagreement():
    # All agree, no ties -> not flagged
    agree = [[0.8, 0.2], [0.7, 0.3], [0.9, 0.1], [0.6, 0.4]]
    choices, flagged = sd.decide_question_from_step_scores(agree)
    assert choices == [0, 0, 0, 0]
    assert flagged is False

    # K=1 disagrees with K=4 -> flagged
    disagree_k1 = [[0.2, 0.8], [0.7, 0.3], [0.9, 0.1], [0.6, 0.4]]
    choices, flagged = sd.decide_question_from_step_scores(disagree_k1)
    assert choices == [1, 0, 0, 0]
    assert flagged is True

    # K=3 tie -> flagged
    tie_k3 = [[0.8, 0.2], [0.7, 0.3], [0.5, 0.5], [0.6, 0.4]]
    choices, flagged = sd.decide_question_from_step_scores(tie_k3)
    assert choices == [0, 0, -1, 0]
    assert flagged is True

    # K=4 tie -> flagged
    tie_k4 = [[0.8, 0.2], [0.7, 0.3], [0.9, 0.1], [0.5, 0.5]]
    choices, flagged = sd.decide_question_from_step_scores(tie_k4)
    assert choices == [0, 0, 0, -1]
    assert flagged is True


def _indep_metrics(records, flag_key=None):
    n = len(records)
    gold = np.array([r["gold"] for r in records], dtype=np.int32)
    c4 = np.array([r["choices"][3] for r in records], dtype=np.int32)
    if flag_key is None:
        fl = np.zeros(n, dtype=bool)
    else:
        fl = np.array([r[flag_key] for r in records], dtype=bool)
    ok = c4 == gold
    err = ~ok
    k4_correct = int(ok.sum())
    k4_errors = int(err.sum())
    errors_flagged = int((err & fl).sum())
    correct_flagged = int((ok & fl).sum())
    flagged_count = int(fl.sum())
    accepted_count = n - flagged_count
    correct_retained = k4_correct - correct_flagged
    return {
        "n_questions": n,
        "k4_correct": k4_correct,
        "k4_errors": k4_errors,
        "errors_flagged": errors_flagged,
        "silent_errors": k4_errors - errors_flagged,
        "correct_flagged": correct_flagged,
        "correct_retained": correct_retained,
        "flagged_count": flagged_count,
        "accepted_count": accepted_count,
        "coverage": float(accepted_count / n) if n else None,
        "error_flag_rate": float(errors_flagged / k4_errors) if k4_errors else None,
        "correct_retain_rate": float(correct_retained / k4_correct) if k4_correct else None,
        "accepted_accuracy": float(correct_retained / accepted_count) if accepted_count else None,
    }


def _indep_summary(records):
    n = len(records)
    step_accs = {}
    for ki, k in enumerate((1, 2, 3, 4)):
        corr = sum(1 for r in records if r["choices"][ki] == r["gold"])
        step_accs[str(k)] = {
            "correct": corr,
            "total": n,
            "acc": float(corr / n) if n else None,
        }
    return {
        "n_questions": n,
        "step_accuracies": step_accs,
        "methods": {
            "primary": _indep_metrics(records, "flagged"),
            "always_accept": _indep_metrics(records, None),
            "matched_margin": _indep_metrics(records, "matched_margin_flagged"),
        },
    }


def _audit(report, j167_report):
    assert report["experiment"] == "J169-step-disagreement"
    assert report["config"] == {
        "arm": "infonce",
        "steps": [1, 2, 3, 4],
        "seeds": [0, 1, 2],
        "length": 72,
        "chunk_size": 256,
        "precision": "float32_similarities_scored_in_float64",
    }
    assert report["total_core_calls"] == 39

    j167_map = {s["seed"]: s for s in j167_report["seeds"]}
    pooled_records = []
    all_parity = True
    all_leakage = True
    retain_each_seed = True

    for seed, sres in zip((0, 1, 2), report["seeds"], strict=True):
        assert sres["seed"] == seed
        cards = [c for c in make_ladder(seed) if c["level"] == 2]
        train = [c for c in cards if c["split"] == "train"]
        seen = {w for c in train for w in c["wordings"]}
        held = {w for c in cards if c["split"] == "test_wording" for w in c["wordings"]}
        facts = {
            c["recipe"][0][0]
            for c in cards
            if c["split"] == "test_combination" and c["held_out"] == "pair"
        }
        assert not seen & held
        assert not {frozenset(f[::2]) for f in facts} & {
            frozenset(c["recipe"][0][0][::2]) for c in train
        }
        lk = sres["leakage"]
        assert lk["wordings_disjoint"] is True
        assert lk["held_pairs_in_l2_train"] == 0
        assert lk["train_text_matches"] == 0
        assert lk["truncated_tokens"] == 0
        all_leakage = all_leakage and lk["wordings_disjoint"]

        rows = sres["records"]
        ref_rows = j167_map[seed]["records"]
        assert len(rows) == 2 * len(ref_rows)
        assert sres["core_calls"] == (len(rows) + 255) // 256
        assert sres["extra_score_evals"] == len(rows) * 6

        for i, r in enumerate(rows):
            sc_idx = i // 2
            q_idx = i % 2
            ref = ref_rows[sc_idx]
            assert r["seed"] == seed
            assert r["scene_index"] == sc_idx
            assert r["q_index"] == q_idx
            assert r["pair"] == ref["pair"]
            assert r["wording"] == ref["wording"]
            assert r["surface_order"] == ref["surface_order"]
            assert r["axis"] == ref["axis"]
            assert r["gold"] == ref["gold"][q_idx]

            scores = np.asarray(r["scores"], dtype=np.float64)
            assert scores.shape == (4, 2)
            assert np.all(np.abs(scores) <= 1.00001)
            assert np.array_equal(scores, scores.astype(np.float32))

            ch = []
            for k in range(4):
                if scores[k, 0] > scores[k, 1]:
                    ch.append(0)
                elif scores[k, 1] > scores[k, 0]:
                    ch.append(1)
                else:
                    ch.append(-1)
            assert r["choices"] == ch
            exp_flag = any(c == -1 for c in ch) or any(c != ch[3] for c in ch[:3])
            assert r["flagged"] is exp_flag

            # J167 independent K4 choice parity
            if ch[3] != ref["choices"]["independent"][q_idx]:
                all_parity = False
                raise AssertionError(f"Parity mismatch seed={seed} i={i}")

        # Matched margin control check
        target_m = sum(1 for r in rows if r["flagged"])
        margins = [abs(float(r["scores"][3][0]) - float(r["scores"][3][1])) for r in rows]
        order = np.argsort(np.asarray(margins, dtype=np.float64), kind="stable")
        exp_mm = [False] * len(rows)
        for idx in order[:target_m]:
            exp_mm[int(idx)] = True
        assert [r["matched_margin_flagged"] for r in rows] == exp_mm

        assert sres["parity_ok"] is True
        exp_sum = _indep_summary(rows)
        assert sres["summary"] == exp_sum
        assert sres["slices"]["wording_4"] == _indep_summary([r for r in rows if r["wording"] == 4])
        assert sres["slices"]["other_wordings"] == _indep_summary([r for r in rows if r["wording"] != 4])

        sp = exp_sum["methods"]["primary"]
        if not (sp["k4_correct"] > 0 and sp["correct_retained"] / sp["k4_correct"] >= 0.90):
            retain_each_seed = False

        pooled_records.extend(rows)

    assert len(pooled_records) == 9336
    exp_pooled = _indep_summary(pooled_records)
    assert report["pooled"] == exp_pooled
    assert report["pooled_slices"]["wording_4"] == _indep_summary(
        [r for r in pooled_records if r["wording"] == 4]
    )
    assert report["pooled_slices"]["other_wordings"] == _indep_summary(
        [r for r in pooled_records if r["wording"] != 4]
    )

    p = exp_pooled["methods"]["primary"]
    m = exp_pooled["methods"]["matched_margin"]
    exp_gate = {
        "coverage_complete": len(pooled_records) == 9336,
        "parity_ok": all_parity,
        "leakage_ok": all_leakage,
        "flag_ge_80pct_errors_pooled": p["k4_errors"] > 0 and p["errors_flagged"] / p["k4_errors"] >= 0.80,
        "retain_ge_90pct_correct_each_seed": retain_each_seed,
        "flag_gt_matched_margin_errors_pooled": p["errors_flagged"] > m["errors_flagged"],
    }
    exp_gate["passed"] = all(exp_gate.values())
    assert report["gate"] == exp_gate


def test_replay_and_tamper_rejection():
    report = json.loads(sd.RESULT_JSON.read_text())
    j167_report = json.loads(oq.RESULT_JSON.read_text())
    _audit(report, j167_report)

    tampered = json.loads(sd.RESULT_JSON.read_text())
    tampered["seeds"][0]["records"][0]["flagged"] = not tampered["seeds"][0]["records"][0]["flagged"]
    with pytest.raises(AssertionError):
        _audit(tampered, j167_report)
