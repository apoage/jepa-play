"""Independent CPU-only replay and unit tests for J170 margin motion.

Saved replay uses only independent helpers. Synthetic tests also exercise production.
"""
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
J170_JSON = ROOT / "notes" / "results" / "margin-motion.json"
J169_JSON = ROOT / "notes" / "results" / "step-disagreement.json"
J167_JSON = ROOT / "notes" / "results" / "opposite-queries.json"

METHODS = (
    "margin_motion",
    "low_abs_final_margin",
    "high_abs_final_margin",
    "shuffled",
)


def _indep_choice(pair):
    a, b = float(pair[0]), float(pair[1])
    if a > b:
        return 0
    if b > a:
        return 1
    return -1


def _indep_risk(scores_4x2):
    arr = np.asarray(scores_4x2, dtype=np.float64)
    m = [float(arr[k, 0] - arr[k, 1]) for k in range(4)]
    return abs(m[1] - m[0]) + abs(m[2] - m[1]) + abs(m[3] - m[2])


def _indep_final_abs(scores_4x2):
    arr = np.asarray(scores_4x2, dtype=np.float64)
    return abs(float(arr[3, 0] - arr[3, 1]))


def _indep_metrics(gold, c4, fl, jfl):
    n = len(gold)
    ok = c4 == gold
    err = ~ok
    js = err & (~jfl)
    kc = int(ok.sum())
    ke = int(err.sum())
    ef = int((err & fl).sum())
    cf = int((ok & fl).sum())
    fc = int(fl.sum())
    ac = n - fc
    cr = kc - cf
    return {
        "n_questions": n,
        "k4_correct": kc,
        "k4_errors": ke,
        "errors_flagged": ef,
        "silent_errors": ke - ef,
        "correct_flagged": cf,
        "correct_retained": cr,
        "flagged_count": fc,
        "accepted_count": ac,
        "coverage": float(ac / n) if n else None,
        "error_flag_rate": float(ef / ke) if ke else None,
        "correct_retain_rate": float(cr / kc) if kc else None,
        "accepted_accuracy": float(cr / ac) if ac else None,
        "j169_silent_errors_total": int(js.sum()),
        "j169_silent_errors_caught": int((js & fl).sum()),
    }


def _assert_metrics_close(actual, expected):
    assert actual.keys() == expected.keys()
    for k, v in expected.items():
        if isinstance(v, float):
            assert actual[k] == pytest.approx(v, rel=0.0, abs=1e-12), k
        else:
            assert actual[k] == v, k


def _indep_audit(j170, j169, j167):
    assert j170["experiment"] == "J170-margin-motion"
    cfg = j170["config"]
    assert cfg["seeds"] == [0, 1, 2]
    assert cfg["steps"] == [1, 2, 3, 4]
    assert cfg["flag_fraction"] == 0.15
    assert cfg["shuffle_seed"] == 170

    # Coverage and J167 parity
    b169 = {int(b["seed"]): b["records"] for b in j169["seeds"]}
    b167 = {int(b["seed"]): b["records"] for b in j167["seeds"]}
    flat = []
    for seed in (0, 1, 2):
        r169 = b169[seed]
        r167 = b167[seed]
        assert len(r169) == 2 * len(r167)
        for si, rec167 in enumerate(r167):
            for qi in (0, 1):
                rec169 = r169[2 * si + qi]
                assert rec169["scene_index"] == si
                assert rec169["q_index"] == qi
                assert rec169["gold"] == rec167["gold"][qi]
                c4 = _indep_choice(rec169["scores"][3])
                assert rec169["choices"][3] == c4
                assert rec167["choices"]["independent"][qi] == c4
        largest = max(abs(x-y) for i, row in enumerate(r169)
                      for x, y in zip(row["scores"][3], r167[i//2]["scores"][i%2], strict=True))
        assert j170["parity"]["by_seed"][str(seed)] == dict(
            n_questions=len(r169), expected_questions=2*len(r167), coverage_ok=True,
            parity_ok=True, mismatches=0, max_abs_k4_diff=largest)
        flat.extend(r169)

    n = len(flat)
    assert n == 9336
    assert cfg["n_questions"] == n
    budget = math.floor(0.15 * n)
    assert cfg["budget"] == budget

    # Exact selections via independent tie-break
    base = list(range(n))
    random.Random(170).shuffle(base)
    risks = [_indep_risk(r["scores"]) for r in flat]
    fabs = [_indep_final_abs(r["scores"]) for r in flat]

    exp_sel = {
        "margin_motion": sorted(sorted(base, key=lambda i: -risks[i])[:budget]),
        "low_abs_final_margin": sorted(sorted(base, key=lambda i: fabs[i])[:budget]),
        "high_abs_final_margin": sorted(sorted(base, key=lambda i: -fabs[i])[:budget]),
        "shuffled": sorted(base[:budget]),
    }
    for m in METHODS:
        assert j170["selected_indices"][m] == exp_sel[m], f"selection mismatch: {m}"

    # Summaries
    gold = np.array([r["gold"] for r in flat], dtype=np.int32)
    c4 = np.array([r["choices"][3] for r in flat], dtype=np.int32)
    seeds = np.array([r["seed"] for r in flat], dtype=np.int32)
    wordings = np.array([r["wording"] for r in flat], dtype=np.int32)
    jfl = np.array([r["flagged"] for r in flat], dtype=np.bool_)

    masks = {}
    for m in METHODS:
        arr = np.zeros(n, dtype=np.bool_)
        arr[exp_sel[m]] = True
        masks[m] = arr
        _assert_metrics_close(j170["pooled"][m], _indep_metrics(gold, c4, arr, jfl))

    for sl_name, sl_mask in (("wording4", wordings == 4), ("rest", wordings != 4)):
        for m in METHODS:
            _assert_metrics_close(
                j170["pooled_slices"][sl_name][m],
                _indep_metrics(gold[sl_mask], c4[sl_mask], masks[m][sl_mask], jfl[sl_mask]),
            )

    for s in (0, 1, 2):
        sm = seeds == s
        for sl_name, sub_m in (("all", sm), ("wording4", sm & (wordings == 4)), ("rest", sm & (wordings != 4))):
            for m in METHODS:
                _assert_metrics_close(
                    j170["per_seed"][str(s)][sl_name][m],
                    _indep_metrics(gold[sub_m], c4[sub_m], masks[m][sub_m], jfl[sub_m]),
                )

    # Gates
    mm_p = j170["pooled"]["margin_motion"]
    assert j170["gate"]["coverage_complete"] is True
    assert j170["gate"]["parity_ok"] is True
    exp_err_ok = (mm_p["error_flag_rate"] is not None) and (mm_p["error_flag_rate"] >= 0.80)
    exp_ret_ok = all(
        j170["per_seed"][str(s)]["all"]["margin_motion"]["correct_retain_rate"] >= 0.90
        for s in (0, 1, 2)
    )
    exp_gt_base = all(
        mm_p["errors_flagged"] > j170["pooled"][b]["errors_flagged"]
        for b in ("low_abs_final_margin", "high_abs_final_margin", "shuffled")
    )
    assert j170["gate"]["flag_ge_80pct_errors_pooled"] is exp_err_ok
    assert j170["gate"]["retain_ge_90pct_correct_each_seed"] is exp_ret_ok
    assert j170["gate"]["beats_all_three_baselines_pooled"] is exp_gt_base
    assert j170["gate"]["passed"] is (exp_err_ok and exp_ret_ok and exp_gt_base)


def test_independent_saved_replay():
    j170 = json.loads(J170_JSON.read_text(encoding="utf-8"))
    j169 = json.loads(J169_JSON.read_text(encoding="utf-8"))
    j167 = json.loads(J167_JSON.read_text(encoding="utf-8"))
    _indep_audit(j170, j169, j167)


def test_tamper_rejection():
    j170 = json.loads(J170_JSON.read_text(encoding="utf-8"))
    j169 = json.loads(J169_JSON.read_text(encoding="utf-8"))
    j167 = json.loads(J167_JSON.read_text(encoding="utf-8"))

    bad = copy.deepcopy(j170)
    bad["pooled"]["margin_motion"]["errors_flagged"] += 1
    with pytest.raises(AssertionError):
        _indep_audit(bad, j169, j167)

    bad2 = copy.deepcopy(j170)
    bad2["selected_indices"]["margin_motion"][0] ^= 1
    with pytest.raises(AssertionError):
        _indep_audit(bad2, j169, j167)


def test_synthetic_reversal_and_ties():
    # A question whose margin oscillates/reverses has strictly higher risk
    # than a flat margin with the same final margin.
    reversing = [[0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.6, 0.4]]
    flat = [[0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4]]
    assert _indep_risk(reversing) > _indep_risk(flat)
    assert _indep_final_abs(reversing) == pytest.approx(_indep_final_abs(flat))

    # Exact ties broken deterministically by Random(170).shuffle
    order = list(range(5))
    random.Random(170).shuffle(order)
    tied_risks = [1.0] * 5
    ranked = sorted(order, key=lambda i: -tied_risks[i])
    assert ranked == order
    from experiments.margin_motion import margin_motion_risk, select_top_indices

    assert margin_motion_risk(reversing) == pytest.approx(3.8)
    assert margin_motion_risk(flat) == 0
    assert select_top_indices(tied_risks, 2, order) == sorted(order[:2])
