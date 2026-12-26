"""CPU tests for J210-question-budget."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_question as j208
from experiments import question_budget as j210

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
REPORT_JSON = RESULTS_DIR / "question-budget.json"


def _make_pred(rows_best_m0_m1: list[tuple[float, float]]) -> np.ndarray:
    arr = np.full((len(rows_best_m0_m1), 16), 1.0, dtype=np.float64)
    for i, (d0, d1) in enumerate(rows_best_m0_m1):
        arr[i, 0] = d0
        arr[i, 8] = d1
    return arr


def test_allocation_weights_ties_and_budget_boundaries():
    # Budget 0 and budget n
    scores = np.array([3.0, 2.0, 2.0, 1.0])
    w0, m0 = j210.allocation_weights(scores, budget=0)
    assert np.all(w0 == 0.0) and m0["n_above"] == 0 and m0["n_tie"] == 0
    wn, mn = j210.allocation_weights(scores, budget=4)
    assert np.all(wn == 1.0) and mn["n_above"] == 4

    # Partial tie block: budget=2 -> 1 above (3.0), 2 tied (2.0) share remaining 1
    w2, m2 = j210.allocation_weights(scores, budget=2)
    assert np.allclose(w2, [1.0, 0.5, 0.5, 0.0])
    assert m2 == {"cutoff": 2.0, "n_above": 1, "n_tie": 2, "n_below": 1, "tie_prob": 0.5}
    assert np.isclose(np.sum(w2), 2.0)

    # All tied: budget=2 of 4 -> 0.5 each
    wt, mt = j210.allocation_weights(np.array([1.0, 1.0, 1.0, 1.0]), budget=2)
    assert np.allclose(wt, 0.5)
    assert mt["n_tie"] == 4 and mt["tie_prob"] == 0.5

    # Out-of-range budget and non-finite scores
    with pytest.raises(ValueError):
        j210.allocation_weights(scores, budget=5)
    with pytest.raises(ValueError):
        j210.allocation_weights(np.array([1.0, np.nan, 0.0]), budget=1)


def test_input_isolation_signatures_and_scores():
    for fn in (j210.score_group_primary, j210.score_group_cheap, j210.score_group_residual):
        sig = inspect.signature(fn)
        assert "pred_sq_4x16" in sig.parameters
        for forbidden in ("true", "label", "row", "seed", "hidden", "reply", "outcome"):
            assert all(forbidden not in p.lower() for p in sig.parameters)

    # 2 rows minus, 2 rows plus: primary gain = 4 - 2 = 2, cheap disagreement = 2
    p_split = _make_pred([(0.0, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 0.0)])
    assert j210.score_group_primary(p_split) == 2
    assert j210.score_group_cheap(p_split) == 2
    assert np.isclose(j210.score_group_residual(p_split), 0.0)

    # Residual uses max across rows of min predicted sq dist
    p_res = _make_pred([(0.02, 0.50), (0.01, 0.50), (0.20, 0.15), (0.05, 0.50)])
    assert np.isclose(j210.score_group_residual(p_res), 0.15)


def test_saved_report_replay_and_mutation_rejection():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    replayed = j210.replay_saved_report(report, RESULTS_DIR)
    assert replayed["overall_pass"] is True
    assert replayed["beyond_cheap"] is False

    bad_j208 = copy.deepcopy(report)
    bad_j208["j208_report_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="j208_report_sha256 mismatch"):
        j210.replay_saved_report(bad_j208, RESULTS_DIR)

    bad_sha = copy.deepcopy(report)
    bad_sha["inputs"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        j210.replay_saved_report(bad_sha, RESULTS_DIR)

    bad_w = copy.deepcopy(report)
    bad_w["inputs"][0]["seeds"][0]["groups"][0]["weights"]["primary"] += 0.01
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j210.replay_saved_report(bad_w, RESULTS_DIR)

    bad_c = copy.deepcopy(report)
    bad_c["inputs"][1]["seeds"][0]["expected_counts"]["primary"] += 1.0
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j210.replay_saved_report(bad_c, RESULTS_DIR)

    bad_p = copy.deepcopy(report)
    bad_p["overall_pass"] = False
    with pytest.raises(ValueError, match="overall_pass mismatch"):
        j210.replay_saved_report(bad_p, RESULTS_DIR)

    bad_b = copy.deepcopy(report)
    bad_b["beyond_cheap"] = True
    with pytest.raises(ValueError, match="beyond_cheap mismatch"):
        j210.replay_saved_report(bad_b, RESULTS_DIR)

    bad_cfg = copy.deepcopy(report)
    bad_cfg["config"]["budget"] = 32
    with pytest.raises(ValueError, match="config mismatch"):
        j210.replay_saved_report(bad_cfg, Path("/nonexistent"))

    bad_dup = copy.deepcopy(report)
    bad_dup["inputs"] = [copy.deepcopy(report["inputs"][0]), copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="input_files mismatch"):
        j210.replay_saved_report(bad_dup, Path("/nonexistent"))

    bad_omit = copy.deepcopy(report)
    bad_omit["inputs"] = [copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="expected 2 inputs"):
        j210.replay_saved_report(bad_omit, Path("/nonexistent"))


def test_independent_budget_replay():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    j208_report = json.loads((RESULTS_DIR / "action-question.json").read_text(encoding="utf-8"))
    j208_by_file = {item["input_file"]: item for item in j208_report["inputs"]}

    def _tie_weights(vals: list[float], budget: int = 64) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        cut = np.sort(arr)[::-1][budget - 1]
        above = arr > cut
        tie = arr == cut
        w = np.zeros_like(arr)
        w[above] = 1.0
        w[tie] = (budget - int(np.sum(above))) / int(np.sum(tie))
        return w

    for item in report["inputs"]:
        source = json.loads((RESULTS_DIR / item["input_file"]).read_text(encoding="utf-8"))
        j_item = j208_by_file[item["input_file"]]
        for seed, saved, raw, js in zip(
            range(229, 232), item["seeds"], source["seeds"], j_item["seeds"], strict=True
        ):
            groups = np.random.default_rng(seed * 1000 + 40).permutation(512).reshape(128, 4)
            pred_all = np.asarray(raw["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
            s_prim, s_cheap, s_res, s_orac, ask_v, off_v = [], [], [], [], [], []
            for g_idx, (rows, jq) in enumerate(zip(groups, js["quartets"], strict=True)):
                pq = pred_all[rows]
                assert jq["rows"] == rows.tolist()
                viable = (pq.reshape(4, 2, 8) <= .01).any(axis=2)
                # All three splits and both possible moves for each reply.
                best = max(sum(int(viable[i, yes if i in (0, k) else no])
                               for i in range(4))
                           for k in (1, 2, 3) for yes in (0, 1) for no in (0, 1))
                s_prim.append(best - int(viable.sum(axis=0).max()))
                assert saved["groups"][g_idx]["scores"]["primary"] == s_prim[-1]
                nearest = np.argmin(pq, axis=1)
                n_plus = int(np.sum(nearest >= 8))
                s_cheap.append(min(n_plus, 4 - n_plus))
                s_res.append(float(np.max(np.min(pq, axis=1))))
                ask_v.append(int(jq["v"]))
                off_v.append(int(jq["offline_v"]))
                s_orac.append(int(jq["v"] - jq["offline_v"]))

            ask_arr = np.asarray(ask_v, dtype=np.float64)
            off_arr = np.asarray(off_v, dtype=np.float64)
            ws = {
                "primary": _tie_weights(s_prim),
                "cheap": _tie_weights(s_cheap),
                "residual": _tie_weights(s_res),
                "uniform": np.full(128, 0.5),
                "oracle": _tie_weights(s_orac),
            }
            for arm, w in ws.items():
                assert np.isclose(np.sum(w), 64.0, atol=1e-12)
                exp = float(np.sum(w * ask_arr + (1.0 - w) * off_arr))
                assert abs(saved["expected_counts"][arm] - exp) < 1e-10
                assert abs(saved["rates"][arm] - exp / 512) < 1e-12
                saved_w = [g["weights"][arm] for g in saved["groups"]]
                assert np.allclose(saved_w, w, atol=1e-12)

            assert saved["expected_counts"]["always_ask"] == float(js["counts"]["primary"])
            assert saved["expected_counts"]["offline"] == float(js["counts"]["offline"])
            r = saved["rates"]
            assert r["primary"] - r["uniform"] >= 0.05
            assert r["primary"] - r["offline"] >= 0.10
            assert r["oracle"] - r["primary"] <= 0.02
            assert saved["gates"]["pass"] is True
            assert saved["gates"]["beyond_cheap"] == (r["primary"] - r["cheap"] >= .01)
        assert item["beyond_cheap"] == all(s["gates"]["beyond_cheap"] for s in item["seeds"])
    assert report["beyond_cheap"] is False
