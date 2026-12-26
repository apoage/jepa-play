"""CPU tests for J209-question-ties."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_question as j208
from experiments import question_ties as j209

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
REPORT_JSON = RESULTS_DIR / "question-ties.json"


def _make_pred(rows_best_m0_m1: list[tuple[float, float]]) -> np.ndarray:
    arr = np.full((len(rows_best_m0_m1), 16), 1.0, dtype=np.float64)
    for i, (d0, d1) in enumerate(rows_best_m0_m1):
        arr[i, 0] = d0
        arr[i, 8] = d1
    return arr


def test_synthetic_tie_cases_and_factorial():
    # Equal support count: tie_rule='D' picks smaller dist sum (move 1), 'M' picks minus (move 0)
    sup = np.array([[1, 1], [1, 1]], dtype=np.int32)
    best_sq = np.array([[0.008, 0.002], [0.008, 0.002]], dtype=np.float64)
    assert j209.choose_branch_move(sup, best_sq, "D") == (1, 2)
    assert j209.choose_branch_move(sup, best_sq, "M") == (0, 2)

    # Exact tie in count AND dist sum -> both pick minus (0)
    best_sq_eq = np.array([[0.005, 0.005], [0.005, 0.005]], dtype=np.float64)
    assert j209.choose_branch_move(sup, best_sq_eq, "D") == (0, 2)
    assert j209.choose_branch_move(sup, best_sq_eq, "M") == (0, 2)

    # Factorial: rows 0,1 support both moves (m1 closer), rows 2,3 support only m1.
    # On branch (0,1), S gives count 2 for both m0 and m1 -> tie broken by D (1) vs M (0).
    p = _make_pred([(0.009, 0.001), (0.009, 0.001), (0.50, 0.001), (0.50, 0.001)])
    res = j209.choose_question_and_moves_factorial(p)
    assert res["q"]["S"] == 0
    assert res["q"]["V"] == 0
    assert res["moves"]["S/S/D"] == [1, 1]  # smaller sum wins on branch (0,1)
    assert res["moves"]["S/S/M"] == [0, 1]  # minus wins tie on branch (0,1)


def test_label_isolation_signature():
    sig = inspect.signature(j209.choose_question_and_moves_factorial)
    assert "pred_sq_4x16" in sig.parameters
    for forbidden in ("true", "label", "row", "seed", "hidden", "reply"):
        assert all(forbidden not in p.lower() for p in sig.parameters)


def test_saved_report_replay_and_mutations():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    replayed = j209.replay_saved_report(report, RESULTS_DIR)
    assert replayed["experiment"] == j209.EXPERIMENT_NAME

    # Config mutation rejected before file access
    bad_cfg = copy.deepcopy(report)
    bad_cfg["config"]["support_sq_dist"] = 0.02
    with pytest.raises(ValueError, match="config mismatch"):
        j209.replay_saved_report(bad_cfg, Path("/nonexistent"))

    # Duplicate input filename rejected before file access
    bad_dup = copy.deepcopy(report)
    bad_dup["inputs"] = [copy.deepcopy(report["inputs"][0]), copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="input_files mismatch"):
        j209.replay_saved_report(bad_dup, Path("/nonexistent"))

    # Omitted input rejected before file access
    bad_omit = copy.deepcopy(report)
    bad_omit["inputs"] = [copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="expected 2 inputs"):
        j209.replay_saved_report(bad_omit, Path("/nonexistent"))

    # Hash mutation rejected
    bad_sha = copy.deepcopy(report)
    bad_sha["inputs"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        j209.replay_saved_report(bad_sha, RESULTS_DIR)

    # Overall pass mutation rejected
    bad_pass = copy.deepcopy(report)
    bad_pass["overall_pass"] = not report["overall_pass"]
    with pytest.raises(ValueError, match="overall_pass mismatch"):
        j209.replay_saved_report(bad_pass, RESULTS_DIR)


def test_independent_factorial_replay():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    j208_report = json.loads((RESULTS_DIR / "action-question.json").read_text(encoding="utf-8"))
    j208_by_file = {it["input_file"]: it for it in j208_report["inputs"]}

    overall = True
    for item in report["inputs"]:
        raw_src = json.loads((RESULTS_DIR / item["input_file"]).read_text(encoding="utf-8"))
        j208_item = j208_by_file[item["input_file"]]
        item_pass = True

        for seed, saved, raw, j_saved in zip(
            range(229, 232), item["seeds"], raw_src["seeds"], j208_item["seeds"], strict=True
        ):
            groups = np.random.default_rng(seed * 1000 + 40).permutation(512).reshape(128, 4)
            counts = {k: 0 for k in j209.CELL_KEYS}
            ocounts = {"S": 0, "V": 0}
            disagr = 0
            wl = {f"{b}/{t}": [0, 0, 0, 0] for b, t in j209.BRANCH_POLICIES}
            owl = [0, 0, 0, 0]

            for g, (rows, rec, jrec) in enumerate(
                zip(groups, saved["quartets"], j_saved["quartets"], strict=True)
            ):
                p_mat = raw["arms"]["honest"]["pred_sq_dists"]
                t_mat = raw["true_sq_dists"]
                pred = [[min(p_mat[r][:8]), min(p_mat[r][8:])] for r in rows]
                truth = [[min(t_mat[r][:8]), min(t_mat[r][8:])] for r in rows]
                sup_s = [[int(a <= 0.01), int(b <= 0.01)] for a, b in pred]
                sup_v = [[int(a <= b), int(b < a)] for a, b in pred]
                sup_map = {"S": sup_s, "V": sup_v}

                def pick_branch(sup, idx, tie_d):
                    return min(
                        (
                            -sum(sup[j][m] for j in idx),
                            sum(pred[j][m] for j in idx) if tie_d else 0.0,
                            m,
                        )
                        for m in (0, 1)
                    )[2]

                def pick_q(sup):
                    best = None
                    for q in range(3):
                        s0 = [0, q + 1]
                        s1 = [j for j in (1, 2, 3) if j != q + 1]
                        tot = sum(
                            max(sum(sup[j][m] for j in side) for m in (0, 1))
                            for side in (s0, s1)
                        )
                        cand = (-tot, q)
                        if best is None or cand < best:
                            best = cand
                    return best[1]

                q_s = pick_q(sup_s)
                q_v = pick_q(sup_v)
                q_map = {"S": q_s, "V": q_v}
                if q_s != q_v:
                    disagr += 1

                assert rec["g"] == g
                assert rec["rows"] == rows.tolist()
                assert rec["q"] == q_map

                v_map = {}
                for q_r in ("S", "V"):
                    q = q_map[q_r]
                    sides = [[0, q + 1], [j for j in (1, 2, 3) if j != q + 1]]
                    for b_r in ("S", "V"):
                        for t_r in ("D", "M"):
                            key = f"{q_r}/{b_r}/{t_r}"
                            moves = [pick_branch(sup_map[b_r], s, t_r == "D") for s in sides]
                            v = sum(
                                int(truth[j][m] <= 0.01)
                                for s, m in zip(sides, moves)
                                for j in s
                            )
                            assert rec["m"][key] == moves
                            assert rec["v"][key] == v
                            v_map[key] = v
                            counts[key] += v

                # Check J208 reproduction
                assert v_map["S/S/D"] == jrec["v"]
                assert v_map["V/V/M"] == jrec["cheap_v"]

                for b_r, t_r in j209.BRANCH_POLICIES:
                    bt = f"{b_r}/{t_r}"
                    diff = v_map[f"S/{bt}"] - v_map[f"V/{bt}"]
                    wl[bt][3] += diff
                    wl[bt][0 if diff > 0 else (1 if diff < 0 else 2)] += 1

                o_vals = {}
                for q_r in ("S", "V"):
                    q = q_map[q_r]
                    sides = [[0, q + 1], [j for j in (1, 2, 3) if j != q + 1]]
                    ov = sum(
                        max(sum(int(truth[j][m] <= 0.01) for j in s) for m in (0, 1))
                        for s in sides
                    )
                    assert rec["oracle_v"][q_r] == ov
                    o_vals[q_r] = ov
                    ocounts[q_r] += ov
                odiff = o_vals["S"] - o_vals["V"]
                owl[3] += odiff
                owl[0 if odiff > 0 else (1 if odiff < 0 else 2)] += 1

            assert saved["counts"] == counts
            assert saved["oracle_counts"] == ocounts
            assert saved["question_disagreements"] == disagr
            assert saved["qs_vs_qv_oracle"] == dict(zip(("wins", "losses", "ties", "delta"), owl))
            for bt, vals in wl.items():
                assert saved["qs_vs_qv_by_branch"][bt] == dict(zip(("wins", "losses", "ties", "delta"), vals))

            seed_pass = wl["S/D"][3] >= 6 and owl[3] >= 6
            assert saved["gates"]["pass"] is seed_pass
            item_pass = item_pass and seed_pass

        assert item["pass"] is item_pass
        overall = overall and item_pass

    assert report["overall_pass"] is overall
