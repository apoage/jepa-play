"""CPU tests for J208-action-question."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_question as j208

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
REPORT_JSON = RESULTS_DIR / "action-question.json"


def _make_pred(rows_best_m0_m1: list[tuple[float, float]]) -> np.ndarray:
    arr = np.full((len(rows_best_m0_m1), 16), 1.0, dtype=np.float64)
    for i, (d0, d1) in enumerate(rows_best_m0_m1):
        arr[i, 0] = d0
        arr[i, 8] = d1
    return arr


def test_branch_move_ties_and_none_supported():
    # Tie in count (both 0 supported) broken by smaller sum of min sq dist
    best_sq = np.array([[0.20, 0.05], [0.20, 0.05]], dtype=np.float64)
    m, cnt, s = j208.choose_branch_move_support(best_sq)
    assert (m, cnt) == (1, 0)
    assert np.isclose(s, 0.10)

    # Exact tie in count AND sum broken by minus (0)
    best_sq_eq = np.array([[0.05, 0.05], [0.05, 0.05]], dtype=np.float64)
    m, cnt, s = j208.choose_branch_move_support(best_sq_eq)
    assert (m, cnt) == (0, 0)
    assert np.isclose(s, 0.10)

    # Both moves viable for both rows -> tie on count=2, broken by sum
    best_sq_both = np.array([[0.005, 0.002], [0.005, 0.002]], dtype=np.float64)
    m, cnt, s = j208.choose_branch_move_support(best_sq_both)
    assert (m, cnt) == (1, 2)
    assert np.isclose(s, 0.004)


def test_all_three_partitions_selected_and_question_tie():
    # Partition 0: (0,1) minus, (2,3) plus
    p0 = _make_pred([(0.0, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 0.0)])
    r0 = j208.choose_question_and_moves_support(p0)
    assert r0["selected_question"] == 0
    assert (r0["move_yes"], r0["move_no"], r0["supported_total"]) == (0, 1, 4)

    # Partition 1: (0,2) minus, (1,3) plus
    p1 = _make_pred([(0.0, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0)])
    r1 = j208.choose_question_and_moves_support(p1)
    assert r1["selected_question"] == 1
    assert (r1["move_yes"], r1["move_no"], r1["supported_total"]) == (0, 1, 4)

    # Partition 2: (0,3) minus, (1,2) plus
    p2 = _make_pred([(0.0, 1.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    r2 = j208.choose_question_and_moves_support(p2)
    assert r2["selected_question"] == 2
    assert (r2["move_yes"], r2["move_no"], r2["supported_total"]) == (0, 1, 4)

    # Question tie: all rows support both moves -> all questions total 4, tie -> q=0
    p_tie = _make_pred([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
    rt = j208.choose_question_and_moves_support(p_tie)
    assert rt["selected_question"] == 0
    assert rt["supported_total"] == 4


def test_cheap_control_nearest_plan_majority():
    # Rows 0,2 nearest move 0; rows 1,3 nearest move 1 -> q=1 wins with total 4
    p = _make_pred([(0.05, 0.50), (0.50, 0.05), (0.05, 0.50), (0.50, 0.05)])
    rc = j208.choose_question_and_moves_cheap(p)
    assert rc["selected_question"] == 1
    assert (rc["move_yes"], rc["move_no"], rc["count_total"]) == (0, 1, 4)


def test_label_isolation_signature():
    import inspect

    sig_prim = inspect.signature(j208.choose_question_and_moves_support)
    assert "pred_sq_4x16" in sig_prim.parameters
    for forbidden in ("true", "label", "row", "seed", "hidden", "reply"):
        assert all(forbidden not in p.lower() for p in sig_prim.parameters)


def test_saved_report_replay_and_mutation_rejection():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    replayed = j208.replay_saved_report(report, RESULTS_DIR)
    assert replayed["overall_pass"] is True

    # Mutate SHA-256
    bad_sha = copy.deepcopy(report)
    bad_sha["inputs"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        j208.replay_saved_report(bad_sha, RESULTS_DIR)

    # Mutate a quartet choice
    bad_q = copy.deepcopy(report)
    bad_q["inputs"][0]["seeds"][0]["quartets"][0]["q"] ^= 1
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j208.replay_saved_report(bad_q, RESULTS_DIR)

    # Mutate a control count
    bad_c = copy.deepcopy(report)
    bad_c["inputs"][1]["seeds"][0]["counts"]["fixed"] += 1
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j208.replay_saved_report(bad_c, RESULTS_DIR)

    # Mutate overall_pass
    bad_p = copy.deepcopy(report)
    bad_p["overall_pass"] = False
    with pytest.raises(ValueError, match="overall_pass mismatch"):
        j208.replay_saved_report(bad_p, RESULTS_DIR)

    # Mutate config (rejected before file access)
    bad_cfg = copy.deepcopy(report)
    bad_cfg["config"]["support_sq_dist"] = 0.02
    with pytest.raises(ValueError, match="config mismatch"):
        j208.replay_saved_report(bad_cfg, Path("/nonexistent"))

    # Duplicate input filename (rejected before file access)
    bad_dup = copy.deepcopy(report)
    bad_dup["inputs"] = [copy.deepcopy(report["inputs"][0]), copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="input_files mismatch"):
        j208.replay_saved_report(bad_dup, Path("/nonexistent"))

    # Omitted input filename (rejected before file access)
    bad_omit = copy.deepcopy(report)
    bad_omit["inputs"] = [copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="expected 2 inputs"):
        j208.replay_saved_report(bad_omit, Path("/nonexistent"))


def test_independent_quartet_replay():
    report = json.loads(REPORT_JSON.read_text())
    for item in report["inputs"]:
        source = json.loads((RESULTS_DIR / item["input_file"]).read_text())
        for seed, saved, raw in zip(range(229, 232), item["seeds"], source["seeds"], strict=True):
            groups = np.random.default_rng(seed*1000+40).permutation(512).reshape(128, 4)
            totals = np.zeros(6, dtype=int)
            for i, (rows, entry) in enumerate(zip(groups, saved["quartets"], strict=True)):
                def minima(matrix):
                    return [[min(matrix[r][:8]), min(matrix[r][8:])] for r in rows]

                pred = minima(raw["arms"]["honest"]["pred_sq_dists"])
                truth = minima(raw["true_sq_dists"])
                vote = [[int(a > b), int(b >= a)] for a, b in pred]

                def branch(costs, idx):
                    return min((sum(costs[j][m] > .01 for j in idx),
                                sum(costs[j][m] for j in idx), m) for m in (0, 1))

                def select(costs):
                    options = []
                    for q in range(3):
                        sides = [[0, q+1], [j for j in (1, 2, 3) if j != q+1]]
                        decisions = [branch(costs, side) for side in sides]
                        moves = [d[2] for d in decisions]
                        hits = sum(truth[j][m] <= .01 for side, m in zip(sides, moves) for j in side)
                        options.append((sum(d[0] for d in decisions), q, moves, hits))
                    return min(options)[1:], options[0][-1], sum(o[-1] for o in options)

                (q, m, v), fixed, uniform = select(pred)
                cq, cm, cv = select(vote)[0]
                oq, om, ov = select(truth)[0]
                offline = branch(pred, range(4))[2]
                off = sum(t[offline] <= .01 for t in truth)
                assert entry == dict(g=i, rows=rows.tolist(), q=q, m=m, v=v, fixed_v=fixed,
                                     uniform_sum=uniform, offline_m=offline, offline_v=off,
                                     cheap_q=cq, cheap_m=cm, cheap_v=cv,
                                     oracle_q=oq, oracle_m=om, oracle_v=ov)
                totals += [v, fixed, uniform, off, cv, ov]
            p, f, u, o, c, best = totals
            assert saved["counts"] == dict(primary=p, fixed=f, uniform_num=u, offline=o, cheap=c, oracle=best)
            assert p >= 384 and p-f >= 26 and 3*p-u >= 77 and p-o >= 52 and best-p <= 25
            assert saved["gates"]["pass"]
