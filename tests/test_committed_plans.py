"""CPU tests for J211-committed-plans."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import committed_plans as j211
from experiments import reply_check as j204

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
REPORT_JSON = RESULTS_DIR / "committed-plans.json"


def _make_pred_plans(rows_plans: list[dict[int, float]], default: float = 1.0) -> np.ndarray:
    arr = np.full((len(rows_plans), 16), default, dtype=np.float64)
    for i, mapping in enumerate(rows_plans):
        for p, d in mapping.items():
            arr[i, p] = d
    return arr


def test_branch_plan_ties_and_none_supported():
    # Tie in count (both 0 supported) broken by smaller sum of sq dist
    sq = np.full((2, 16), 0.50, dtype=np.float64)
    sq[:, 3] = 0.20
    sq[:, 7] = 0.05
    p, cnt, s = j211.choose_branch_plan_support(sq)
    assert (p, cnt) == (7, 0)
    assert np.isclose(s, 0.10)

    # Exact tie in count AND sum broken by smallest plan ID
    sq_eq = np.full((2, 16), 0.50, dtype=np.float64)
    sq_eq[:, 4] = 0.05
    sq_eq[:, 9] = 0.05
    p, cnt, s = j211.choose_branch_plan_support(sq_eq)
    assert (p, cnt) == (4, 0)
    assert np.isclose(s, 0.10)

    # Multiple plans supported for both rows -> tie on count=2, broken by sum
    sq_both = np.full((2, 16), 0.50, dtype=np.float64)
    sq_both[:, 2] = 0.005
    sq_both[:, 11] = 0.002
    p, cnt, s = j211.choose_branch_plan_support(sq_both)
    assert (p, cnt) == (11, 2)
    assert np.isclose(s, 0.004)


def test_all_three_partitions_selected_and_question_tie():
    # Partition 0: (0,1) plan 2, (2,3) plan 10
    p0 = _make_pred_plans([{2: 0.0}, {2: 0.0}, {10: 0.0}, {10: 0.0}])
    r0 = j211.choose_question_and_plans_support(p0)
    assert r0["selected_question"] == 0
    assert (r0["plan_yes"], r0["plan_no"], r0["supported_total"]) == (2, 10, 4)

    # Partition 1: (0,2) plan 2, (1,3) plan 10
    p1 = _make_pred_plans([{2: 0.0}, {10: 0.0}, {2: 0.0}, {10: 0.0}])
    r1 = j211.choose_question_and_plans_support(p1)
    assert r1["selected_question"] == 1
    assert (r1["plan_yes"], r1["plan_no"], r1["supported_total"]) == (2, 10, 4)

    # Partition 2: (0,3) plan 2, (1,2) plan 10
    p2 = _make_pred_plans([{2: 0.0}, {10: 0.0}, {10: 0.0}, {2: 0.0}])
    r2 = j211.choose_question_and_plans_support(p2)
    assert r2["selected_question"] == 2
    assert (r2["plan_yes"], r2["plan_no"], r2["supported_total"]) == (2, 10, 4)

    # Question tie: all rows support plan 0 -> all questions total 4, tie -> q=0
    p_tie = _make_pred_plans([{0: 0.0}, {0: 0.0}, {0: 0.0}, {0: 0.0}])
    rt = j211.choose_question_and_plans_support(p_tie)
    assert rt["selected_question"] == 0
    assert rt["supported_total"] == 4


def test_cheap_control_nearest_plan_id_majority():
    # Rows 0,2 nearest plan 5; rows 1,3 nearest plan 12 -> q=1 wins with vote_total=4
    p = _make_pred_plans([{5: 0.05}, {12: 0.05}, {5: 0.05}, {12: 0.05}])
    rc = j211.choose_question_cheap_nearest_plan(p)
    assert rc["selected_question"] == 1
    assert (rc["plan_yes"], rc["plan_no"], rc["vote_total"]) == (5, 12, 4)


def test_label_isolation_signature():
    sig_prim = inspect.signature(j211.choose_question_and_plans_support)
    assert "pred_sq_4x16" in sig_prim.parameters
    for forbidden in ("true", "label", "row", "seed", "hidden", "reply", "j208"):
        assert all(forbidden not in p.lower() for p in sig_prim.parameters)


def test_saved_report_replay_and_mutation_rejection():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    replayed = j211.replay_saved_report(report, RESULTS_DIR)
    assert replayed["overall_pass"] is True

    bad_j208_sha = copy.deepcopy(report)
    bad_j208_sha["j208_report_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="j208_report_sha256 mismatch"):
        j211.replay_saved_report(bad_j208_sha, RESULTS_DIR)

    bad_sha = copy.deepcopy(report)
    bad_sha["inputs"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        j211.replay_saved_report(bad_sha, RESULTS_DIR)

    bad_q = copy.deepcopy(report)
    bad_q["inputs"][0]["seeds"][0]["quartets"][0]["q"] ^= 1
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j211.replay_saved_report(bad_q, RESULTS_DIR)

    bad_c = copy.deepcopy(report)
    bad_c["inputs"][1]["seeds"][0]["counts"]["fixed"] += 1
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j211.replay_saved_report(bad_c, RESULTS_DIR)

    bad_p = copy.deepcopy(report)
    bad_p["overall_pass"] = False
    with pytest.raises(ValueError, match="overall_pass mismatch"):
        j211.replay_saved_report(bad_p, RESULTS_DIR)

    bad_cfg = copy.deepcopy(report)
    bad_cfg["config"]["support_sq_dist"] = 0.02
    with pytest.raises(ValueError, match="config mismatch"):
        j211.replay_saved_report(bad_cfg, Path("/nonexistent"))

    bad_dup = copy.deepcopy(report)
    bad_dup["inputs"] = [copy.deepcopy(report["inputs"][0]), copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="input_files mismatch"):
        j211.replay_saved_report(bad_dup, Path("/nonexistent"))

    bad_omit = copy.deepcopy(report)
    bad_omit["inputs"] = [copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="expected 2 inputs"):
        j211.replay_saved_report(bad_omit, Path("/nonexistent"))


def test_independent_quartet_replay():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    for item in report["inputs"]:
        source = json.loads((RESULTS_DIR / item["input_file"]).read_text(encoding="utf-8"))
        for seed, saved, raw in zip(range(229, 232), item["seeds"], source["seeds"], strict=True):
            groups = np.random.default_rng(seed * 1000 + 40).permutation(512).reshape(128, 4)
            totals = np.zeros(7, dtype=int)
            pred_all = np.asarray(raw["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
            true_all = np.asarray(raw["true_sq_dists"], dtype=np.float64)
            for i, (rows, entry) in enumerate(zip(groups, saved["quartets"], strict=True)):
                pred = pred_all[rows]
                truth = true_all[rows]

                def branch(costs: np.ndarray, idx: list[int] | range):
                    return min(
                        (int(np.sum(costs[idx, p] > 0.01)), float(np.sum(costs[idx, p])), p)
                        for p in range(16)
                    )

                def select(costs: np.ndarray):
                    options = []
                    for q in range(3):
                        sides = [[0, q + 1], [j for j in (1, 2, 3) if j != q + 1]]
                        decs = [branch(costs, side) for side in sides]
                        plans = [d[2] for d in decs]
                        hits = sum(
                            int(truth[j, p] <= 0.01)
                            for side, p in zip(sides, plans)
                            for j in side
                        )
                        options.append((sum(d[0] for d in decs), q, plans, hits))
                    return min(options)[1:], options[0], sum(o[-1] for o in options)

                (q, p_pair, v), opt0, uniform = select(pred)
                # Cheap: majority vote for nearest plan ID per branch
                nearest = np.argmin(pred, axis=1)
                cheap_opts = []
                for q_c in range(3):
                    sides = [[0, q_c + 1], [j for j in (1, 2, 3) if j != q_c + 1]]
                    votes = sum(int(np.max(np.unique(nearest[side], return_counts=True)[1])) for side in sides)
                    plans = [branch(pred, side)[2] for side in sides]
                    hits = sum(
                        int(truth[j, p_id] <= 0.01)
                        for side, p_id in zip(sides, plans)
                        for j in side
                    )
                    cheap_opts.append((-votes, q_c, plans, hits))
                _nv, cq, cp, cv = min(cheap_opts)

                # J208 first-action q
                pred_min = np.stack([np.min(pred[:, :8], axis=1), np.min(pred[:, 8:], axis=1)], axis=1)
                j208_opts = []
                for q_j in range(3):
                    sides = [[0, q_j + 1], [j for j in (1, 2, 3) if j != q_j + 1]]
                    miss = sum(
                        min((int(np.sum(pred_min[side, m] > 0.01)), float(np.sum(pred_min[side, m])), m) for m in (0, 1))[0]
                        for side in sides
                    )
                    j208_opts.append((miss, q_j))
                jq = min(j208_opts)[1]
                j_sides = [[0, jq + 1], [j for j in (1, 2, 3) if j != jq + 1]]
                jp = [branch(pred, side)[2] for side in j_sides]
                jv = sum(int(truth[j, p_id] <= 0.01) for side, p_id in zip(j_sides, jp) for j in side)

                oq, op, ov = select(truth)[0]
                offline_p = branch(pred, range(4))[2]
                off_v = int(np.sum(truth[:, offline_p] <= 0.01))

                assert entry == dict(
                    g=i,
                    rows=rows.tolist(),
                    q=q,
                    p=p_pair,
                    v=v,
                    j208_q=jq,
                    j208_p=jp,
                    j208_v=jv,
                    fixed_p=opt0[2],
                    fixed_v=opt0[3],
                    uniform_sum=uniform,
                    offline_p=offline_p,
                    offline_v=off_v,
                    cheap_q=cq,
                    cheap_p=cp,
                    cheap_v=cv,
                    oracle_q=oq,
                    oracle_p=op,
                    oracle_v=ov,
                )
                totals += [v, jv, opt0[3], uniform, off_v, cv, ov]

            p_c, j_c, f_c, u_c, o_c, c_c, best_c = totals
            assert saved["counts"] == dict(
                primary=p_c,
                j208_q=j_c,
                fixed=f_c,
                uniform_num=u_c,
                offline=o_c,
                cheap=c_c,
                oracle=best_c,
            )
            r = saved["rates"]
            assert r["primary"] >= 0.50
            assert r["primary"] - r["j208_q"] >= 0.02
            assert r["primary"] - r["uniform"] >= 0.02
            assert r["primary"] - r["offline"] >= 0.10
            assert r["oracle"] - r["primary"] <= 0.03
            assert saved["gates"]["pass"] is True


def test_independent_j204_simulator_replay():
    # Compute chord distances before the orthonormal projection.
    for fname in j211.INPUT_FILES:
        payload = json.loads((RESULTS_DIR / fname).read_text(encoding="utf-8"))
        summary = j204.evaluate_payload(payload)
        assert summary == payload["summary"]

        for seed, rec in zip((229, 230, 231), payload["seeds"], strict=True):
            rng = np.random.default_rng(seed * 1000 + 3)
            x, y = rng.uniform(0, 2*np.pi, size=(2, 512, 1))
            hidden = np.repeat(np.arange(16), 32)
            rng.shuffle(hidden)
            np.testing.assert_array_equal(hidden, rec["hidden_plans"])
            for bit in (8, 4, 2, 1):
                a = np.where(np.arange(16) & bit, 1, -1).astype(np.float32)
                x, y = (x + .65 + .35*np.sin(y) + .4*a,
                        y + .45 + .30*np.cos(x) - .3*a)
            def chord_sq(theta):
                offset = theta - theta[np.arange(512), hidden][:, None]
                return 4*np.sin(offset/2)**2

            expected = chord_sq(x) + chord_sq(y)
            saved = np.asarray(rec["true_sq_dists"])
            np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(saved <= .01, expected <= .01)
