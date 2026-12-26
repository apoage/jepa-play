"""CPU tests for J212-second-bit."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import second_bit as j212

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
REPORT_JSON = RESULTS_DIR / "second-bit.json"


def test_boundaries_and_ties():
    # Exact boundary: both rows == 0.01 -> stop
    pair = np.full((2, 16), 0.50, dtype=np.float64)
    pair[0, 5] = 0.01
    pair[1, 5] = 0.01
    dec = j212.decide_pair_primary(pair, branch_plan=5)
    assert dec["stop"] is True
    assert dec["stop_plan"] == 5
    assert dec["branch_supported"] == [True, True]

    # One row slightly above 0.01 -> do not stop
    pair_above = pair.copy()
    pair_above[1, 5] = 0.0100001
    dec_above = j212.decide_pair_primary(pair_above, branch_plan=5)
    assert dec_above["stop"] is False
    assert dec_above["branch_supported"] == [True, False]

    # Ties in argmin break to smallest plan ID
    pair_tie = np.full((2, 16), 0.50, dtype=np.float64)
    pair_tie[0, 9] = 0.005
    pair_tie[0, 3] = 0.005
    pair_tie[1, 12] = 0.002
    pair_tie[1, 4] = 0.002
    dec_tie = j212.decide_pair_primary(pair_tie, branch_plan=3)
    assert dec_tie["second_bit_plans"] == [3, 4]

    cheap_tie = j212.decide_pair_cheap(pair_tie, branch_plan=3)
    assert cheap_tie["stop"] is False
    assert cheap_tie["second_bit_plans"] == [3, 4]

    # Cheap stops iff nearest plan IDs agree (even if branch_plan not <= 0.01)
    pair_cheap = np.full((2, 16), 0.50, dtype=np.float64)
    pair_cheap[0, 7] = 0.20
    pair_cheap[1, 7] = 0.20
    assert j212.decide_pair_cheap(pair_cheap, branch_plan=7)["stop"] is True
    assert j212.decide_pair_primary(pair_cheap, branch_plan=7)["stop"] is False


def test_no_premature_second_reply_or_truth_access():
    sig = inspect.signature(j212.decide_pair_primary)
    assert "pred_sq_2x16" in sig.parameters
    for forbidden in ("true", "label", "row", "seed", "hidden", "reply", "second"):
        assert all(forbidden not in p.lower() for p in sig.parameters)

    from unittest.mock import Mock
    pair = np.full((2, 16), 0.40, dtype=np.float64)
    pair[0, 2] = 0.001
    pair[1, 2] = 0.002
    dec = j212.decide_pair_primary(pair, branch_plan=2)
    assert dec["stop"] is True
    assert dec["second_bit_plans"] == [2, 2]
    read = Mock(return_value=1)
    assert j212.execute_decision(dec, read) == 2
    read.assert_not_called()
    pair[1, 2], pair[1, 9] = .2, .001
    ask = j212.decide_pair_primary(pair, branch_plan=2)
    read.assert_not_called()
    pair[:] = 0
    assert j212.execute_decision(ask, read) == 9
    read.assert_called_once_with()


def test_saved_report_replay_and_mutation_rejection():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    replayed = j212.replay_saved_report(report, RESULTS_DIR)
    assert replayed["experiment"] == j212.EXPERIMENT_NAME

    bad_j211_sha = copy.deepcopy(report)
    bad_j211_sha["j211_report_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="j211_report_sha256 mismatch"):
        j212.replay_saved_report(bad_j211_sha, RESULTS_DIR)

    bad_sha = copy.deepcopy(report)
    bad_sha["inputs"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        j212.replay_saved_report(bad_sha, RESULTS_DIR)

    bad_stop = copy.deepcopy(report)
    bad_stop["inputs"][0]["seeds"][0]["pairs"][0]["stop"] ^= 1
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j212.replay_saved_report(bad_stop, RESULTS_DIR)

    bad_count = copy.deepcopy(report)
    bad_count["inputs"][1]["seeds"][0]["counts"]["always_two"] += 1
    with pytest.raises(ValueError, match="replayed report mismatch"):
        j212.replay_saved_report(bad_count, RESULTS_DIR)

    bad_useful = copy.deepcopy(report)
    bad_useful["overall_useful_pass"] = not bad_useful["overall_useful_pass"]
    with pytest.raises(ValueError, match="overall_useful_pass mismatch"):
        j212.replay_saved_report(bad_useful, RESULTS_DIR)

    bad_cfg = copy.deepcopy(report)
    bad_cfg["config"]["support_sq_dist"] = 0.02
    with pytest.raises(ValueError, match="config mismatch"):
        j212.replay_saved_report(bad_cfg, Path("/nonexistent"))

    bad_omit = copy.deepcopy(report)
    bad_omit["inputs"] = [copy.deepcopy(report["inputs"][0])]
    with pytest.raises(ValueError, match="expected 2 inputs"):
        j212.replay_saved_report(bad_omit, Path("/nonexistent"))


def test_independent_pair_replay():
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    for item in report["inputs"]:
        source = json.loads((RESULTS_DIR / item["input_file"]).read_text(encoding="utf-8"))
        for seed, saved, raw in zip(range(229, 232), item["seeds"], source["seeds"], strict=True):
            groups = np.random.default_rng(seed * 1000 + 40).permutation(512).reshape(128, 4)
            pred_all = np.asarray(raw["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
            true_all = np.asarray(raw["true_sq_dists"], dtype=np.float64)

            c_prim = c_stop = c_ask = c_cheap = 0
            sk_prim = sk_cheap = 0
            assert [(e["g"], e["b"]) for e in saved["pairs"]] == [
                (g, b) for g in range(128) for b in (0, 1)]
            for entry in saved["pairs"]:
                g_idx = entry["g"]
                b_idx = entry["b"]
                q = entry["q"]
                rows = groups[g_idx]
                sides = [[0, q + 1], [j for j in (1, 2, 3) if j != q + 1]]
                side = sides[b_idx]
                pair_pred = pred_all[rows][side]
                pair_true = true_all[rows][side]

                p_stop = entry["p_stop"]
                stop = bool(pair_pred[0, p_stop] <= 0.01 and pair_pred[1, p_stop] <= 0.01)
                n0, n1 = int(np.argmin(pair_pred[0])), int(np.argmin(pair_pred[1]))
                cheap_stop = bool(n0 == n1)

                assert stop == bool(entry["stop"])
                assert cheap_stop == bool(entry["cheap_stop"])
                assert [n0, n1] == entry["p_ask"]

                v_stop = [int(pair_true[0, p_stop] <= 0.01), int(pair_true[1, p_stop] <= 0.01)]
                v_ask = [int(pair_true[0, n0] <= 0.01), int(pair_true[1, n1] <= 0.01)]
                assert v_stop == entry["v_stop"]
                assert v_ask == entry["v_ask"]

                c_stop += sum(v_stop)
                c_ask += sum(v_ask)
                c_prim += sum(v_stop if stop else v_ask)
                c_cheap += sum(v_stop if cheap_stop else v_ask)
                if stop:
                    sk_prim += 2
                if cheap_stop:
                    sk_cheap += 2

            assert c_prim == saved["counts"]["primary"]
            assert c_stop == saved["counts"]["always_stop"]
            assert c_ask == saved["counts"]["always_two"]
            assert c_cheap == saved["counts"]["cheap"]
            assert sk_prim == saved["skipped_second_reads"]["primary"]
            assert sk_cheap == saved["skipped_second_reads"]["cheap"]

            stop_frac = (sk_prim / 2) / 256
            exp_u = stop_frac * c_stop + (1.0 - stop_frac) * c_ask
            assert np.isclose(exp_u, saved["counts"]["uniform_expected"])

            useful = (c_prim >= .98*512 and sk_prim >= .1*512
                      and c_ask-c_prim <= .01*512 and c_prim-exp_u >= .03*512)
            stronger = useful and sk_prim-sk_cheap >= .02*512 and c_cheap-c_prim <= .01*512
            assert useful == saved["gates"]["useful_pass"]
            assert stronger == saved["gates"]["stronger_pass"]
            assert 2 - sk_prim / 512 == saved["questions_per_situation"]["primary"]
