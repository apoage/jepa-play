"""CPU tests for J213-fresh-stops. No training in tests."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import fresh_stops as j213
from experiments import reply_check as j204
from experiments import second_bit as j212

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
REPORT_JSON = RESULTS_DIR / "fresh-stops.json"
J204_JSON = RESULTS_DIR / "reply-check.json"


def test_config_and_old_j204_replay_compatibility():
    cfg = j213.protocol_config()
    assert cfg["seeds"] == [232, 233, 234]
    assert cfg["source_seed_map"] == {"232": 229, "233": 230, "234": 231}
    assert j213.FRESH_SEED_SPECS[232]["markers"] == j204.SEED_SPECS[229]["markers"]
    assert j213.FRESH_SEED_SPECS[232]["relevant_xy"] == j204.SEED_SPECS[229]["relevant_xy"]
    assert j213.FRESH_SEED_SPECS[233]["markers"] == j204.SEED_SPECS[230]["markers"]
    assert j213.FRESH_SEED_SPECS[234]["markers"] == j204.SEED_SPECS[231]["markers"]

    # Optional keyword-only spec defaults cleanly for old J204 replay
    sig_run = inspect.signature(j204.run_seed)
    assert sig_run.parameters["spec"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_run.parameters["spec"].default is None

    sig_eval = inspect.signature(j204.evaluate_seed_record)
    assert sig_eval.parameters["spec"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_eval.parameters["spec"].default is None

    j204_payload = json.loads(J204_JSON.read_text(encoding="utf-8"))
    summary_default = j204.evaluate_payload(j204_payload)
    assert summary_default == j204_payload["summary"]
    for rec, rep in zip(j204_payload["seeds"], summary_default["per_seed"], strict=True):
        assert j204.evaluate_seed_record(rec, spec=None) == rep
        assert j204.evaluate_seed_record(rec, spec=j204.SEED_SPECS[int(rec["seed"])]) == rep


def test_input_isolation_and_no_corrupt_arm_leakage():
    sig = inspect.signature(j212.decide_pair_primary)
    assert "pred_sq_2x16" in sig.parameters
    for forbidden in ("true", "label", "row", "seed", "hidden", "reply", "second"):
        assert all(forbidden not in p.lower() for p in sig.parameters)

    payload = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    # Mutating corrupt arms must not change J212 scores or decisions
    tampered = copy.deepcopy(payload)
    for rec in tampered["seed_records"]:
        order = np.asarray(rec["candidate_order"], dtype=np.int32)
        for arm_name in ("shift_8", "shift_64"):
            rec["arms"][arm_name]["pred_sq_dists"] = np.zeros((512, 16)).tolist()
            rec["arms"][arm_name]["choices"] = [int(order[i, 0]) for i in range(512)]
            rec["arms"][arm_name]["accepted"] = [True] * 512
    tampered_eval = j213.evaluate_seed_records(tampered["seed_records"])
    assert tampered_eval["j212_seeds"] == payload["summary"]["j212_seeds"]


def test_saved_report_replay_and_mutation_rejection():
    payload = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    replayed = j213.evaluate_payload(payload)
    assert replayed == payload["summary"]

    # Mutate experiment name
    bad = copy.deepcopy(payload)
    bad["experiment"] = "wrong"
    with pytest.raises(ValueError, match="unexpected experiment name"):
        j213.evaluate_payload(bad)

    # Mutate config
    bad = copy.deepcopy(payload)
    bad["config"]["seeds"] = [1, 2, 3]
    with pytest.raises(ValueError, match="config mismatch"):
        j213.evaluate_payload(bad)

    # Mutate summary
    bad = copy.deepcopy(payload)
    bad["summary"]["useful_pass"] = not bad["summary"]["useful_pass"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        j213.evaluate_payload(bad)

    # Mutate read_count -> structural gate fails
    bad = copy.deepcopy(payload)
    bad["seed_records"][0]["arms"]["honest"]["read_counts"][0] = 0
    del bad["summary"]
    ev = j213.evaluate_payload(bad)
    assert ev["structural_per_seed"][0]["gates"]["one_read_per_case"] is False
    assert ev["structural_pass"] is False
    assert ev["useful_pass"] is False
    assert ev["stronger_pass"] is False


@pytest.mark.parametrize("filename", ["fresh-stops.json", "fresh-stops-repeat.json"])
def test_independent_saved_file_simulator_and_quartet_replay(filename):
    payload = json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))
    assert j213.evaluate_payload(payload) == payload["summary"]
    rows = np.arange(512)

    for rec, saved in zip(payload["seed_records"], payload["summary"]["j212_seeds"], strict=True):
        seed = int(rec["seed"])
        # Independent simulator truth replay
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (
                x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                y + 0.45 + 0.30 * np.cos(x) - 0.3 * a,
            )
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)

        # Independent quartet & pair replay
        groups = np.random.default_rng(seed * 1000 + 40).permutation(512).reshape(128, 4)
        pred_all = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        c_prim = c_stop = c_ask = c_cheap = 0
        sk_prim = sk_cheap = 0
        wrong_stop_rows = 0

        assert [(e["g"], e["b"]) for e in saved["pairs"]] == [
            (g, b) for g in range(128) for b in (0, 1)]
        for entry in saved["pairs"]:
            g_idx, b_idx, q_idx = entry["g"], entry["b"], entry["q"]
            g_rows = groups[g_idx]
            options = []
            for partner in (1, 2, 3):
                plans = []
                hits = 0
                for idx in ([0, partner], [k for k in (1, 2, 3) if k != partner]):
                    costs = pred_all[g_rows[idx]]
                    misses, _, plan = min(
                        (int(sum(d > .01)), sum(d), i) for i, d in enumerate(costs.T)
                    )
                    hits += 2 - misses
                    plans.append(plan)
                options.append((-hits, partner - 1, plans))
            _, question, plans = min(options)
            assert question == q_idx and plans[b_idx] == entry["p_stop"]
            sides = [[0, q_idx + 1], [j for j in (1, 2, 3) if j != q_idx + 1]]
            side = sides[b_idx]
            pair_pred = pred_all[g_rows][side]
            pair_true = truth[g_rows][side]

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
                wrong_stop_rows += 2 - sum(v_stop)
            if cheap_stop:
                sk_cheap += 2

        assert c_prim == saved["counts"]["primary"]
        assert c_stop == saved["counts"]["always_stop"]
        assert c_ask == saved["counts"]["always_two"]
        assert c_cheap == saved["counts"]["cheap"]
        assert sk_prim == saved["skipped_second_reads"]["primary"]
        assert sk_cheap == saved["skipped_second_reads"]["cheap"]
        assert wrong_stop_rows == saved["diagnostics"]["wrong_stop_rows"]

        stop_frac = (sk_prim / 2) / 256
        exp_u = stop_frac * c_stop + (1.0 - stop_frac) * c_ask
        assert np.isclose(exp_u, saved["counts"]["uniform_expected"])

        useful = (
            c_prim >= 0.98 * 512
            and sk_prim >= 0.10 * 512
            and c_ask - c_prim <= 0.01 * 512
            and c_prim - exp_u >= 0.03 * 512
        )
        stronger = useful and sk_prim - sk_cheap >= 0.02 * 512 and c_cheap - c_prim <= 0.01 * 512
        assert useful == saved["gates"]["useful_pass"]
        assert stronger == saved["gates"]["stronger_pass"]
