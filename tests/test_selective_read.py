"""CPU tests for J203-selective-read. No training in tests."""
from __future__ import annotations

import copy
import json
import itertools
from pathlib import Path

import numpy as np
import pytest

from experiments import role_binding as j195
from experiments import selective_read as j203

RESULTS_JSON = Path(__file__).resolve().parent.parent / "notes" / "results" / "selective-read.json"


def test_config_and_constants():
    cfg = j203.protocol_config()
    assert cfg["seeds"] == [226, 227, 228]
    assert cfg["blank_token"] == "?"
    assert cfg["avg_sample_count"] == 200
    assert cfg["trainable_param_count"] == 16832
    assert cfg["min_complete_success"] == 0.90
    assert cfg["min_first_blank_margin"] == 0.20


@pytest.mark.parametrize("offset,start,goal,expected", [
    (1, "dax ? wug ? zup v003", "dax v004 wug v005 zup v006", ("start", "dax")),
    (1, "dax v001 wug ? zup ?", "dax v004 wug v005 zup v006", ("start", "zup")),
    (1, "dax v001 wug v002 zup v003", "dax v004 wug ? zup ?", ("goal", "zup")),
    (1, "dax v001 wug ? zup v003", "dax v004 wug v005 zup v006", None),
    (-1, "? wug v002 kiv ? dax", "v004 wug v005 kiv v006 dax", ("start", "wug")),
    (-1, "v001 wug v002 kiv v003 dax", "v004 wug ? kiv v006 dax", ("goal", "kiv")),
    (-1, "v001 wug v002 kiv v003 dax", "v004 wug v005 kiv ? dax", None),
])
def test_route_missing_slot_both_directions(offset, start, goal, expected):
    markers = ("dax", "wug", "zup") if offset == 1 else ("dax", "kiv", "wug")
    selected = ("dax", "zup") if offset == 1 else ("kiv", "wug")
    got = j203.route_missing_slot(start, goal, markers, offset, selected)
    assert got == expected


def test_controls_and_spread_tie_break():
    markers = ("dax", "wug", "zup")
    s = "dax ? wug ? zup v003"
    g = "dax v004 wug v005 zup v006"
    assert j203.route_first_blank(s, g, markers, 1) == ("start", "dax")
    # Tie on spread -> earliest blank wins
    tied_spread = {"dax": 1.0, "wug": 1.0, "zup": 0.5}
    assert j203.route_spread_blank(s, g, markers, 1, tied_spread) == ("start", "dax")
    # Higher spread on wug -> wug wins
    wug_spread = {"dax": 1.0, "wug": 2.0, "zup": 0.5}
    assert j203.route_spread_blank(s, g, markers, 1, wug_spread) == ("start", "wug")


def test_spy_store_prediction_and_counterfactual_no_fallback():
    markers = ("dax", "wug", "zup")
    selected = ("dax", "zup")
    starts = ["dax ? wug ? zup v003", "dax v001 wug ? zup v003"]
    goals = ["dax v004 wug v005 zup v006", "dax v004 wug v005 zup v006"]

    store_calls = []
    enc_inputs = []
    pred_calls = []

    def encode_fn(descs):
        enc_inputs.append(list(descs))
        arr = np.zeros((len(descs), j195.STATE_DIM), dtype=np.float32)
        for i, d in enumerate(descs):
            arr[i, 0] = 1.0 if "v999" in d else 2.0
        return arr, 0

    def predict_fn(enc_s, enc_g):
        pred_calls.append((enc_s.copy(), enc_g.copy()))
        out = np.full((enc_s.shape[0], j195.NUM_PLANS), 1.0, dtype=np.float64)
        out[:, 0] = enc_s[:, 0]
        return out

    # Offline: row 0 abstains with ZERO store calls and ZERO encode/predict for row 0
    res_off = j203.run_selective_case(
        starts, goals, markers, 1, selected, encode_fn, predict_fn, store_fn=None
    )
    assert res_off["abstained"] == [True, False]
    assert res_off["read_counts"] == [0, 0]
    assert enc_inputs[0] == [starts[1]]
    assert pred_calls[0][0].shape == (1, j195.STATE_DIM)

    # Online absent: row 0 calls store once, gets None, abstains without encode/predict
    enc_inputs.clear()
    pred_calls.clear()

    def absent_store(row, side, marker):
        store_calls.append((row, side, marker))
        return None

    res_abs = j203.run_selective_case(
        starts, goals, markers, 1, selected, encode_fn, predict_fn, store_fn=absent_store
    )
    assert store_calls == [(0, "start", "dax")]
    assert res_abs["abstained"] == [True, False]
    assert res_abs["read_counts"] == [1, 0]
    assert enc_inputs[0] == [starts[1]]

    # Online counterfactual: store returns v999 -> only requested blank replaced, other stays '?'
    store_calls.clear()
    enc_inputs.clear()
    pred_calls.clear()

    def cf_store(row, side, marker):
        store_calls.append((row, side, marker))
        return "v999"

    res_cf = j203.run_selective_case(
        starts, goals, markers, 1, selected, encode_fn, predict_fn, store_fn=cf_store
    )
    assert store_calls == [(0, "start", "dax")]
    assert res_cf["abstained"] == [False, False]
    assert res_cf["read_counts"] == [1, 0]
    assert enc_inputs[0][0] == "dax v999 wug ? zup v003"
    assert res_cf["pred_sq_dists"][0, 0] == 1.0


def test_saved_replay_and_mutation_rejection():

    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    assert j203.evaluate_payload(payload) == payload["summary"]
    assert payload["summary"]["passed"] is True

    # Mutation: flip summary.passed
    bad = copy.deepcopy(payload)
    bad["summary"]["passed"] = not bad["summary"]["passed"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        j203.evaluate_payload(bad)

    # Mutation: break chosen_subset vs validation minimum
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["chosen_subset"] = ["dax"]
    with pytest.raises(ValueError, match="chosen rule contradicts"):
        j203.evaluate_payload(bad)

    # Mutation: flip avg_sample_count -> gate fails
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["planner"]["avg_sample_count"] = 199
    del bad["summary"]
    ev = j203.evaluate_payload(bad)
    assert ev["per_seed"][0]["gates"]["avg_sample_count_200"] is False
    assert ev["passed"] is False

    # Mutation: drop a candidate
    bad = copy.deepcopy(payload)
    del bad["seeds"][0]["binding"]["candidates"]["dax:+1"]
    with pytest.raises(ValueError, match="incomplete candidates dict"):
        j203.evaluate_payload(bad)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_replay(suffix):
    path = Path(__file__).resolve().parents[1] / "notes/results" / f"selective-read{suffix}.json"
    payload = json.loads(path.read_text())
    assert j203.evaluate_payload(payload) == payload["summary"]
    rows = np.arange(512)
    for seed, rec, report in zip((226, 227, 228), payload["seeds"],
                                  payload["summary"]["per_seed"], strict=True):
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2*np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + .65 + .35*np.sin(y) + .4*a,
                    y + .45 + .30*np.cos(x) - .3*a)
        q = np.linalg.qr(np.random.default_rng(seed*1000+1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None])**2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)
        rng = np.random.default_rng(seed*1000+8)
        order = np.array([rng.permutation(16) for _ in rows])
        np.testing.assert_array_equal(order, rec["candidate_order"])
        axes = {226: ("dax", "zup"), 227: ("wug", "kiv"), 228: ("pel", "dax")}[seed]
        markers = rec["binding"]["markers"]
        assert rec["binding"]["chosen_subset"] == sorted(axes)
        assert rec["binding"]["chosen_offset"] == rec["binding"]["all_markers_offset"] == (1 if seed % 2 == 0 else -1)
        nuisance = sorted(set(markers) - set(axes))
        perms = list(itertools.permutations(markers))
        def draws(offset, size):
            return np.random.default_rng(seed*1000+offset).integers(size, size=512)
        permutations = [draws(i, len(perms)) for i in (26, 27)]
        which = np.repeat(np.arange(4), 128)
        np.random.default_rng(seed*1000+28).shuffle(which)
        fillers = draws(29, len(nuisance))
        keys, first, spread = [], [], []
        for i, bucket in enumerate(which):
            side = ("start", "goal")[bucket//2]
            relevant, filler = axes[bucket % 2], nuisance[fillers[i]]
            assert rec["mask_meta"][i] == dict(side=side, relevant_axis=bucket % 2,
                relevant_marker=relevant, nuisance_marker=filler)
            keys.append([side, relevant])
            sequence = perms[permutations[bucket//2][i]]
            blanks = [m for m in sequence if m in (relevant, filler)]
            first.append([side, blanks[0]])
            spread.append([side, max(blanks, key=rec["binding"]["all_markers_spread"].get)])
        assert keys == rec["expected_keys"]
        assert first == rec["controls"]["first_blank_requests"]
        assert spread == rec["controls"]["spread_blank_requests"]
        assert report["first_blank_query_correct"] == sum(a == b for a,b in zip(first, keys)) <= .8*512
        assert report["spread_blank_query_correct"] == sum(a == b for a,b in zip(spread, keys))
        for name, case in rec["cases"].items():
            double = name.startswith("double_blank")
            abstain = name.endswith(("offline", "absent"))
            assert case["requests"] == (keys if double else [None]*512)
            assert case["read_counts"] == [int("online" in name)]*512
            assert case["abstained"] == [abstain]*512
            assert case["active_count"] == (0 if abstain else 512)
        chosen = {}
        for arm, scores in rec["pred_sq_dists"].items():
            chosen[arm] = order[rows, np.asarray(scores)[rows[:, None], order].argmin(1)]
        for arm in ("online_present", "nuisance_only"):
            np.testing.assert_array_equal(chosen[arm], chosen["complete"])
        reached = truth[rows, chosen["complete"]] <= .1**2
        assert reached.sum() == report["complete_success_count"] >= .90*512
        assert report["router_query_correct"] == 512
        assert rec["planner"]["avg_sample_count"] == 200 and rec["split_check"]["passed"]
        assert report["passed"]


@pytest.mark.parametrize("field", ["active_count", "abstained", "read_counts"])
def test_corrupt_activity(field):
    payload = json.loads(RESULTS_JSON.read_text())
    case = payload["seeds"][0]["cases"]["double_blank_offline"]
    if field == "active_count":
        case[field] = 1
    else:
        case[field][0] = -1
    with pytest.raises(ValueError, match="activity"):
        j203.evaluate_payload(payload)


@pytest.mark.parametrize("section,field,value", [
    ("planner", "avg_sample_count", v) for v in (200.5, "200", True)
] + [
    ("binding", "all_markers_vocab_size", 1),
    ("binding", "missing_online_present_tokens", 1),
    ("binding", "missing_nuisance_only_tokens", 1),
])
def test_bad_diagnostics(section, field, value):
    payload = json.loads(RESULTS_JSON.read_text())
    payload["seeds"][0][section][field] = value
    with pytest.raises(ValueError, match="average count|vocabulary|coverage"):
        j203.evaluate_payload(payload)
