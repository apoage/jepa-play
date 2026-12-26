"""CPU tests for J204-reply-check. No training in tests."""
from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import reply_check as j204
from experiments import role_binding as j195

RESULTS_JSON = Path(__file__).resolve().parent.parent / "notes" / "results" / "reply-check.json"


def test_config_and_shift_bin_token():
    cfg = j204.protocol_config()
    assert cfg["seeds"] == [229, 230, 231]
    assert cfg["reply_arms_bin_shift"] == {"honest": 0, "shift_8": 8, "shift_64": 64}
    assert cfg["max_accept_sq_dist"] == 0.01
    assert cfg["min_honest_accepted"] == 0.95
    assert cfg["min_honest_accepted_success"] == 0.90
    assert cfg["min_corrupt_flagged"] == 0.90
    assert cfg["avg_sample_count"] == 200
    assert cfg["trainable_param_count"] == 16832

    assert j204.shift_bin_token("v000", 0) == "v000"
    assert j204.shift_bin_token("v000", 8) == "v008"
    assert j204.shift_bin_token("v250", 8) == "v002"
    assert j204.shift_bin_token("v200", 64) == "v008"


def test_policy_boundary_and_ties():
    order = np.arange(16, dtype=np.int32)

    # Exact boundary: <= 0.01 accepted
    scores_eq = np.full(16, 1.0, dtype=np.float64)
    scores_eq[5] = 0.01
    ch, acc = j204.check_reply_policy(scores_eq, order, max_accept_sq_dist=0.01)
    assert ch == 5
    assert acc is True

    # Just above boundary: rejected
    scores_gt = np.full(16, 1.0, dtype=np.float64)
    scores_gt[5] = np.nextafter(0.01, 1.0)
    ch, acc = j204.check_reply_policy(scores_gt, order, max_accept_sq_dist=0.01)
    assert ch == 5
    assert acc is False

    # Tie broken by tie_order
    scores_tie = np.full(16, 1.0, dtype=np.float64)
    scores_tie[3] = 0.005
    scores_tie[7] = 0.005
    order_7_first = np.array([7, 3] + [i for i in range(16) if i not in (3, 7)], dtype=np.int32)
    ch, acc = j204.check_reply_policy(scores_tie, order_7_first, max_accept_sq_dist=0.01)
    assert ch == 7
    assert acc is True

    # Non-finite input rejected
    scores_nan = scores_eq.copy()
    scores_nan[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        j204.check_reply_policy(scores_nan, order)

    # Invalid permutation rejected
    bad_order = order.copy()
    bad_order[0] = 1
    with pytest.raises(ValueError, match="invalid tie permutation"):
        j204.check_reply_policy(scores_eq, bad_order)


def test_counterfactual_store_spy_and_no_fallback():
    markers = ("dax", "wug", "zup")
    selected = ("dax", "zup")
    starts = ["dax ? wug ? zup v003"]
    goals = ["dax v004 wug v005 zup v006"]
    store_rows = [{("start", "dax"): "v252", ("start", "wug"): "v010"}]
    tie_orders = np.arange(16, dtype=np.int32)[None, :]

    store_calls = []
    enc_inputs = []

    raw_store = j204.make_shifted_store(store_rows, bin_shift=8)

    def spy_store(row, side, marker):
        tok = raw_store(row, side, marker)
        store_calls.append((row, side, marker, tok))
        return tok

    def encode_fn(descs):
        enc_inputs.append(list(descs))
        arr = np.zeros((len(descs), j195.STATE_DIM), dtype=np.float32)
        for i, d in enumerate(descs):
            arr[i, 0] = 0.002 if "v004" in d else 0.5
        return arr, 0

    def predict_fn(enc_s, enc_g):
        out = np.full((enc_s.shape[0], j195.NUM_PLANS), 1.0, dtype=np.float64)
        out[:, 2] = enc_s[:, 0]
        return out

    res = j204.run_reply_arm(
        starts, goals, markers, 1, selected, encode_fn, predict_fn, spy_store, tie_orders
    )
    assert store_calls == [(0, "start", "dax", "v004")]
    assert res["read_counts"] == [1]
    assert res["reply_bins"] == [4]
    # Nuisance blank remains '?'
    assert enc_inputs[0] == ["dax v004 wug ? zup v003"]
    assert res["choices"] == [2]
    assert res["accepted"] == [True]


@pytest.mark.parametrize("filename", ["reply-check.json", "reply-check-repeat.json"])
def test_saved_replay_and_mutation_rejection(filename):
    payload = json.loads(RESULTS_JSON.with_name(filename).read_text(encoding="utf-8"))
    summary = j204.evaluate_payload(payload)
    assert summary == payload["summary"]

    rows = np.arange(512)
    for seed, rec, report in zip((229, 230, 231), payload["seeds"], summary["per_seed"], strict=True):
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        start = np.stack([x[:, 0], y[:, 0]], axis=1)
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                    y + 0.45 + 0.30 * np.cos(x) - 0.3 * a)
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)

        rng = np.random.default_rng(seed * 1000 + 8)
        order = np.array([rng.permutation(16) for _ in rows])
        np.testing.assert_array_equal(order, rec["candidate_order"])

        axes = {229: ("dax", "zup"), 230: ("wug", "kiv"), 231: ("pel", "dax")}[seed]
        markers = rec["binding"]["markers"]
        assert rec["binding"]["chosen_subset"] == sorted(axes)
        assert rec["binding"]["chosen_offset"] == (1 if seed % 2 == 0 else -1)
        nuisance = sorted(set(markers) - set(axes))
        which = np.repeat(np.arange(4), 128)
        np.random.default_rng(seed * 1000 + 28).shuffle(which)
        fillers = np.random.default_rng(seed * 1000 + 29).integers(len(nuisance), size=512)
        keys = []
        for i, bucket in enumerate(which):
            side = ("start", "goal")[bucket // 2]
            relevant, filler = axes[bucket % 2], nuisance[fillers[i]]
            assert rec["mask_meta"][i] == dict(
                side=side, relevant_axis=bucket % 2, relevant_marker=relevant, nuisance_marker=filler
            )
            keys.append([side, relevant])
        assert keys == rec["expected_keys"]
        goal = np.stack([x[rows, hidden], y[rows, hidden]], axis=1)
        values = np.where(which < 2, start[rows, which % 2], goal[rows, which % 2])
        bins = np.floor((values % (2*np.pi)) * 256 / (2*np.pi)).astype(int)
        np.testing.assert_array_equal(bins, rec["expected_honest_bins"])
        assert not report["passed"]
        assert report["gates"]["honest_accepted_ge_95"]
        assert report["gates"]["honest_accepted_success_ge_90"]

        for arm_name, shift in j204.REPLY_ARMS.items():
            arm = rec["arms"][arm_name]
            assert arm["bin_shift"] == shift
            assert arm["requests"] == keys
            assert arm["read_counts"] == [1] * 512
            expected_bins = [(hb + shift) % 256 for hb in rec["expected_honest_bins"]]
            assert arm["reply_bins"] == expected_bins

            scores = np.asarray(arm["pred_sq_dists"], dtype=np.float64)
            ch = order[rows, scores[rows[:, None], order].argmin(axis=1)]
            acc = scores[rows, ch] <= 0.01
            np.testing.assert_array_equal(ch, arm["choices"])
            np.testing.assert_array_equal(acc, arm["accepted"])

            ok = truth[rows, ch] <= 0.01
            rep_arm = report["arms"][arm_name]
            assert rep_arm["accepted"] == int(acc.sum())
            assert rep_arm["flagged"] == int((~acc).sum())
            assert rep_arm["silent_wrong"] == int((acc & ~ok).sum())
            assert rep_arm["always_trust_wrong"] == int((~ok).sum())
            assert rep_arm["accepted_successful"] == int((acc & ok).sum())

            if shift:
                assert rep_arm["accepted_successful"] == 0
                if shift == 8:
                    assert (~acc).sum() < .9 * 512 and (acc & ~ok).any()
            else:
                assert (acc & ok).sum() >= .95 * 512
    assert summary["passed"] is False

    # Mutation: flip summary.passed
    bad = copy.deepcopy(payload)
    bad["summary"]["passed"] = not bad["summary"]["passed"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        j204.evaluate_payload(bad)

    # Mutation: tamper with reply_bins -> gate fails
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["arms"]["shift_8"]["reply_bins"][0] = (
        bad["seeds"][0]["arms"]["shift_8"]["reply_bins"][0] + 1
    ) % 256
    del bad["summary"]
    ev = j204.evaluate_payload(bad)
    assert ev["per_seed"][0]["gates"]["all_reply_bins_correct"] is False
    assert ev["passed"] is False

    # Mutation: tamper with accepted flag -> policy replay mismatch
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["arms"]["honest"]["accepted"][0] = not bad["seeds"][0]["arms"]["honest"]["accepted"][0]
    del bad["summary"]
    with pytest.raises(ValueError, match="policy replay mismatch"):
        j204.evaluate_payload(bad)

    # Mutation: tamper with read_count -> gate fails
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["arms"]["honest"]["read_counts"][0] = 0
    del bad["summary"]
    ev = j204.evaluate_payload(bad)
    assert ev["per_seed"][0]["gates"]["one_read_per_case"] is False
    assert ev["passed"] is False
