"""CPU unit tests and independent replay verification for J186 unseen_plans."""
from __future__ import annotations

import copy
import json
import itertools
from pathlib import Path

import numpy as np
import pytest

from experiments import action_plans as j183
from experiments import unseen_plans as j186

ROOT = Path(__file__).resolve().parent.parent
RESULT_JSON = ROOT / "notes" / "results" / "unseen-plans.json"


def _independent_select(sq_dists: np.ndarray, cand_order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent argmin with per-row candidate tie-break order."""
    n = sq_dists.shape[0]
    chosen = np.empty(n, dtype=np.int32)
    is_tie = np.empty(n, dtype=bool)
    for i in range(n):
        row = sq_dists[i]
        m = np.min(row)
        is_tie[i] = int(np.sum(row == m)) > 1
        for pid in cand_order[i]:
            if row[pid] == m:
                chosen[i] = pid
                break
    return chosen, is_tie


def test_parity_split_marginal_balance_and_prefix():
    rng = np.random.default_rng(42)
    full_ids = np.repeat(np.arange(16, dtype=np.int32), 64)
    rng.shuffle(full_ids)
    rest_ids = j186.make_restricted_plan_ids(full_ids)

    # First three actions identical
    assert np.array_equal(j183.ALL_PLANS[full_ids, :3], j183.ALL_PLANS[rest_ids, :3])
    # No odd strings in restricted
    assert not np.any(j186.ODD_PLAN_MASK[rest_ids])
    # Exact counts: 128 for even, 0 for odd
    for pid in range(16):
        expected = 128 if j186.EVEN_PLAN_MASK[pid] else 0
        assert int(np.sum(rest_ids == pid)) == expected

    # Singles (512 each), pairs (256 each), triples (128 each) all balanced
    mb = j186.marginal_balance_report(rest_ids)
    assert mb["all_balanced"] is True
    assert mb["k1"]["expected_per_combo"] == 512 and mb["k1"]["balanced"] is True
    assert mb["k2"]["expected_per_combo"] == 256 and mb["k2"]["balanced"] is True
    assert mb["k3"]["expected_per_combo"] == 128 and mb["k3"]["balanced"] is True
    assert len(mb["k1"]["counts"]) == 4
    assert len(mb["k2"]["counts"]) == 6
    assert len(mb["k3"]["counts"]) == 4


def test_no_parity_filtering_at_selection():
    # Give an odd plan (ID 1) strictly lowest predicted distance
    cand_order = np.tile(np.arange(16, dtype=np.int32), (2, 1))
    pred_sq = np.full((2, 16), 1.0, dtype=np.float64)
    pred_sq[0, 1] = 0.01  # odd
    pred_sq[1, 0] = 0.01  # even
    true_sq = pred_sq.copy()
    fit_rec = {
        "pred_sq_dists": pred_sq.tolist(),
        "greedy_choices": [1, 0],
        "greedy_step_tie_counts": [0, 0],
    }
    # Pad to TEST_TOTAL for _compute_fit_choices
    full_pred = np.full((j186.TEST_TOTAL, 16), 1.0, dtype=np.float64)
    full_pred[0, 1] = 0.01
    full_pred[1, 0] = 0.01
    full_co = np.tile(np.arange(16, dtype=np.int32), (j186.TEST_TOTAL, 1))
    full_sp = np.tile(np.arange(16, dtype=np.int32), (j186.TEST_TOTAL, 1))
    fit_rec = {
        "pred_sq_dists": full_pred.tolist(),
        "greedy_choices": [1, 0] + [0] * (j186.TEST_TOTAL - 2),
        "greedy_step_tie_counts": [0] * j186.TEST_TOTAL,
    }
    choices, _ = j186._compute_fit_choices(fit_rec, full_co, full_sp, full_pred)
    assert int(choices["learned"][0]) == 1  # odd plan selected, not masked out
    assert int(choices["learned"][1]) == 0


def test_mixed_equivalence_exclusion_only_at_evaluation():
    tol_sq = 0.10 ** 2
    # Query 0: hidden odd (1), no even reaches tolerance -> IN primary
    # Query 1: hidden odd (1), even plan 0 reaches tolerance -> EXCLUDED from primary
    # Query 2: hidden even (0) -> EXCLUDED from primary, IN all_even
    hidden = np.array([1, 1, 0], dtype=np.int32)
    true_sq = np.full((3, 16), 1.0, dtype=np.float64)
    true_sq[0, 1] = 0.0
    true_sq[1, 1] = 0.0
    true_sq[1, 0] = 0.005  # within tol_sq = 0.01
    true_sq[2, 0] = 0.0

    masks = j186.build_slice_masks(hidden, true_sq, tol_sq)
    assert masks["primary_odd_unambiguous"].tolist() == [True, False, False]
    assert masks["all_odd"].tolist() == [True, True, False]
    assert masks["all_even"].tolist() == [False, False, True]
    assert masks["all_queries"].tolist() == [True, True, True]


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_independent_replay_of_saved_results(suffix):
    payload = json.loads(RESULT_JSON.with_name(f"unseen-plans{suffix}.json").read_text())
    assert payload["experiment"] == "J186-unseen-plans"
    assert [r["seed"] for r in payload["seeds"]] == [196, 197, 198]
    assert len({f["final_fingerprint"] for r in payload["seeds"] for f in r["fits"].values()}) == 6
    passes = []
    saved_summary = payload["summary"]
    tol_sq = 0.1 ** 2

    odd_mask = np.array([i in payload["config"]["odd_plan_ids"] for i in range(16)], dtype=bool)
    even_mask = ~odd_mask

    assert odd_mask.tolist() == [bool(i.bit_count() % 2) for i in range(16)]
    for rec, sr in zip(payload["seeds"], saved_summary["per_seed"], strict=True):
        assert rec["prefix_actions_equal"] and rec["prefix_states_equal"]
        full, restricted = rec["fits"]["full"], rec["fits"]["restricted"]
        assert full["train_plan_counts"] == [64]*16
        assert restricted["train_plan_counts"] == (128*even_mask).tolist()
        assert full["init_fingerprint"] == restricted["init_fingerprint"]
        for fit, split in zip(rec["fits"].values(), rec["split_checks"].values()):
            assert fit["final_fingerprint"] != fit["init_fingerprint"]
            for k in (1, 2, 3):
                expected = 1024 // (2**k)
                counts = {"".join(cols): [expected] * (2**k)
                          for cols in itertools.combinations("0123", k)}
                assert fit["marginal_balance"][f"k{k}"] == {
                    "balanced": True, "expected_per_combo": expected, "counts": counts}
            assert min(v for k, v in split.items() if k.startswith("min_")) >= 1e-6
        hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
        co = np.asarray(rec["candidate_order"], dtype=np.int32)
        sp = np.asarray(rec["shuffled_perm"], dtype=np.int32)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)

        seed = rec["seed"]
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16, dtype=np.int32), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])

        for shift in (3, 2, 1, 0):
            action = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + 0.65 + 0.35 * np.sin(y) + 0.4 * action, y + 0.45 + 0.30 * np.cos(x) - 0.3 * action)
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).standard_normal((64, 4)))[0]
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        idx = np.arange(512)
        truth = ((endpoints - endpoints[idx, hidden][:, None]) ** 2).sum(axis=-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], rtol=0, atol=5.1e-9)

        assert np.array_equal(true_sq <= tol_sq, truth <= tol_sq)
        any_even = np.any(truth[:, even_mask] <= tol_sq, axis=1)
        primary_mask = odd_mask[hidden] & ~any_even
        assert int(np.sum(primary_mask)) == sr["slice_counts"]["primary_odd_unambiguous"]
        assert int(np.sum(primary_mask)) >= 180

        ok_by_fit = {}
        for fit_name in ("full", "restricted"):
            f = rec["fits"][fit_name]
            pred_sq = np.asarray(f["pred_sq_dists"], dtype=np.float64)
            shuf_sq = np.empty_like(pred_sq)
            for i in range(len(hidden)):
                shuf_sq[i] = pred_sq[i, sp[i]]
            lc, _ = _independent_select(pred_sq, co)
            sc, _ = _independent_select(shuf_sq, co)
            gc = np.asarray(f["greedy_choices"], dtype=np.int32)
            oc, _ = _independent_select(true_sq, co)

            for label, mask in (("all_even", even_mask[hidden]), ("all_odd", odd_mask[hidden]),
                                ("all_queries", np.ones(512, bool))):
                hits = truth[np.arange(512), lc] <= tol_sq
                assert hits[mask].sum() == sr["fits"][fit_name][label]["learned"]["success_count"]
            if fit_name == "restricted":
                even_hits = int(hits[even_mask[hidden]].sum())
                assert odd_mask[lc[primary_mask & hits]].all()
            idx = np.flatnonzero(primary_mask)
            ok_l = true_sq[idx, lc[idx]] <= tol_sq
            ok_s = true_sq[idx, sc[idx]] <= tol_sq
            ok_g = true_sq[idx, gc[idx]] <= tol_sq
            ok_o = true_sq[idx, oc[idx]] <= tol_sq
            ok_by_fit[fit_name] = {"learned": ok_l, "shuffled": ok_s, "greedy": ok_g, "oracle": ok_o}

            saved_p = sr["fits"][fit_name]["primary_odd_unambiguous"]
            assert int(np.sum(ok_l)) == saved_p["learned"]["success_count"]
            assert int(np.sum(ok_s)) == saved_p["shuffled"]["success_count"]
            assert int(np.sum(ok_g)) == saved_p["greedy"]["success_count"]
            assert int(np.sum(ok_o)) == saved_p["oracle"]["success_count"]

        rl = ok_by_fit["restricted"]["learned"]
        fl = ok_by_fit["full"]["learned"]
        rs = ok_by_fit["restricted"]["shuffled"]
        rg = ok_by_fit["restricted"]["greedy"]
        saved_pair = sr["paired"]["primary_odd_unambiguous"]
        assert int(np.sum(rl & ~fl)) == saved_pair["restricted_vs_full"]["wins"]
        assert int(np.sum(~rl & fl)) == saved_pair["restricted_vs_full"]["losses"]
        assert int(np.sum(rl & ~rs)) == saved_pair["restricted_vs_shuffled"]["wins"]
        assert int(np.sum(~rl & rs)) == saved_pair["restricted_vs_shuffled"]["losses"]
        assert int(np.sum(rl & ~rg)) == saved_pair["restricted_vs_greedy"]["wins"]
        assert int(np.sum(~rl & rg)) == saved_pair["restricted_vs_greedy"]["losses"]

        n = len(rl)
        assert all(f["oracle"].all() for f in ok_by_fit.values())
        count = int(rl.sum())
        passed = (n >= 180 and 10*count >= 9*n and 10*even_hits >= 9*256
                  and 20*(count-int(rs.sum())) >= 3*n and 20*(count-int(rg.sum())) >= 3*n
                  and 20*(int(fl.sum())-count) <= n)
        assert sr["gates"]["passed"] is passed
        passes.append(passed)
    assert saved_summary["overall_pass"] is all(passes)
    assert j186.summarize_and_gate(payload) == saved_summary


def test_mutation_rejection():
    assert RESULT_JSON.exists()
    base = json.loads(RESULT_JSON.read_text())

    # 1. Odd plan leak into restricted training counts
    bad = copy.deepcopy(base)
    bad["seeds"][0]["fits"]["restricted"]["train_plan_counts"][1] = 1
    with pytest.raises(ValueError, match="restricted"):
        j186.summarize_and_gate(bad)

    # 2. Marginal balance flag corrupted
    bad = copy.deepcopy(base)
    bad["seeds"][0]["fits"]["restricted"]["marginal_balance"]["all_balanced"] = False
    with pytest.raises(ValueError, match="marginal_balance"):
        j186.summarize_and_gate(bad)

    # 3. Mismatched init fingerprint
    bad = copy.deepcopy(base)
    bad["seeds"][0]["fits"]["restricted"]["init_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="init_fingerprint mismatch"):
        j186.summarize_and_gate(bad)

    # 4. Inconsistent split check
    bad = copy.deepcopy(base)
    bad["seeds"][0]["split_checks"]["restricted"]["passed"] = False
    with pytest.raises(ValueError, match="split_check"):
        j186.summarize_and_gate(bad)

    # 5. Non-permutation candidate_order
    bad = copy.deepcopy(base)
    bad["seeds"][0]["candidate_order"][0][1] = bad["seeds"][0]["candidate_order"][0][0]
    with pytest.raises(ValueError, match="not a permutation"):
        j186.summarize_and_gate(bad)

    # 6. Hidden plan true_sq_dist non-zero
    bad = copy.deepcopy(base)
    hp0 = bad["seeds"][0]["hidden_plans"][0]
    bad["seeds"][0]["true_sq_dists"][0][hp0] = 0.01
    with pytest.raises(ValueError, match="exact goal"):
        j186.summarize_and_gate(bad)

@pytest.mark.parametrize("damage", [
    lambda m: m["k3"]["counts"]["012"].__setitem__(0, 999),
    lambda m: m["k2"].update(expected_per_combo=0),
    lambda m: m["k1"].update(balanced=False),
    lambda m: m.pop("k3"),
])
def test_nested_balance_rejection(damage):
    payload = json.loads(RESULT_JSON.read_text())
    report = payload["seeds"][0]["fits"]["restricted"]["marginal_balance"]
    damage(report)
    assert report["all_balanced"] is True
    with pytest.raises(ValueError, match="marginal_balance"):
        j186.summarize_and_gate(payload)
