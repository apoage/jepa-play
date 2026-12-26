"""CPU tests for J217-query-scorer. No training, no GPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import coordinate_queries as j216
from experiments import fresh_stops as j213
from experiments import plan_groups as j215
from experiments import query_scorer as j217

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
OUT_JSON = RESULTS_DIR / "query-scorer.json"


def test_histogram_invariance():
    plans_a = [3, 1, 3, 2, 1, 3, 7, 1]
    plans_b = [1, 3, 1, 3, 7, 1, 2, 3]  # permuted positions
    plans_c = [9, 4, 9, 8, 4, 9, 0, 4]  # renamed plan IDs
    ha = j217.plan_multiplicity_histogram(plans_a)
    hb = j217.plan_multiplicity_histogram(plans_b)
    hc = j217.plan_multiplicity_histogram(plans_c)
    assert ha.dtype == np.float32
    assert ha.shape == (8,)
    np.testing.assert_array_equal(ha, hb)
    np.testing.assert_array_equal(ha, hc)
    # Two plans occur once (2, 7), two plans occur three times (1, 3).
    expected = np.array([2, 0, 2, 0, 0, 0, 0, 0], dtype=np.float32) / 8.0
    np.testing.assert_allclose(ha, expected)


def test_training_labels_and_root_cost_match():
    obs = [(0, 1, 2, 3), (1, 1, 2, 3), (2, 0, 2, 3), (3, 0, 2, 3)]
    plans = [0, 1, 1, 2]
    feats, targs, root_cost = j217.collect_group_dp_examples(obs, plans)
    ref_tree = j216.build_optimal_tree(obs, plans)
    assert root_cost == j217._tree_total_reads(ref_tree)
    assert len(feats) == len(targs) > 0
    for f, t in zip(feats, targs, strict=True):
        assert f.shape == (8,)
        assert 0.0 <= t <= 1.0
    # Pure children must have target 0.0
    assert any(t == 0.0 for t in targs)


def test_ties_and_no_dp_inference():
    # Two distinct observations differing in both bit 0 (q=0) and bit 1 (q=1) of field 0.
    obs = [(0, 0, 0, 0), (3, 0, 0, 0)]
    plans = [1, 2]
    # Constant scorer always returns negative value -> must be clamped to 0.0, pure=0.0.
    tree, decisions = j217.build_scored_tree(obs, plans, lambda _h: -5.0)
    assert tree["q"] == 0
    assert len(decisions) == 1
    assert decisions[0]["chosen_q"] == 0
    # All candidate scores must be 0.0 (clamped)
    assert all(score == 0.0 for _q, score in decisions[0]["candidates"])

    ent_tree = j217.build_entropy_tree(obs, plans)
    assert ent_tree["q"] == 0


def test_scorer_prefers_pure_child_over_impure():
    # 3 items: plans [0, 1, 1]. q=0 splits [0] vs [1, 1] (both pure -> cost 0+0=0).
    # q=9 (field 1, bit 1) splits [0, 1] vs [1] (one impure -> cost > 0).
    obs = [(0, 0, 0, 0), (1, 0, 0, 0), (1, 2, 0, 0)]
    plans = [0, 1, 1]
    calls = []

    def spy_score(h: np.ndarray) -> float:
        calls.append(h.copy())
        return 1.0

    tree, decisions = j217.build_scored_tree(obs, plans, spy_score)
    assert tree["q"] == 0
    assert decisions[0]["chosen_q"] == 0
    scores_by_q = dict(decisions[0]["candidates"])
    assert scores_by_q[0] == 0.0
    assert scores_by_q[9] == 1.0
    # Pure children never called spy_score
    assert len(calls) == 1


def test_entropy_formula_and_rounding():
    # Pure -> 0
    assert j217.conditional_entropy_term([5, 5, 5]) == 0.0
    # 2 items, 2 distinct plans -> 2*log2(2) - 0 = 2.0
    assert np.isclose(j217.conditional_entropy_term([1, 2]), 2.0)
    assert j217.entropy_split_score([1, 2], [3, 3]) == 2.0


@pytest.mark.parametrize("filename", ["query-scorer.json", "query-scorer-repeat.json"])
def test_persisted_artifact_replay(filename):
    OUT_JSON = RESULTS_DIR / filename
    assert OUT_JSON.exists(), "Run experiments.query_scorer first"
    saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert saved["experiment"] == "J217-query-scorer"
    assert saved["config"] == j217.protocol_config()
    assert saved["frozen_verified"] is True
    assert (
        saved["training"]["frozen_fingerprint_before_eval"]
        == saved["training"]["frozen_fingerprint_after_eval"]
    )
    for key, name in (("train", "reply-check.json"), ("controls", "coordinate-queries.json")):
        assert saved["hashes"][key + "_input_sha256"] == hashlib.sha256((RESULTS_DIR / name).read_bytes()).hexdigest()
    assert saved["training"]["train_seeds"] == [229, 230, 231]
    assert [s["seed"] for s in saved["seeds"]] == [232, 233, 234]
    assert saved["training"]["param_count"] == 321
    assert saved["training"]["root_costs_matched_j216"] is True

    eval_path = RESULTS_DIR / j217.EVAL_INPUT_FILE
    eval_raw = eval_path.read_bytes()
    assert saved["hashes"]["eval_input_sha256"] == hashlib.sha256(eval_raw).hexdigest()
    eval_payload = json.loads(eval_raw.decode("utf-8"))
    j213.evaluate_payload(eval_payload)

    controls_payload = json.loads(
        (RESULTS_DIR / j217.CONTROLS_INPUT_FILE).read_text(encoding="utf-8")
    )
    controls_by_seed = {
        int(s["seed"]): s for s in controls_payload["inputs"]["fresh_stops"]["seeds"]
    }

    for rec, s_res in zip(eval_payload["seed_records"], saved["seeds"], strict=True):
        seed = int(rec["seed"])
        assert s_res["seed"] == seed
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        ctrl_seed = controls_by_seed[seed]

        groups = np.random.default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)
        assert len(s_res["groups"]) == 64

        s_reads_all, e_reads_all, g_reads_all, o_reads_all = [], [], [], []
        s_ok_all, s_resolved_all, s_exact_all = 0, 0, 0

        for g_idx, g_saved in enumerate(s_res["groups"]):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            assert g_saved["nearest"] == g_plans

            # Replay decision score choices: chosen_q must be min (score, q) among candidates
            for dec in g_saved["decisions"]:
                best_q = min(dec["candidates"], key=lambda pair: (pair[1], pair[0]))[0]
                assert dec["chosen_q"] == best_q

            decisions = {tuple(d["indices"]): d for d in g_saved["decisions"]}
            assert len(decisions) == len(g_saved["decisions"])
            visited = set()
            bits = np.unpackbits(np.asarray(g_obs, dtype=np.uint8), axis=1, bitorder="little")
            for pos, case in enumerate(g_saved["cases"]):
                active = tuple(range(8))
                for step in case["scorer_transcript"]:
                    visited.add(active)
                    assert len({g_plans[i] for i in active}) > 1
                    options = [q for q in range(32) if len({bits[i, q] for i in active}) == 2]
                    candidates = decisions[active]["candidates"]
                    assert [q for q, _ in candidates] == options
                    assert all(np.isfinite(v) and v >= 0 for _, v in candidates)
                    q = decisions[active]["chosen_q"]
                    assert step == {"q": q, "a": int(bits[pos, q])}
                    active = tuple(i for i in active if bits[i, q] == bits[pos, q])
                assert {g_plans[i] for i in active} == {case["scorer_plan"]}
            assert visited == set(decisions)
            ent_tree = j217.build_entropy_tree(g_obs, g_plans)
            ctrl_group = ctrl_seed["groups"][g_idx]

            for local_pos, c in enumerate(g_saved["cases"]):
                assert c["pos"] == local_pos
                assert c["nearest"] == g_plans[local_pos]
                assert j216.verify_coordinate_transcript(
                    ent_tree,
                    g_obs[local_pos],
                    c["entropy_plan"],
                    c["entropy_resolved"],
                    c["entropy_transcript"],
                )
                # Verify scorer transcript matches actual bits of g_obs[local_pos]
                for step in c["scorer_transcript"]:
                    assert step["a"] == j216.read_bit(g_obs[local_pos], step["q"])
                assert c["scorer_reads"] == len(c["scorer_transcript"])
                assert c["entropy_reads"] == len(c["entropy_transcript"])

                ctrl_case = ctrl_group["cases"][local_pos]
                assert c["greedy_reads"] == ctrl_case["greedy_reads"]
                assert c["optimal_reads"] == ctrl_case["primary_reads"]

                s_reads_all.append(c["scorer_reads"])
                e_reads_all.append(c["entropy_reads"])
                g_reads_all.append(c["greedy_reads"])
                o_reads_all.append(c["optimal_reads"])
                if c["scorer_resolved"]:
                    s_resolved_all += 1
                if c["scorer_resolved"] and c["scorer_plan"] == g_plans[local_pos]:
                    s_exact_all += 1
                if c["scorer_resolved"] and c["scorer_plan"] is not None:
                    ok = int(true_sq[g_rows[local_pos], c["scorer_plan"]] <= 0.01)
                    assert c["scorer_ok"] == ok
                    s_ok_all += ok

        assert s_res["resolved_counts"]["scorer"] == s_resolved_all
        assert s_res["exact_match_counts"]["scorer"] == s_exact_all
        assert s_res["success_counts"]["scorer"] == s_ok_all
        assert np.isclose(s_res["mean_reads"]["scorer"], float(np.mean(s_reads_all)))
        assert np.isclose(s_res["mean_reads"]["entropy"], float(np.mean(e_reads_all)))
        assert np.isclose(s_res["mean_reads"]["greedy"], float(np.mean(g_reads_all)))
        assert np.isclose(s_res["mean_reads"]["optimal"], float(np.mean(o_reads_all)))

        gates = s_res["gates"]
        assert gates["all_scorer_resolved"] == (s_resolved_all == 512)
        assert gates["exact_plan_agreement"] == (s_exact_all == 512)
        assert gates["success_ge_98"] == (s_ok_all / 512 >= 0.98)
        assert gates["beats_greedy_010"] == (
            s_res["mean_reads"]["greedy"] - s_res["mean_reads"]["scorer"] >= 0.10
        )
        assert gates["within_optimal_010"] == (
            s_res["mean_reads"]["scorer"] - s_res["mean_reads"]["optimal"] <= 0.10
        )
        assert gates["pass"] == all(
            gates[k]
            for k in (
                "all_scorer_resolved",
                "exact_plan_agreement",
                "success_ge_98",
                "beats_greedy_010",
                "within_optimal_010",
                "all_paths_valid",
            )
        )
        assert gates["stronger_beats_entropy_003"] == (
            gates["pass"]
            and (s_res["mean_reads"]["entropy"] - s_res["mean_reads"]["scorer"] >= 0.03)
        )


def test_mutation_rejection():
    obs = [(0, 0, 0, 0), (1, 0, 0, 0)]
    plans = [4, 7]
    tree, _ = j217.build_scored_tree(obs, plans, lambda _h: 0.5)
    emitted, resolved, transcript = j216.execute_coordinate_tree(
        tree, j216.make_bit_oracle(obs[0])
    )
    assert j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, transcript)
    bad = [{"q": transcript[0]["q"], "a": 1 - transcript[0]["a"]}]
    assert not j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, bad)
