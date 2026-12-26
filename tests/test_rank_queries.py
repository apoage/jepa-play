"""CPU tests for J219-rank-queries. No training, no GPU."""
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
from experiments import rank_queries as j219

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
OUT_JSON = RESULTS_DIR / "rank-queries.json"


def reference_pairs(obs, plans, emit=False):
    from collections import Counter
    from functools import cache

    bits = np.unpackbits(np.asarray(obs, dtype=np.uint8), axis=1, bitorder="little")
    questions = [frozenset(map(int, np.flatnonzero(col))) for col in bits.T]
    root = frozenset(range(len(obs)))
    nodes = {}

    @cache
    def cost(rows):
        if len({plans[i] for i in rows}) == 1:
            return 0
        choices = []
        for ones in questions:
            left, right = rows - ones, rows & ones
            if left and right:
                choices.append((cost(left) + cost(right), left, right))
        nodes[sum(2**i for i in rows)] = choices
        return len(rows) + min(c[0] for c in choices)

    def signature(choice):
        result = []
        for child in choice[1:]:
            freq = Counter(plans[i] for i in child)
            hist = Counter(freq.values()) if len(freq) > 1 else Counter()
            result.extend([tuple(hist[k] / 8 for k in range(1, 9)), len(freq) == 1])
        return tuple(result)

    total = cost(root)
    counts = [0, 0]
    pairs = [[], []]
    for mask, choices in sorted(nodes.items()):
        bucket = int(mask != 2**len(obs) - 1)
        best = min(c[0] for c in choices)
        winners = [c for c in choices if c[0] == best]
        losers = [c for c in choices if c[0] > best]
        counts[bucket] += len(winners) * len(losers)
        if emit:
            pairs[bucket].extend(signature(a) + signature(b) for a in winners for b in losers)
    return total, counts, pairs


@pytest.mark.parametrize("plans", [[0, 1, 1], list(range(4)), [0, 0, 1, 2, 3, 4, 4, 5]])
def test_pair_generation_labels_and_no_ties(plans):
    obs = [(i, 0, 0, 0) for i in range(len(plans))]
    if len(plans) == 3:
        obs[-1] = (1, 2, 0, 0)
    cost, counts, expected = reference_pairs(obs, plans, True)
    root, deeper, actual = j219.collect_group_ranking_pairs(obs, plans)
    assert cost == actual
    if len(plans) == 8:
        assert counts[1] > 0
    else:
        assert counts == [int(len(plans) == 3), 0]
    keys = "b_h0 b_p0 b_h1 b_p1 w_h0 w_p0 w_h1 w_p1".split()
    for bucket, want in zip((root, deeper), expected):
        rows = zip(*(bucket[k] for k in keys), strict=True)
        assert [tuple(tuple(v) if i % 2 == 0 else bool(v) for i, v in enumerate(row))
                for row in rows] == want


def test_independent_training_counts():
    records = json.loads((RESULTS_DIR / "reply-check.json").read_text())["seeds"]
    counts = {}
    for rec in records:
        seed = int(rec["seed"])
        bins = j216.reconstruct_clean_bins(seed, rec)
        plans = np.argmin(rec["arms"]["honest"]["pred_sq_dists"], axis=1)
        groups = np.random.default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)
        counts[str(seed)] = np.sum([
            reference_pairs([bins[i] for i in rows], plans[rows])[1] for rows in groups
        ], axis=0)
    for path in (OUT_JSON, RESULTS_DIR / "rank-queries-repeat.json"):
        meta = json.loads(path.read_text())["training"]
        for i, kind in enumerate(("root", "deeper")):
            want = {seed: n[i] for seed, n in counts.items()}
            assert meta[f"per_seed_{kind}_pairs"] == want
            assert meta[f"num_{kind}_pairs"] == sum(want.values())


def test_train_reads_only_j204(monkeypatch):
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path == RESULTS_DIR / "reply-check.json"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(j219, "NUM_GROUPS", 1)
    monkeypatch.setattr(j219, "TOTAL_CASES", 8)
    j219.build_training_dataset(RESULTS_DIR)
    with pytest.raises(AssertionError):
        (RESULTS_DIR / j219.EVAL_INPUT_FILE).read_bytes()


@pytest.mark.parametrize("mutate", [False, True])
def test_freeze_before_evaluation(monkeypatch, tmp_path, mutate):
    events = []

    def data(src):
        events.append("data")
        return {}, {}, {"train_input_sha256": "stub"}

    def fit(root, deeper):
        events.append("fit")
        params = {k: np.zeros(1, np.float32) for k in ("w1", "w2", "b1", "b2")}
        return params, {"frozen_fingerprint_before_eval": j217.param_fingerprint(params)}

    def evaluate(src, params):
        assert events == ["data", "fit"]
        events.append("eval")
        if mutate:
            params["w1"][0] += 1
        return {}, [{"gates": {"pass": True, "competitive_within_entropy_002": True}}]

    monkeypatch.setattr(j219, "build_training_dataset", data)
    monkeypatch.setattr(j219, "init_and_train_jax", fit)
    monkeypatch.setattr(j219, "evaluate_on_j213", evaluate)
    monkeypatch.setattr(j219, "render_markdown", lambda *args: "")
    payload = j219.run(tmp_path)
    assert events == ["data", "fit", "eval"]
    for field in ("frozen_verified", "overall_pass", "competitive_pass"):
        assert payload[field] == (not mutate)


def test_histogram_pure_zero_and_ties_no_dp():
    obs = [(0, 0, 0, 0), (3, 0, 0, 0)]
    plans = [1, 2]
    # Constant scorer returns 5.0, but both children are pure -> score 0.0, tie smallest q=0
    tree, decisions = j219.build_scored_tree(obs, plans, lambda _h: 5.0)
    assert tree["q"] == 0
    assert len(decisions) == 1
    assert decisions[0]["chosen_q"] == 0
    assert all(score == 0.0 for _q, score in decisions[0]["candidates"])

    # Softplus positivity on negative linear output
    params = {
        "w1": np.zeros((8, 32), dtype=np.float32),
        "b1": np.zeros((32,), dtype=np.float32),
        "w2": np.zeros((32, 1), dtype=np.float32),
        "b2": np.array([-3.0], dtype=np.float32),
    }
    scorer = j219.make_numpy_scorer(params)
    val = scorer(np.zeros((8,), dtype=np.float32))
    assert val > 0.0
    assert np.isclose(val, np.log1p(np.exp(-3.0)))


def test_scorer_prefers_pure_child_and_skips_pure_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("search during selection")

    monkeypatch.setattr(j216, "build_optimal_tree", forbidden)
    monkeypatch.setattr(j217, "collect_group_dp_examples", forbidden)
    monkeypatch.setattr(j219, "collect_group_ranking_pairs", forbidden)
    obs = [(0, 0, 0, 0), (1, 0, 0, 0), (1, 2, 0, 0)]
    plans = [0, 1, 1]
    calls = []

    def spy_score(h: np.ndarray) -> float:
        calls.append(h.copy())
        return 1.25

    tree, decisions = j219.build_scored_tree(obs, plans, spy_score)
    assert tree["q"] == 0
    assert decisions[0]["chosen_q"] == 0
    scores_by_q = dict(decisions[0]["candidates"])
    assert scores_by_q[0] == 0.0
    assert scores_by_q[9] == 1.25
    assert len(calls) == 1


def test_mutation_rejection():
    obs = [(0, 0, 0, 0), (1, 0, 0, 0)]
    plans = [4, 7]
    tree, _ = j219.build_scored_tree(obs, plans, lambda _h: 0.5)
    emitted, resolved, transcript = j216.execute_coordinate_tree(
        tree, j216.make_bit_oracle(obs[0])
    )
    assert j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, transcript)
    bad = [{"q": transcript[0]["q"], "a": 1 - transcript[0]["a"]}]
    assert not j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, bad)


@pytest.mark.parametrize("filename", ["rank-queries.json", "rank-queries-repeat.json"])
def test_persisted_artifact_replay(filename):
    OUT_JSON = RESULTS_DIR / filename
    assert OUT_JSON.exists(), "Run experiments.rank_queries first"
    saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert saved["experiment"] == "J219-rank-queries"
    assert saved["config"] == j219.protocol_config()
    assert saved["frozen_verified"] is True
    assert (
        saved["training"]["frozen_fingerprint_before_eval"]
        == saved["training"]["frozen_fingerprint_after_eval"]
    )
    assert saved["training"]["train_seeds"] == [229, 230, 231]
    assert [s["seed"] for s in saved["seeds"]] == [232, 233, 234]
    assert saved["training"]["param_count"] == 321
    assert saved["training"]["root_costs_matched_j216"] is True
    assert saved["training"]["num_root_pairs"] > 0
    assert saved["training"]["num_deeper_pairs"] > 0
    assert (
        saved["training"]["num_total_pairs"]
        == saved["training"]["num_root_pairs"] + saved["training"]["num_deeper_pairs"]
    )

    for key, name in (
        ("train_input_sha256", j219.TRAIN_INPUT_FILE),
        ("eval_input_sha256", j219.EVAL_INPUT_FILE),
        ("j217_controls_sha256", j219.J217_CONTROLS_FILE),
    ):
        assert (
            saved["hashes"][key]
            == hashlib.sha256((RESULTS_DIR / name).read_bytes()).hexdigest()
        )

    eval_payload = json.loads((RESULTS_DIR / j219.EVAL_INPUT_FILE).read_text(encoding="utf-8"))
    j213.evaluate_payload(eval_payload)

    j217_payload = json.loads(
        (RESULTS_DIR / j219.J217_CONTROLS_FILE).read_text(encoding="utf-8")
    )
    assert saved["training"]["init_fingerprint"] == j217_payload["training"]["init_fingerprint"]
    j217_by_seed = {int(s["seed"]): s for s in j217_payload["seeds"]}

    for rec, s_res in zip(eval_payload["seed_records"], saved["seeds"], strict=True):
        seed = int(rec["seed"])
        assert s_res["seed"] == seed
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        j217_seed = j217_by_seed[seed]

        groups = np.random.default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)
        assert len(s_res["groups"]) == 64

        r_reads_all, j_reads_all, e_reads_all, g_reads_all, o_reads_all = [], [], [], [], []
        r_ok_all, r_resolved_all, r_exact_all = 0, 0, 0
        root_changed = 0

        for g_idx, g_saved in enumerate(s_res["groups"]):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            j217_group = j217_seed["groups"][g_idx]
            assert g_saved["nearest"] == g_plans
            assert j217_group["nearest"] == g_plans

            for dec in g_saved["decisions"]:
                best_q = min(dec["candidates"], key=lambda pair: (pair[1], pair[0]))[0]
                assert dec["chosen_q"] == best_q

            decisions = {tuple(d["indices"]): d for d in g_saved["decisions"]}
            j217_root_q = next(
                (d["chosen_q"] for d in j217_group["decisions"] if d["indices"] == list(range(8))),
                None,
            )
            r_root_q = decisions.get(tuple(range(8)), {}).get("chosen_q")
            if j217_root_q is not None and r_root_q != j217_root_q:
                root_changed += 1

            bits = np.unpackbits(np.asarray(g_obs, dtype=np.uint8), axis=1, bitorder="little")
            visited = set()
            assert len(g_saved["cases"]) == 8
            assert len(decisions) == len(g_saved["decisions"])
            for pos, c in enumerate(g_saved["cases"]):
                ref = j217_group["cases"][pos]
                for arm in ("j217_mse", "entropy", "greedy", "optimal"):
                    key = "scorer" if arm == "j217_mse" else arm
                    assert c[arm+"_reads"] == ref[key+"_reads"]
                    assert c[arm+"_ok"] == ref[key+"_ok"]
                active = tuple(range(8))
                for step in c["ranker_transcript"]:
                    visited.add(active)
                    assert len({g_plans[i] for i in active}) > 1
                    options = [q for q in range(32) if len({bits[i, q] for i in active}) == 2]
                    cands = decisions[active]["candidates"]
                    assert [q for q, _ in cands] == options
                    assert all(np.isfinite(v) and v >= 0.0 for _, v in cands)
                    q = decisions[active]["chosen_q"]
                    assert step == {"q": q, "a": int(bits[pos, q])}
                    active = tuple(i for i in active if bits[i, q] == bits[pos, q])
                assert {g_plans[i] for i in active} == {c["ranker_plan"]}
                assert c["ranker_reads"] == len(c["ranker_transcript"])

                j217_case = j217_group["cases"][pos]
                assert c["j217_mse_reads"] == j217_case["scorer_reads"]
                assert c["entropy_reads"] == j217_case["entropy_reads"]
                assert c["greedy_reads"] == j217_case["greedy_reads"]
                assert c["optimal_reads"] == j217_case["optimal_reads"]

                r_reads_all.append(c["ranker_reads"])
                j_reads_all.append(c["j217_mse_reads"])
                e_reads_all.append(c["entropy_reads"])
                g_reads_all.append(c["greedy_reads"])
                o_reads_all.append(c["optimal_reads"])
                if c["ranker_resolved"]:
                    r_resolved_all += 1
                if c["ranker_resolved"] and c["ranker_plan"] == g_plans[pos]:
                    r_exact_all += 1
                if c["ranker_resolved"] and c["ranker_plan"] is not None:
                    ok = int(true_sq[g_rows[pos], c["ranker_plan"]] <= 0.01)
                    assert c["ranker_ok"] == ok
                    r_ok_all += ok
            assert visited == set(decisions)

        assert s_res["root_decisions_changed_vs_j217"] == root_changed
        assert s_res["resolved_counts"]["ranker"] == r_resolved_all
        assert s_res["exact_match_counts"]["ranker"] == r_exact_all
        assert s_res["success_counts"]["ranker"] == r_ok_all
        assert np.isclose(s_res["mean_reads"]["ranker"], float(np.mean(r_reads_all)))
        assert np.isclose(s_res["mean_reads"]["j217_mse"], float(np.mean(j_reads_all)))
        assert np.isclose(s_res["mean_reads"]["entropy"], float(np.mean(e_reads_all)))
        assert np.isclose(s_res["mean_reads"]["greedy"], float(np.mean(g_reads_all)))
        assert np.isclose(s_res["mean_reads"]["optimal"], float(np.mean(o_reads_all)))

        gates = s_res["gates"]
        assert gates["all_ranker_resolved"] == (r_resolved_all == 512)
        assert gates["exact_plan_agreement"] == (r_exact_all == 512)
        assert gates["success_ge_98"] == (r_ok_all / 512 >= 0.98)
        assert gates["beats_greedy_010"] == (
            s_res["mean_reads"]["greedy"] - s_res["mean_reads"]["ranker"] >= 0.10
        )
        assert gates["beats_j217_007"] == (
            s_res["mean_reads"]["j217_mse"] - s_res["mean_reads"]["ranker"] >= 0.07
        )
        assert gates["within_optimal_005"] == (
            s_res["mean_reads"]["ranker"] - s_res["mean_reads"]["optimal"] <= 0.05
        )
        assert gates["pass"] == all(
            gates[k]
            for k in (
                "all_ranker_resolved",
                "exact_plan_agreement",
                "success_ge_98",
                "beats_greedy_010",
                "beats_j217_007",
                "within_optimal_005",
                "all_paths_valid",
            )
        )
        assert gates["competitive_within_entropy_002"] == (
            gates["pass"]
            and (s_res["mean_reads"]["ranker"] - s_res["mean_reads"]["entropy"] <= 0.02)
        )

        assert s_res["total_reads"] == dict(ranker=sum(r_reads_all), j217_mse=sum(j_reads_all),
                                           entropy=sum(e_reads_all), greedy=sum(g_reads_all),
                                           optimal=sum(o_reads_all))
    assert saved["overall_pass"] == all(s["gates"]["pass"] for s in saved["seeds"])
    assert saved["competitive_pass"] == all(
        s["gates"]["competitive_within_entropy_002"] for s in saved["seeds"]
    )
