"""CPU tests for J216-coordinate-queries. No training, no GPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import coordinate_queries as j216
from experiments import fresh_stops as j213
from experiments import plan_groups as j215

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
OUT_JSON = RESULTS_DIR / "coordinate-queries.json"


def _tree_total_reads(node: dict) -> int:
    if "q" not in node:
        return 0
    return len(node["indices"]) + _tree_total_reads(node["0"]) + _tree_total_reads(node["1"])


def test_all_identical_plans_zero_reads():
    obs = [(i, 0, 0, 0) for i in range(8)]
    plans = [5] * 8
    for builder in (j216.build_optimal_tree, j216.build_greedy_tree):
        tree = builder(obs, plans)
        assert tree == {"plan": 5, "indices": list(range(8))}
        for o in obs:
            emitted, resolved, transcript = j216.execute_coordinate_tree(
                tree, j216.make_bit_oracle(o)
            )
            assert resolved is True
            assert emitted == 5
            assert transcript == []
            assert j216.verify_coordinate_transcript(tree, o, emitted, resolved, transcript)


def test_ties_break_to_smallest_q():
    # Two distinct observations differing in both bit 0 (q=0) and bit 1 (q=1) of field 0.
    obs = [(0, 0, 0, 0), (3, 0, 0, 0)]
    plans = [1, 2]
    opt = j216.build_optimal_tree(obs, plans)
    grd = j216.build_greedy_tree(obs, plans)
    assert opt["q"] == 0
    assert grd["q"] == 0


def test_conflicting_duplicates_unresolved():
    # Two identical observations with different predicted plans must be unresolved, not dropped.
    obs = [(10, 20, 30, 40), (10, 20, 30, 40), (11, 20, 30, 40)]
    plans = [1, 2, 3]
    for builder in (j216.build_optimal_tree, j216.build_greedy_tree):
        tree = builder(obs, plans)
        # Item 2 is separable (bit 0 of field 0 is 1), items 0 and 1 conflict.
        assert tree["q"] == 0
        e0, r0, t0 = j216.execute_coordinate_tree(tree, j216.make_bit_oracle(obs[0]))
        assert r0 is False
        assert e0 is None
        assert len(t0) == 1
        assert j216.verify_coordinate_transcript(tree, obs[0], e0, r0, t0)

        e2, r2, t2 = j216.execute_coordinate_tree(tree, j216.make_bit_oracle(obs[2]))
        assert r2 is True
        assert e2 == 3
        assert len(t2) == 1
        assert j216.verify_coordinate_transcript(tree, obs[2], e2, r2, t2)


def test_callback_spy_and_isolation():
    obs = [(i, i * 2, i * 3, i * 4) for i in range(4)]
    plans = [0, 1, 2, 3]
    tree = j216.build_optimal_tree(obs, plans)
    calls: list[int] = []
    hidden_obs = obs[2]

    def spy_oracle(q: int) -> int:
        assert isinstance(q, int)
        assert 0 <= q < 32
        calls.append(q)
        return j216.read_bit(hidden_obs, q)

    emitted, resolved, transcript = j216.execute_coordinate_tree(tree, spy_oracle)
    assert resolved is True
    assert emitted == 2
    assert calls == [step["q"] for step in transcript]


def test_independent_dp_optimality_check():
    # Brute-force optimal cost without memoization on a small 4-item group.
    obs = [(0, 1, 2, 3), (1, 1, 2, 3), (2, 0, 2, 3), (3, 0, 2, 3)]
    plans = [0, 1, 1, 2]

    def brute_cost(indices: list[int]) -> int:
        if len({plans[i] for i in indices}) == 1:
            return 0
        best = None
        for q in range(j216.NUM_QUESTIONS):
            z0 = [i for i in indices if j216.read_bit(obs[i], q) == 0]
            z1 = [i for i in indices if j216.read_bit(obs[i], q) == 1]
            if not z0 or not z1:
                continue
            c = brute_cost(z0) + brute_cost(z1) + len(indices)
            if best is None or c < best:
                best = c
        return 0 if best is None else best

    tree = j216.build_optimal_tree(obs, plans)
    assert _tree_total_reads(tree) == brute_cost(list(range(len(obs))))


def test_mutation_rejection():
    obs = [(0, 0, 0, 0), (1, 0, 0, 0)]
    plans = [4, 7]
    tree = j216.build_optimal_tree(obs, plans)
    emitted, resolved, transcript = j216.execute_coordinate_tree(
        tree, j216.make_bit_oracle(obs[0])
    )
    assert j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, transcript)

    # Wrong emitted plan
    assert not j216.verify_coordinate_transcript(tree, obs[0], 99, resolved, transcript)
    # Wrong answer bit
    bad_a = [{"q": transcript[0]["q"], "a": 1 - transcript[0]["a"]}]
    assert not j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, bad_a)
    # Wrong question index
    bad_q = [{"q": (transcript[0]["q"] + 1) % 32, "a": transcript[0]["a"]}]
    assert not j216.verify_coordinate_transcript(tree, obs[0], emitted, resolved, bad_q)
    # Wrong resolved flag
    assert not j216.verify_coordinate_transcript(tree, obs[0], emitted, False, transcript)


def test_persisted_artifact_replay_both_files():
    assert OUT_JSON.exists(), "Run experiments.coordinate_queries first"
    saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert saved["experiment"] == "J216-coordinate-queries"
    assert saved["config"] == j216.protocol_config()

    for label, filename in j216.INPUT_FILES.items():
        src_path = RESULTS_DIR / filename
        raw = src_path.read_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        saved_inp = saved["inputs"][label]
        assert saved_inp["sha256"] == expected_sha

        src_payload = json.loads(raw.decode("utf-8"))
        j213.evaluate_payload(src_payload)

        for rec, s_res in zip(src_payload["seed_records"], saved_inp["seeds"], strict=True):
            seed = int(rec["seed"])
            assert s_res["seed"] == seed
            obs_bins = j216.reconstruct_clean_bins(seed, rec)
            pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
            true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)

            groups = np.random.default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)
            assert len(s_res["groups"]) == 64

            p_reads_all = []
            g_reads_all = []
            j_reads_all = []
            p_ok_all = 0
            p_resolved_all = 0
            p_exact_all = 0

            for g_idx, g_saved in enumerate(s_res["groups"]):
                g_rows = groups[g_idx]
                g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
                g_plans = j215.nearest_plans(pred_sq[g_rows])
                assert g_saved["nearest"] == g_plans

                p_tree = j216.build_optimal_tree(g_obs, g_plans)
                g_tree = j216.build_greedy_tree(g_obs, g_plans)
                assert g_saved["primary_tree"] == p_tree

                for local_pos, c in enumerate(g_saved["cases"]):
                    assert c["pos"] == local_pos
                    assert c["nearest"] == g_plans[local_pos]
                    assert j216.verify_coordinate_transcript(
                        p_tree, g_obs[local_pos], c["primary_plan"], c["primary_resolved"], c["primary_transcript"]
                    )
                    assert j216.verify_coordinate_transcript(
                        g_tree, g_obs[local_pos], c["greedy_plan"], c["greedy_resolved"], c["greedy_transcript"]
                    )
                    p_reads_all.append(c["primary_reads"])
                    g_reads_all.append(c["greedy_reads"])
                    j_reads_all.append(c["j215_reads"])
                    if c["primary_resolved"]:
                        p_resolved_all += 1
                    if c["primary_resolved"] and c["primary_plan"] == g_plans[local_pos]:
                        p_exact_all += 1
                    if c["primary_resolved"] and c["primary_plan"] is not None:
                        ok = int(true_sq[g_rows[local_pos], c["primary_plan"]] <= 0.01)
                        assert c["primary_ok"] == ok
                        p_ok_all += ok

            assert s_res["resolved_counts"]["primary"] == p_resolved_all
            assert s_res["exact_match_counts"]["primary"] == p_exact_all
            assert s_res["success_counts"]["primary"] == p_ok_all
            assert np.isclose(s_res["mean_reads"]["primary"], float(np.mean(p_reads_all)))
            assert np.isclose(s_res["mean_reads"]["greedy"], float(np.mean(g_reads_all)))
            assert np.isclose(s_res["mean_reads"]["j215_huffman"], float(np.mean(j_reads_all)))

            b = s_res["idealized_bits_per_situation"]
            assert np.isclose(b["primary"], s_res["mean_reads"]["primary"] * 6.0)
            assert np.isclose(b["greedy"], s_res["mean_reads"]["greedy"] * 6.0)
            assert np.isclose(b["j215_huffman"], s_res["mean_reads"]["j215_huffman"] * 9.0)
            assert b["direct_id_descriptive"] == 3.0

            gates = s_res["gates"]
            assert gates["all_primary_resolved"] == (p_resolved_all == 512)
            assert gates["exact_plan_agreement"] == (p_exact_all == 512)
            assert gates["success_ge_98"] == (p_ok_all / 512 >= 0.98)
            assert gates["primary_mean_le_290"] == (s_res["mean_reads"]["primary"] <= 2.90)
            assert gates["primary_beats_greedy_010"] == (
                s_res["mean_reads"]["greedy"] - s_res["mean_reads"]["primary"] >= 0.10
            )
            assert gates["primary_bits_lt_j215"] == (b["primary"] < b["j215_huffman"])
            assert gates["pass"] == all(gates.values())


def test_independent_paths():
    from functools import lru_cache
    from experiments import action_plans

    report = json.loads(OUT_JSON.read_text())
    baseline = json.loads((RESULTS_DIR / "plan-groups.json").read_text())
    for label, filename in j216.INPUT_FILES.items():
        raw = json.loads((RESULTS_DIR / filename).read_text())
        for rec, result, old in zip(raw["seed_records"], report["inputs"][label]["seeds"],
                                    baseline["inputs"][label]["seeds"], strict=True):
            seed = rec["seed"]
            start = np.random.default_rng(seed*1000+3).uniform(0, 2*np.pi, (2, 512))
            actions = action_plans.ALL_PLANS[rec["hidden_plans"]]
            x, y = action_plans.rollout_angles_actions(*start, actions)
            bins = np.floor(np.vstack((*start, x[:, -1], y[:, -1])).T * 256/(2*np.pi)).astype("uint8")
            bits = np.unpackbits(bins, axis=1, bitorder="little")
            ids = np.argmin(rec["arms"]["honest"]["pred_sq_dists"], axis=1)
            perm = np.random.default_rng(seed*1000+41).permutation(512).reshape(64, 8)
            for rows, group, prior in zip(perm, result["groups"], old["groups"], strict=True):
                plans = ids[rows].tolist()
                ones = [frozenset(np.flatnonzero(col)) for col in bits[rows].T]

                @lru_cache(None)
                def choose(active, greedy):
                    if len({plans[i] for i in active}) == 1:
                        return 0, None
                    candidates = []
                    for q, yes in enumerate(ones):
                        a, b = active & yes, active - yes
                        if a and b:
                            cost = abs(len(a)-len(b)) if greedy else (
                                len(active) + choose(a, False)[0] + choose(b, False)[0])
                            candidates.append((cost, q))
                    return min(candidates)

                paths = [[] for _ in plans]
                blocks = [tuple(i for i, v in enumerate(plans) if v == x) for x in set(plans)]
                while len(blocks) > 1:
                    a, b, *blocks = sorted(blocks, key=lambda x: (len(x), x))
                    for i in a + b:
                        paths[i].insert(0, dict(subset=list(a), answer=i in a))
                    blocks.append(tuple(sorted(a + b)))
                for case, ref in zip(group["cases"], prior["cases"], strict=True):
                    path = paths[case["pos"]]
                    assert case["j215_transcript"] == path == ref["primary_transcript"]
                    assert case["j215_plan"] == plans[case["pos"]] == ref["primary_plan"]
                    assert case["j215_reads"] == len(path)
                    assert case["j215_ok"] == ref["primary_ok"]
                    assert case["j215_reads"] == ref["primary_reads"]
                    pos = case["pos"]
                    for arm in ("primary", "greedy"):
                        active = frozenset(range(8))
                        trace = []
                        while True:
                            _, q = choose(active, arm == "greedy")
                            if q is None:
                                break
                            a = int(pos in ones[q])
                            trace.append(dict(q=q, a=a))
                            active = active & ones[q] if a else active - ones[q]
                        assert trace == case[arm+"_transcript"]
                        assert len(trace) == case[arm+"_reads"]
                        assert case[arm+"_plan"] == plans[pos]
                choose.cache_clear()

def test_reject_modified_baseline_transcript():
    import copy

    group = json.loads(OUT_JSON.read_text())["inputs"]["fresh_stops"]["seeds"][0]["groups"][0]
    tree = j215.build_huffman_tree(group["nearest"])
    case = group["cases"][0]
    args = tree, case["pos"], case["j215_plan"]
    trace = case["j215_transcript"]
    assert j215.verify_tree_and_transcript(*args, trace)
    altered = copy.deepcopy(trace)
    altered[0]["answer"] = not altered[0]["answer"]
    assert not j215.verify_tree_and_transcript(*args, altered)
    assert not j215.verify_tree_and_transcript(*args, trace[:-1])
