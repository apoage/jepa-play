"""Independent replay and unit verification for J247 predecessor-set search."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import converging_paths as cp
from experiments import goal_rollout as gr
from experiments import meet_goal as mg
from experiments import predecessor_set as ps


def _symbolic_exec(clauses: np.ndarray, starts: np.ndarray) -> np.ndarray:
    out = np.empty((len(starts), 16), dtype=np.int32)
    for i, graph in enumerate(clauses):
        edges = {}
        for clause in graph:
            verb, = [int(v) for v in clause if v >= 24]
            a, b = [int(v) for v in clause if v < 24]
            relation, reverse = divmod(verb - 24, 2)
            src, dst = (b, a) if reverse else (a, b)
            edges[src, relation] = dst
        assert len(edges) == 24
        for code in range(16):
            state = int(starts[i])
            for bit in format(code, "04b"):
                state = edges[state, int(bit)]
            out[i, code] = state
    return out


def _replay(row: dict):
    orig = np.array(row["original_clauses"], dtype=np.int32)
    merged = np.array(row["merged_clauses"], dtype=np.int32)
    starts = np.array(row["starts"], dtype=np.int32)
    goals = np.array(row["goals"], dtype=np.int32)

    assert orig.shape == (512, 24, 3)
    assert merged.shape == (512, 24, 3)
    assert starts.shape == (512,)
    assert goals.shape == (512,)

    assert ps.digest(orig) == row["sha256"]["original_clauses"]
    assert ps.digest(merged) == row["sha256"]["merged_clauses"]
    assert ps.digest(starts) == row["sha256"]["starts"]
    assert ps.digest(goals) == row["sha256"]["goals"]

    regenerated = ps.tr.generate_test(row["seed"])
    np.testing.assert_array_equal(orig, regenerated["held_clauses"])
    np.testing.assert_array_equal(starts, regenerated["starts"])
    ranks = np.random.default_rng(row["seed"] * 1000 + 35).integers(0, 12, size=512)
    expected_goals = [sorted(set(int(v) for v in c.ravel() if v < 24))[idx] for c, idx in zip(orig, ranks)]
    np.testing.assert_array_equal(goals, expected_goals)
    np.testing.assert_array_equal(merged, cp.build_merged_clauses(orig, row["seed"]))
    assert cp.verify_paired_intervention(orig, merged) is True

    orig_sym = _symbolic_exec(orig, starts)
    merged_sym = _symbolic_exec(merged, starts)
    np.testing.assert_array_equal(orig_sym, gr.symbolic_endpoints(orig, starts))
    np.testing.assert_array_equal(merged_sym, gr.symbolic_endpoints(merged, starts))

    expected_metrics = {}
    for v, sym in (("original", orig_sym), ("merged", merged_sym)):
        choices, accepted = {}, {}
        for method in ("set", "collapse"):
            counts = row["counts"][v][method]
            root, first, second = counts["state_counts_by_depth"]
            assert root == len(goals)
            requests = 2 * (root + first)
            assert counts["clause_scans"] == 24 * requests
            assert counts["midpoint_comparisons"] == 4 * second
            assert counts["multi_hit_requests"] <= requests - counts["empty_requests"]
            if method == "collapse":
                assert first + second == requests - counts["empty_requests"]
            else:
                assert first + second >= requests - counts["empty_requests"] + counts["multi_hit_requests"]
        for name in ps.PLANNERS:
            s = np.array(row[v]["sims"][name], dtype=np.float32)
            c = np.array(row[v]["choices"][name], dtype=np.int32)
            a = np.array(row[v]["accepted"][name], dtype=bool)
            assert s.shape == (512, 16)
            assert c.shape == (512,)
            assert a.shape == (512,)
            assert ps.digest(s) == row["sha256"][v]["sims"][name]
            assert ps.digest(c) == row["sha256"][v]["choices"][name]
            assert ps.digest(a) == row["sha256"][v]["accepted"][name]
            np.testing.assert_array_equal(c, np.argmax(s, axis=-1))
            np.testing.assert_array_equal(a, np.max(s, axis=-1) >= mg.THRESHOLD)
            choices[name], accepted[name] = c, a
            pm = row["metrics"][v]["planners"][name]
            ok = sym[np.arange(len(goals)), c] == goals
            possible = (sym == goals[:, None]).any(axis=1)
            assert pm["silent_wrong_all"] == int((a & ~ok).sum())
            assert pm["false_abstention"] == int((possible & ~a).sum())
            assert pm["reachable_accepted_correct"] == int((a & ok).sum())
            assert pm["unreachable_accepted"] == int((a & ~possible).sum())
        expected_metrics[v] = ps.compute_variant_metrics(choices, accepted, goals, sym)
        assert row["metrics"][v] == expected_metrics[v]

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = ps.evaluate_gates(
        expected_metrics["original"],
        expected_metrics["merged"],
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
        True,
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_zero_one_multiple_predecessors_and_suffix_direction():
    # Orthogonal basis in R^6
    basis = np.eye(6, dtype=np.float32)
    goal = basis[0]
    p1 = basis[1]
    p2 = basis[2]
    m1 = basis[3]
    m2 = basis[4]
    unused = basis[5]

    # Case 1: zero predecessors -> all plans return missing sentinel -2.0
    sims0, st0 = ps.reverse_search_single(
        goal,
        keys_norm=np.stack([p1]),
        values_norm=np.stack([unused]),
        rel_probs=np.array([[1.0, 0.0]], dtype=np.float32),
        fwd_mid=np.stack([m1, m2, unused, unused]),
        collapse=False,
    )
    assert np.all(sims0 == ps.MISSING_SENTINEL)
    assert st0["state_counts_by_depth"] == [1, 0, 0]
    assert st0["empty_requests"] == 2

    # Case 2: one predecessor chain goal <-(b3=1)- p1 <-(b2=0)- m1
    # Forward suffix is (b2=0, b3=1), so compatible plans end in 01 (indices 1, 5, 9, 13).
    keys_one = np.stack([p1, m1])
    vals_one = np.stack([goal, p1])
    rel_one = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    fwd_mid_one = np.stack([m1, unused, unused, unused])  # f_idx=0 (00) matches m1
    sims1, st1 = ps.reverse_search_single(goal, keys_one, vals_one, rel_one, fwd_mid_one, collapse=False)
    assert st1["state_counts_by_depth"] == [1, 1, 1]
    assert st1["multi_hit_requests"] == 0
    # Only plan 0001 (index 1) has f_idx=0 and suffix=01
    assert sims1[1] == pytest.approx(1.0)
    assert np.all(sims1[[0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15]] == ps.MISSING_SENTINEL)

    # Case 3: multiple predecessors at depth 1 (both p1 and p2 -> goal on action 1),
    # then m1 -> p1 on action 0, m2 -> p2 on action 0.
    # Set planner keeps p1 and p2 separate and matches m1 cleanly (score 1.0).
    # Collapse planner averages (p1 + p2)/sqrt(2), whose cosine to p1 is 1/sqrt(2) < 0.80, so depth 2 dies.
    keys_mul = np.stack([p1, p2, m1, m2])
    vals_mul = np.stack([goal, goal, p1, p2])
    rel_mul = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    sims_set, st_set = ps.reverse_search_single(goal, keys_mul, vals_mul, rel_mul, fwd_mid_one, collapse=False)
    sims_col, st_col = ps.reverse_search_single(goal, keys_mul, vals_mul, rel_mul, fwd_mid_one, collapse=True)
    assert st_set["state_counts_by_depth"] == [1, 2, 2]
    assert st_set["multi_hit_requests"] == 1
    assert sims_set[1] == pytest.approx(1.0)
    assert st_col["state_counts_by_depth"] == [1, 1, 0]
    assert np.all(sims_col == ps.MISSING_SENTINEL)


def test_merged_graph_invariants():
    orig = ps.tr.generate_test(281)["held_clauses"][:8]
    merged = cp.build_merged_clauses(orig, 281)
    assert cp.verify_paired_intervention(orig, merged) is True
    for i in range(len(orig)):
        succ = gr.parse_graph_tokens(merged[i])
        for r in (0, 1):
            deg = Counter(succ[r].values())
            assert len(deg) == 6
            assert set(deg.values()) == {2}
            assert all(succ[r][u] != u for u in succ[r])
        assert all(succ[0][u] != succ[1][u] for u in succ[0])


def test_tie_break_and_threshold():
    sims = np.zeros((2, 16), dtype=np.float32)
    sims[0, 3] = 0.80
    sims[0, 7] = 0.80
    sims[1, 3] = 0.799
    sims[1, 7] = 0.799
    assert int(np.argmax(sims[0])) == 3 and bool(np.max(sims[0]) >= mg.THRESHOLD) is True
    assert int(np.argmax(sims[1])) == 3 and bool(np.max(sims[1]) >= mg.THRESHOLD) is False


def test_gates_mutation_rejection():
    def _m(reach=350, unreach=162, fwd_ok=0.99, meet_ok=0.40, set_ok=0.98, col_ok=0.60, ua=0.0, silent=0.0):
        def _p(ok, ua_r=0.0, sw=0.0):
            return dict(
                reachable_accepted_correct=int(reach * ok),
                reachable_accepted_correct_rate=ok,
                false_abstention=0, false_abstention_rate=0.0,
                wrong_plans=0, wrong_plan_rate=0.0,
                unreachable_accepted=0, unreachable_accepted_rate=ua_r,
                silent_wrong_all=int(512 * sw), silent_wrong_all_rate=sw,
            )
        return dict(
            denominators=dict(total_goals=512, reachable=reach, unreachable=unreach),
            planners=dict(forward=_p(fwd_ok), meet=_p(meet_ok), set=_p(set_ok, ua, silent), collapse=_p(col_ok)),
        )

    ok_g = ps.evaluate_gates(_m(), _m(), True, True, True, True)
    assert ok_g["passed"] is True
    assert ok_g["branching_benefit"] is True
    assert ps.evaluate_gates(_m(), _m(), True, False, True, True)["passed"] is False
    assert ps.evaluate_gates(_m(), _m(), True, True, True, False)["prerequisites_passed"] is False
    assert ps.evaluate_gates(_m(), _m(silent=0.02), True, True, True, True)["passed"] is False
    assert ps.evaluate_gates(_m(), _m(meet_ok=0.60, set_ok=0.98), True, True, True, True)["passed"] is False
    assert ps.evaluate_gates(_m(), _m(col_ok=0.80, set_ok=0.98), True, True, True, True)["branching_benefit"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/predecessor-set{suffix}.json")
    assert path.exists(), "Run experiments.predecessor_set first"
    payload = json.loads(path.read_text())
    assert payload["config"] == ps.CONFIG
    assert payload["passed"] == all(row["passed"] for row in payload["results"])
    assert payload["branching_benefit"] == all(row["gates"]["branching_benefit"] for row in payload["results"])
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(ps.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [281, 282, 283]
    for row in payload["results"]:
        assert row["training"]["n_params"] == 256
        assert row["training"]["train_cells_ok"] is True
        _replay(row)

    # Mutation rejection
    bad = json.loads(json.dumps(payload["results"][0]))
    bad["merged"]["choices"]["set"][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(bad)
