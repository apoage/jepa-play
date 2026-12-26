"""Independent replay and gate verification for J246 converging paths."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import converging_paths as cp
from experiments import goal_rollout as gr
from experiments import meet_goal as mg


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

    assert cp.digest(orig) == row["sha256"]["original_clauses"]
    assert cp.digest(merged) == row["sha256"]["merged_clauses"]
    assert cp.digest(starts) == row["sha256"]["starts"]
    assert cp.digest(goals) == row["sha256"]["goals"]

    # Independently regenerate test graphs, goals, and merged clauses
    regenerated = cp.tr.generate_test(row["seed"])
    np.testing.assert_array_equal(orig, regenerated["held_clauses"])
    np.testing.assert_array_equal(starts, regenerated["starts"])
    ranks = np.random.default_rng(row["seed"] * 1000 + 35).integers(0, 12, size=512)
    expected_goals = [sorted(set(int(v) for v in c.ravel() if v < 24))[idx] for c, idx in zip(orig, ranks)]
    np.testing.assert_array_equal(goals, expected_goals)
    np.testing.assert_array_equal(merged, cp.build_merged_clauses(orig, row["seed"]))
    assert cp.verify_paired_intervention(orig, merged) is True

    # Verify update counts & comparisons
    for v in cp.VARIANTS:
        assert row["update_counts"][v] == {"meet": 12, "forward": 30, "wrong_inverse": 12}
        assert row["comparisons"][v] == {"meet": 16, "forward": 16, "wrong_inverse": 16}

    orig_sym = _symbolic_exec(orig, starts)
    merged_sym = _symbolic_exec(merged, starts)
    np.testing.assert_array_equal(orig_sym, gr.symbolic_endpoints(orig, starts))
    np.testing.assert_array_equal(merged_sym, gr.symbolic_endpoints(merged, starts))

    expected_metrics = {}
    for v, sym in (("original", orig_sym), ("merged", merged_sym)):
        choices, accepted, sims = {}, {}, {}
        for name in cp.PLANNERS:
            s = np.array(row[v]["sims"][name], dtype=np.float32)
            c = np.array(row[v]["choices"][name], dtype=np.int32)
            a = np.array(row[v]["accepted"][name], dtype=bool)
            assert s.shape == (512, 16)
            assert c.shape == (512,)
            assert a.shape == (512,)
            assert cp.digest(s) == row["sha256"][v]["sims"][name]
            assert cp.digest(c) == row["sha256"][v]["choices"][name]
            assert cp.digest(a) == row["sha256"][v]["accepted"][name]
            np.testing.assert_array_equal(c, np.argmax(s, axis=-1))
            np.testing.assert_array_equal(a, np.max(s, axis=-1) >= mg.THRESHOLD)
            sims[name], choices[name], accepted[name] = s, c, a
            pm = row["metrics"][v]["planners"][name]
            ok = sym[np.arange(len(goals)), c] == goals
            possible = (sym == goals[:, None]).any(axis=1)
            assert pm["silent_wrong_all"] == int((a & ~ok).sum())
            assert pm["false_abstention"] == int((possible & ~a).sum())
            assert pm["reachable_accepted_correct"] == int((a & ok).sum())
            assert pm["unreachable_accepted"] == int((a & ~possible).sum())
        expected_metrics[v] = cp.compute_variant_metrics(choices, accepted, sims, goals, sym)
        assert row["metrics"][v] == expected_metrics[v]

    assert row["reachability_shift"] == cp.compute_reachability_shift(orig_sym, merged_sym, goals)

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = cp.evaluate_gates(
        expected_metrics["original"],
        expected_metrics["merged"],
        row["update_counts"]["original"],
        row["update_counts"]["merged"],
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
        True,
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_merged_graph_invariants():
    orig = cp.tr.generate_test(278)["held_clauses"][:8]
    merged = cp.build_merged_clauses(orig, 278)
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
    def _m(reach=350, unreach=162, meet_ok=0.98, fwd_ok=0.99, meet_ua=0.0, fwd_ua=0.0, silent_all=0.0):
        return dict(
            denominators=dict(total_goals=512, reachable=reach, unreachable=unreach),
            planners={
                "meet": dict(
                    reachable_accepted_correct=int(reach * meet_ok),
                    reachable_accepted_correct_rate=meet_ok,
                    false_abstention=0, false_abstention_rate=0.0,
                    wrong_plans=0, wrong_plan_rate=0.0,
                    unreachable_accepted=0, unreachable_accepted_rate=meet_ua,
                    raw_reachable_correct=int(reach * meet_ok),
                    raw_reachable_correct_rate=meet_ok,
                    silent_wrong_all=int(512 * silent_all),
                    silent_wrong_all_rate=silent_all,
                ),
                "forward": dict(
                    reachable_accepted_correct=int(reach * fwd_ok),
                    reachable_accepted_correct_rate=fwd_ok,
                    false_abstention=0, false_abstention_rate=0.0,
                    wrong_plans=0, wrong_plan_rate=0.0,
                    unreachable_accepted=0, unreachable_accepted_rate=fwd_ua,
                    raw_reachable_correct=int(reach * fwd_ok),
                    raw_reachable_correct_rate=fwd_ok,
                    silent_wrong_all=0, silent_wrong_all_rate=0.0,
                ),
                "wrong_inverse": dict(
                    reachable_accepted_correct=10, reachable_accepted_correct_rate=0.03,
                    false_abstention=0, false_abstention_rate=0.0,
                    wrong_plans=0, wrong_plan_rate=0.0,
                    unreachable_accepted=0, unreachable_accepted_rate=0.0,
                    raw_reachable_correct=35, raw_reachable_correct_rate=0.10,
                    silent_wrong_all=0, silent_wrong_all_rate=0.0,
                ),
            },
            comparison=dict(changed_plans=0, alternate_correct=0, meet_minus_forward_pp=0.0, meet_minus_wrong_inverse_raw_pp=88.0),
        )

    u = {"meet": 12, "forward": 30, "wrong_inverse": 12}
    assert cp.evaluate_gates(_m(), _m(), u, u, True, True, True, True)["passed"] is True
    assert cp.evaluate_gates(_m(), _m(), u, u, True, False, True, True)["passed"] is False
    assert cp.evaluate_gates(_m(), _m(), u, u, True, True, True, False)["prerequisites_passed"] is False
    assert cp.evaluate_gates(_m(), _m(silent_all=0.02), u, u, True, True, True, True)["passed"] is False
    assert cp.evaluate_gates(_m(), _m(meet_ok=0.96, fwd_ok=0.99), u, u, True, True, True, True)["passed"] is False
    assert cp.evaluate_gates(_m(), _m(reach=149), u, u, True, True, True, True)["prerequisites_passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/converging-paths{suffix}.json")
    assert path.exists(), "Run experiments.converging_paths first"
    payload = json.loads(path.read_text())
    assert payload["config"] == cp.CONFIG
    assert payload["passed"] == all(row["passed"] for row in payload["results"])
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(cp.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [278, 279, 280]
    for row in payload["results"]:
        assert row["training"]["n_params"] == 256
        assert row["training"]["train_cells_ok"] is True
        _replay(row)

    # Mutation rejection
    bad = json.loads(json.dumps(payload["results"][0]))
    bad["merged"]["choices"]["meet"][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(bad)
