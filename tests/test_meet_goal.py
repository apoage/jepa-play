"""Independent replay and gate verification for J245 meet-in-the-middle planning."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import goal_rollout as gr
from experiments import meet_goal as mg


def _replay(row: dict):
    held = np.array(row["held_clauses"], dtype=np.int32)
    starts = np.array(row["starts"], dtype=np.int32)
    goals = np.array(row["goals"], dtype=np.int32)

    assert held.shape == (512, 24, 3)
    assert starts.shape == (512,)
    assert goals.shape == (512,)

    assert mg.digest(held) == row["sha256"]["held_clauses"]
    assert mg.digest(starts) == row["sha256"]["starts"]
    assert mg.digest(goals) == row["sha256"]["goals"]

    # Independently regenerate test graphs and sampled goals
    regenerated = mg.tr.generate_test(row["seed"])
    np.testing.assert_array_equal(held, regenerated["held_clauses"])
    np.testing.assert_array_equal(starts, regenerated["starts"])
    ranks = np.random.default_rng(row["seed"] * 1000 + 35).integers(0, 12, size=512)
    expected_goals = [sorted(set(c[c < 24]))[idx] for c, idx in zip(held, ranks)]
    np.testing.assert_array_equal(goals, expected_goals)

    # Check update counts & comparisons
    assert row["update_counts"] == {"meet": 12, "forward": 30, "wrong_inverse": 12}
    assert row["comparisons"] == {"meet": 16, "forward": 16, "wrong_inverse": 16}

    choices = {}
    accepted = {}
    for name in ("meet", "forward", "wrong_inverse"):
        sims = np.array(row["sims"][name], dtype=np.float32)
        c = np.array(row["choices"][name], dtype=np.int32)
        a = np.array(row["accepted"][name], dtype=bool)
        assert sims.shape == (512, 16)
        assert c.shape == (512,)
        assert a.shape == (512,)
        assert mg.digest(sims) == row["sha256"]["sims"][name]
        assert mg.digest(c) == row["sha256"]["choices"][name]
        assert mg.digest(a) == row["sha256"]["accepted"][name]
        np.testing.assert_array_equal(c, np.argmax(sims, axis=-1))
        np.testing.assert_array_equal(a, np.max(sims, axis=-1) >= mg.THRESHOLD)
        choices[name] = c
        accepted[name] = a

    # Independent symbolic execution
    sym_end = gr.symbolic_endpoints(held, starts)
    for i, graph in enumerate(held):
        edges = {}
        for clause in graph:
            verb, = [v for v in clause if v >= 24]
            a, b = [v for v in clause if v < 24]
            relation, reverse = divmod(int(verb)-24, 2)
            src, dst = (b, a) if reverse else (a, b)
            edges[src, relation] = dst
        assert len(edges) == 24
        for code in range(16):
            state = starts[i]
            for bit in format(code, "04b"):
                state = edges[state, int(bit)]
            assert state == sym_end[i, code]
    expected_metrics = mg.compute_metrics(choices, accepted, goals, sym_end)
    assert row["metrics"] == expected_metrics

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = mg.evaluate_gates(
        expected_metrics,
        row["update_counts"],
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_suffix_direction_mapping():
    """Verify backward path (a0, a1) maps to forward suffix (a1, a0)."""
    for p_idx in range(mg.NUM_PLANS):
        b0, b1, b2, b3 = [int(x) for x in mg.PLANS[p_idx]]
        assert int(mg.PLAN_F_IDX[p_idx]) == b0 * 2 + b1
        # Backward steps from goal are (a0=b3, a1=b2); reversing gives forward suffix (b2, b3)
        assert int(mg.PLAN_B_IDX[p_idx]) == b3 * 2 + b2


def test_tie_break_and_threshold():
    sims = np.zeros((2, 16), dtype=np.float32)
    sims[0, 3] = 0.80
    sims[0, 7] = 0.80  # tie -> pick 3
    sims[1, 3] = 0.799
    sims[1, 7] = 0.799
    choices = np.argmax(sims, axis=-1)
    accepted = np.max(sims, axis=-1) >= mg.THRESHOLD
    assert int(choices[0]) == 3 and bool(accepted[0]) is True
    assert int(choices[1]) == 3 and bool(accepted[1]) is False


def test_gates_mutation_rejection():
    metrics = dict(
        denominators=dict(total_goals=512, reachable=400, unreachable=112),
        planners={
            "meet": dict(
                reachable_accepted_correct=392, reachable_accepted_correct_rate=0.98,
                false_abstention=4, false_abstention_rate=0.01,
                wrong_plans=4, wrong_plan_rate=0.01,
                unreachable_accepted=0, unreachable_accepted_rate=0.0,
                raw_reachable_correct=396, raw_reachable_correct_rate=0.99,
            ),
            "forward": dict(
                reachable_accepted_correct=396, reachable_accepted_correct_rate=0.99,
                false_abstention=2, false_abstention_rate=0.005,
                wrong_plans=2, wrong_plan_rate=0.005,
                unreachable_accepted=0, unreachable_accepted_rate=0.0,
                raw_reachable_correct=398, raw_reachable_correct_rate=0.995,
            ),
            "wrong_inverse": dict(
                reachable_accepted_correct=20, reachable_accepted_correct_rate=0.05,
                false_abstention=350, false_abstention_rate=0.875,
                wrong_plans=30, wrong_plan_rate=0.075,
                unreachable_accepted=5, unreachable_accepted_rate=0.04,
                raw_reachable_correct=40, raw_reachable_correct_rate=0.10,
            ),
        },
        comparison=dict(changed_plans=1, alternate_correct=1, meet_minus_forward_pp=-1.0, meet_minus_wrong_inverse_raw_pp=88.0),
    )
    updates = {"meet": 12, "forward": 30, "wrong_inverse": 12}
    assert mg.evaluate_gates(metrics, updates, True, True, True)["passed"] is True
    assert mg.evaluate_gates(metrics, updates, True, False, True)["passed"] is False
    assert mg.evaluate_gates(metrics, {"meet": 13, "forward": 30, "wrong_inverse": 12}, True, True, True)["passed"] is False

    bad_count = json.loads(json.dumps(metrics))
    bad_count["denominators"]["unreachable"] = 49
    assert mg.evaluate_gates(bad_count, updates, True, True, True)["prerequisites_passed"] is False

    bad_gap = json.loads(json.dumps(metrics))
    bad_gap["planners"]["meet"]["reachable_accepted_correct_rate"] = 0.96
    assert mg.evaluate_gates(bad_gap, updates, True, True, True)["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/meet-goal{suffix}.json")
    assert path.exists(), "Run experiments.meet_goal first"
    payload = json.loads(path.read_text())
    assert payload["config"] == mg.CONFIG
    assert payload["passed"] == all(row["passed"] for row in payload["results"])
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(mg.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [275, 276, 277]
    for row in payload["results"]:
        assert row["training"]["n_params"] == 256
        assert row["training"]["train_cells_ok"] is True
        _replay(row)

    # Mutation rejection
    row = json.loads(json.dumps(payload["results"][0]))
    row["choices"]["meet"][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(row)
    row = json.loads(json.dumps(payload["results"][0]))
    row["gates"]["checks"]["meet_beats_wrong_inverse_40pp"] = not row["gates"]["checks"]["meet_beats_wrong_inverse_40pp"]
    with pytest.raises(AssertionError):
        _replay(row)


def test_tree_counts_real_updates_and_shares_parents(monkeypatch):
    calls = []

    def step(state, keys, values, relations, bit, rel_temp):
        calls.append(len(state))
        return 2 * state + bit[:, None]

    monkeypatch.setattr(mg.tr, "step_fn", step)
    for depth, count in [(2, 6), (4, 30)]:
        calls.clear()
        leaves, measured = mg._expand_binary_tree(np.zeros((3, 1)), None, None, None, depth, 10)
        assert calls == [3] * count
        assert measured == count
        np.testing.assert_array_equal(leaves[:, :, 0], np.tile(np.arange(2**depth), (3, 1)))
