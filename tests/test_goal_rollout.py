"""Independent replay and gate verification for J244 goal rollout."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import goal_rollout as gr


def _replay(row: dict):
    held = np.array(row["held_clauses"], dtype=np.int32)
    starts = np.array(row["starts"], dtype=np.int32)
    goals = np.array(row["goals"], dtype=np.int32)
    sims = np.array(row["sims"], dtype=np.float32)
    choices = np.array(row["choices"], dtype=np.int32)
    accepted = np.array(row["accepted"], dtype=bool)
    ctrl_choices = {k: np.array(v, dtype=np.int32) for k, v in row["controls"].items()}

    assert held.shape == (512, 24, 3)
    assert starts.shape == (512,)
    assert goals.shape == (512, 12)
    assert sims.shape == (512, 12, 16)
    assert choices.shape == (512, 12)
    assert accepted.shape == (512, 12)

    assert gr.digest(held) == row["sha256"]["held_clauses"]
    assert gr.digest(starts) == row["sha256"]["starts"]
    assert gr.digest(goals) == row["sha256"]["goals"]
    assert gr.digest(choices) == row["sha256"]["choices"]
    assert gr.digest(accepted) == row["sha256"]["accepted"]
    for k in gr.CONTROLS:
        assert gr.digest(ctrl_choices[k]) == row["sha256"]["controls"][k]
    np.testing.assert_array_equal(ctrl_choices["goal_blind"], 0)

    assert gr.digest(sims) == row["sha256"]["sims"]
    # Verify tie-break (lexicographic first) and threshold (0.80) on exact sims
    expected_choices = np.argmax(sims, axis=-1)
    np.testing.assert_array_equal(choices, expected_choices)
    expected_accepted = np.max(sims, axis=-1) >= gr.THRESHOLD
    np.testing.assert_array_equal(accepted, expected_accepted)

    sym_end = gr.symbolic_endpoints(held, starts)
    regenerated = gr.tr.generate_test(row["seed"])
    np.testing.assert_array_equal(held, regenerated["held_clauses"])
    np.testing.assert_array_equal(starts, regenerated["starts"])
    for i, graph in enumerate(held):
        edges = {}
        for clause in graph:
            verb, = [v for v in clause if v >= 24]
            a, b = [v for v in clause if v < 24]
            relation, reverse = divmod(int(verb)-24, 2)
            src, dst = (b, a) if reverse else (a, b)
            edges[src, relation] = dst
        assert len(edges) == 24
        assert set(goals[i]) == {src for src, _ in edges}
        for code in range(16):
            state = starts[i]
            for bit in format(code, "04b"):
                state = edges[state, int(bit)]
            assert state == sym_end[i, code]
    reachable = (sym_end[:, None, :] == goals[:, :, None]).any(-1)
    solved = sym_end[np.arange(512)[:, None], choices] == goals
    assert reachable.sum() == row["metrics"]["denominators"]["reachable"]
    assert (accepted & solved).sum() == row["metrics"]["exhaustive"]["reachable_accepted_correct"]
    assert (accepted & ~reachable).sum() == row["metrics"]["exhaustive"]["unreachable_accepted"]
    expected_metrics = gr.compute_metrics(choices, accepted, ctrl_choices, goals, sym_end)
    assert row["metrics"] == expected_metrics

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = gr.evaluate_gates(
        expected_metrics,
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_tie_break_and_threshold():
    endpoints = np.zeros((1, 16, 2), dtype=np.float32)
    endpoints[0, 3, 0] = 0.80
    endpoints[0, 7, 0] = 0.80  # tie with index 3 -> pick 3
    goal_embs = np.array([[[1.0, 0.0]]], dtype=np.float32)
    _, choices, accepted = gr.plan_exhaustive(endpoints, goal_embs, threshold=0.80)
    assert int(choices[0, 0]) == 3
    assert bool(accepted[0, 0]) is True

    endpoints[0, 3, 0] = 0.799
    endpoints[0, 7, 0] = 0.799
    _, choices, accepted = gr.plan_exhaustive(endpoints, goal_embs, threshold=0.80)
    assert int(choices[0, 0]) == 3
    assert bool(accepted[0, 0]) is False


def test_gates_mutation_rejection():
    metrics = dict(
        denominators=dict(total_goals=400, reachable=200, unreachable=200, forced_0=100, forced_1=100, both=0),
        exhaustive=dict(
            reachable_accepted_correct=196,
            reachable_accepted_correct_rate=0.98,
            false_abstention=2,
            false_abstention_rate=0.01,
            wrong_plans=2,
            wrong_plan_rate=0.01,
            unreachable_accepted=0,
            unreachable_accepted_rate=0.0,
            forced_0_correct=98,
            forced_0_acc=0.98,
            forced_1_correct=98,
            forced_1_acc=0.98,
        ),
        controls={
            "greedy": dict(raw_reachable_correct=20, raw_reachable_correct_rate=0.10, margin_pp=88.0),
            "zero_bonus": dict(raw_reachable_correct=20, raw_reachable_correct_rate=0.10, margin_pp=88.0),
            "goal_blind": dict(raw_reachable_correct=20, raw_reachable_correct_rate=0.10, margin_pp=88.0),
        },
    )
    assert gr.evaluate_gates(metrics, True, True, True)["passed"] is True
    assert gr.evaluate_gates(metrics, True, False, True)["passed"] is False

    bad_count = json.loads(json.dumps(metrics))
    bad_count["denominators"]["forced_0"] = 99
    assert gr.evaluate_gates(bad_count, True, True, True)["prerequisites_passed"] is False

    bad_margin = json.loads(json.dumps(metrics))
    bad_margin["controls"]["greedy"]["raw_reachable_correct_rate"] = 0.60
    assert gr.evaluate_gates(bad_margin, True, True, True)["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/goal-rollout{suffix}.json")
    assert path.exists(), "Run experiments.goal_rollout first"
    payload = json.loads(path.read_text())
    assert payload["config"] == gr.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(gr.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [272, 273, 274]
    for row in payload["results"]:
        assert row["training"]["n_params"] == 256
        assert row["training"]["train_cells_ok"] is True
        _replay(row)

    # Mutation rejection
    row = json.loads(json.dumps(payload["results"][0]))
    row["choices"][0][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(row)
    row = json.loads(json.dumps(payload["results"][0]))
    row["gates"]["checks"]["beats_greedy_40pp"] = not row["gates"]["checks"]["beats_greedy_40pp"]
    with pytest.raises(AssertionError):
        _replay(row)
