"""Focused unit tests for experiments/reverse_key.py (no scored fits)."""
from __future__ import annotations

import inspect

import jax
import numpy as np
import pytest

from experiments.missing_action import ActionStore
from experiments.reverse_key import (
    ANISO_SCALES,
    ARMS,
    DIM,
    N_QUERIES,
    ORTHO_SCALES,
    draw_paired_data,
    evaluate_seed_verdict,
    paired_gain_loss,
    run_retrieval_policy,
    score_decisions,
)


@pytest.fixture(scope="module", autouse=True)
def _enable_x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_independent_count_and_gate_reconstruction():
    truth = np.array([0, 1, 2, 3], dtype=np.int64)
    opaque_to_true = {"op_a": 0, "op_b": 1, "op_c": 2, "op_d": 3}
    decisions_prim = ["op_a", "op_b", "op_c", None]
    decisions_base = ["op_a", "op_c", None, "op_d"]

    sp = score_decisions(decisions_prim, truth, opaque_to_true)
    sb = score_decisions(decisions_base, truth, opaque_to_true)
    assert sp["correct"] == 3
    assert sp["misses_or_ties"] == 1
    assert sp["errors"] == 1
    assert sb["correct"] == 2
    assert sb["misses_or_ties"] == 1

    gl = paired_gain_loss(sp["correct_mask"], sb["correct_mask"])
    assert gl == {"gains": 2, "losses": 1, "net": 1, "both_correct": 1, "both_wrong": 0}

    def _make_cond(rr: int, ft: int, fs: int = 128, calls: int = N_QUERIES):
        return {
            "arms": {
                "reverse_ridge": {"correct": rr, "lookup_calls": calls},
                "forward_transpose": {"correct": ft, "lookup_calls": calls},
                "forward_solve": {"correct": fs, "lookup_calls": calls},
            }
        }

    no_coll = {
        "anisotropic": {"start_hits": 0, "intermediate_hits": 0, "goal_hits": 0},
        "orthogonal": {"start_hits": 0, "intermediate_hits": 0, "goal_hits": 0},
    }
    passing = evaluate_seed_verdict(
        {"anisotropic": _make_cond(120, 108), "orthogonal": _make_cond(120, 120)},
        no_coll,
    )
    assert passing["pass"] is True

    fail_gain = evaluate_seed_verdict(
        {"anisotropic": _make_cond(120, 109), "orthogonal": _make_cond(120, 120)},
        no_coll,
    )
    assert fail_gain["aniso_gain_ge_12"] is False
    assert fail_gain["pass"] is False

    fail_ortho = evaluate_seed_verdict(
        {"anisotropic": _make_cond(125, 100), "orthogonal": _make_cond(125, 119)},
        no_coll,
    )
    assert fail_ortho["ortho_transpose_ge_120"] is False
    assert fail_ortho["pass"] is False

    fail_coll = evaluate_seed_verdict(
        {"anisotropic": _make_cond(128, 100), "orthogonal": _make_cond(128, 128)},
        {
            "anisotropic": {"start_hits": 1, "intermediate_hits": 0, "goal_hits": 0},
            "orthogonal": {"start_hits": 0, "intermediate_hits": 0, "goal_hits": 0},
        },
    )
    assert fail_coll["no_collisions"] is False
    assert fail_coll["pass"] is False

    fail_calls = evaluate_seed_verdict(
        {"anisotropic": _make_cond(128, 100, calls=127), "orthogonal": _make_cond(128, 128)},
        no_coll,
    )
    assert fail_calls["exact_calls"] is False
    assert fail_calls["pass"] is False
    assert set(ARMS) == {"reverse_ridge", "forward_transpose", "forward_solve"}


def test_policy_has_no_label_access():
    params = list(inspect.signature(run_retrieval_policy).parameters.keys())
    assert params == ["store", "starts", "goals", "key_op"]
    for forbidden in ("truth", "label", "opaque_to_true", "condition", "id_map"):
        assert forbidden not in params


def test_paired_draws_deterministic_and_balanced():
    a = draw_paired_data(53)
    b = draw_paired_data(53)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    counts = np.bincount(a["labels"], minlength=32)
    assert counts.shape == (32,)
    assert np.all(counts == 4)
    assert len(ANISO_SCALES) == DIM
    assert len(ORTHO_SCALES) == DIM


def test_noncommuting_orientation_right_multiply():
    rng = np.random.default_rng(123)
    # Non-symmetric orthogonal/anisotropic matrices where row@B != B@row.
    m0 = np.eye(2, dtype=np.float64)
    m1 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    store = ActionStore(["op_0", "op_1"], np.stack([m0, m1], axis=0))

    start = np.array([[1.0, 0.0]], dtype=np.float64)
    key_op = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)  # 90-deg CCW for left, CW for right
    goal = np.array([[1.0, 0.0]], dtype=np.float64)
    # goal @ key_op = [0, -1]; start @ m1 = [0, 1]; key_op @ goal = [0, 1].
    # With desired = [0, -1], cosine with m0=[1,0] is 0, m1=[0,1] is -1 -> winner is op_0.
    decisions, calls = run_retrieval_policy(store, start, goal, key_op)
    assert calls == 1
    assert decisions == ["op_0"]
    # Verify non-commutation explicitly on a generic vector.
    v = rng.standard_normal(2)
    assert not np.allclose(v @ key_op, key_op @ v)


def test_tie_fixture_counts_as_error():
    m = np.eye(2, dtype=np.float64)
    store = ActionStore(["op_0", "op_1"], np.stack([m, m], axis=0))
    starts = np.array([[1.0, 0.0]], dtype=np.float64)
    goals = np.array([[1.0, 0.0]], dtype=np.float64)

    decisions, calls = run_retrieval_policy(store, starts, goals, np.eye(2, dtype=np.float64))
    assert calls == 1
    assert decisions == [None]

    scored = score_decisions(decisions, np.array([0], dtype=np.int64), {"op_0": 0, "op_1": 1})
    assert scored["correct"] == 0
    assert scored["misses_or_ties"] == 1
    assert scored["errors"] == 1


def test_saved_decisions_against_external_rng():
    import json
    from pathlib import Path

    report = json.loads(Path("notes/results/reverse-key.json").read_text())
    assert [r["seed"] for r in report["seeds"]] == [53, 54, 55]
    for r in report["seeds"]:
        # Replay only the random draws before the store permutation, without fitting.
        rng = np.random.default_rng(r["seed"] + 2000)
        rng.standard_normal((33, 12, 12))
        rng.standard_normal((32, 2, 96, 12))
        mapping = {f"op_{i}": int(t) for i, t in enumerate(rng.permutation(32))}
        assert mapping == r["opaque_to_true"]
        assert sorted(r["truth"]) == sorted(list(range(32)) * 4)
        counts = {}
        for name, condition in r["conditions"].items():
            assert not any(r["checks"][name].values())
            counts[name] = {}
            for arm, result in condition["arms"].items():
                assert result["lookup_calls"] == len(result["decisions"]) == 128
                correct = sum(mapping.get(d) == t for d, t in
                              zip(result["decisions"], r["truth"], strict=True))
                assert result["correct"] == correct
                counts[name][arm] = correct
        a, o = counts["anisotropic"], counts["orthogonal"]
        expected = (a["reverse_ridge"] >= 120 and
                    a["reverse_ridge"] - a["forward_transpose"] >= 12 and
                    min(o["reverse_ridge"], o["forward_transpose"]) >= 120)
        assert r["verdict"]["pass"] == expected


def test_disjointness_boundary():
    from experiments.reverse_key import check_disjointness_jax

    nodes = np.zeros((1, 2))
    hits = check_disjointness_jax(nodes, nodes, nodes + 2e-5, nodes + 1e-5)
    assert hits == {"start_hits": 1, "intermediate_hits": 0, "goal_hits": 1}
