"""Tests for J40 hidden-suffix retrieval and forward reranking (no scored fit)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments.hidden_suffix import (
    ARMS,
    EXPECTED_CALLS,
    JSON_PATH,
    MD_PATH,
    SUFFIXES,
    evaluate_seed_verdict,
    run_arm_policy,
    score_arm,
    select_plan_for_query,
)
from experiments.missing_action import ActionStore


@pytest.fixture(autouse=True)
def _enable_x64():
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


class _RecordingStore(ActionStore):
    """Spy store verifying noncommuting reverse order and no full-table access."""

    def __init__(self, opaque_ids, fitted_maps, return_override=None):
        super().__init__(opaque_ids, fitted_maps)
        self.queries: list[tuple[np.ndarray, np.ndarray]] = []
        self._return_override = return_override

    def lookup(self, desired_in: np.ndarray, desired_out: np.ndarray):
        self.queries.append((np.asarray(desired_in).copy(), np.asarray(desired_out).copy()))
        if self._return_override is not None:
            self.lookup_calls += 1
            return self._return_override
        return super().lookup(desired_in, desired_out)


def test_noncommuting_reverse_order():
    """Verify query key uses unit(goal @ B_b @ B_a) rather than B_a @ B_b."""
    eye = np.eye(2, dtype=np.float64)
    b0 = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.float64)
    b1 = np.array([[1.0, 0.0], [3.0, 1.0]], dtype=np.float64)
    store = _RecordingStore(["op_0"], np.stack([eye], axis=0))

    start = np.array([[1.0, 0.0]], dtype=np.float64)
    goal = np.array([[1.0, 1.0]], dtype=np.float64)
    out = run_arm_policy(store, start, goal, (eye, eye), (b0, b1))

    assert out["lookup_calls"] == 4
    keys = (b0, b1)
    for idx, (a, b) in enumerate(SUFFIXES):
        expected = goal[0] @ keys[b] @ keys[a]
        expected = expected / np.linalg.norm(expected)
        actual = store.queries[idx][1]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        if a != b:
            wrong = goal[0] @ keys[a] @ keys[b]
            wrong = wrong / np.linalg.norm(wrong)
            assert np.linalg.norm(actual - wrong) > 1e-2


def test_dedup_and_null_and_tie_fixtures():
    """Deduplicating opaque IDs crosses unique actions with all 4 suffixes; null/tie -> None."""
    eye = np.eye(2, dtype=np.float64)
    start = np.array([1.0, 0.0], dtype=np.float64)
    goal = np.array([1.0, 0.0], dtype=np.float64)

    # No candidates -> None, 0.
    plan_empty, n_empty = select_plan_for_query(start, goal, {}, (eye, eye))
    assert plan_empty is None and n_empty == 0

    # Two identical suffix maps tie -> None, 4 candidates.
    plan_tie, n_tie = select_plan_for_query(start, goal, {"op_0": eye}, (eye, eye))
    assert plan_tie is None and n_tie == 4

    # Dedup fixture in run_arm_policy: 4 identical returns -> 1 unique action -> 4 candidates.
    store = _RecordingStore(["op_0"], np.stack([eye], axis=0))
    out = run_arm_policy(store, start[None, :], goal[None, :], (eye, eye), (eye, eye))
    assert out["unique_action_counts"] == [1]
    assert out["candidate_counts"] == [4]
    assert out["picks"] == [None]

    # Null return fixture contributes nothing.
    class _AlwaysNoneStore(ActionStore):
        def lookup(self, desired_in, desired_out):
            self.lookup_calls += 1
            return None

    none_out = run_arm_policy(
        _AlwaysNoneStore(["op_0"], np.stack([eye], axis=0)),
        start[None, :],
        goal[None, :],
        (eye, eye),
        (eye, eye),
    )
    assert none_out["lookup_calls"] == 4
    assert none_out["unique_action_counts"] == [0]
    assert none_out["candidate_counts"] == [0]
    assert none_out["picks"] == [None]


def test_saved_results_reconstruct_counts_and_verdicts():
    """Independently reconstruct decisions, counts, and verdicts from saved JSON."""
    if not JSON_PATH.exists():
        pytest.skip("notes/results/hidden-suffix.json not generated yet")

    report = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert MD_PATH.exists()
    md_text = MD_PATH.read_text(encoding="utf-8")
    assert "/home/" not in md_text and "/run/" not in md_text

    for s in report["seeds"]:
        truth = [tuple(t) for t in s["truth"]]
        opaque_to_true = s["opaque_to_true"]
        assert len(truth) == 128
        assert len(set(truth)) == 128

        reconstructed = {}
        for arm in ARMS:
            a = s["arms"][arm]
            assert a["lookup_calls"] == EXPECTED_CALLS
            scored = score_arm(a, truth, opaque_to_true)
            assert scored["correct"] == a["correct"]
            assert scored["errors"] == a["errors"]
            assert scored["coverage_errors"] == a["coverage_errors"]
            assert scored["rerank_errors"] == a["rerank_errors"]
            assert scored["null_or_tie"] == a["null_or_tie"]
            reconstructed[arm] = {
                "correct": scored["correct"],
                "lookup_calls": a["lookup_calls"],
            }

        verdict = evaluate_seed_verdict(reconstructed, s["checks"])
        assert verdict == s["verdict"]


def test_jax_store_unique_and_near_tie():
    from experiments.hidden_suffix import JaxActionStore

    x = np.array([1., 0.])
    for delta, expected in [(0., None), (1e-6, None), (2e-6, "a")]:
        maps = np.array([np.eye(2), [[1., delta], [0., 1.]]])
        store = JaxActionStore.from_store(ActionStore(["a", "b"], maps, 1e-12))
        hit = store.lookup(x, x)
        assert (hit[0] if hit else None) == expected
        assert store.lookup_calls == 1


def test_independent_plan_audit():
    for s in json.loads(JSON_PATH.read_text())["seeds"]:
        rng = np.random.default_rng(s["seed"] + 2000)
        rng.standard_normal((33, 12, 12))
        rng.standard_normal((32, 2, 96, 12))
        mapping = {f"op_{i}": int(t) for i, t in enumerate(rng.permutation(32))}
        assert mapping == s["opaque_to_true"]
        order = np.random.default_rng(s["seed"] + 8000).permutation(128)
        assert s["truth"] == [[i // 4, i // 2 % 2, i % 2] for i in order]
        counts = {}
        for arm, rec in s["arms"].items():
            correct = missing = 0
            for t, p, ids, n in zip(s["truth"], rec["picks"], rec["returned_ids"],
                                    rec["candidate_counts"], strict=True):
                assert len(ids) == 4 and n == 4 * len(set(ids) - {None})
                missing += t[0] not in [mapping.get(k) for k in ids]
                if p is not None:
                    assert p[0] in ids
                    correct += [mapping[p[0]], *p[1:]] == t
            assert correct == rec["correct"]
            assert missing == rec["coverage_errors"]
            assert 128 - correct - missing == rec["rerank_errors"]
            assert rec["lookup_calls"] == 512
            counts[arm] = correct
        valid = (counts["forward_solve"] >= max(120, counts["forward_transpose"] + 12)
                 and not any(s["checks"].values()))
        assert valid == s["verdict"]["pass"]
