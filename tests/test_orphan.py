"""Tests for experiments.orphan."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import blind_eval, orphan

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/orphan.json"
J76_PATH = ROOT / "notes/results/blind-eval.json"


def test_spy_matcher_receives_only_live_rows_and_no_duplicates():
    # 4 vectors: 2 well-separated pairs.
    x = jnp.array(
        [
            [1.0, 0.05, 0.0],
            [1.0, -0.05, 0.0],
            [0.0, 0.05, 1.0],
            [0.0, -0.05, 1.0],
        ],
        dtype=jnp.float32,
    )
    countries = ["A", "A", "B", "B"]
    is_cap = [True, False, True, False]

    seen_shapes = []

    def spy_matcher(matrix):
        seen_shapes.append(tuple(int(d) for d in matrix.shape))
        return blind_eval.reciprocal_nn_match(matrix)

    res = orphan.evaluate(x, countries, is_cap, matcher=spy_matcher)
    # First call is full (4, 3), next 4 calls are live (3, 3).
    assert seen_shapes == [(4, 3), (3, 3), (3, 3), (3, 3), (3, 3)]

    for t in res["trials"]:
        flat = [idx for e in t["edges"] for idx in e]
        assert len(flat) == len(set(flat))
        assert t["deleted_id"] not in flat
        assert all(i < j for i, j in t["edges"])


def test_synthetic_false_match_when_orphan_pairs_with_other_group():
    # A0 and A1 are closest to each other; B0 is slightly closer to A1 than to anything else
    # when A0 is deleted. A0=(1,0), A1=(0.9,0.4), B0=(0.8,0.6), B1=(-1,0).
    x = jnp.array(
        [
            [1.0, 0.0],
            [0.9, 0.4358899],
            [0.8, 0.6],
            [-1.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    countries = ["A", "A", "B", "B"]
    is_cap = [True, False, True, False]

    res = orphan.evaluate(x, countries, is_cap)
    # Deleting A0 (id 0) leaves A1 (id 1) and B0 (id 2) as mutual nearest neighbors -> false match!
    t0 = res["trials"][0]
    assert t0["orphan_matched"] is True
    assert t0["false_edges"] == 1
    assert t0["false_edge_list"] == [[1, 2]]
    assert res["gates"]["checks"]["zero_false_edges_all_trials"] is False
    assert res["gates"]["checks"]["all_orphans_refused"] is False
    assert res["gates"]["passed"] is False
    assert len(res["counterexamples"]) >= 1


def test_synthetic_ties_abstain():
    # Three identical vectors plus one distinct vector -> ties abstain.
    x = jnp.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    countries = ["A", "A", "B", "B"]
    is_cap = [True, False, True, False]

    res = orphan.evaluate(x, countries, is_cap)
    # Full 4-vector pool: the 3 identical vectors tie with each other and all abstain.
    assert res["full_edges"] == []
    # Deleting A0 (id 0) breaks the 3-way tie into a false match between A1 (1) and B0 (2).
    assert res["trials"][0]["false_edge_list"] == [[1, 2]]
    # Deleting B1 (id 3) leaves the 3-way tie intact -> still abstains.
    assert res["trials"][3]["edges"] == []


def test_saved_report_independent_reconstruction_and_gates():
    assert RESULTS_PATH.is_file()
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j76 = json.loads(J76_PATH.read_text())

    assert report["eval_seed"] == 76
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["n_eval_pairs"] == 46
    assert report["n_eval_vectors"] == 92
    assert report["n_trials"] == 92
    assert report["n_pairs_remaining"] == 45
    assert report["export_file_sha256"] == j76["export_file_sha256"]

    j76_edges = sorted([int(e["i"]), int(e["j"])] for e in j76["edges"]["reciprocal"])
    assert report["full_edges"] == j76_edges

    trials = report["trials"]
    assert len(trials) == 92
    assert [t["deleted_id"] for t in trials] == list(range(92))

    countries = [t["deleted_country"] for t in trials]
    for e in j76["edges"]["greedy"]:
        assert [countries[e["i"]], countries[e["j"]]] == e["countries"]
    assert all(countries[a] == countries[b] for a, b in j76_edges)
    controls = []
    failures = []
    total_true = 0
    total_false = 0
    orphans_matched = 0
    true_counts = []
    for t in trials:
        edges = t["edges"]
        flat = [idx for e in edges for idx in e]
        assert len(flat) == len(set(flat))
        assert t["deleted_id"] not in flat
        assert all(0 <= e[0] < e[1] < 92 for e in edges)
        assert len(edges) == t["accepted_edges"]
        assert t["true_matches"] + t["false_edges"] == len(edges)
        assert len(t["false_edge_list"]) == t["false_edges"]
        d = t["deleted_id"]
        mate, = [i for i, c in enumerate(countries) if i != d and c == countries[d]]
        assert mate == t["orphan_id"]
        assert trials[mate]["deleted_is_capital"] != t["deleted_is_capital"]
        bad = [[a, b] for a, b in edges if countries[a] != countries[b]]
        orphan_edge = next((e for e in edges if mate in e), None)
        assert t["false_edge_list"] == bad
        assert t["orphan_edge"] == orphan_edge
        assert t["orphan_matched"] == (mate in flat)
        assert t["unaffected_false_edges"] == len(bad) - int(mate in flat)
        hits = len(edges) - len(bad)
        assert t["true_matches"] == hits
        assert t["coverage"] == round(hits / 45, 6)
        controls.append(sum(d not in e for e in j76_edges))
        assert t["control_true_matches"] == controls[-1]
        assert t["control_false_edges"] == 0
        assert not t["control_orphan_matched"]
        if bad:
            failures.append(dict(deleted_id=d, deleted_country=countries[d],
                                 orphan_id=mate, orphan_matched=mate in flat,
                                 orphan_edge=orphan_edge, true_matches=hits, false_edges=bad))
        total_true += hits
        total_false += t["false_edges"]
        orphans_matched += int(t["orphan_matched"])
        true_counts.append(t["true_matches"])

    s = report["summary"]
    assert s["total_true_matches"] == total_true
    assert s["total_false_edges"] == total_false
    assert s["orphans_matched"] == orphans_matched
    assert s["orphans_refused"] == 92 - orphans_matched
    assert s["min_true_matches"] == min(true_counts)
    assert s["max_true_matches"] == max(true_counts)
    assert s["median_true_matches"] == float(np.median(true_counts))

    assert s["min_coverage"] == round(min(true_counts) / 45, 6)
    assert s["max_coverage"] == round(max(true_counts) / 45, 6)
    assert s["unaffected_false_edges"] == total_false - orphans_matched
    assert report["counterexamples"] == failures
    assert report["control_summary"] == dict(total_true_matches=sum(controls),
                                             total_false_edges=0, min_true_matches=min(controls))

    expected_checks = {
        "full_j76_edges_reproduced": report["full_edges"] == j76_edges,
        "zero_false_edges_all_trials": total_false == 0,
        "all_orphans_refused": orphans_matched == 0,
        "min_true_matches_at_least_34": min(true_counts) >= 34,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())


def test_exact_live_rows():
    rows = np.arange(184, dtype=np.float32).reshape(92, 2)
    calls = []

    def spy(matrix):
        expected = rows if not calls else np.delete(rows, len(calls) - 1, axis=0)
        np.testing.assert_array_equal(matrix, expected)
        calls.append(len(matrix))
        return []

    orphan.evaluate(jnp.asarray(rows), [str(i // 2) for i in range(92)],
                    [True, False] * 46, matcher=spy)
    assert calls == [92] + [91] * 92
