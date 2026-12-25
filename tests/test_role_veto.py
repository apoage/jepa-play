"""Tests for experiments.role_veto."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import blind_eval, role_veto

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/role-veto.json"
J76_PATH = ROOT / "notes/results/blind-eval.json"
J77_PATH = ROOT / "notes/results/orphan.json"
J78_PATH = ROOT / "notes/results/orphan-margin.json"


def test_sign_reversal_invariance_and_zero_rejection():
    matrix = np.array(
        [
            [2.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    axis = np.array([1.0, 0.0], dtype=np.float32)
    center = 0.0
    edges = [[0, 1], [0, 2], [0, 3], [1, 2]]

    acc, vetoed = role_veto.filter_by_opposite_sign(edges, matrix, axis, center)
    assert acc == [[0, 1]]
    assert vetoed == [[0, 2], [0, 3], [1, 2]]

    # Negating both axis and center leaves accepted/vetoed identical.
    acc_rev, vetoed_rev = role_veto.filter_by_opposite_sign(edges, matrix, -axis, -center)
    assert acc_rev == acc
    assert vetoed_rev == vetoed


def test_training_only_fitting_and_exact_live_inputs():
    rows = np.array(
        [
            [1.0, 0.02, 0.0],
            [1.0, -0.02, 0.0],
            [0.0, 0.02, 1.0],
            [0.0, -0.02, 1.0],
        ],
        dtype=np.float32,
    )
    info = role_veto.fit_anonymous_role_axis(jnp.asarray(rows))
    assert info["n_train_vectors"] == 4
    assert info["n_train_pairs"] == 2
    assert len(info["greedy_pairs"]) == 2
    assert info["axis"].shape == (3,)
    assert (
        info["n_train_centered_pos"]
        + info["n_train_centered_neg"]
        + info["n_train_centered_zero"]
        == 4
    )

    calls = []

    def spy(matrix):
        expected = rows if not calls else np.delete(rows, len(calls) - 1, axis=0)
        np.testing.assert_array_equal(matrix, expected)
        calls.append(int(matrix.shape[0]))
        return blind_eval.reciprocal_nn_match(matrix)

    role_veto.evaluate(
        jnp.asarray(rows),
        ["A", "A", "B", "B"],
        [True, False, True, False],
        threshold=0.0,
        axis=info["axis"],
        center=info["center"],
        matcher=spy,
    )
    assert calls == [4, 3, 3, 3, 3]


def test_saved_report_independent_reconstruction_and_gates():
    assert RESULTS_PATH.is_file()
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j76 = json.loads(J76_PATH.read_text())
    j77 = json.loads(J77_PATH.read_text())
    j78 = json.loads(J78_PATH.read_text())

    assert report["train_seed"] == 75
    assert report["eval_seed"] == 76
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["export_file_sha256"] == j76["export_file_sha256"]
    assert report["export_file_sha256"] == j77["export_file_sha256"]
    assert report["export_file_sha256"] == j78["export_file_sha256"]
    assert report["n_eval_pairs"] == 46
    assert report["n_eval_vectors"] == 92
    assert report["n_trials"] == 92
    assert report["n_pairs_remaining"] == 45
    assert report["min_true_matches_gate"] == 30
    assert np.isclose(report["threshold"], j78["threshold"], rtol=0.0, atol=1e-6)

    aa = report["anonymous_axis"]
    assert aa["n_train_vectors"] == 80
    assert aa["n_train_pairs"] == 40
    assert len(aa["greedy_pairs"]) == 40
    assert aa["n_train_centered_pos"] + aa["n_train_centered_neg"] + aa["n_train_centered_zero"] == 80

    # Full eval checks.
    j76_edges = sorted([int(e["i"]), int(e["j"])] for e in j76["edges"]["reciprocal"])
    fe = report["full_eval"]
    assert fe["raw_edges"] == j76_edges
    assert fe["j78_edge_list"] == j78["full_eval"]["accepted_edge_list"]
    assert sorted(fe["accepted_edge_list"] + fe["vetoed_edge_list"]) == fe["j78_edge_list"]
    assert fe["accepted_edges"] + fe["vetoed_edges"] == fe["j78_accepted_edges"]

    # Trials reconstruction against J77 country IDs and J78 edges.
    trials = report["trials"]
    assert len(trials) == 92
    assert [t["deleted_id"] for t in trials] == list(range(92))
    countries = [t["deleted_country"] for t in trials]
    assert countries == [t["deleted_country"] for t in j77["trials"]]

    total_true = 0
    total_false = 0
    j78_total_true = 0
    j78_total_false = 0
    raw_total_true = 0
    raw_total_false = 0
    so_total_true = 0
    so_total_false = 0
    orphans_matched = 0
    so_orphans_matched = 0
    true_counts = []
    so_true_counts = []
    failures = []

    for t in trials:
        d = t["deleted_id"]
        ref77 = j77["trials"][d]
        ref78 = j78["trials"][d]
        assert ref77["deleted_id"] == d
        assert ref78["deleted_id"] == d

        edges = t["edges"]
        vetoed = t["vetoed_edge_list"]
        j78_edges = t["j78_edge_list"]
        j78_rej = t["j78_rejected_edge_list"]
        so_edges = t["sign_only_edge_list"]
        so_vetoed = t["sign_only_vetoed_edge_list"]

        assert sorted(j78_edges + j78_rej) == sorted(ref77["edges"])
        assert sorted(j78_edges) == sorted(ref78["edges"])
        assert sorted(edges + vetoed) == sorted(j78_edges)
        assert sorted(so_edges + so_vetoed) == sorted(ref77["edges"])

        flat = [idx for e in edges for idx in e]
        assert len(flat) == len(set(flat))
        assert d not in flat
        assert all(0 <= e[0] < e[1] < 92 for e in edges)

        mate, = [i for i, c in enumerate(countries) if i != d and c == countries[d]]
        assert mate == t["orphan_id"]
        bad = [[a, b] for a, b in edges if countries[a] != countries[b]]
        orphan_edge = next((e for e in edges if mate in e), None)
        assert t["false_edge_list"] == bad
        assert t["orphan_edge"] == orphan_edge
        assert t["orphan_matched"] == (mate in flat)
        assert t["unaffected_false_edges"] == len(bad) - int(mate in flat)
        hits = len(edges) - len(bad)
        assert t["true_matches"] == hits
        assert t["false_edges"] == len(bad)
        assert t["coverage"] == round(hits / 45, 6)

        so_bad = sum(1 for a, b in so_edges if countries[a] != countries[b])
        so_hits = len(so_edges) - so_bad
        so_flat = [idx for e in so_edges for idx in e]
        assert t["sign_only_true_matches"] == so_hits
        assert t["sign_only_false_edges"] == so_bad
        assert t["sign_only_orphan_matched"] == (mate in so_flat)

        if bad or hits < 30:
            failures.append(
                dict(
                    deleted_id=d,
                    deleted_country=countries[d],
                    orphan_id=mate,
                    orphan_matched=mate in flat,
                    orphan_edge=orphan_edge,
                    true_matches=hits,
                    false_edges=bad,
                )
            )

        total_true += hits
        total_false += len(bad)
        j78_total_true += ref78["true_matches"]
        j78_total_false += ref78["false_edges"]
        raw_total_true += ref77["true_matches"]
        raw_total_false += ref77["false_edges"]
        so_total_true += so_hits
        so_total_false += so_bad
        orphans_matched += int(t["orphan_matched"])
        so_orphans_matched += int(t["sign_only_orphan_matched"])
        true_counts.append(hits)
        so_true_counts.append(so_hits)

    s = report["summary"]
    assert s["total_true_matches"] == total_true
    assert s["total_false_edges"] == total_false
    assert s["orphans_matched"] == orphans_matched
    assert s["orphans_refused"] == 92 - orphans_matched
    assert s["unaffected_false_edges"] == total_false - orphans_matched
    assert s["min_true_matches"] == min(true_counts)
    assert s["max_true_matches"] == max(true_counts)
    assert s["median_true_matches"] == float(np.median(true_counts))
    assert s["j78_total_true_matches"] == j78_total_true
    assert s["j78_total_false_edges"] == j78_total_false
    assert s["raw_j77_total_true_matches"] == raw_total_true
    assert s["raw_j77_total_false_edges"] == raw_total_false
    assert s["true_matches_delta_vs_j78"] == total_true - j78_total_true
    assert s["false_edges_delta_vs_j78"] == total_false - j78_total_false
    assert s["true_matches_delta_vs_raw_j77"] == total_true - raw_total_true

    so_s = report["sign_only_summary"]
    assert so_s["total_true_matches"] == so_total_true
    assert so_s["total_false_edges"] == so_total_false
    assert so_s["orphans_matched"] == so_orphans_matched
    assert so_s["orphans_refused"] == 92 - so_orphans_matched
    assert so_s["min_true_matches"] == min(so_true_counts)
    assert so_s["max_true_matches"] == max(so_true_counts)
    assert so_s["median_true_matches"] == float(np.median(so_true_counts))
    assert report["failures"] == failures

    expected_checks = {
        "full_j76_edges_reproduced": fe["raw_edges"] == j76_edges,
        "raw_j77_edges_reproduced": True,
        "j78_edges_reproduced": True,
        "zero_false_edges_all_trials": total_false == 0,
        "min_true_matches_at_least_30": min(true_counts) >= 30,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())
