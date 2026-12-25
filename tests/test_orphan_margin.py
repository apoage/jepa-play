"""Tests for experiments.orphan_margin."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import blind_eval, orphan_margin

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/orphan-margin.json"
J76_PATH = ROOT / "notes/results/blind-eval.json"
J77_PATH = ROOT / "notes/results/orphan.json"


def test_strict_equality_rejection():
    scored = [(0, 1, 0.05), (2, 3, 0.05 + 1e-6), (4, 5, 0.04)]
    acc, rej = orphan_margin.filter_by_threshold(scored, 0.05)
    assert [(i, j) for i, j, _ in acc] == [(2, 3)]
    assert [(i, j) for i, j, _ in rej] == [(0, 1), (4, 5)]


def test_synthetic_margin_scores_and_training_only_calibration():
    # Two separated pairs; when 0 is deleted, 1 and 2 form a false mutual edge.
    x = jnp.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.4358899, 0.0],
            [0.8, 0.6, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    countries = ["A", "A", "B", "B"]

    cal = orphan_margin.calibrate(x, countries)
    assert cal["n_train_vectors"] == 4
    assert cal["n_calibration_matrices"] == 5
    assert cal["n_false_edges_seen"] >= 1
    assert cal["threshold"] == max(r["score"] for r in cal["false_edges"])

    # Well-separated pairs have no false edges -> threshold defaults to 0.0.
    x_clean = jnp.array(
        [
            [1.0, 0.01, 0.0],
            [1.0, -0.01, 0.0],
            [0.0, 0.01, 1.0],
            [0.0, -0.01, 1.0],
        ],
        dtype=jnp.float32,
    )
    cal_clean = orphan_margin.calibrate(x_clean, countries)
    assert cal_clean["n_false_edges_seen"] == 0
    assert cal_clean["threshold"] == 0.0


def test_exact_live_rows_no_metadata_leak():
    rows = np.array(
        [
            [1.0, 0.02, 0.0],
            [1.0, -0.02, 0.0],
            [0.0, 0.02, 1.0],
            [0.0, -0.02, 1.0],
        ],
        dtype=np.float32,
    )
    calls = []

    def spy(matrix):
        expected = rows if not calls else np.delete(rows, len(calls) - 1, axis=0)
        np.testing.assert_array_equal(matrix, expected)
        calls.append(int(matrix.shape[0]))
        return blind_eval.reciprocal_nn_match(matrix)

    orphan_margin.evaluate(
        jnp.asarray(rows),
        ["A", "A", "B", "B"],
        [True, False, True, False],
        threshold=0.0,
        matcher=spy,
    )
    assert calls == [4, 3, 3, 3, 3]


def test_saved_report_independent_reconstruction_and_gates():
    assert RESULTS_PATH.is_file()
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j76 = json.loads(J76_PATH.read_text())
    j77 = json.loads(J77_PATH.read_text())

    assert report["train_seed"] == 75
    assert report["eval_seed"] == 76
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["export_file_sha256"] == j76["export_file_sha256"]
    assert report["export_file_sha256"] == j77["export_file_sha256"]
    assert report["n_eval_pairs"] == 46
    assert report["n_eval_vectors"] == 92
    assert report["n_trials"] == 92
    assert report["n_pairs_remaining"] == 45
    assert report["min_true_matches_gate"] == 30

    # Calibration checks.
    cal = report["calibration"]
    assert cal["n_train_vectors"] == 80
    assert cal["n_calibration_matrices"] == 81
    assert cal["n_false_edges_seen"] == len(cal["false_edges"])
    expected_thr = max(r["score"] for r in cal["false_edges"]) if cal["false_edges"] else 0.0
    assert cal["threshold"] == expected_thr
    assert report["threshold"] == expected_thr

    # Full eval checks.
    j76_edges = sorted([int(e["i"]), int(e["j"])] for e in j76["edges"]["reciprocal"])
    fe = report["full_eval"]
    assert fe["raw_edges"] == j76_edges
    assert fe["raw_edge_count"] == len(j76_edges)
    assert fe["accepted_edges"] == len(fe["accepted_edge_list"])
    assert fe["rejected_edges"] == len(fe["rejected_edge_list"])
    assert fe["accepted_edges"] + fe["rejected_edges"] == fe["raw_edge_count"]
    assert sorted(fe["accepted_edge_list"] + fe["rejected_edge_list"]) == j76_edges

    # Trials reconstruction against J77 country IDs.
    trials = report["trials"]
    assert len(trials) == 92
    assert [t["deleted_id"] for t in trials] == list(range(92))
    countries = [t["deleted_country"] for t in trials]
    j77_countries = [t["deleted_country"] for t in j77["trials"]]
    assert countries == j77_countries

    total_true = 0
    total_false = 0
    raw_total_true = 0
    raw_total_false = 0
    orphans_matched = 0
    true_counts = []
    controls = []
    failures = []

    for t in trials:
        d = t["deleted_id"]
        edges = t["edges"]
        rej = t["rejected_edge_list"]
        ref = j77["trials"][d]
        assert ref["deleted_id"] == d
        assert sorted(edges + rej) == sorted(ref["edges"])
        assert t["raw_true_matches"] == ref["true_matches"]
        assert t["raw_false_edges"] == ref["false_edges"]
        flat = [idx for e in edges for idx in e]
        assert len(flat) == len(set(flat))
        assert d not in flat
        assert all(0 <= e[0] < e[1] < 92 for e in edges)
        assert len(edges) == t["accepted_edges"]
        assert len(rej) == t["rejected_edges"]
        assert t["accepted_edges"] + t["rejected_edges"] == t["raw_edges"]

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

        ctrl_true = sum(d not in e for e in j76_edges)
        assert t["control_true_matches"] == ctrl_true
        assert t["control_false_edges"] == 0
        controls.append(ctrl_true)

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
        raw_total_true += t["raw_true_matches"]
        raw_total_false += t["raw_false_edges"]
        orphans_matched += int(t["orphan_matched"])
        true_counts.append(hits)

    s = report["summary"]
    assert s["total_true_matches"] == total_true
    assert s["total_false_edges"] == total_false
    assert s["orphans_matched"] == orphans_matched
    assert s["orphans_refused"] == 92 - orphans_matched
    assert s["unaffected_false_edges"] == total_false - orphans_matched
    assert s["min_true_matches"] == min(true_counts)
    assert s["max_true_matches"] == max(true_counts)
    assert s["median_true_matches"] == float(np.median(true_counts))
    assert s["min_coverage"] == round(min(true_counts) / 45, 6)
    assert s["max_coverage"] == round(max(true_counts) / 45, 6)
    assert s["raw_j77_total_true_matches"] == raw_total_true
    assert s["raw_j77_total_false_edges"] == raw_total_false
    assert s["true_matches_delta_vs_raw_j77"] == total_true - raw_total_true
    assert s["true_matches_delta_vs_control"] == total_true - sum(controls)
    assert report["control_summary"] == dict(
        total_true_matches=sum(controls),
        total_false_edges=0,
        min_true_matches=min(controls),
    )
    assert report["failures"] == failures

    expected_checks = {
        "raw_j77_edges_reproduced": True,
        "full_j76_edges_reproduced": fe["raw_edges"] == j76_edges,
        "zero_false_edges_all_trials": total_false == 0,
        "min_true_matches_at_least_30": min(true_counts) >= 30,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())
