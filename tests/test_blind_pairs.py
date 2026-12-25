"""Tests for experiments.blind_pairs."""
import inspect
import json
from pathlib import Path

import numpy as np

from experiments import blind_pairs
from tools.ro02_harvest import cues

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/blind-pairs.json"
J73_PATH = ROOT / "notes/results/neutral-anchors.json"
J74_PATH = ROOT / "notes/results/pair-control.json"


def test_greedy_uses_every_vector_once_and_no_metadata():
    sig = inspect.signature(blind_pairs.greedy_pair_match)
    assert list(sig.parameters.keys()) == ["matrix"]

    rng = np.random.default_rng(0)
    mat = rng.normal(size=(12, 5)).astype(np.float32)
    pairs = blind_pairs.greedy_pair_match(mat)
    assert len(pairs) == 6
    flat = [idx for p in pairs for idx in p]
    assert sorted(flat) == list(range(12))
    assert all(i < j for i, j in pairs)


def test_tie_handling_lex_order():
    # All identical unit vectors => all cosines == 1.0 => lex pairs (0,1), (2,3), (4,5).
    mat = np.ones((6, 3), dtype=np.float32)
    pairs = blind_pairs.greedy_pair_match(mat)
    assert pairs == [(0, 1), (2, 3), (4, 5)]


def test_synthetic_easy_permutation_invariance():
    # Two well-separated orthogonal country clusters (4 vectors = 2 pairs).
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]
    lengths = {w: 1 for g in training + eval_groups for w in g}

    vecs = {
        cues.prompt("A", "CapA", "association"): np.array([1.0, 0.2, 0.0], dtype=np.float32),
        cues.prompt("A", "OthA", "association"): np.array([1.0, -0.2, 0.0], dtype=np.float32),
        cues.prompt("B", "CapB", "association"): np.array([0.0, 0.2, 1.0], dtype=np.float32),
        cues.prompt("B", "OthB", "association"): np.array([0.0, -0.2, 1.0], dtype=np.float32),
        cues.prompt("C", "CapC", "association"): np.array([0.5, 1.0, 0.5], dtype=np.float32),
        cues.prompt("C", "OthC", "association"): np.array([0.5, -1.0, 0.5], dtype=np.float32),
        cues.prompt("D", "CapD", "association"): np.array([-0.5, 1.0, -0.5], dtype=np.float32),
        cues.prompt("D", "OthD", "association"): np.array([-0.5, -1.0, -0.5], dtype=np.float32),
    }

    for seed in (1, 2, 75, 999):
        res = blind_pairs.evaluate(vecs, lengths, training, eval_groups, seed=seed)
        assert res["recovered_groups"]["greedy"] == 2
        assert res["totals"]["greedy"] == 4


def test_saved_report_independent_reconstruction_and_gates():
    if not RESULTS_PATH.exists():
        return
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j73 = json.loads(J73_PATH.read_text())
    j74 = json.loads(J74_PATH.read_text())

    assert report["seed"] == 75
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["n_anchors"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["total_observations"] == 1840
    assert report["exact_lookup"] == {"hits": 0, "total": 46}
    assert report["export_file_sha256"] == j73["export_file_sha256"]
    assert report["export_file_sha256"] == j74["export_file_sha256"]

    # Every vector used once in both matchings
    for arm in blind_pairs.ARMS:
        pairs = report["recovered_pairs"][arm]
        assert len(pairs) == 40
        used = [p["i"] for p in pairs] + [p["j"] for p in pairs]
        assert sorted(used) == list(range(80))
        same = sum(1 for p in pairs if p["same_country"])
        assert report["recovered_groups"][arm] == same

    # Reconstruct totals from saved picks and eval capital_idx
    cap_idx = [e["capital_idx"] for e in report["eval_pairs"]]
    assert len(cap_idx) == 46
    for arm in blind_pairs.ARMS:
        picks_mat = report["picks"][arm]
        assert len(picks_mat) == 40
        assert all(len(r) == 46 for r in picks_mat)
        c = np.array([[picks_mat[a][e] == cap_idx[e] for e in range(46)] for a in range(40)], dtype=bool)
        assert report["totals"][arm] == int(c.sum())
        counts = c.sum(axis=1)
        assert report["per_anchor_stats"][arm] == {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "max": int(counts.max()),
        }

    g_rec = report["recovered_groups"]["greedy"]
    g_tot = report["totals"]["greedy"]
    r_tot = report["totals"]["random_adjacent"]
    s_tot = int(j73["totals"]["single_anchor"])

    expected_checks = {
        "recovered_at_least_20": g_rec >= 20,
        "greedy_total_at_least_1488": g_tot >= 1488,
        "beats_random_by_80": (g_tot - r_tot) >= 80,
        "beats_j73_single_by_80": (g_tot - s_tot) >= 80,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())
