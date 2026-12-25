"""Tests for experiments.blind_eval."""
import inspect
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import blind_eval
from tools.ro02_harvest import cues

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/blind-eval.json"
J75_PATH = ROOT / "notes/results/blind-pairs.json"


def test_reciprocal_no_metadata_and_no_duplicate_edges():
    sig = inspect.signature(blind_eval.reciprocal_nn_match)
    assert list(sig.parameters.keys()) == ["matrix"]

    rng = np.random.default_rng(0)
    mat = rng.normal(size=(18, 6)).astype(np.float32)
    edges = blind_eval.reciprocal_nn_match(mat)
    flat = [idx for e in edges for idx in e]
    assert len(flat) == len(set(flat))
    assert all(i < j for i, j in edges)
    assert len(edges) == len(set(edges))


def test_reciprocal_ties_abstain():
    # Three identical unit vectors: every node ties for highest cosine -> all abstain.
    mat = np.ones((3, 4), dtype=np.float32)
    assert blind_eval.reciprocal_nn_match(mat) == []


def test_synthetic_easy_permutation_invariance_and_wrong_pair_zero():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]

    vecs = {
        cues.prompt("A", "CapA", "association"): np.array([1.0, 0.2, 0.0], dtype=np.float32),
        cues.prompt("A", "OthA", "association"): np.array([1.0, -0.2, 0.0], dtype=np.float32),
        cues.prompt("B", "CapB", "association"): np.array([0.0, 0.2, 1.0], dtype=np.float32),
        cues.prompt("B", "OthB", "association"): np.array([0.0, -0.2, 1.0], dtype=np.float32),
        cues.prompt("C", "CapC", "association"): np.array([1.0, 0.2, 0.0], dtype=np.float32),
        cues.prompt("C", "OthC", "association"): np.array([1.0, -0.2, 0.0], dtype=np.float32),
        cues.prompt("D", "CapD", "association"): np.array([-1.0, 0.2, 0.0], dtype=np.float32),
        cues.prompt("D", "OthD", "association"): np.array([-1.0, -0.2, 0.0], dtype=np.float32),
    }

    for eval_seed in (1, 2, 76, 999):
        res = blind_eval.evaluate(vecs, training, eval_groups, train_seed=75, eval_seed=eval_seed)
        rec = res["summary"]["reciprocal"]
        assert rec["true_pairs"] == 2
        assert rec["false_edges"] == 0
        assert rec["gap_vectors"] == 0
        assert rec["joint_hits"] == 4

    # Wrong pair receives zero even if a capital wins.
    x = jnp.array([[0.0, 1.0], [0.0, -1.0]], dtype=jnp.float32)
    d = [jnp.array([0.0, 1.0], dtype=jnp.float32)]
    scored = blind_eval.score_eval_edges(x, [(0, 1)], d, ["C", "D"], [True, False], n_pairs_total=1)
    assert scored["true_pairs"] == 0
    assert scored["false_edges"] == 1
    assert scored["joint_hits"] == 0
    assert scored["picks"] == [[0]]


def test_saved_report_independent_reconstruction_and_gates():
    if not RESULTS_PATH.exists():
        return
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j75 = json.loads(J75_PATH.read_text())

    assert report["train_seed"] == 75
    assert report["eval_seed"] == 76
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["n_anchors"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["n_eval_vectors"] == 92
    assert report["total_observations"] == 1840
    assert report["export_file_sha256"] == j75["export_file_sha256"]
    assert report["j75_supplied_eval"] == int(j75["totals"]["greedy"])

    for arm in blind_eval.ARMS:
        edges = report["edges"][arm]
        picks = report["picks"][arm]
        s = report["summary"][arm]

        # No duplicate vertices or edges.
        used = [e["i"] for e in edges] + [e["j"] for e in edges]
        assert len(used) == len(set(used))
        assert all(0 <= e["i"] < e["j"] < 92 for e in edges)

        n_edges = len(edges)
        true_pairs = sum(1 for e in edges if e["same_country"])
        false_edges = n_edges - true_pairs
        gap_vectors = 92 - 2 * n_edges

        assert s["accepted_edges"] == n_edges
        assert s["true_pairs"] == true_pairs
        assert s["false_edges"] == false_edges
        assert s["gap_vectors"] == gap_vectors

        assert len(picks) == 40
        assert all(len(row) == n_edges for row in picks)
        hits = 0
        per_a = []
        for a in range(40):
            ah = sum(
                1
                for e_idx, e in enumerate(edges)
                if e["same_country"] and picks[a][e_idx] == e["capital_pos"]
            )
            hits += ah
            per_a.append(ah)
        assert s["joint_hits"] == hits
        assert s["per_anchor_stats"] == {
            "min": int(min(per_a)),
            "median": float(np.median(per_a)),
            "max": int(max(per_a)),
        }

    rec = report["summary"]["reciprocal"]
    rnd = report["summary"]["random_adjacent"]
    expected_checks = {
        "reciprocal_true_pairs_at_least_30": rec["true_pairs"] >= 30,
        "reciprocal_zero_false_edges": rec["false_edges"] == 0,
        "reciprocal_joint_hits_at_least_960": rec["joint_hits"] >= 960,
        "reciprocal_beats_random_by_800": (rec["joint_hits"] - rnd["joint_hits"]) >= 800,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())
