import numpy as np

from experiments.piece_length import piece_weight, pool_weighted, unit


def test_one_piece_invariance():
    vectors = {10: np.array([3.0, 4.0], dtype=np.float32)}
    pieces = {"A": [[10], [10, 10]]}
    surfaces = {"10": "Ġab"}
    expected = unit(vectors[10])
    for reverse in (False, True):
        out = pool_weighted(pieces, vectors, surfaces, reverse=reverse)["A"]
        np.testing.assert_allclose(out, expected, atol=1e-6)


def test_leading_marker_and_minimum_weight():
    assert piece_weight("Ġ") == 1.0
    assert piece_weight("Ġa") == 1.0
    assert piece_weight("a") == 1.0
    assert piece_weight("Ġabc") == 9.0
    assert piece_weight("abc") == 9.0
    assert piece_weight("ĠĠa") == 4.0  # only a single leading Ġ is removed


def test_normalization():
    vectors = {
        1: np.array([10.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 0.1, 0.0], dtype=np.float32),
    }
    pieces = {"X": [[1, 2]]}
    surfaces = {"1": "Ġa", "2": "bcde"}
    for reverse in (False, True):
        out = pool_weighted(pieces, vectors, surfaces, reverse=reverse)["X"]
        np.testing.assert_allclose(np.linalg.norm(out), 1.0, atol=1e-6)


def test_reversal_and_synthetic_contrast():
    vectors = {
        1: np.array([1.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 1.0], dtype=np.float32),
    }
    pieces = {"W": [[1, 2]]}
    surfaces = {"1": "Ġa", "2": "bcdef"}  # weights: 1 vs 25
    normal = pool_weighted(pieces, vectors, surfaces, reverse=False)["W"]
    rev = pool_weighted(pieces, vectors, surfaces, reverse=True)["W"]
    np.testing.assert_allclose(normal, unit(np.array([1.0, 25.0])), atol=1e-6)
    np.testing.assert_allclose(rev, unit(np.array([25.0, 1.0])), atol=1e-6)
    assert normal[1] > rev[1]
    assert rev[0] > normal[0]


def test_saved_pairs_independently():
    import json
    from math import comb
    from pathlib import Path
    from tools.ro02_probe.fresh import FRESH

    results = Path(__file__).resolve().parents[1] / 'notes/results'
    score = json.loads((results / "piece-length.json").read_text())
    reference = json.loads((results / "multitoken.json").read_text())
    lengths = reference["lengths"]
    baseline = reference["standard"]["results"]["routed"]["answers"]
    assert score["arms"]["uniform"]["routed_answers"] == baseline
    groups = [line.split() for line in FRESH]
    for label, saved in score["paired_vs_uniform"].items():
        answers = score["arms"][label]["routed_answers"]
        for split, expected in saved.items():
            idx = 1 if split.startswith("capital") else 2
            diffs = []
            for group in groups:
                name, target = group[0], group[idx]
                multiple = lengths[name] > 1 or lengths[target] > 1
                if split.endswith("multiple") and not multiple or split.endswith("single") and multiple:
                    continue
                diffs.append((answers[name][idx-1] == target) - (baseline[name][idx-1] == target))
            assert len(diffs) == {"capital_multiple": 33, "capital_single": 22}.get(split, 55)
            gain, loss = diffs.count(1), diffs.count(-1)
            n = gain+loss
            probability = sum(comb(n, k) for k in range(n+1) if abs(2*k-n) >= abs(gain-loss)) / 2**n
            assert expected == dict(gains=gain, losses=loss, discordances=n, sign_test_p=probability)
