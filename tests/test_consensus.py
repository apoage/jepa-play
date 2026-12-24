import json
from math import comb
from pathlib import Path

import numpy as np

from experiments.consensus import consensus_weights, pool_consensus, unit

ROOT = Path(__file__).resolve().parents[1]


def test_no_alt_gives_uniform_weights():
    vectors = {
        1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        3: np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    w = consensus_weights([[1, 2, 3]], vectors)
    np.testing.assert_allclose(w, np.array([1 / 3, 1 / 3, 1 / 3]), atol=1e-12)


def test_repeated_ids_excluded_from_alternative():
    vectors = {
        1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    # Alt contains only [1, 1], so excluding tid=1 leaves empty alt (score 0.0).
    # For tid=2, excluding tid=2 leaves [1, 1], orthogonal to 2 (cosine 0.0).
    w = consensus_weights([[1, 2], [1, 1]], vectors)
    np.testing.assert_allclose(w, np.array([0.5, 0.5]), atol=1e-12)


def test_reversal_reverses_weights():
    vectors = {
        1: np.array([1.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 1.0], dtype=np.float32),
        3: np.array([0.9, 0.1], dtype=np.float32),
    }
    pieces = {"word": [[1, 2], [3]]}
    fwd, w_map = pool_consensus(pieces, vectors, reverse=False)
    rev, _ = pool_consensus(pieces, vectors, reverse=True)
    w = w_map["word"]
    assert w[0] > w[1]
    expected_rev = unit(
        unit(vectors[1]).astype(np.float64) * w[1]
        + unit(vectors[2]).astype(np.float64) * w[0]
    ).astype(np.float32)
    np.testing.assert_allclose(rev["word"], expected_rev, atol=1e-6)
    assert not np.allclose(fwd["word"], rev["word"])


def test_identical_singletons():
    vectors = {
        10: np.array([3.0, 4.0], dtype=np.float32),
    }
    pieces = {"solo": [[10], [10]]}
    fwd, _ = pool_consensus(pieces, vectors, reverse=False)
    rev, _ = pool_consensus(pieces, vectors, reverse=True)
    expected = unit(vectors[10])
    np.testing.assert_allclose(fwd["solo"], expected, atol=1e-6)
    np.testing.assert_allclose(rev["solo"], expected, atol=1e-6)


def test_synthetic_independent_alternate_evidence():
    # Canonical has piece 1 (aligned with alt piece 3) and piece 2 (orthogonal).
    vectors = {
        1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        3: np.array([0.98, 0.02, 0.0], dtype=np.float32),
        4: np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    w = consensus_weights([[1, 2], [3, 4]], vectors)
    assert w[0] > 0.99
    assert w[1] < 0.01


def _exact_sign_p(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def test_recompute_paired_outcomes_from_committed_json():
    from tools.ro02_probe.fresh import FRESH

    report = json.loads((ROOT / "notes/results/consensus.json").read_text())
    mt = json.loads((ROOT / "notes/results/multitoken.json").read_text())
    lengths = mt["lengths"]
    baseline = mt["standard"]["results"]["routed"]["answers"]
    u_ans = report["arms"]["uniform"]["routed_answers"]
    assert u_ans == baseline

    groups = [line.split() for line in FRESH]
    for arm_name in ("consensus", "reversed"):
        a_ans = report["arms"][arm_name]["routed_answers"]
        for split_name, j, pred in [
            ("capital_multiple", 0, lambda g: max(lengths[g[0]], lengths[g[1]]) > 1),
            ("capital_single", 0, lambda g: max(lengths[g[0]], lengths[g[1]]) == 1),
            ("capital_all", 0, lambda g: True),
            ("adjective_all", 1, lambda g: True),
        ]:
            gains = losses = 0
            count = 0
            for g in groups:
                if not pred(g):
                    continue
                count += 1
                target = g[j + 1]
                u_ok = u_ans[g[0]][j] == target
                a_ok = a_ans[g[0]][j] == target
                if a_ok and not u_ok:
                    gains += 1
                elif u_ok and not a_ok:
                    losses += 1
            assert count == {"capital_multiple": 33, "capital_single": 22}.get(split_name, 55)
            rec = report["paired_vs_uniform"][arm_name][split_name]
            assert rec["gains"] == gains
            assert rec["losses"] == losses
            assert rec["discordances"] == gains + losses
            assert abs(rec["sign_test_p"] - _exact_sign_p(gains, losses)) < 1e-12
