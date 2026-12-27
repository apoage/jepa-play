"""Mock unit tests for experiments/lexical_controls.py.

Independent of experiments.lexical_projection and any real data files.
"""
import numpy as np
import pytest

from experiments.lexical_controls import (
    N_TEST_PAIRS,
    N_TOTAL_ROWS,
    N_TRAIN_PAIRS,
    SEEDS,
    WIDTH,
    run,
    score_pairs,
)


def _mock_fixture(dim=40):
    rng = np.random.default_rng(123)
    train = [[f"tc{i}", f"tcap{i}", f"tadj{i}", "-"] for i in range(N_TRAIN_PAIRS)]
    test = [[f"ec{i}", f"ecap{i}", f"eadj{i}", "-"] for i in range(N_TEST_PAIRS)]
    pieces = {}
    vectors = {}
    tok_id = 0
    for row in train + test:
        for w in row[1:3]:
            pieces[w] = [[tok_id], [tok_id + 10000]]
            vectors[tok_id] = rng.normal(size=(dim,)).astype(np.float32)
            # Unused second spelling sentinel: must never be read.
            vectors[tok_id + 10000] = np.full((dim,), np.nan, dtype=np.float32)
            tok_id += 1
    return pieces, vectors, train, test


def _fake_pool(pieces, vectors, multi):
    assert multi is False
    out = {}
    for w, seqs in pieces.items():
        assert len(seqs) == 1
        v = vectors[seqs[0][0]]
        assert np.all(np.isfinite(v)), f"unused spelling vector read for {w}"
        out[w] = v / np.maximum(np.linalg.norm(v), 1e-12)
    return out


def test_score_pairs_ties_fail():
    rows = np.zeros((N_TOTAL_ROWS, WIDTH), dtype=np.float32)
    assert score_pairs(rows) == 0


def test_score_pairs_perfect_separation():
    rows = np.zeros((N_TOTAL_ROWS, WIDTH), dtype=np.float32)
    # Interleaved cap (+1) and adj (-1) along dim 0.
    rows[0::2, 0] = 1.0
    rows[1::2, 0] = -1.0
    assert score_pairs(rows) == N_TEST_PAIRS


def test_run_gate_pass_and_no_unused_spellings():
    pieces, vectors, train, test = _mock_fixture(dim=40)
    calls = {"select": 0, "project": 0}

    def fake_select(p, tr, te):
        calls["select"] += 1
        assert tr == train and te == test
        return te

    def fake_project(tr_arr, te_arr):
        calls["project"] += 1
        assert tr_arr.shape == (N_TRAIN_PAIRS * 2, 40)
        assert te_arr.shape == (N_TEST_PAIRS * 2, 40)
        centered = np.zeros((N_TOTAL_ROWS, 40), dtype=np.float32)
        centered[0::2, 0] = 1.0
        centered[1::2, 0] = -1.0
        projected = centered[:, :WIDTH].copy()
        singular = np.ones((WIDTH,), dtype=np.float32)
        return centered, projected, singular

    out = run(
        data_fn=lambda: (pieces, vectors, train, test),
        select_fn=fake_select,
        project_fn=fake_project,
        pool_fn=_fake_pool,
        seeds=SEEDS,
    )

    assert calls == {"select": 1, "project": 1}
    assert out["full_correct"] == N_TEST_PAIRS
    assert out["projected_correct"] == N_TEST_PAIRS
    assert len(out["permutation_controls"]) == 32
    assert len(out["random_qr_controls"]) == 32
    assert out["seeds"] == list(SEEDS)
    assert out["length_only_correct"] == 0
    assert out["gate"] is True


def test_run_gate_fail_when_below_threshold():
    pieces, vectors, train, test = _mock_fixture(dim=40)

    def fake_project(tr_arr, te_arr):
        centered = np.zeros((N_TOTAL_ROWS, 40), dtype=np.float32)
        projected = np.zeros((N_TOTAL_ROWS, WIDTH), dtype=np.float32)
        singular = np.ones((WIDTH,), dtype=np.float32)
        return centered, projected, singular

    out = run(
        data_fn=lambda: (pieces, vectors, train, test),
        select_fn=lambda p, tr, te: te,
        project_fn=fake_project,
        pool_fn=_fake_pool,
        seeds=SEEDS[:4],
    )
    assert out["projected_correct"] == 0
    assert out["full_correct"] == 0
    assert out["gate"] is False


def test_run_rejects_bad_retained_count():
    pieces, vectors, train, test = _mock_fixture(dim=40)
    with pytest.raises(ValueError, match="retained test pairs"):
        run(
            data_fn=lambda: (pieces, vectors, train, test),
            select_fn=lambda p, tr, te: te[:-1],
            project_fn=lambda tr, te: None,
            pool_fn=_fake_pool,
            seeds=SEEDS[:2],
        )
