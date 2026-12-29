"""Tests for pure NumPy synthetic paired and missing object references."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from experiments import goal_views


def test_seed_determinism() -> None:
    x1, q1, y1 = goal_views.make(seed=896000, batch=32, n=4, d=64)
    x2, q2, y2 = goal_views.make(seed=896000, batch=32, n=4, d=64)
    x3, q3, y3 = goal_views.make(seed=896001, batch=32, n=4, d=64)

    assert np.array_equal(x1, x2)
    assert np.array_equal(q1, q2)
    assert np.array_equal(y1, y2)
    assert not np.array_equal(x1, x3)
    assert not np.array_equal(q1, q3)


def test_shapes_dtypes_and_unit_norms() -> None:
    x, q, labels = goal_views.make()
    assert x.shape == (512, 4, 384)
    assert q.shape == (512, 4, 384)
    assert labels.shape == (512, 4)
    assert x.dtype == np.float32
    assert q.dtype == np.float32
    assert labels.dtype == np.int32

    x_norms = np.linalg.norm(x, axis=-1)
    q_norms = np.linalg.norm(q, axis=-1)
    assert np.allclose(x_norms, 1.0, atol=1e-5)
    assert np.allclose(q_norms, 1.0, atol=1e-5)


def test_missing_and_permuted_labels() -> None:
    batch, n = 512, 4
    _, _, labels = goal_views.make(seed=896000, batch=batch, n=n, d=384)

    missing_counts = np.sum(labels == n, axis=1)
    assert np.all((missing_counts == 0) | (missing_counts == 1))
    missing_rate = float(np.mean(missing_counts == 1))
    assert 0.4 <= missing_rate <= 0.6

    # Non-missing labels in each row must be unique indices in [0, n-1].
    non_identity = 0
    for row in labels:
        valid = row[row != n]
        assert np.all((valid >= 0) & (valid < n))
        assert len(set(valid.tolist())) == len(valid)
        if not np.array_equal(row[row != n], np.sort(row[row != n])):
            non_identity += 1
    assert non_identity > 0


def test_cosine_range_by_labels() -> None:
    batch, n, d = 512, 4, 384
    x, q, labels = goal_views.make(seed=896000, batch=batch, n=n, d=d)

    matched_cos = []
    missing_cos_all = []
    for b in range(batch):
        for j in range(n):
            lbl = int(labels[b, j])
            if lbl < n:
                c = float(np.dot(q[b, j], x[b, lbl]))
                matched_cos.append(c)
            else:
                # Unrelated vector should have near-zero cosine to every object name.
                cs = np.dot(x[b], q[b, j])
                missing_cos_all.extend(cs.tolist())

    matched_arr = np.asarray(matched_cos, dtype=np.float32)
    assert np.all(matched_arr >= 0.35 - 1e-5)
    assert np.all(matched_arr <= 1.0 + 1e-5)
    assert 0.60 <= float(np.mean(matched_arr)) <= 0.75

    missing_arr = np.asarray(missing_cos_all, dtype=np.float32)
    assert abs(float(np.mean(missing_arr))) < 0.05
    assert float(np.std(missing_arr)) < 0.15


def test_synthesis_not_based_on_minilm() -> None:
    src_path = Path(goal_views.__file__)
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {"sentence_transformers", "transformers", "torch", "jax", "minilm"}
    assert imported.isdisjoint(forbidden)
    assert "minilm" not in source.lower()
