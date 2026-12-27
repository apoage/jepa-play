"""Mock-only unit tests for experiments.lexical_projection."""

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.lexical_projection import project, select


def _make_mock_selection_data():
    pieces = {}
    train = []
    next_tok = 100
    for i in range(40):
        row = []
        for col in range(4):
            if col == 3 and i % 5 == 0:
                row.append("-")
                continue
            name = f"tr_{i}_{col}"
            pieces[name] = [[next_tok], [999999]]
            next_tok += 1
            row.append(name)
        train.append(row)

    test = []
    # 5 overlapping rows sharing a first-spelling token with a training name
    for i in range(5):
        country = f"te_ov_c_{i}"
        cap = f"te_ov_cap_{i}"
        adj = f"te_ov_adj_{i}"
        other = f"te_ov_o_{i}"
        shared = pieces[f"tr_{i}_0"][0][0]
        pieces[country] = [[next_tok]]
        next_tok += 1
        pieces[cap] = [[shared, next_tok]]
        next_tok += 1
        pieces[adj] = [[next_tok]]
        next_tok += 1
        pieces[other] = [[next_tok]]
        next_tok += 1
        test.append([country, cap, adj, other])

    # 25 disjoint equal-length rows
    for i in range(25):
        country = f"te_eq_c_{i}"
        cap = f"te_eq_cap_{i}"
        adj = f"te_eq_adj_{i}"
        other = f"te_eq_o_{i}"
        pieces[country] = [[next_tok]]
        next_tok += 1
        pieces[cap] = [[next_tok, next_tok + 1]]
        next_tok += 2
        pieces[adj] = [[next_tok, next_tok + 1]]
        next_tok += 2
        pieces[other] = [[next_tok]]
        next_tok += 1
        test.append([country, cap, adj, other])

    # 25 disjoint unequal-length rows
    for i in range(25):
        country = f"te_ne_c_{i}"
        cap = f"te_ne_cap_{i}"
        adj = f"te_ne_adj_{i}"
        other = f"te_ne_o_{i}"
        pieces[country] = [[next_tok]]
        next_tok += 1
        pieces[cap] = [[next_tok, next_tok + 1]]
        next_tok += 2
        pieces[adj] = [[next_tok]]
        next_tok += 1
        pieces[other] = [[next_tok]]
        next_tok += 1
        test.append([country, cap, adj, other])

    return pieces, train, test


def test_select_filters_disjoint_and_equal_length():
    pieces, train, test = _make_mock_selection_data()
    retained = select(pieces, train, test)
    assert len(retained) == 25
    assert all(len(pieces[r[1]][0]) == len(pieces[r[2]][0]) for r in retained)
    assert all(r[0].startswith("te_eq_c_") for r in retained)


def test_select_asserts_counts():
    pieces, train, test = _make_mock_selection_data()
    with pytest.raises(ValueError):
        select(pieces, train, test[:-1])


def test_project_shapes_dtypes_and_centering():
    rng = np.random.default_rng(544)
    train = rng.normal(size=(80, 48)).astype(np.float32) + 2.0
    test = rng.normal(size=(50, 48)).astype(np.float32) - 1.5

    centered, projected, singular = project(train, test)

    assert centered.shape == (130, 48)
    assert projected.shape == (130, 32)
    assert singular.shape == (32,)
    assert centered.dtype == jnp.float32
    assert projected.dtype == jnp.float32
    assert singular.dtype == jnp.float32

    np.testing.assert_allclose(np.asarray(centered[:80]).mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(projected[:80]).mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(centered[80:]).mean(axis=0),
        test.mean(axis=0) - train.mean(axis=0),
        atol=1e-5,
    )
    # No whitening / no post-projection normalization: column L2 norms match singular values.
    col_norms = np.linalg.norm(np.asarray(projected[:80]), axis=0)
    np.testing.assert_allclose(col_norms, np.asarray(singular), rtol=1e-4, atol=1e-4)


def test_project_independent_of_test_rows():
    rng = np.random.default_rng(54400)
    train = rng.normal(size=(80, 40)).astype(np.float32)
    test_a = rng.normal(size=(50, 40)).astype(np.float32)
    test_b = rng.normal(loc=10.0, scale=5.0, size=(50, 40)).astype(np.float32)

    centered_a, projected_a, singular_a = project(train, test_a)
    centered_b, projected_b, singular_b = project(train, test_b)

    np.testing.assert_array_equal(np.asarray(centered_a[:80]), np.asarray(centered_b[:80]))
    np.testing.assert_array_equal(np.asarray(projected_a[:80]), np.asarray(projected_b[:80]))
    np.testing.assert_array_equal(np.asarray(singular_a), np.asarray(singular_b))
