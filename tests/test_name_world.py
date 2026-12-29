"""Mock tests for experiments.name_world (J702)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import mixed_world, name_world


def _make_mock_data(
    dim: int = 40,
    n_train: int = 40,
    n_eligible: int = 46,
    n_overlap: int = 9,
    seed: int = 123,
):
    """Build synthetic (pieces, vectors, training, groups) with exactly 46 retained."""
    rng = np.random.default_rng(seed)
    pieces: dict[str, list[list[int]]] = {}
    vectors: dict[int, np.ndarray] = {}
    next_id = 0

    def add_word(name: str, form_lens: list[int]) -> None:
        nonlocal next_id
        seqs = []
        for length in form_lens:
            seq = list(range(next_id, next_id + length))
            next_id += length
            for tid in seq:
                vectors[tid] = rng.standard_normal(dim).astype(np.float32)
            seqs.append(seq)
        pieces[name] = seqs

    training = []
    for i in range(n_train):
        country = f"tr_c_{i}"
        cap = f"tr_cap_{i}"
        adj = f"tr_adj_{i}"
        other = f"tr_oth_{i}"
        add_word(country, [2])
        add_word(cap, [2])
        add_word(adj, [1])
        add_word(other, [1])
        training.append((country, cap, adj, other))

    groups = []
    for i in range(n_eligible):
        country = f"te_c_{i}"
        cap = f"te_cap_{i}"
        adj = f"te_adj_{i}"
        add_word(country, [2, 2])
        add_word(cap, [1])
        add_word(adj, [1])
        groups.append((country, cap, adj, "-"))

    # Add countries that are eligible individually (disjoint from train and self)
    # but share a token ID with te_c_0 so greedy retention skips them?
    # Actually greedy order is randomized by default_rng(702), so instead add
    # countries whose form0 shares a train token ID to test train-ID filtering.
    for i in range(n_overlap):
        country = f"te_bad_{i}"
        cap = f"te_bad_cap_{i}"
        adj = f"te_bad_adj_{i}"
        add_word(cap, [1])
        add_word(adj, [1])
        # Reuse a train token ID in form 0.
        t_shared = pieces[training[0][0]][0][0]
        t_fresh = next_id
        next_id += 1
        vectors[t_fresh] = rng.standard_normal(dim).astype(np.float32)
        pieces[country] = [[t_shared], [t_fresh]]
        groups.append((country, cap, adj, "-"))

    return pieces, vectors, training, groups


def test_fit_svd_projection_canonical_sign():
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((80, 48))
    mean, basis = name_world.fit_svd_projection(mat, out_dim=32)
    assert mean.shape == (48,)
    assert basis.shape == (32, 48)
    assert basis.dtype == np.float64
    for row in basis:
        idx = int(np.argmax(np.abs(row)))
        assert row[idx] > 0.0


def test_prepare_modes_ordering_and_controls(monkeypatch):
    mock = _make_mock_data()
    monkeypatch.setattr(name_world.multitoken, "data", lambda _root: mock)

    datasets = name_world.prepare("unused")
    assert tuple(datasets.keys()) == name_world.MODES

    expected_n = len(name_world.SEEDS) * len(name_world.DELAYS) * len(name_world.LAYOUTS) * 2
    assert expected_n == 184

    ref = datasets["exact"]
    for mode, ds in datasets.items():
        assert set(ds.keys()) == set(name_world.EXPECTED_KEYS)
        for key in name_world.EXPECTED_KEYS:
            assert ds[key].shape[0] == expected_n
            if np.issubdtype(ds[key].dtype, np.floating):
                assert np.all(np.isfinite(ds[key]))
        # Previews, futures, mask, labels, and metadata are identical across modes.
        for key in ("x", "mask", "future", "labels", "seed", "delay", "layout", "order"):
            np.testing.assert_array_equal(ds[key], ref[key])

    # Check preview placement, mixed future, and unblended goal order on exact.
    for row_idx in range(0, expected_n, 2):
        lay = int(ref["layout"][row_idx])
        assert int(ref["order"][row_idx]) == 0
        assert int(ref["order"][row_idx + 1]) == 1

        p0 = ref["x"][row_idx, 1 + lay : 3 + lay]
        p1 = ref["x"][row_idx + 1, 1 + lay : 3 + lay]
        np.testing.assert_array_equal(p1, p0[::-1])

        np.testing.assert_allclose(ref["future"][row_idx], mixed_world.mix_pairs(p0), atol=1e-6)
        np.testing.assert_allclose(ref["future"][row_idx + 1], mixed_world.mix_pairs(p1), atol=1e-6)

        # Exact goals match original-order form0 regardless of preview order.
        np.testing.assert_array_equal(ref["goals"][row_idx], p0)
        np.testing.assert_array_equal(ref["goals"][row_idx + 1], p0)

        # Shuffled/alternate/random goals are also invariant to preview order.
        for mode in ("alternate", "shuffled", "random"):
            ds = datasets[mode]
            np.testing.assert_array_equal(ds["goals"][row_idx], ds["goals"][row_idx + 1])

    # Shuffled goals differ from alternate goals on every pair (rolled by 2).
    alt_goals = datasets["alternate"]["goals"]
    shuf_goals = datasets["shuffled"]["goals"]
    assert not np.allclose(alt_goals, shuf_goals)
    for pair_idx in range(23):
        row_cur = pair_idx * 8
        row_prev = ((pair_idx - 1) % 23) * 8
        np.testing.assert_array_equal(shuf_goals[row_cur], alt_goals[row_prev])

    # Random goals match unit Gaussian from default_rng(703).
    rng_rand = np.random.default_rng(703)
    raw = rng_rand.standard_normal((46, 32))
    expected_rand = (raw / np.linalg.norm(raw, axis=-1, keepdims=True)).astype(np.float32)
    rand_goals = datasets["random"]["goals"]
    for pair_idx in range(23):
        np.testing.assert_array_equal(
            rand_goals[pair_idx * 8],
            expected_rand[2 * pair_idx : 2 * pair_idx + 2],
        )


def test_leakage_filters_and_duplicate_rejection():
    pieces, vectors, training, groups = _make_mock_data()
    # Duplicate country identity must raise.
    with pytest.raises(ValueError, match="Duplicate"):
        name_world._select_retained_countries(pieces, training, groups + [groups[0]])

    # Retained countries exclude te_bad_* and have mutually disjoint token unions.
    retained = name_world._select_retained_countries(pieces, training, groups)
    assert len(retained) == 46
    assert all(not c.startswith("te_bad_") for c in retained)
    seen: set[int] = set()
    for c in retained:
        f0 = set(pieces[c][0])
        f1 = set(pieces[c][1])
        assert f0.isdisjoint(f1)
        assert (f0 | f1).isdisjoint(seen)
        seen.update(f0 | f1)


def test_pack_cli_numeric_only(monkeypatch, tmp_path):
    mock = _make_mock_data()
    monkeypatch.setattr(name_world.multitoken, "data", lambda _root: mock)

    out_dir = tmp_path / "packed"
    rc = name_world.main(["pack", "--data-root", str(tmp_path), "--out", str(out_dir)])
    assert rc == 0

    for mode in name_world.MODES:
        path = out_dir / f"{mode}.npz"
        assert path.exists()
        with np.load(path, allow_pickle=False) as f:
            assert set(f.files) == set(name_world.EXPECTED_KEYS)
            for key in f.files:
                arr = f[key]
                assert arr.dtype.kind in ("f", "i", "b")
