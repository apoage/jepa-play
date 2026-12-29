"""Unit tests for experiments.bookmark_view (J762)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.bookmark_view import NUM_ITEMS, NUM_PAIRS, OUTPUT_KEYS, VEC_DIM, view


def _make_synthetic_data(seeds=range(762000, 762023), t_steps=7):
    rows = []
    for seed in seeds:
        for order in (0, 1):
            rows.append((seed, order))
    n = len(rows)
    rng = np.random.default_rng(123)
    x = rng.standard_normal((n, t_steps, VEC_DIM)).astype(np.float32)
    actions = np.zeros((n, t_steps), dtype=np.int32)
    mask = np.ones((n, t_steps), dtype=bool)
    mask[:, -1] = False
    current = rng.standard_normal((n, VEC_DIM)).astype(np.float32)
    seed_arr = np.array([r[0] for r in rows], dtype=np.int32)
    order_arr = np.array([r[1] for r in rows], dtype=np.int32)
    return {
        "x": x,
        "actions": actions,
        "mask": mask,
        "current": current,
        "seed": seed_arr,
        "order": order_arr,
        "future": rng.standard_normal((n, 2, VEC_DIM)).astype(np.float32),
        "labels": np.zeros((n, 3), dtype=bool),
        "slot": np.zeros((n,), dtype=np.int32),
    }


def _make_banks():
    canonical = np.arange(NUM_ITEMS * VEC_DIM, dtype=np.float32).reshape(NUM_ITEMS, VEC_DIM)
    queries = (canonical + 1000.0).astype(np.float32)
    return canonical, queries


def test_output_keys_and_no_labels_or_future_access():
    data = _make_synthetic_data()
    # Removing labels/slot/future proves view never reads them.
    minimal = {k: v for k, v in data.items() if k not in ("labels", "slot", "future")}
    canonical, queries = _make_banks()
    out = view(minimal, canonical, queries)
    assert set(out.keys()) == set(OUTPUT_KEYS)
    assert out["queries"].shape == (minimal["x"].shape[0], 3, VEC_DIM)
    assert out["queries"].dtype == np.float32


def test_orders_and_seed_wrap_and_preservation():
    data = _make_synthetic_data()
    canonical, queries = _make_banks()
    out = view(data, canonical, queries)

    # Pair 0, order 0 (row 0)
    assert np.array_equal(out["x"][0, 1], canonical[0])
    assert np.array_equal(out["x"][0, 3], canonical[1])
    assert np.array_equal(out["queries"][0, 0], queries[0])
    assert np.array_equal(out["queries"][0, 1], queries[1])
    assert np.array_equal(out["queries"][0, 2], queries[2])  # first of pair 1

    # Pair 0, order 1 (row 1) -> reversed presentation, same lure
    assert np.array_equal(out["x"][1, 1], canonical[1])
    assert np.array_equal(out["x"][1, 3], canonical[0])
    assert np.array_equal(out["queries"][1, 0], queries[1])
    assert np.array_equal(out["queries"][1, 1], queries[0])
    assert np.array_equal(out["queries"][1, 2], queries[2])

    # Pair 22 (last), both orders -> lure wraps to pair 0 first member (index 0)
    last_o0 = 2 * (NUM_PAIRS - 1)
    last_o1 = last_o0 + 1
    assert np.array_equal(out["x"][last_o0, 1], canonical[44])
    assert np.array_equal(out["x"][last_o0, 3], canonical[45])
    assert np.array_equal(out["queries"][last_o0, 0], queries[44])
    assert np.array_equal(out["queries"][last_o0, 1], queries[45])
    assert np.array_equal(out["queries"][last_o0, 2], queries[0])

    assert np.array_equal(out["x"][last_o1, 1], canonical[45])
    assert np.array_equal(out["x"][last_o1, 3], canonical[44])
    assert np.array_equal(out["queries"][last_o1, 0], queries[45])
    assert np.array_equal(out["queries"][last_o1, 1], queries[44])
    assert np.array_equal(out["queries"][last_o1, 2], queries[0])

    # Preserve x elsewhere, actions, mask, current
    for t in (0, 2, 4, 5, 6):
        assert np.array_equal(out["x"][:, t], data["x"][:, t])
    assert np.array_equal(out["actions"], data["actions"])
    assert np.array_equal(out["mask"], data["mask"])
    assert np.array_equal(out["current"], data["current"])


def test_immutable_source():
    data = _make_synthetic_data()
    canonical, queries = _make_banks()
    x_orig = data["x"].copy()
    act_orig = data["actions"].copy()
    mask_orig = data["mask"].copy()
    cur_orig = data["current"].copy()
    can_orig = canonical.copy()
    qry_orig = queries.copy()

    out = view(data, canonical, queries)
    out["x"][0, 0, 0] += 999.0
    out["actions"][0, 0] = 7
    out["mask"][0, 0] = False
    out["current"][0, 0] += 999.0
    out["queries"][0, 0, 0] += 999.0

    assert np.array_equal(data["x"], x_orig)
    assert np.array_equal(data["actions"], act_orig)
    assert np.array_equal(data["mask"], mask_orig)
    assert np.array_equal(data["current"], cur_orig)
    assert np.array_equal(canonical, can_orig)
    assert np.array_equal(queries, qry_orig)


def test_malformed_shapes_and_dtypes():
    data = _make_synthetic_data()
    canonical, queries = _make_banks()

    with pytest.raises(ValueError):
        view(data, canonical[:44], queries)
    with pytest.raises(ValueError):
        view(data, canonical, queries.astype(np.float64))
    with pytest.raises(ValueError):
        bad_can = canonical.copy()
        bad_can[0, 0] = np.nan
        view(data, bad_can, queries)
    with pytest.raises(ValueError):
        bad_data = dict(data)
        bad_data["order"] = bad_data["order"].copy()
        bad_data["order"][0] = 2
        view(bad_data, canonical, queries)
    with pytest.raises(ValueError):
        bad_data = dict(data)
        bad_data["x"] = data["x"][:, :3, :]
        view(bad_data, canonical, queries)
