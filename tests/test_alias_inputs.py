"""CPU unit tests for experiments/alias_inputs.py (J438)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import alias_inputs as ai
from experiments.memory_world import (
    FORK_ID,
    LEAF_IDS,
    MODES,
    PREVIEW_0_ID,
    PREVIEW_1_ID,
    START_ID,
    U_IDS,
    W_IDS,
    make_world as base_make_world,
)


def _mock_raw(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((ai.NUM_PAIRS, 2, 2, ai.RAW_DIM)).astype(np.float32)
    arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr.astype(np.float32)


def test_pairs_structure():
    assert len(ai.PAIRS) == 16
    words = [w for pair in ai.PAIRS for ent in pair for w in ent]
    assert len(words) == 64
    assert len(set(words)) == 64
    assert ai.PAIRS[0] == (("car", "automobile"), ("dog", "canine"))
    assert ai.PAIRS[-1] == (("sword", "blade"), ("bird", "avian"))


def test_prepare_calls_teacher_once_and_no_overwrite(tmp_path, monkeypatch):
    calls: list[tuple[str, list[str]]] = []
    mock = _mock_raw(1402).reshape(64, ai.RAW_DIM)

    def fake_embed_text(name: str, texts: list[str], batch_size: int = 8):
        calls.append((name, list(texts)))
        return mock, {"mock": True}

    import jepa_play.teachers as teachers

    monkeypatch.setattr(teachers, "embed_text", fake_embed_text)
    out = tmp_path / "inputs.npy"
    raw = ai.prepare(out)
    assert len(calls) == 1
    assert calls[0][0] == "minilm"
    assert len(calls[0][1]) == 64
    assert raw.shape == (16, 2, 2, 384)
    assert raw.dtype == np.float32

    loaded = ai.load(out)
    np.testing.assert_array_equal(loaded, raw)

    with pytest.raises(FileExistsError):
        ai.prepare(out)


def test_load_validation_rejects_bad_arrays(tmp_path):
    p_bad_shape = tmp_path / "bad_shape.npy"
    np.save(p_bad_shape, np.ones((16, 2, 2, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        ai.load(p_bad_shape)

    p_bad_norm = tmp_path / "bad_norm.npy"
    np.save(p_bad_norm, np.ones((16, 2, 2, 384), dtype=np.float32))
    with pytest.raises(ValueError, match="unit length"):
        ai.load(p_bad_norm)

    p_nan = tmp_path / "nan.npy"
    arr = _mock_raw(1402)
    arr[0, 0, 0, 0] = np.nan
    np.save(p_nan, arr)
    with pytest.raises(ValueError, match="NaN"):
        ai.load(p_nan)


def test_project_deterministic_and_unit_norm():
    raw = _mock_raw(1403)
    p1 = ai.project(raw)
    p2 = ai.project(raw)
    assert p1.shape == (16, 2, 2, 32)
    assert p1.dtype == np.float32
    np.testing.assert_array_equal(p1, p2)
    norms = np.linalg.norm(p1, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_original_world_unchanged():
    proj = ai.project(_mock_raw(1402))
    for mode in MODES:
        w = ai.make_world(proj, 439000, delay=2, order=0, goal=1, mode=mode, condition="original")
        base = base_make_world(439000, delay=2, order=0, goal=1, mode=mode)
        np.testing.assert_array_equal(w.goal_vec, base.goal_vec)
        assert w.goal_leaf_id == base.goal_leaf_id
        assert w.edges == base.edges
        assert w.budget == base.budget
        assert set(w.node_vecs.keys()) == set(base.node_vecs.keys())
        for k in base.node_vecs:
            np.testing.assert_array_equal(w.node_vecs[k], base.node_vecs[k])


def test_exact_alias_swapped_order_goal_and_hidden_label_invariance():
    proj = ai.project(_mock_raw(1402))
    seed = 439005
    idx = seed - ai.SEED_BASE
    canon = (proj[idx, 0, 0], proj[idx, 1, 0])
    syn = (proj[idx, 0, 1], proj[idx, 1, 1])

    for order in (0, 1):
        for goal in (0, 1):
            base = base_make_world(seed, delay=1, order=order, goal=goal, mode="clean")
            w_exact = ai.make_world(proj, seed, 1, order, goal, "clean", "exact")
            w_alias = ai.make_world(proj, seed, 1, order, goal, "clean", "alias")
            w_swap = ai.make_world(proj, seed, 1, order, goal, "clean", "swapped")

            expected_p = (canon[0], canon[1]) if order == 0 else (canon[1], canon[0])
            for w in (w_exact, w_alias, w_swap):
                assert w.goal_leaf_id == base.goal_leaf_id
                assert w.edges == base.edges
                assert w.budget == base.budget
                assert w.root_id == base.root_id
                assert w.fork_id == base.fork_id
                np.testing.assert_array_equal(w.node_vecs[PREVIEW_0_ID], expected_p[0])
                np.testing.assert_array_equal(w.node_vecs[PREVIEW_1_ID], expected_p[1])
                np.testing.assert_array_equal(w.node_vecs[LEAF_IDS[0]], expected_p[0])
                np.testing.assert_array_equal(w.node_vecs[LEAF_IDS[1]], expected_p[1])
                for nid in (START_ID, FORK_ID, *U_IDS, *W_IDS):
                    np.testing.assert_array_equal(w.node_vecs[nid], base.node_vecs[nid])

            np.testing.assert_array_equal(w_exact.goal_vec, canon[goal])
            np.testing.assert_array_equal(w_alias.goal_vec, syn[goal])
            np.testing.assert_array_equal(w_swap.goal_vec, syn[1 - goal])

            # All three non-original worlds share identical node_vecs, memory, edges.
            for k in w_exact.node_vecs:
                np.testing.assert_array_equal(w_exact.node_vecs[k], w_alias.node_vecs[k])
                np.testing.assert_array_equal(w_exact.node_vecs[k], w_swap.node_vecs[k])


def test_no_online_teacher_during_make_world(monkeypatch):
    import jepa_play.teachers as teachers

    def forbidden(*args, **kwargs):
        raise AssertionError("teacher must not be called online")

    monkeypatch.setattr(teachers, "embed_text", forbidden)
    proj = ai.project(_mock_raw(1403))
    w = ai.make_world(proj, 439015, delay=3, order=1, goal=0, mode="conflict", condition="alias")
    assert w.goal_leaf_id == LEAF_IDS[1]
