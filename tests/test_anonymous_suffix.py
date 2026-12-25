"""Tests for J41 anonymous-suffix retrieval and EM mixture (no scored fit)."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments.anonymous_suffix import (
    ARMS,
    EXPECTED_CALLS,
    JSON_PATH,
    MAX_DROP_VS_LABELLED,
    MIN_GAIN_OVER_RANDOM,
    PRIMARY_MIN_CORRECT,
    PRIMARY_MIN_DEMO_ALIGNED,
    SEEDS,
    align_clusters_by_demo_overlap,
    evaluate_seed_verdict,
    fit_em_mixture,
    mix_local_demos,
)


@pytest.fixture(autouse=True)
def _scoped_x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_em_signature_has_no_label_or_query_leakage():
    params = set(inspect.signature(fit_em_mixture).parameters.keys())
    forbidden = {"labels", "true_labels", "mixed_labels", "truth", "queries", "goals", "w_true"}
    assert params.isdisjoint(forbidden)
    assert {"x_mixed", "y_mixed", "init_assignments"}.issubset(params)


def test_mix_local_demos_preserves_rows_and_uses_seed():
    rng = np.random.default_rng(0)
    x0, y0 = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    x1, y1 = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    xm, ym, lm, perm = mix_local_demos(x0, y0, x1, y1, seed=59)

    expected_perm = np.random.default_rng(59 + 9000).permutation(8)
    assert np.array_equal(perm, expected_perm)
    x_cat = np.concatenate([x0, x1], axis=0)
    y_cat = np.concatenate([y0, y1], axis=0)
    assert np.array_equal(xm, x_cat[expected_perm])
    assert np.array_equal(ym, y_cat[expected_perm])
    assert int(np.sum(lm == 0)) == 4
    assert int(np.sum(lm == 1)) == 4


def test_alignment_max_overlap_and_tie_identity():
    # Exact match -> identity
    cmap, count = align_clusters_by_demo_overlap([0, 0, 1, 1], [0, 0, 1, 1])
    assert cmap == [0, 1] and count == 4

    # Fully swapped -> [1, 0]
    cmap, count = align_clusters_by_demo_overlap([1, 1, 0, 0], [0, 0, 1, 1])
    assert cmap == [1, 0] and count == 4

    # Tie (2 vs 2) -> identity [0, 1]
    cmap, count = align_clusters_by_demo_overlap([0, 1, 0, 1], [0, 0, 1, 1])
    assert cmap == [0, 1] and count == 2


def test_degeneracy_all_invalid_when_cluster_too_small():
    # Identical rows with identical maps collapse or violate min_cluster_size=12
    x = np.eye(3, dtype=np.float64).repeat(4, axis=0)  # 12 rows total
    y = x.copy()
    init = np.array([[0] * 11 + [1]], dtype=np.int64)
    res = fit_em_mixture(x, y, init, ridge=1e-3, n_rounds=2, min_cluster_size=12)
    assert res["all_invalid"] is True
    assert res["valid_restarts"] == 0
    assert res["selected_restart"] is None


def test_saved_report_independent_gate_and_alignment_reconstruction():
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}; run experiments.anonymous_suffix first"
    report = json.loads(Path(JSON_PATH).read_text(encoding="utf-8"))
    assert [s["seed"] for s in report["seeds"]] == list(SEEDS)

    for s in report["seeds"]:
        true_labels = np.asarray(s["mixed_true_labels"], dtype=np.int64)
        truth = [tuple(t) for t in s["truth"]]
        o2t = s["opaque_to_true"]
        assert len(truth) == 128
        assert len(set(truth)) == 128

        for arm in ARMS:
            a = s["arms"][arm]
            pred_labels = np.asarray(a["assignments"], dtype=np.int64)
            cmap, aligned = align_clusters_by_demo_overlap(pred_labels, true_labels)
            assert cmap == a["cluster_alignment"]
            assert aligned == a["demo_aligned"]
            assert a["lookup_calls"] == EXPECTED_CALLS

            correct = 0
            cov_err = 0
            rerank_err = 0
            for pick, ret_ids, (te, ta, tb) in zip(a["picks"], a["returned_ids"], truth, strict=True):
                assert len(ret_ids) == 4
                ret_true = {o2t[oid] for oid in ret_ids if oid is not None}
                covered = te in ret_true
                if pick is None:
                    is_exact = False
                else:
                    p_oid, pa_raw, pb_raw = pick
                    is_exact = (
                        o2t[str(p_oid)] == te
                        and cmap[int(pa_raw)] == ta
                        and cmap[int(pb_raw)] == tb
                    )
                if is_exact:
                    correct += 1
                elif not covered:
                    cov_err += 1
                else:
                    rerank_err += 1

            assert correct == a["correct"]
            assert cov_err == a["coverage_errors"]
            assert rerank_err == a["rerank_errors"]

        # Reconstruct verdict independently
        prim = s["arms"]["primary"]
        lab = s["arms"]["labelled"]
        rnd = s["arms"]["random"]
        expected_pass = (
            prim["demo_aligned"] >= PRIMARY_MIN_DEMO_ALIGNED
            and prim["correct"] >= PRIMARY_MIN_CORRECT
            and prim["correct"] >= lab["correct"] - MAX_DROP_VS_LABELLED
            and (prim["correct"] - rnd["correct"]) >= MIN_GAIN_OVER_RANDOM
            and all(s["arms"][arm]["lookup_calls"] == EXPECTED_CALLS for arm in ARMS)
            and all(v == 0 for v in s["checks"].values())
        )
        rebuilt = evaluate_seed_verdict(s["arms"], s["checks"], all_invalid=False)
        assert rebuilt["pass"] == expected_pass
        assert s["verdict"]["pass"] == expected_pass


def test_restart_residual_uses_assigned_cluster_without_extra_round():
    import jax.numpy as jnp
    from experiments.anonymous_suffix import _single_restart_em

    x = jnp.ones((4, 1))
    y = jnp.array([[0.], [0.], [9.], [10.]])
    labels = jnp.array([0, 0, 0, 1])
    final, maps, residual, valid = _single_restart_em(
        x, y, labels, n_rounds=0, min_cluster_size=1)
    assert valid
    np.testing.assert_array_equal(final, labels)
    expected = jnp.sum((maps[labels, 0, 0] - y[:, 0]) ** 2)
    assert float(residual) == pytest.approx(float(expected))
    assert float(residual) > 50
