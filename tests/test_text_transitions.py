"""CPU tests for J229 text transitions (no training)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import text_transitions as tt

RESULTS_JSON = Path("notes/results/text-transitions.json")


def test_generator_splits_and_mixed_direction():
    data = tt.generate_dataset(244)
    checks = data["checks"]
    assert all(checks.values()), f"Split checks failed: {checks}"
    assert data["group_counts"] == [tt.TRAIN_CYCLES // 2, tt.TRAIN_CYCLES // 2]
    assert data["unique_test_cycles"] == tt.TEST_CYCLES

    # Check mixed direction verbs appear in both train and test
    train_verbs = data["train_clauses"][..., 1]
    test_verbs = data["test_clauses"][..., 1]
    assert np.any(train_verbs == tt.VERB_FOLLOWS)
    assert np.any(train_verbs == tt.VERB_PRECEDES)
    assert np.any(test_verbs == tt.VERB_FOLLOWS)
    assert np.any(test_verbs == tt.VERB_PRECEDES)

    # Check forward and reverse symbolic targets match stored targets
    for i in range(16):
        cl = data["test_clauses"][i]
        s = int(data["test_starts"][i])
        fwd = tt.symbolic_traverse(cl, s, tt.NUM_STEPS)
        rev = tt.symbolic_traverse(tt.reverse_verbs(cl), s, tt.NUM_STEPS)
        assert fwd == data["test_fwd_targets"][i].tolist()
        assert rev == data["test_rev_targets"][i].tolist()


def test_continuous_feedback_no_discrete_decoding():
    params = tt.init_params(244)
    vocab, entity_table = tt.make_embeddings(244)
    rng = np.random.default_rng(123)
    cl = tt.render_clauses(np.arange(tt.CYCLE_LEN, dtype=np.int32), rng)
    c_embs = jnp.asarray(vocab[cl].reshape(1, tt.CYCLE_LEN, 3 * tt.EMB_DIM), dtype=jnp.float32)
    s_emb = jnp.asarray(entity_table[0:1], dtype=jnp.float32)

    states = tt.rollout_continuous(params, c_embs, s_emb, tt.NUM_STEPS)
    assert states.shape == (1, tt.NUM_STEPS, tt.EMB_DIM)
    # Continuous step-1 state should differ from nearest discrete entity embedding
    pred_id, top_cos = tt.read_nearest(states[:, 0, :], jnp.asarray(entity_table))
    assert float(top_cos[0]) < 0.9999
    assert not jnp.allclose(states[:, 0, :], entity_table[int(pred_id[0])])


def test_clause_permutation_invariance():
    params = tt.init_params(244)
    vocab, entity_table = tt.make_embeddings(244)
    rng = np.random.default_rng(99)
    cl = tt.render_clauses(np.arange(tt.CYCLE_LEN, dtype=np.int32), rng)
    perm = rng.permutation(tt.CYCLE_LEN)
    cl_perm = cl[perm]

    c1 = jnp.asarray(vocab[cl].reshape(1, tt.CYCLE_LEN, 3 * tt.EMB_DIM), dtype=jnp.float32)
    c2 = jnp.asarray(vocab[cl_perm].reshape(1, tt.CYCLE_LEN, 3 * tt.EMB_DIM), dtype=jnp.float32)
    s = jnp.asarray(entity_table[3:4], dtype=jnp.float32)

    out1 = tt.rollout_continuous(params, c1, s, tt.NUM_STEPS)
    out2 = tt.rollout_continuous(params, c2, s, tt.NUM_STEPS)
    assert np.allclose(np.asarray(out1), np.asarray(out2), atol=1e-5)


def test_controls_and_thresholds_and_mutations():
    n = 100
    fwd_targets = np.tile(np.array([[1, 2, 3, 4]], dtype=np.int32), (n, 1))
    rev_targets = np.tile(np.array([[11, 10, 9, 8]], dtype=np.int32), (n, 1))
    fwd_preds = fwd_targets.copy()
    rev_preds = rev_targets.copy()

    good_metrics = tt.evaluate_predictions(fwd_preds, rev_preds, fwd_targets, rev_targets)
    good_split = {"no_directed_pair_leakage": True}
    assert tt.check_seed_pass(good_metrics, good_split, freeze_ok=True)["passed"] is True

    # Mutate freeze -> rejected
    assert tt.check_seed_pass(good_metrics, good_split, freeze_ok=False)["passed"] is False
    # Mutate split -> rejected
    assert tt.check_seed_pass(good_metrics, {"no_directed_pair_leakage": False}, freeze_ok=True)["passed"] is False
    # Mutate fwd_k1 below 95% -> rejected
    bad_k1 = dict(good_metrics, fwd_k1=0.90)
    assert tt.check_seed_pass(bad_k1, good_split, freeze_ok=True)["passed"] is False
    # Mutate control margin below 40pp -> rejected
    bad_ctrl = dict(good_metrics, control_single_update_same_target=0.65)
    assert tt.check_seed_pass(bad_ctrl, good_split, freeze_ok=True)["passed"] is False


@pytest.mark.parametrize("filename", ["text-transitions.json", "text-transitions-repeat.json"])
def test_persisted_replay(filename):
    payload = json.loads(RESULTS_JSON.with_name(filename).read_text())
    assert payload["all_passed"] and [r["seed"] for r in payload["results"]] == [244, 245, 246]
    assert payload["fitted_count"] == 3
    for r in payload["results"]:
        rep = r["replay"]
        clauses = np.asarray(rep["test_clauses"], dtype=np.int32)
        starts = np.asarray(rep["test_starts"], dtype=np.int32)
        fwd_targets = np.asarray(rep["fwd_targets"], dtype=np.int32)
        rev_targets = np.asarray(rep["rev_targets"], dtype=np.int32)
        fwd_preds = np.asarray(rep["fwd_preds"], dtype=np.int32)
        rev_preds = np.asarray(rep["rev_preds"], dtype=np.int32)

        generated = tt.generate_dataset(r["seed"])
        np.testing.assert_array_equal(clauses, generated["test_clauses"])
        np.testing.assert_array_equal(starts, generated["test_starts"])
        train = generated["train_clauses"]
        assert set(train.flat) == set(range(26))
        assert np.all(train[..., 0] // 12 == train[..., 2] // 12)
        assert np.all(clauses[..., 0] // 12 != clauses[..., 2] // 12)
        assert r["fp_trained"] == r["fp_after_eval"] != r["fp_init"]
        for direction in ("fwd", "rev"):
            scores = np.asarray(rep[direction + "_cos"])
            assert scores.shape == (512, 4) and np.all(np.abs(scores) <= 1.00001)
        for i, start in enumerate(starts):
            forward = {a if v == 24 else b: b if v == 24 else a for a, v, b in clauses[i]}
            reverse = {b: a for a, b in forward.items()}
            assert len(forward) == len(reverse) == 12
            for edges, targets in ((forward, fwd_targets), (reverse, rev_targets)):
                node = start
                for target in targets[i]:
                    node = edges[node]
                    assert node == target
        f = fwd_preds == fwd_targets
        b = rev_preds == rev_targets
        assert f[:, 0].mean() >= .95 and b[:, 0].mean() >= .95
        assert min(f[:, 3].mean(), b[:, 3].mean()) >= .8
        assert (f[:, 3] & b[:, 3]).mean() >= .75
        for control in (fwd_preds[:, 0], rev_preds[:, 3]):
            assert f[:, 3].mean() - (control == fwd_targets[:, 3]).mean() >= .4

        recomputed = tt.evaluate_predictions(fwd_preds, rev_preds, fwd_targets, rev_targets)
        for k, v in recomputed.items():
            if isinstance(v, list):
                assert np.allclose(v, r["metrics"][k], atol=1e-7)
            else:
                assert np.isclose(v, r["metrics"][k], atol=1e-7)

        gate = tt.check_seed_pass(recomputed, r["split_checks"], r["freeze_ok"])
        assert gate["passed"] == r["gate"]["passed"]
