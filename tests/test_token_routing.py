"""CPU tests for J232 token routing (no training)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import token_routing as tr
from experiments import unseen_names as un

RESULTS_PATH = Path("notes/results/token-routing.json")


def test_init_params_shape_and_count():
    p = tr.init_params(244)
    assert p["w1"].shape == (192, 256)
    assert p["b1"].shape == (256,)
    assert p["w2"].shape == (256, 6)
    assert p["b2"].shape == (6,)
    assert un.count_params(p) == 50950
    assert un.count_params(p) < un.count_params(tt.init_params(244))
    assert np.allclose(np.asarray(p["b1"]), 0.0)
    assert np.allclose(np.asarray(p["b2"]), 0.0)


def test_soft_routing_covers_all_three_slots():
    p = tr.init_params(244)
    rng = np.random.default_rng(0)
    clause_embs = jnp.asarray(rng.standard_normal((2, 4, 3 * tt.EMB_DIM)).astype(np.float32))
    w = np.asarray(tr.routing_weights(p, clause_embs), dtype=np.float32)
    assert w.shape == (2, 4, 2, 3)
    assert np.all(w > 0.0)
    assert np.allclose(w.sum(axis=-1), 1.0, atol=1e-6)

    keys, values = tr.encode_clauses(p, clause_embs)
    assert keys.shape == (2, 4, tt.EMB_DIM)
    assert values.shape == (2, 4, tt.EMB_DIM)
    tokens = np.asarray(clause_embs).reshape(2, 4, 3, tt.EMB_DIM)
    exp_keys = np.einsum("bcs,bcsd->bcd", w[..., 0, :], tokens)
    exp_vals = np.einsum("bcs,bcsd->bcd", w[..., 1, :], tokens)
    assert np.allclose(np.asarray(keys), exp_keys, atol=1e-5)
    assert np.allclose(np.asarray(values), exp_vals, atol=1e-5)


def test_continuous_rollout_matches_unseen_steps_and_no_snapping():
    p = tr.init_params(244)
    vocab, entities = tt.make_embeddings(244)
    data = tt.generate_dataset(244)
    c_ids = jnp.asarray(data["test_clauses"][:4])
    s_ids = jnp.asarray(data["test_starts"][:4])
    vocab_j = jnp.asarray(vocab)
    entity_j = jnp.asarray(entities)
    c_embs = vocab_j[c_ids].reshape(4, tt.CYCLE_LEN, 3 * tt.EMB_DIM)
    s_embs = tt.l2_normalize(entity_j[s_ids], axis=-1)

    states = np.asarray(tr.rollout_continuous(p, c_embs, s_embs, tt.NUM_STEPS))
    assert states.shape == (4, tt.NUM_STEPS, tt.EMB_DIM)
    norms = np.linalg.norm(states, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Continuous state should not be identical to any single entity vector at random init
    max_cos = np.max(states @ entities.T, axis=-1)
    assert np.all(max_cos < 0.999)


def test_changing_bindings_and_fixed_verbs():
    rng = np.random.default_rng(244 * 1000 + rb.BINDING_RNG_OFFSET)
    t1 = rb.make_step_entity_table(rng)
    t2 = rb.make_step_entity_table(rng)
    assert t1.shape == (tt.NUM_ENTITIES, tt.EMB_DIM)
    assert not np.allclose(t1, t2)
    base_vocab, _ = tt.make_embeddings(244)
    verbs = base_vocab[tt.NUM_ENTITIES :]
    v1 = rb.assemble_vocab(t1, verbs)
    v2 = rb.assemble_vocab(t2, verbs)
    assert np.array_equal(v1[tt.NUM_ENTITIES :], v2[tt.NUM_ENTITIES :])
    assert not np.array_equal(v1[: tt.NUM_ENTITIES], v2[: tt.NUM_ENTITIES])


def test_no_dup_entity_vectors_check_rejects_match():
    rng = np.random.default_rng(123)
    t_train = rb.make_step_entity_table(rng)
    t_eval = rb.make_step_entity_table(rng)
    h = {hashlib.sha256(row.tobytes()).hexdigest() for row in t_train}
    assert tr.check_no_dup_entity_vectors(h, [t_eval]) is True
    t_bad = np.array(t_eval, copy=True)
    t_bad[3] = t_train[7]
    assert tr.check_no_dup_entity_vectors(h, [t_bad]) is False


def test_gates_and_mutation_rejection():
    split_ok = {k: True for k in ("no_directed_pair_leakage", "no_undirected_pair_leakage",
                                  "no_repeated_test_cycles", "all_entities_trained",
                                  "train_groups_balanced")}
    good_m = {
        "fwd_k1": 0.98,
        "rev_k1": 0.97,
        "fwd_k4": 0.90,
        "rev_k4": 0.88,
        "both_correct": 0.82,
        "control_single_update_same_target": 0.05,
        "control_verbs_flipped_same_target": 0.05,
    }
    res = tr.check_new_gate(good_m, 0.20, split_ok, True, True, True)
    assert res["passed"] is True
    # Mutate j231 baseline up so gain < 40pp
    bad = tr.check_new_gate(good_m, 0.55, split_ok, True, True, True)
    assert bad["passed"] is False
    assert bad["checks"]["fwd_k4_beats_j231_new_40pp"] is False
    # Mutate no_dup_entity_vecs
    bad_vec = tr.check_new_gate(good_m, 0.20, split_ok, True, True, False)
    assert bad_vec["passed"] is False


@pytest.mark.parametrize("filename", ["token-routing.json", "token-routing-repeat.json"])
def test_persisted_replay_matches_metrics_and_argmax(filename):
    payload = json.loads(RESULTS_PATH.with_name(filename).read_text())
    prior = json.loads(RESULTS_PATH.with_name("random-bindings.json").read_text())
    refs = {r["seed"]: r for r in prior["results"]}
    assert payload["all_passed"] and [r["seed"] for r in payload["results"]] == [244, 245, 246]
    assert payload["experiment"] == "J232-token-routing"
    assert payload["fitted_count"] == 3
    for r in payload["results"]:
        assert r["param_count"] == 50950
        assert r["freeze_ok"] is True
        assert r["no_train_eval_dup_rows"] is True
        assert r["no_train_eval_dup_entity_vecs"] is True
        assert all(r["j231_match"].values())

        test_clauses = np.asarray(r["test_clauses"], dtype=np.int32)
        ref = refs[r["seed"]]
        for field in ("hashes", "test_clauses", "test_starts", "fwd_targets", "rev_targets"):
            assert r[field] == ref[field]
        assert r["fp_trained"] == r["fp_after_eval"] != r["fp_init"]
        assert r["j231_new_metrics"] == ref["arms"]["new"]["metrics"]
        test_starts = np.asarray(r["test_starts"], dtype=np.int32)
        fwd_targets = np.asarray(r["fwd_targets"], dtype=np.int32)
        rev_targets = np.asarray(r["rev_targets"], dtype=np.int32)

        for i, clauses in enumerate(test_clauses):
            assert set(clauses[:, 1]) <= {24, 25}
            edges = {a if v == 24 else b: b if v == 24 else a for a, v, b in clauses}
            reverse = {b: a for a, b in edges.items()}
            assert len(edges) == len(reverse) == 12
            for lookup, targets in ((edges, fwd_targets), (reverse, rev_targets)):
                node = test_starts[i]
                for expected in targets[i]:
                    node = lookup[node]
                    assert node == expected

        for arm_name in tr.ARMS:
            arm = r["arms"][arm_name]
            fwd_scores = np.asarray(arm["fwd_scores"], dtype=np.float32)
            rev_scores = np.asarray(arm["rev_scores"], dtype=np.float32)
            fwd_preds = np.asarray(arm["fwd_preds"], dtype=np.int32)
            rev_preds = np.asarray(arm["rev_preds"], dtype=np.int32)
            assert fwd_scores.shape == (tt.TEST_CYCLES, tt.NUM_STEPS, tt.NUM_ENTITIES)
            assert rev_scores.shape == (tt.TEST_CYCLES, tt.NUM_STEPS, tt.NUM_ENTITIES)
            assert np.array_equal(np.argmax(fwd_scores, axis=-1), fwd_preds)
            assert np.array_equal(np.argmax(rev_scores, axis=-1), rev_preds)
            replayed = tt.evaluate_predictions(fwd_preds, rev_preds, fwd_targets, rev_targets)
            for k in ("fwd_k1", "fwd_k4", "rev_k1", "rev_k4", "both_correct",
                      "control_single_update_same_target", "control_verbs_flipped_same_target"):
                assert abs(replayed[k] - arm["metrics"][k]) < 1e-12

            for scores in (fwd_scores, rev_scores):
                # GPU float32 matrix products can use reduced precision near unity.
                assert np.isfinite(scores).all() and np.max(np.abs(scores)) <= 1.001
                top = np.sort(scores, axis=-1)[..., -2:]
                assert np.min(top[..., 1] - top[..., 0]) > .01
            np.testing.assert_array_equal(fwd_preds, fwd_targets)
            np.testing.assert_array_equal(rev_preds, rev_targets)
            assert replayed == arm["metrics"]
            for key, delta in arm["delta_vs_j231_new"].items():
                assert delta == replayed[key] - ref["arms"]["new"]["metrics"][key]
        gates = tr.check_seed_all_gates(
            *(r["arms"][name]["metrics"] for name in ("original", "permuted", "new")),
            ref["arms"]["new"]["metrics"]["fwd_k4"], r["split_checks"], r["freeze_ok"],
            r["no_train_eval_dup_rows"], r["no_train_eval_dup_entity_vecs"],
        )
        assert gates == r["gate"] and gates["passed"]
