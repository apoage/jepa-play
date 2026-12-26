"""CPU tests for J230 unseen names (no training)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import text_transitions as tt
from experiments import unseen_names as un

RESULTS_JSON = Path("notes/results/unseen-names.json")


def test_generator_splits_and_param_count():
    data = tt.generate_dataset(244)
    assert all(data["checks"].values())
    assert data["group_counts"] == [tt.TRAIN_CYCLES // 2, tt.TRAIN_CYCLES // 2]
    assert data["unique_test_cycles"] == tt.TEST_CYCLES
    params = tt.init_params(244)
    assert un.count_params(params) == 82304


def test_name_isolation_and_consistency():
    fam_vocab, fam_entities = tt.make_embeddings(244)
    new_vocab, new_entities = un.make_new_embeddings(244, fam_vocab)
    perm_vocab, perm_entities, perm_idx = un.make_permuted_embeddings(244, fam_vocab)

    # Verbs unchanged across all arms
    np.testing.assert_array_equal(new_vocab[tt.NUM_ENTITIES:], fam_vocab[tt.NUM_ENTITIES:])
    np.testing.assert_array_equal(perm_vocab[tt.NUM_ENTITIES:], fam_vocab[tt.NUM_ENTITIES:])

    # All entity vectors unit-normalized
    for ents in (fam_entities, new_entities, perm_entities):
        norms = np.linalg.norm(ents, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    # Permuted stays within each group of 12
    assert set(perm_idx[:12]) == set(range(0, 12))
    assert set(perm_idx[12:]) == set(range(12, 24))
    assert not np.array_equal(perm_entities, fam_entities)
    np.testing.assert_array_equal(perm_entities, fam_entities[perm_idx])

    # New vectors are distinct from familiar and have no duplicates
    overlap = un.embedding_overlap_stats(new_entities, fam_entities)
    assert overlap["no_duplicates"] is True
    assert overlap["max_cosine_vs_train"] < 0.99

    # Duplicate rejection check
    dup_entities = np.array(new_entities, copy=True)
    dup_entities[1] = dup_entities[0]
    with pytest.raises(AssertionError):
        un.embedding_overlap_stats(dup_entities, fam_entities)


def test_continuous_vs_discrete_rollout():
    params = tt.init_params(244)
    fam_vocab, _ = tt.make_embeddings(244)
    new_vocab, new_entities = un.make_new_embeddings(244, fam_vocab)
    rng = np.random.default_rng(7)
    cl = tt.render_clauses(np.arange(tt.CYCLE_LEN, dtype=np.int32), rng)
    c_embs = jnp.asarray(new_vocab[cl].reshape(1, tt.CYCLE_LEN, 3 * tt.EMB_DIM), dtype=jnp.float32)
    s_emb = jnp.asarray(new_entities[0:1], dtype=jnp.float32)
    e_j = jnp.asarray(new_entities, dtype=jnp.float32)

    cont_states = tt.rollout_continuous(params, c_embs, s_emb, tt.NUM_STEPS)
    cont_ids, cont_scores = un.score_states_full(cont_states, e_j)
    disc_ids, disc_scores, disc_states = un.rollout_discrete(params, c_embs, s_emb, e_j, tt.NUM_STEPS)

    assert cont_scores.shape == (1, tt.NUM_STEPS, tt.NUM_ENTITIES)
    assert disc_scores.shape == (1, tt.NUM_STEPS, tt.NUM_ENTITIES)
    # First step must match identically (same input start)
    np.testing.assert_array_equal(np.asarray(cont_ids[:, 0]), np.asarray(disc_ids[:, 0]))
    np.testing.assert_allclose(np.asarray(cont_scores[:, 0]), np.asarray(disc_scores[:, 0]), atol=1e-5)
    # Discrete fed-back state equals exact entity vector; continuous does not
    np.testing.assert_allclose(
        np.asarray(disc_states[0, 0]), new_entities[int(disc_ids[0, 0])], atol=1e-5
    )
    assert not np.allclose(np.asarray(cont_states[0, 0]), new_entities[int(cont_ids[0, 0])])


def test_controls_gates_and_mutation_rejection():
    n = 100
    fwd_t = np.tile(np.array([[1, 2, 3, 4]], dtype=np.int32), (n, 1))
    rev_t = np.tile(np.array([[11, 10, 9, 8]], dtype=np.int32), (n, 1))
    good_m = tt.evaluate_predictions(fwd_t.copy(), rev_t.copy(), fwd_t, rev_t)
    split_ok = {"no_directed_pair_leakage": True}

    assert un.check_unseen_gate(good_m, split_ok, freeze_ok=True)["passed"] is True
    assert un.check_unseen_gate(good_m, split_ok, freeze_ok=False)["passed"] is False
    assert un.check_unseen_gate(good_m, {"no_directed_pair_leakage": False}, freeze_ok=True)["passed"] is False
    assert un.check_unseen_gate(dict(good_m, rev_k1=0.90), split_ok, freeze_ok=True)["passed"] is False
    assert un.check_unseen_gate(dict(good_m, fwd_k4=0.75), split_ok, freeze_ok=True)["passed"] is False
    assert un.check_unseen_gate(dict(good_m, both_correct=0.70), split_ok, freeze_ok=True)["passed"] is False
    assert un.check_unseen_gate(
        dict(good_m, control_single_update_same_target=0.65), split_ok, freeze_ok=True
    )["passed"] is False
    assert un.check_unseen_gate(
        dict(good_m, control_verbs_flipped_same_target=0.65), split_ok, freeze_ok=True
    )["passed"] is False


@pytest.mark.parametrize("filename", ["unseen-names.json", "unseen-names-repeat.json"])
def test_persisted_replay(filename):
    payload = json.loads(RESULTS_JSON.with_name(filename).read_text(encoding="utf-8"))
    assert payload["all_passed"] is False
    assert [r["seed"] for r in payload["results"]] == [244, 245, 246]
    assert payload["experiment"] == "J230-unseen-names"
    assert payload["fitted_count"] == 3
    assert [r["seed"] for r in payload["results"]] == [244, 245, 246]

    for r in payload["results"]:
        assert r["param_count"] == 82304
        assert r["fp_trained"] == r["fp_after_eval"] != r["fp_init"]
        assert r["freeze_ok"] is True
        assert all(r["split_checks"].values())
        assert r["new_overlap"]["no_duplicates"] is True

        clauses = np.asarray(r["test_clauses"], dtype=np.int32)
        starts = np.asarray(r["test_starts"], dtype=np.int32)
        fwd_targets = np.asarray(r["fwd_targets"], dtype=np.int32)
        rev_targets = np.asarray(r["rev_targets"], dtype=np.int32)

        generated = tt.generate_dataset(r["seed"])
        np.testing.assert_array_equal(clauses, generated["test_clauses"])
        np.testing.assert_array_equal(starts, generated["test_starts"])

        # Recompute targets from surface tokens independently
        for i, start in enumerate(starts):
            forward = {
                int(a) if int(v) == tt.VERB_FOLLOWS else int(b): int(b) if int(v) == tt.VERB_FOLLOWS else int(a)
                for a, v, b in clauses[i]
            }
            reverse = {b: a for a, b in forward.items()}
            assert len(forward) == len(reverse) == tt.CYCLE_LEN
            for edges, targets in ((forward, fwd_targets), (reverse, rev_targets)):
                node = int(start)
                for target in targets[i]:
                    node = edges[node]
                    assert node == int(target)

        # Verify every arm's scores, argmax, metrics, and deltas
        for arm_name in un.ARMS:
            arm = r["arms"][arm_name]
            fwd_scores = np.asarray(arm["fwd_scores"], dtype=np.float32)
            rev_scores = np.asarray(arm["rev_scores"], dtype=np.float32)
            fwd_preds = np.asarray(arm["fwd_preds"], dtype=np.int32)
            rev_preds = np.asarray(arm["rev_preds"], dtype=np.int32)

            assert fwd_scores.shape == (tt.TEST_CYCLES, tt.NUM_STEPS, tt.NUM_ENTITIES)
            assert rev_scores.shape == (tt.TEST_CYCLES, tt.NUM_STEPS, tt.NUM_ENTITIES)
            assert np.all(np.isfinite(fwd_scores)) and np.all(np.abs(fwd_scores) <= 1.0001)
            assert np.all(np.isfinite(rev_scores)) and np.all(np.abs(rev_scores) <= 1.0001)

            # Argmax with smallest-ID tie-breaking matches stored preds
            np.testing.assert_array_equal(np.argmax(fwd_scores, axis=-1), fwd_preds)
            np.testing.assert_array_equal(np.argmax(rev_scores, axis=-1), rev_preds)

            recomputed = tt.evaluate_predictions(fwd_preds, rev_preds, fwd_targets, rev_targets)
            base = r["arms"]["familiar"]["metrics"]
            for key, delta in arm["delta_vs_familiar"].items():
                assert delta == recomputed[key] - base[key]
            if arm_name == "new":
                assert (fwd_preds[:, 0] == fwd_targets[:, 0]).mean() < .95
                assert (fwd_preds[:, 3] == fwd_targets[:, 3]).mean() < .80
            for k, v in recomputed.items():
                if isinstance(v, list):
                    assert np.allclose(v, arm["metrics"][k], atol=1e-7)
                else:
                    assert np.isclose(v, arm["metrics"][k], atol=1e-7)

        gates = un.check_seed_all_gates(
            r["arms"]["familiar"]["metrics"],
            r["arms"]["permuted"]["metrics"],
            r["arms"]["new"]["metrics"],
            r["split_checks"],
            r["freeze_ok"],
        )
        assert gates["passed"] == r["gate"]["passed"]
