"""CPU tests for J231 random bindings (no training)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import unseen_names as un

RESULTS_JSON = Path("notes/results/random-bindings.json")


def test_per_step_binding_changing_tables_and_fixed_verbs():
    seed = 244
    base_vocab, _ = tt.make_embeddings(seed)
    verb_vecs = base_vocab[tt.NUM_ENTITIES :]

    rng = np.random.default_rng(seed * 1000 + rb.BINDING_RNG_OFFSET)
    e0 = rb.make_step_entity_table(rng)
    e1 = rb.make_step_entity_table(rng)

    assert e0.shape == (tt.NUM_ENTITIES, tt.EMB_DIM)
    assert e0.dtype == np.float32
    assert np.allclose(np.linalg.norm(e0, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(e1, axis=-1), 1.0, atol=1e-5)
    assert not np.array_equal(e0, e1)

    v0 = rb.assemble_vocab(e0, verb_vecs)
    v1 = rb.assemble_vocab(e1, verb_vecs)
    np.testing.assert_array_equal(v0[tt.NUM_ENTITIES :], verb_vecs)
    np.testing.assert_array_equal(v1[tt.NUM_ENTITIES :], verb_vecs)
    np.testing.assert_array_equal(v0[: tt.NUM_ENTITIES], e0)
    np.testing.assert_array_equal(v1[: tt.NUM_ENTITIES], e1)


def test_training_eval_isolation_and_dup_rejection():
    data = tt.generate_dataset(244)
    assert rb.check_train_eval_no_dup_rows(data["train_clauses"], data["test_clauses"]) is True

    # Inject a duplicate clause row and verify rejection
    bad_test = np.array(data["test_clauses"], copy=True)
    bad_test[0] = data["train_clauses"][0]
    assert rb.check_train_eval_no_dup_rows(data["train_clauses"], bad_test) is False


def test_matched_batches_and_table_hashes_deterministic():
    seed = 244
    b1 = np.random.default_rng(seed * 1000 + 4)
    b2 = np.random.default_rng(seed * 1000 + 4)
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    for _ in range(10):
        idx1 = b1.integers(0, tt.TRAIN_CYCLES, size=tt.BATCH_SIZE)
        idx2 = b2.integers(0, tt.TRAIN_CYCLES, size=tt.BATCH_SIZE)
        np.testing.assert_array_equal(idx1, idx2)
        h1.update(np.asarray(idx1, dtype=np.int64).tobytes())
        h2.update(np.asarray(idx2, dtype=np.int64).tobytes())
    assert h1.hexdigest() == h2.hexdigest()


def test_controls_gates_and_mutation_rejection():
    n = 100
    fwd_t = np.tile(np.array([[1, 2, 3, 4]], dtype=np.int32), (n, 1))
    rev_t = np.tile(np.array([[11, 10, 9, 8]], dtype=np.int32), (n, 1))
    good_m = tt.evaluate_predictions(fwd_t.copy(), rev_t.copy(), fwd_t, rev_t)
    split_ok = {"no_directed_pair_leakage": True}

    assert rb.check_new_gate(good_m, 0.15, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is True
    assert rb.check_new_gate(good_m, 0.15, split_ok, freeze_ok=False, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(good_m, 0.15, split_ok, freeze_ok=True, no_dup_rows=False)["passed"] is False
    assert rb.check_new_gate(good_m, 0.15, {"no_directed_pair_leakage": False}, freeze_ok=True, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(dict(good_m, fwd_k1=0.90), 0.15, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(dict(good_m, rev_k1=0.90), 0.15, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(dict(good_m, fwd_k4=0.75), 0.15, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(dict(good_m, rev_k4=0.75), 0.15, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(dict(good_m, both_correct=0.70), 0.15, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is False
    assert rb.check_new_gate(
        dict(good_m, control_single_update_same_target=0.65), 0.15, split_ok, freeze_ok=True, no_dup_rows=True
    )["passed"] is False
    assert rb.check_new_gate(
        dict(good_m, control_verbs_flipped_same_target=0.65), 0.15, split_ok, freeze_ok=True, no_dup_rows=True
    )["passed"] is False
    assert rb.check_new_gate(good_m, 0.65, split_ok, freeze_ok=True, no_dup_rows=True)["passed"] is False


@pytest.mark.parametrize("filename", ["random-bindings.json", "random-bindings-repeat.json"])
def test_persisted_replay(filename):
    payload = json.loads(RESULTS_JSON.with_name(filename).read_text(encoding="utf-8"))
    baseline = json.loads(RESULTS_JSON.with_name("unseen-names.json").read_text())
    refs = {r["seed"]: r for r in baseline["results"]}
    assert payload["experiment"] == "J231-random-bindings"
    assert payload["fitted_count"] == 3
    assert [r["seed"] for r in payload["results"]] == [244, 245, 246]
    assert isinstance(payload["code_hash"], str) and len(payload["code_hash"]) == 16

    for r in payload["results"]:
        assert r["param_count"] == 82304
        assert r["fp_trained"] == r["fp_after_eval"] != r["fp_init"]
        assert r["freeze_ok"] is True
        assert all(r["split_checks"].values())
        assert r["no_train_eval_dup_rows"] is True
        assert all(r["j230_match"].values())
        assert r["new_overlap"]["no_duplicates"] is True
        seed = r["seed"]
        ref = refs[seed]
        assert ref["fp_init"] == r["fp_init"]
        assert ref["arms"]["new"]["metrics"] == r["j230_new_metrics"]
        for key in ("test_clauses", "test_starts", "fwd_targets", "rev_targets"):
            assert r[key] == ref[key]
        batches = np.random.default_rng(seed * 1000 + 4).integers(0, 4096, (3000, 64), dtype=np.int64)
        assert hashlib.sha256(batches.tobytes()).hexdigest()[:16] == r["hashes"]["batch_indices_sha256"]
        rng = np.random.default_rng(seed * 1000 + 7)
        vocab, original = tt.make_embeddings(seed)
        _, fresh = un.make_new_embeddings(seed, vocab)
        held_out = {hashlib.sha256(row.tobytes()).digest() for row in np.vstack((original, fresh))}
        assert len(held_out) == 48
        tables = hashlib.sha256()
        for _ in range(3000):
            raw = rng.standard_normal((24, 64)).astype(np.float32)
            table = raw / np.linalg.norm(raw, axis=1, keepdims=True)
            assert held_out.isdisjoint(hashlib.sha256(row.tobytes()).digest() for row in table)
            tables.update(table.tobytes())
        assert tables.hexdigest()[:16] == r["hashes"]["tables_sha256"]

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
        for arm_name in rb.ARMS:
            arm = r["arms"][arm_name]
            fwd_scores = np.asarray(arm["fwd_scores"], dtype=np.float32)
            rev_scores = np.asarray(arm["rev_scores"], dtype=np.float32)
            fwd_preds = np.asarray(arm["fwd_preds"], dtype=np.int32)
            rev_preds = np.asarray(arm["rev_preds"], dtype=np.int32)

            assert fwd_scores.shape == (tt.TEST_CYCLES, tt.NUM_STEPS, tt.NUM_ENTITIES)
            assert rev_scores.shape == (tt.TEST_CYCLES, tt.NUM_STEPS, tt.NUM_ENTITIES)
            assert np.all(np.isfinite(fwd_scores)) and np.all(np.abs(fwd_scores) <= 1.0001)
            assert np.all(np.isfinite(rev_scores)) and np.all(np.abs(rev_scores) <= 1.0001)

            np.testing.assert_array_equal(np.argmax(fwd_scores, axis=-1), fwd_preds)
            np.testing.assert_array_equal(np.argmax(rev_scores, axis=-1), rev_preds)

            recomputed = tt.evaluate_predictions(fwd_preds, rev_preds, fwd_targets, rev_targets)
            orig_base = r["arms"]["original"]["metrics"]
            j230_base = r["j230_new_metrics"]
            for key, delta in arm["delta_vs_original"].items():
                assert np.isclose(delta, recomputed[key] - orig_base[key], atol=1e-7)
            for key, delta in arm["delta_vs_j230_new"].items():
                assert np.isclose(delta, recomputed[key] - j230_base[key], atol=1e-7)
            for k, v in recomputed.items():
                if isinstance(v, list):
                    assert np.allclose(v, arm["metrics"][k], atol=1e-7)
                else:
                    assert np.isclose(v, arm["metrics"][k], atol=1e-7)

        gates = rb.check_seed_all_gates(
            r["arms"]["original"]["metrics"],
            r["arms"]["permuted"]["metrics"],
            r["arms"]["new"]["metrics"],
            float(r["j230_new_metrics"]["fwd_k4"]),
            r["split_checks"],
            r["freeze_ok"],
            r["no_train_eval_dup_rows"],
        )
        assert gates["passed"] == r["gate"]["passed"]
