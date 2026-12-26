"""Independent replay and gate verification for J241 shared token router."""

import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import crossed_paths as cp
from experiments import held_layout as hl
from experiments import shared_router as sr


def _reconstruct_targets(infix_clauses, starts):
    targets = np.empty((2, len(starts), 8), np.int32)
    for i, start in enumerate(starts):
        for arm in range(2):
            links = {}
            for x, v, y in infix_clauses[arm, i]:
                assert v in (24, 25)
                if v == 25:
                    x, y = y, x
                links[x] = y
            cur = int(start)
            for k in range(8):
                cur = links[cur]
                targets[arm, i, k] = cur
    return targets


def _replay(row):
    infix = np.array(row["clauses"], np.int32)
    starts = np.array(row["starts"], np.int32)
    targets = _reconstruct_targets(infix, starts)
    np.testing.assert_array_equal(targets, row["targets"])

    assert hashlib.sha256(infix.tobytes()).hexdigest() == row["sha256"]["infix_clauses"]
    assert hashlib.sha256(starts.tobytes()).hexdigest() == row["sha256"]["starts"]
    assert hashlib.sha256(targets.tobytes()).hexdigest() == row["sha256"]["targets"]

    cond_clauses = sr.build_conditions(infix)
    np.testing.assert_array_equal(cond_clauses["oracle"], infix)
    np.testing.assert_array_equal(cond_clauses["uniform"], cond_clauses["held"])

    preds = {}
    metrics = {}
    for name in sr.CONDITIONS:
        pred = np.array(row["predictions"][name], np.int32)
        assert pred.shape == targets.shape and ((pred >= 0) & (pred < 24)).all()
        assert hashlib.sha256(pred.tobytes()).hexdigest() == row["sha256"]["predictions"][name]
        paired = ((pred[0] == targets[0]) & (pred[1] == targets[1])).mean(axis=0)
        assert paired.tolist() == row["metrics"][name]["by_step"]["paired"]
        preds[name] = pred
        metrics[name] = hl.condition_metrics(pred, targets)
        assert row["metrics"][name] == metrics[name]

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = sr.evaluate_gates(
        metrics,
        preds,
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_six_candidate_semantics():
    # Three distinct 4-dim vectors to verify candidate ordering exactly
    x0 = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    x1 = jnp.array([0.0, 2.0, 0.0, 0.0], dtype=jnp.float32)
    x2 = jnp.array([0.0, 0.0, 3.0, 0.0], dtype=jnp.float32)
    tokens = jnp.stack([x0, x1, x2], axis=0)
    cand_k, cand_v = sr.candidate_pairs(tokens)
    assert cand_k.shape == (6, 4)
    assert cand_v.shape == (6, 4)
    expected = [
        (x1, x2),  # i=0, d=0
        (x2, x1),  # i=0, d=1
        (x0, x2),  # i=1, d=0
        (x2, x0),  # i=1, d=1
        (x0, x1),  # i=2, d=0
        (x1, x0),  # i=2, d=1
    ]
    for idx, (ek, ev) in enumerate(expected):
        np.testing.assert_array_equal(cand_k[idx], ek)
        np.testing.assert_array_equal(cand_v[idx], ev)

    # Check correct_option_index for every verb/condition in CONDITION_ROLES
    assert sr.correct_option_index(1, 0, 2) == 2  # infix follows
    assert sr.correct_option_index(1, 2, 0) == 3  # infix precedes
    assert sr.correct_option_index(0, 1, 2) == 0  # prefix follows
    assert sr.correct_option_index(2, 1, 0) == 5  # suffix precedes
    assert sr.correct_option_index(2, 0, 1) == 4  # suffix follows
    assert sr.correct_option_index(0, 2, 1) == 1  # prefix precedes


def test_router_param_count_and_uniform():
    params = sr.init_params(266)
    assert params["w"].shape == (64, 2)
    assert params["w"].dtype == jnp.float32
    assert params["w"].size == 128

    zero_params = {"w": jnp.zeros((64, 2), dtype=jnp.float32)}
    tokens = jnp.ones((5, 3, 64), dtype=jnp.float32)
    w = sr.routing_weights(zero_params, tokens)
    np.testing.assert_allclose(w, np.full((5, 6), 1.0 / 6.0), atol=1e-6)


def test_permutations_and_training_split():
    infix = np.array([[[1, 24, 2], [3, 25, 4]]], dtype=np.int32)
    conds = sr.build_conditions(infix)
    np.testing.assert_array_equal(conds["seen"], [[[24, 1, 2], [3, 4, 25]]])
    np.testing.assert_array_equal(conds["held"], [[[1, 2, 24], [25, 3, 4]]])
    np.testing.assert_array_equal(conds["held_flipped"], [[[1, 2, 25], [24, 3, 4]]])
    np.testing.assert_array_equal(conds["uniform"], conds["held"])
    np.testing.assert_array_equal(conds["oracle"], infix)

    train_in = np.tile(infix, (20, 1, 1))
    permuted, counts, cells_ok, mask_hash = hl.permute_train_clauses(train_in, 266)
    assert cells_ok is True
    assert len(mask_hash) == 64
    assert hl.count_clause_cells(permuted) == counts
    assert all(counts[k] > 0 for k in hl.ALLOWED_CELLS)
    assert all(counts[k] == 0 for k in hl.HELD_CELLS)


def test_gates_logic_and_mutation_rejection():
    _, _, targets = cp.generate(17, 100)
    preds = {name: targets.copy() for name in sr.CONDITIONS}
    preds["held_flipped"] = (targets + 1) % 24
    preds["uniform"] = (targets + 2) % 24
    cm = {name: hl.condition_metrics(preds[name], targets) for name in sr.CONDITIONS}
    g = sr.evaluate_gates(cm, preds, True, True, True)
    assert g["passed"] is True
    assert g["prerequisites_passed"] is True

    # Narrow margin vs uniform breaks transfer
    cm_bad_unif = dict(cm)
    cm_bad_unif["uniform"] = dict(by_step={}, paired_k1=0.0, paired_k8=0.61)
    g2 = sr.evaluate_gates(cm_bad_unif, preds, True, True, True)
    assert g2["prerequisites_passed"] is True
    assert g2["transfer"]["checks"]["beats_uniform_40pp"] is False
    assert g2["passed"] is False

    # Oracle mismatch breaks prerequisite
    bad = dict(preds)
    bad["oracle"] = preds["oracle"].copy()
    bad["oracle"][0, 0, 0] = (bad["oracle"][0, 0, 0] + 1) % 24
    assert sr.evaluate_gates(cm, bad, True, True, True)["prerequisites_passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/shared-router{suffix}.json")
    assert path.exists(), "Run experiments.shared_router first"
    payload = json.loads(path.read_text())
    assert payload["config"] == sr.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(sr.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [266, 267, 268]
    for row in payload["results"]:
        clauses, starts, targets = cp.generate(row["seed"], 512)
        assert clauses.tolist() == row["clauses"] and starts.tolist() == row["starts"]
        assert targets.tolist() == row["targets"]
        assert row["training"]["n_params"] == 128
        assert row["training"]["train_cells_ok"] is True
        counts = row["training"]["train_cell_counts"]
        original = hl.tt.generate_dataset(row["seed"])["train_clauses"]
        mask = np.random.default_rng(row["seed"] * 1000 + 23).integers(0, 2, original.shape[:2])
        shifted = np.where((original[..., 1] == 24)[..., None],
                           original[..., [1, 0, 2]], original[..., [0, 2, 1]])
        expected = np.where(mask[..., None], shifted, original).astype(np.int32)
        assert hl.digest(mask.astype(np.int32)) == row["training"]["train_layout_mask_sha256"]
        assert hl.digest(expected) == row["training"]["train_clauses_sha256"]
        assert hl.count_clause_cells(expected) == counts
        assert all(counts[k] > 0 for k in hl.ALLOWED_CELLS)
        assert all(counts[k] == 0 for k in hl.HELD_CELLS)
        _replay(row)

    # Mutation rejection on a copy of the first row
    row = json.loads(json.dumps(payload["results"][0]))
    row["predictions"]["held"][0][0][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(row)
    row = json.loads(json.dumps(payload["results"][0]))
    row["gates"]["transfer"]["checks"]["beats_uniform_40pp"] = not row["gates"]["transfer"]["checks"]["beats_uniform_40pp"]
    with pytest.raises(AssertionError):
        _replay(row)
    assert payload["passed"] == all(r["passed"] for r in payload["results"])


def test_moving_a_token_preserves_its_direction_probabilities_before_learning():
    # The scorer already shares both directional logits across slots.
    # This property alone says nothing about identifying the correct operator.
    rng = np.random.default_rng(42)
    tokens = jnp.asarray(rng.normal(size=(8, 3, 64)), dtype=jnp.float32)
    params = sr.init_params(42)
    base = sr.routing_weights(params, tokens).reshape(8, 3, 2)
    for perm in ([1, 0, 2], [0, 2, 1]):
        moved = sr.routing_weights(params, tokens[:, perm, :]).reshape(8, 3, 2)
        np.testing.assert_allclose(moved, base[:, perm, :], atol=1e-6)
