"""Independent replay and gate verification for J240 held-layout transfer."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments import crossed_paths as cp
from experiments import held_layout as hl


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

    cond_clauses = hl.build_conditions(infix)
    np.testing.assert_array_equal(cond_clauses["oracle"], infix)

    preds = {}
    metrics = {}
    for name in hl.CONDITIONS:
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
    expected_gates = hl.evaluate_gates(
        metrics,
        preds,
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_permutations_and_training_split():
    infix = np.array([[[1, 24, 2], [3, 25, 4]]], dtype=np.int32)
    conds = hl.build_conditions(infix)
    np.testing.assert_array_equal(conds["seen"], [[[24, 1, 2], [3, 4, 25]]])
    np.testing.assert_array_equal(conds["held"], [[[1, 2, 24], [25, 3, 4]]])
    np.testing.assert_array_equal(conds["held_flipped"], [[[1, 2, 25], [24, 3, 4]]])
    np.testing.assert_array_equal(conds["oracle"], infix)

    train_in = np.tile(infix, (20, 1, 1))
    permuted, counts, cells_ok, mask_hash = hl.permute_train_clauses(train_in, 263)
    assert cells_ok is True
    assert len(mask_hash) == 64
    scanned = hl.count_clause_cells(permuted)
    assert scanned == counts
    assert all(counts[k] > 0 for k in hl.ALLOWED_CELLS)
    assert all(counts[k] == 0 for k in hl.HELD_CELLS)


def test_gates_logic():
    _, _, targets = cp.generate(17, 100)
    preds = {name: targets.copy() for name in hl.CONDITIONS}
    preds["held_flipped"] = (targets + 1) % 24
    cm = {name: hl.condition_metrics(preds[name], targets) for name in hl.CONDITIONS}
    g = hl.evaluate_gates(cm, preds, True, True, True)
    assert g["passed"] is True
    assert g["prerequisites_passed"] is True

    # Seen below threshold breaks prerequisite
    cm_bad_seen = dict(cm)
    cm_bad_seen["seen"] = dict(by_step={}, paired_k1=0.90, paired_k8=0.95)
    assert hl.evaluate_gates(cm_bad_seen, preds, True, True, True)["prerequisites_passed"] is False

    # Oracle mismatch breaks prerequisite
    bad = dict(preds)
    bad["oracle"] = preds["oracle"].copy()
    bad["oracle"][0, 0, 0] = (bad["oracle"][0, 0, 0] + 1) % 24
    assert hl.evaluate_gates(cm, bad, True, True, True)["prerequisites_passed"] is False

    # Narrow margin breaks transfer
    cm_bad_flip = dict(cm)
    cm_bad_flip["held_flipped"] = dict(by_step={}, paired_k1=0.0, paired_k8=0.61)
    g2 = hl.evaluate_gates(cm_bad_flip, preds, True, True, True)
    assert g2["prerequisites_passed"] is True
    assert g2["transfer"]["passed"] is False
    assert g2["passed"] is False


def test_persisted_replay_and_mutation_rejection(tmp_path, monkeypatch):
    log = []
    generate = cp.generate

    def fake_fit(seed):
        log.append(seed)
        params = {"dummy": np.array([seed])}
        return dict(
            params=params,
            fp_init="initial",
            fp_trained=hl.tt.params_fingerprint(params),
            n_params=50950,
            first_loss=1.0,
            last_loss=0.0,
            batch_sha256="",
            tables_sha256="",
            train_row_hashes=set(range(72000)),
            train_cell_counts={k: 1 if k in hl.ALLOWED_CELLS else 0 for k in hl.ALLOWED_CELLS + hl.HELD_CELLS},
            train_cells_ok=True,
            train_layout_mask_sha256="0" * 64,
            train_clauses_sha256="1" * 64,
        )

    def small(seed, count=hl.CASES):
        assert log == [263, 264, 265]
        return generate(seed, 8)

    def fake_infer(params, vocab, clauses, starts):
        return np.random.default_rng(42).uniform(-1, 1, (len(starts), 8, 24)).astype(np.float32)

    def fake_routing(params, vocab, clauses, cond_name):
        return {
            verb: dict(layout="infix", count=1, src_slot=0, dst_slot=1, key_on_src=0.5, val_on_dst=0.5,
                       mean_key=[0.5, 0.25, 0.25], mean_val=[0.25, 0.5, 0.25])
            for verb in ("follows", "precedes")
        }

    monkeypatch.setattr(hl, "train_seed", fake_fit)
    monkeypatch.setattr(hl.cp, "generate", small)
    monkeypatch.setattr(hl.cp, "infer", fake_infer)
    monkeypatch.setattr(hl, "routing_summary", fake_routing)
    monkeypatch.setattr(sys, "argv", ["held_layout", "--output-dir", str(tmp_path)])
    hl.main()

    payload = json.loads((tmp_path / "held-layout.json").read_text())
    assert [r["seed"] for r in payload["results"]] == [263, 264, 265]
    row = payload["results"][0]
    _replay(row)

    # Mutation rejection on predictions
    row["predictions"]["infix"][0][0][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(row)
    row["predictions"]["infix"][0][0][0] ^= 1

    # Mutation rejection on gate
    row["gates"]["prerequisites"]["infix_k1"] = True
    with pytest.raises(AssertionError):
        _replay(row)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/held-layout{suffix}.json")
    assert path.exists(), "Run experiments.held_layout first"
    payload = json.loads(path.read_text())
    assert payload["config"] == hl.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(hl.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [263, 264, 265]
    for row in payload["results"]:
        clauses, starts, targets = cp.generate(row["seed"], 512)
        assert clauses.tolist() == row["clauses"] and starts.tolist() == row["starts"]
        assert targets.tolist() == row["targets"]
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
        assert row["gates"]["prerequisites_passed"]
        assert all(counts[k] > 0 for k in hl.ALLOWED_CELLS)
        assert all(counts[k] == 0 for k in hl.HELD_CELLS)
        _replay(row)
    assert payload["passed"] == all(r["passed"] for r in payload["results"])
