"""Independent replay and gate verification for J239 verb-position transfer."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments import crossed_paths as cp
from experiments import verb_position as vp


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

    cond_clauses = vp.build_conditions(infix)
    np.testing.assert_array_equal(cond_clauses["prefix_inverse"], infix)
    np.testing.assert_array_equal(cond_clauses["suffix_inverse"], infix)

    preds = {}
    metrics = {}
    for name in vp.CONDITIONS:
        pred = np.array(row["predictions"][name], np.int32)
        assert pred.shape == targets.shape and ((pred >= 0) & (pred < 24)).all()
        assert hashlib.sha256(pred.tobytes()).hexdigest() == row["sha256"]["predictions"][name]
        paired = ((pred[0] == targets[0]) & (pred[1] == targets[1])).mean(axis=0)
        assert paired.tolist() == row["metrics"][name]["by_step"]["paired"]
        preds[name] = pred
        metrics[name] = vp.condition_metrics(pred, targets)
        assert row["metrics"][name] == metrics[name]

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = vp.evaluate_gates(metrics, preds, row["gates"]["prerequisites"]["split"], frozen)
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_permutations_and_verb_flips():
    infix = np.array([[[1, 24, 2], [3, 25, 4]]], dtype=np.int32)
    conds = vp.build_conditions(infix)
    np.testing.assert_array_equal(conds["prefix"], [[[24, 1, 2], [25, 3, 4]]])
    np.testing.assert_array_equal(conds["suffix"], [[[1, 2, 24], [3, 4, 25]]])
    np.testing.assert_array_equal(conds["prefix_inverse"], infix)
    np.testing.assert_array_equal(conds["suffix_inverse"], infix)
    np.testing.assert_array_equal(conds["prefix_flipped"], [[[25, 1, 2], [24, 3, 4]]])
    np.testing.assert_array_equal(conds["suffix_flipped"], [[[1, 2, 25], [3, 4, 24]]])


def test_gates_logic():
    _, _, targets = cp.generate(17, 100)
    preds = {name: targets.copy() for name in vp.CONDITIONS}
    for layout in ("prefix", "suffix"):
        preds[f"{layout}_flipped"] = (targets + 1) % 24
    cm = {name: vp.condition_metrics(preds[name], targets) for name in vp.CONDITIONS}
    g = vp.evaluate_gates(cm, preds, True, True)
    assert g["passed"] is True
    assert g["prerequisites_passed"] is True

    # Inverse mismatch breaks prerequisite
    bad = dict(preds)
    bad["prefix_inverse"] = preds["prefix_inverse"].copy()
    bad["prefix_inverse"][0, 0, 0] = (bad["prefix_inverse"][0, 0, 0] + 1) % 24
    assert vp.evaluate_gates(cm, bad, True, True)["prerequisites_passed"] is False

    # Narrow margin breaks transfer
    cm_bad = dict(cm)
    cm_bad["suffix_flipped"] = dict(by_step={}, paired_k1=0.0, paired_k8=0.61)
    g2 = vp.evaluate_gates(cm_bad, preds, True, True)
    assert g2["prerequisites_passed"] is True
    assert g2["transfer"]["prefix"]["passed"] is True
    assert g2["transfer"]["suffix"]["passed"] is False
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
            fp_trained=vp.tt.params_fingerprint(params),
            n_params=50950,
            first_loss=1.0,
            last_loss=0.0,
            batch_sha256="",
            tables_sha256="",
            train_row_hashes=set(range(72000)),
        )

    def small(seed, count=vp.CASES):
        assert log == [260, 261, 262]
        return generate(seed, 8)

    def fake_infer(params, vocab, clauses, starts):
        return np.random.default_rng(42).uniform(-1, 1, (len(starts), 8, 24)).astype(np.float32)

    def fake_routing(params, vocab, clauses, layout):
        return {
            verb: dict(count=1, src_slot=0, dst_slot=1, key_on_src=0.5, val_on_dst=0.5,
                       mean_key=[0.5, 0.25, 0.25], mean_val=[0.25, 0.5, 0.25])
            for verb in ("follows", "precedes")
        }

    monkeypatch.setattr(vp.routing, "train_seed", fake_fit)
    monkeypatch.setattr(vp.cp, "generate", small)
    monkeypatch.setattr(vp.cp, "infer", fake_infer)
    monkeypatch.setattr(vp, "routing_summary", fake_routing)
    monkeypatch.setattr(sys, "argv", ["verb_position", "--output-dir", str(tmp_path)])
    vp.main()

    payload = json.loads((tmp_path / "verb-position.json").read_text())
    assert [r["seed"] for r in payload["results"]] == [260, 261, 262]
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
    path = Path(f"notes/results/verb-position{suffix}.json")
    assert path.exists(), "Run experiments.verb_position first"
    payload = json.loads(path.read_text())
    assert payload["config"] == vp.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(vp.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [260, 261, 262]
    for row in payload["results"]:
        clauses, starts, targets = cp.generate(row["seed"], 512)
        assert clauses.tolist() == row["clauses"] and starts.tolist() == row["starts"]
        assert targets.tolist() == row["targets"]
        assert row["gates"]["prerequisites_passed"]
        _replay(row)
    assert payload["passed"] == all(r["passed"] for r in payload["results"])
