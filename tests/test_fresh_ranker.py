"""CPU tests for J220 fresh_ranker: isolation, freeze order, persisted replay, mutation rejection."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import hashlib

from experiments import fresh_ranker as j220
from experiments import reply_check as j204

RESULTS_PATH = Path(__file__).resolve().parent.parent / "notes" / "results" / "fresh-ranker.json"


def test_config_isolation_and_seed_mapping() -> None:
    cfg = j220.protocol_config()
    assert cfg["experiment"] == "J220-fresh-ranker"
    assert cfg["train_input"] == "reply-check.json"
    assert cfg["train_seeds"] == [229, 230, 231]
    assert cfg["eval_seeds"] == [235, 236, 237]
    assert cfg["source_seed_map"] == {"235": 229, "236": 230, "237": 231}
    for new_seed, old_seed in j220.SOURCE_SEED_MAP.items():
        assert j220.FRESH_SEED_SPECS[new_seed]["markers"] == tuple(
            j204.SEED_SPECS[old_seed]["markers"]
        )
        assert j220.FRESH_SEED_SPECS[new_seed]["relevant_xy"] == tuple(
            j204.SEED_SPECS[old_seed]["relevant_xy"]
        )
    # Top-level J220 config does not use J213 data or archived scorer results
    assert "eval_input" not in cfg
    assert cfg["train_input"] == "reply-check.json"
    assert cfg["eval_seeds"] == [235, 236, 237]


def test_freeze_order_in_run_source() -> None:
    src = Path(j220.__file__).read_text(encoding="utf-8")
    run_src = src[src.index("def run("):]
    fit_ranker_idx = run_src.index("j219.init_and_train_jax")
    fit_j217_idx = run_src.index("j217.init_and_train_jax")
    gen_fresh_idx = run_src.index("j204.run_seed")
    eval_idx = run_src.index("evaluate_fresh_records(")
    assert fit_ranker_idx < fit_j217_idx < gen_fresh_idx < eval_idx
    assert "del root_pairs, deeper_pairs" in run_src
    assert "del x_train, y_train" in run_src


def test_j217_export_preserves_precision():
    value = 1.123456789123
    _, decisions = j220._build_j217_full_precision_tree(
        [(0,0,0,0), (1,0,0,0), (3,0,0,0)], [0,1,1], lambda _: value
    )
    assert dict(decisions[0]["candidates"])[1] == value


@pytest.mark.parametrize("filename", ["fresh-ranker.json", "fresh-ranker-repeat.json"])
def test_persisted_replay_and_mutation_rejection(filename):
    payload = json.loads(RESULTS_PATH.with_name(filename).read_text())
    digest = hashlib.sha256(RESULTS_PATH.with_name("reply-check.json").read_bytes()).hexdigest()
    for arm in ("ranker", "j217_mse"):
        meta = payload["training"][arm]
        assert meta["train_input_sha256"] == digest
        assert meta["train_seeds"] == [229, 230, 231]
        assert meta["frozen_fingerprint_before_eval"] == payload["freeze_verification"][arm]["before_fresh_worlds"]
    rows = np.arange(512)
    for rec, result in zip(payload["seed_records"], payload["seeds"], strict=True):
        seed = int(rec["seed"])
        # Independent simulator truth replay
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (
                x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                y + 0.45 + 0.30 * np.cos(x) - 0.3 * a,
            )
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)
        totals = result["total_reads"]
        n = totals["ranker"]
        assert result["exact_match_counts"]["ranker"] == 512
        assert result["success_counts"]["ranker"] >= 502
        assert totals["greedy"] - n >= 52 and totals["j217_mse"] - n >= 36
        assert n - totals["optimal"] <= 25
        assert result["gates"]["competitive_within_entropy_002"] == (n - totals["entropy"] <= 10)
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["groups"][0]["cases"][0]["j217_mse_transcript"][0]["a"] ^= 1
    with pytest.raises(ValueError, match="learned path"):
        j220.replay_and_verify(bad)
    summary = j220.replay_and_verify(payload)
    assert summary["structural_pass"] is True
    assert payload["frozen_verified"] is True

    # Mutation 1: tampered frozen fingerprint must be rejected
    bad_fp = copy.deepcopy(payload)
    bad_fp["freeze_verification"]["ranker"]["after_eval"] = "0" * 64
    with pytest.raises(ValueError, match="frozen fingerprint mismatch"):
        j220.replay_and_verify(bad_fp)

    # Mutation 2: tampered choice argmin must be rejected
    bad_choice = copy.deepcopy(payload)
    dec = bad_choice["seeds"][0]["groups"][0]["ranker_decisions"][0]
    other_q = next(q for q, _s in dec["candidates"] if q != dec["chosen_q"])
    dec["chosen_q"] = other_q
    with pytest.raises(ValueError, match="chosen_q"):
        j220.replay_and_verify(bad_choice)

    # Mutation 3: tampered simulator truth outcome must be rejected
    bad_ok = copy.deepcopy(payload)
    case = bad_ok["seeds"][0]["groups"][0]["cases"][0]
    case["ranker_ok"] = 1 - int(case["ranker_ok"])
    with pytest.raises(ValueError, match="ok mismatch"):
        j220.replay_and_verify(bad_ok)

    # Mutation 4: tampered control transcript must be rejected
    bad_ctrl = copy.deepcopy(payload)
    case = bad_ctrl["seeds"][0]["groups"][0]["cases"][0]
    case["optimal_reads"] = int(case["optimal_reads"]) + 1
    with pytest.raises(ValueError, match="transcript len mismatch"):
        j220.replay_and_verify(bad_ctrl)

    # Mutation 5: tampered overall_pass must be rejected
    bad_gate = copy.deepcopy(payload)
    bad_gate["overall_pass"] = not bool(bad_gate["overall_pass"])
    with pytest.raises(ValueError, match="overall_pass mismatch"):
        j220.replay_and_verify(bad_gate)
