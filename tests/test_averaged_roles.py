"""CPU tests for J199-averaged-roles. No training in tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import averaged_roles as j199
from experiments import role_binding as j195

RESULTS_JSON = Path(__file__).resolve().parent.parent / "notes" / "results" / "averaged-roles.json"


def _load_saved_payload() -> dict:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def test_config_and_constants():
    cfg = j199.protocol_config()
    assert cfg["seeds"] == [217, 218, 219]
    assert cfg["avg_start_step_zero_based"] == 1800
    assert cfg["avg_end_step_zero_based_exclusive"] == 2000
    assert cfg["avg_sample_count"] == 200
    assert cfg["trainable_param_count"] == 16832
    assert cfg["max_loss_vs_terminal"] == 5
    assert cfg["min_pooled_gain"] == 16
    assert cfg["min_positive_seeds"] == 2


def test_mocked_training_and_word_only_arm_wiring(monkeypatch):
    """Verify run_seed calls J198 _fit_arm_with_tail_avg once with word-only arms."""
    fit_calls = []

    def fake_fit(init_model, z_traj, actions, batch_key, arm, **kwargs):
        fit_calls.append((arm, kwargs))
        v = jnp.zeros((2 * j195.STATE_DIM,), dtype=jnp.float32)
        losses = np.linspace(0.1, 0.001, j195.TRAIN_STEPS, dtype=np.float64)
        # Distinct sentinel models via return values tracked in predict
        return ("TERM_MODEL", v, "AVG_MODEL", v + 1.0, losses, j195.TRAINABLE_PARAM_COUNT, 200)

    def fake_fp(model, v):
        tag = f"{model}:{float(v[0])}"
        import hashlib
        return hashlib.sha256(tag.encode()).hexdigest()

    values = iter(range(10, 21))
    def sentinel(strings, *args):
        return np.full((len(strings), 64), next(values), dtype=np.float32), 0

    monkeypatch.setattr(j195, "encode_role_descriptions", sentinel)
    monkeypatch.setattr(j195, "encode_bag_descriptions", sentinel)
    pred_calls = []

    def fake_predict(model, v, starts_enc, goals_enc, label):
        expected = {"selected_primary": (10, 11), "selected_reordered": (12, 13),
                    "selected_redrawn": (14, 15), "opposite_primary": (16, 17),
                    "bag_primary": (18, 19), "swapped_goal_primary": (10, 20)}
        start, goal = expected[label.split()[-1]]
        assert np.all(starts_enc == start) and np.all(goals_enc == goal)
        pred_calls.append((model, label, starts_enc.shape, goals_enc.shape))
        rng = np.random.default_rng(len(pred_calls))
        return rng.uniform(0.0, 1.0, size=(j195.TEST_TOTAL, j195.NUM_PLANS))

    monkeypatch.setattr(j199.j198, "_fit_arm_with_tail_avg", fake_fit)
    monkeypatch.setattr(j199.j183, "predictor_and_action_fingerprint", fake_fp)
    monkeypatch.setattr(j199.j195, "_predict_arm_sq_dists", fake_predict)

    rec = j199.run_seed(217)
    assert len(fit_calls) == 1
    assert fit_calls[0][0] == j199.ARM
    assert fit_calls[0][1]["avg_start_step"] == 1800
    assert fit_calls[0][1]["avg_end_step"] == 2000

    # 6 averaged arms + 1 terminal selected_primary
    assert len(pred_calls) == 7
    avg_calls = [c for c in pred_calls if c[0] == "AVG_MODEL"]
    term_calls = [c for c in pred_calls if c[0] == "TERM_MODEL"]
    assert len(avg_calls) == 6
    assert len(term_calls) == 1
    assert "selected_primary" in term_calls[0][1]

    # Held-out order isolation
    assert rec["binding"]["held_out_order_seen_in_train"] == 0
    assert rec["planner"]["avg_sample_count"] == 200


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_replay(suffix):
    path = Path(__file__).resolve().parents[1] / "notes/results" / f"averaged-roles{suffix}.json"
    payload = json.loads(path.read_text())
    assert j199.evaluate_payload(payload) == payload["summary"]
    gains = []
    rows = np.arange(512)
    for seed, rec, report in zip((217, 218, 219), payload["seeds"],
                                  payload["summary"]["per_seed"], strict=True):
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2*np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + .65 + .35*np.sin(y) + .4*a,
                    y + .45 + .30*np.cos(x) - .3*a)
        q = np.linalg.qr(np.random.default_rng(seed*1000+1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None])**2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)
        rng = np.random.default_rng(seed*1000+8)
        order = np.array([rng.permutation(16) for _ in rows])
        np.testing.assert_array_equal(order, rec["candidate_order"])
        choices, ok = {}, {}
        for arm, scores in dict(rec["pred_sq_dists"], oracle=truth).items():
            d = np.asarray(scores)
            choices[arm] = order[rows, d[rows[:, None], order].argmin(1)]
            ok[arm] = truth[rows, choices[arm]] <= .1**2
            assert ok[arm].sum() == report["arms"][arm]["success_count"]
            tied = (d == d.min(axis=1, keepdims=True)).sum(axis=1) > 1
            assert tied.sum() == report["arms"][arm]["ties"]
        primary = ok["selected_primary"]
        assert ok["oracle"].all()
        for arm in ("selected_reordered", "selected_redrawn"):
            np.testing.assert_array_equal(choices[arm], choices["selected_primary"])
        for arm in ("opposite_primary", "bag_primary", "swapped_goal_primary"):
            assert primary.sum() - ok[arm].sum() >= .20 * 512
            assert report["paired_vs_controls"][arm] == {
                "wins": int((primary & ~ok[arm]).sum()), "losses": int((~primary & ok[arm]).sum())}
        b = rec["binding"]
        assert b["chosen_offset"] == (1 if seed % 2 == 0 else -1)
        assert b["chosen_vocab_size"] == 512 and rec["split_check"]["passed"]

        assert rec["planner"]["avg_sample_count"] == 200
        d = np.asarray(rec["terminal_pred_sq_dists"]["selected_primary"])
        ch = order[rows, d[rows[:, None], order].argmin(1)]
        terminal = truth[rows, ch] <= .1**2
        paired = report["paired_vs_terminal"]
        assert terminal.sum() == report["terminal_selected_primary"]["success_count"]
        assert paired["repaired"] == (~terminal & primary).sum()
        assert paired["newly_broken"] == (terminal & ~primary).sum()
        gains.append(int(primary.sum() - terminal.sum()))
        assert primary.mean() >= .90 and gains[-1] >= -5
        assert report["passed"]
    summary = payload["summary"]
    for field in ("final_fingerprint", "averaged_fingerprint"):
        assert len({r["planner"][field] for r in payload["seeds"]}) == 3
    assert summary["primary_pass"] and summary["improvement_evidence"]
    assert sum(gains) >= 16 and sum(g > 0 for g in gains) >= 2
    assert summary["pooled"]["delta_avg_minus_terminal"] == sum(gains)


def test_mutation_rejection():
    payload = _load_saved_payload()

    bad = copy.deepcopy(payload)
    bad["summary"]["pooled"]["delta_avg_minus_terminal"] += 1
    with pytest.raises(ValueError, match="inconsistent summary"):
        j199.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["summary"]["primary_pass"] = not bad["summary"]["primary_pass"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        j199.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["held_out_order_seen_in_train"] = 1
    with pytest.raises(ValueError, match="held-out order leaked"):
        j199.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["planner"]["terminal_eval_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="terminal fingerprint drift"):
        j199.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["planner"]["avg_sample_count"] = 199
    del bad["summary"]
    ev = j199.evaluate_payload(bad)
    assert ev["per_seed"][0]["gates"]["avg_sample_count_200"] is False
    assert ev["primary_pass"] is False
