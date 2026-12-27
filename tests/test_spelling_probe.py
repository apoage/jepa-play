"""Unit tests for experiments.spelling_probe (mock-only, no external modules)."""

import json
import numpy as np

import jax
import jax.numpy as jnp

from experiments import spelling_probe as sp


def _make_synthetic_x():
    """Return a (130, 32) matrix where cap and adj are separable on dim 0."""
    x = jnp.zeros((130, 32), dtype=jnp.float32)
    x = x.at[0::2, 0].set(1.0)
    x = x.at[1::2, 0].set(-1.0)
    return x


def _make_constant_counts(overrides=None):
    counts = {
        arm: {
            str(s): {str(b): 12 for b in sp.BUDGETS}
            for s in sp.SEEDS
        }
        for arm in sp.ARMS
    }
    if overrides:
        for arm, val in overrides.items():
            for s in sp.SEEDS:
                for b in sp.BUDGETS:
                    counts[arm][str(s)][str(b)] = val
    return counts


def test_score_features_perfect_and_opposite():
    x = _make_synthetic_x()
    perm = jnp.arange(40)
    scores = sp.score_features(x, perm)
    assert scores == {1: 25, 4: 25, 12: 25, 40: 25}

    # Flip test signs so every paired dot product is negative.
    x_flip = x.at[80:, 0].set(-x[80:, 0])
    scores_flip = sp.score_features(x_flip, perm)
    assert scores_flip == {1: 0, 4: 0, 12: 0, 40: 0}


def test_gate_passes_when_all_criteria_met():
    counts = _make_constant_counts({"teacher": 18, "raw": 16})
    res = sp.summarize(counts)
    assert res["gate"]["pass"] is True
    assert res["gate"]["teacher_mean"] == 18.0
    assert res["gate"]["best_comparison"] == "raw"
    assert res["gate"]["margin"] == 2.0
    assert res["gate"]["min_wins"] == 8


def test_gate_fails_on_mean_margin_or_wins():
    # Mean below 18
    res_mean = sp.summarize(_make_constant_counts({"teacher": 17, "raw": 10}))
    assert res_mean["gate"]["pass"] is False

    # Margin below 2
    res_margin = sp.summarize(_make_constant_counts({"teacher": 18, "raw": 17}))
    assert res_margin["gate"]["pass"] is False

    # Wins below 6/8 even with mean >= 18 and margin >= 2
    counts = _make_constant_counts({"teacher": 18, "raw": 12})
    for s in sp.SEEDS[:3]:
        for b in sp.BUDGETS:
            counts["raw"][str(s)][str(b)] = 19
    res_wins = sp.summarize(counts)
    assert res_wins["gate"]["pass"] is False
    assert res_wins["gate"]["wins_by_comparison"]["raw"] == 5


def test_evaluate_with_mock_maps():
    x = _make_synthetic_x()

    def mock_maps(x_train, seed):
        assert x_train.shape == (80, 32)
        w = jnp.zeros((24, 32), dtype=jnp.float32)
        w = w.at[0, 0].set(1.0)
        w = w.at[12, 0].set(-1.0)
        return {arm: w for arm in sp.MAP_ARMS}

    res = sp.evaluate(x, mock_maps)
    assert set(res["counts"].keys()) == set(sp.ARMS)
    assert res["means"]["teacher"] == 25.0
    assert res["means"]["raw"] == 25.0
    assert res["gate"]["pass"] is False


def test_run_probe_restricts_pooling_to_train_names(monkeypatch, capsys):
    pooled_args = []
    train = [("g", f"tcap{i}", f"tadj{i}", "-") for i in range(40)]
    test = [("g", f"ecap{i}", f"eadj{i}", "-") for i in range(55)]
    retained = test[:25]

    from experiments import lexical_projection, multitoken, spelling_map
    pieces = {w: [[i], [999]] for i, w in enumerate(sp.interleave_names(train + test))}
    vectors = {i: np.ones(4, dtype=np.float32) for i in range(190)}
    monkeypatch.setattr(multitoken, "data", lambda: (pieces, vectors, train, test))
    pool = multitoken.pool

    def checked_pool(names, subset, flag):
        assert set(subset) == set(range(80))
        pooled_args.append((list(names), flag))
        return pool(names, subset, flag)

    monkeypatch.setattr(multitoken, "pool", checked_pool)
    monkeypatch.setattr(lexical_projection, "select", lambda *args: retained)
    monkeypatch.setattr(spelling_map, "encode", lambda names: _make_synthetic_x())

    def fake_maps(x_train, y_train, seed):
        assert x_train.shape == (80, 32)
        assert y_train.shape == (80, 4)
        w = jnp.zeros((24, 32), dtype=jnp.float32).at[0, 0].set(1.0)
        return {arm: w for arm in sp.MAP_ARMS}

    monkeypatch.setattr(spelling_map, "maps", fake_maps)
    rc = sp.main()
    assert rc == 0
    assert len(pooled_args) == 1
    assert len(pooled_args[0][0]) == 80
    assert pooled_args[0][1] is False

    payload = json.loads(capsys.readouterr().out)
    assert "counts" in payload and "means" in payload and "gate" in payload
