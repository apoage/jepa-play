"""Unit tests for experiments/return_score.py (J753)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.return_score import INSPECT_0, INSPECT_1, SAVE, score


def _make_fixture(seeds=(0, 1, 2), delays=(1, 2), dim=32, t=8):
    """Build a valid synthetic paired return-world fixture."""
    rng = np.random.default_rng(42)
    rows_x = []
    rows_actions = []
    rows_mask = []
    rows_current = []
    rows_future = []
    rows_seed = []
    rows_delay = []
    rows_order = []
    rows_slot = []

    for d in delays:
        for s in seeds:
            for o in (0, 1):
                base_x = rng.normal(size=(t, dim)).astype(np.float32)
                base_mask = np.ones(t, dtype=bool)
                base_mask[-1] = False
                base_current = rng.normal(size=(dim,)).astype(np.float32)
                ret0 = rng.normal(size=(dim,)).astype(np.float32)
                ret1 = rng.normal(size=(dim,)).astype(np.float32)
                # Ensure distinct returns
                ret1 = ret1 + np.float32(1.0)

                base_actions_0 = np.full(t, INSPECT_0, dtype=np.int32)
                base_actions_0[1] = SAVE
                base_actions_0[3] = INSPECT_1

                base_actions_1 = base_actions_0.copy()
                base_actions_1[1] = INSPECT_1
                base_actions_1[3] = SAVE

                for sl, acts, ret in ((0, base_actions_0, ret0), (1, base_actions_1, ret1)):
                    rows_x.append(base_x.copy())
                    rows_actions.append(acts.copy())
                    rows_mask.append(base_mask.copy())
                    rows_current.append(base_current.copy())
                    rows_future.append(np.stack([base_current.copy(), ret.copy()], axis=0))
                    rows_seed.append(s)
                    rows_delay.append(d)
                    rows_order.append(o)
                    rows_slot.append(sl)

    data = {
        "x": np.stack(rows_x, axis=0),
        "actions": np.stack(rows_actions, axis=0),
        "mask": np.stack(rows_mask, axis=0),
        "current": np.stack(rows_current, axis=0),
        "future": np.stack(rows_future, axis=0),
        "seed": np.asarray(rows_seed, dtype=np.int32),
        "delay": np.asarray(rows_delay, dtype=np.int32),
        "order": np.asarray(rows_order, dtype=np.int32),
        "slot": np.asarray(rows_slot, dtype=np.int32),
    }
    return data


def test_positive_perfect_predictions():
    data = _make_fixture(seeds=(0, 1, 2, 3), delays=(1, 2))
    targets = data["future"].copy()
    predictions = targets.copy()

    res = score(data, predictions, targets)
    assert set(res.keys()) == {"1", "2"}
    # Ensure JSON-serializable
    json.dumps(res)

    for d_key in ("1", "2"):
        entry = res[d_key]
        assert entry["groups"] == 4
        assert entry["total"] == 4
        assert entry["accuracy"] == 1.0
        assert entry["margin"] > 0.5
        assert entry["save_cosine"] == pytest.approx(1.0, abs=1e-6)
        assert entry["rank"] > 1.0
        assert entry["prediction_rank"] == pytest.approx(entry["rank"], abs=1e-6)


def test_missing_group_rejected():
    data = _make_fixture(seeds=(0, 1), delays=(1,))
    targets = data["future"].copy()
    preds = targets.copy()

    # Drop last row so one (seed, delay) group is incomplete
    truncated = {k: v[:-1] for k, v in data.items()}
    with pytest.raises(ValueError, match="incomplete pairing"):
        score(truncated, preds[:-1], targets[:-1])


def test_malformed_pairing_rejected():
    data = _make_fixture(seeds=(0,), delays=(1,))
    targets = data["future"].copy()
    preds = targets.copy()

    # 1) Mismatched paired x
    bad_x = {k: v.copy() for k, v in data.items()}
    bad_x["x"][1, 0, 0] += 1.0
    with pytest.raises(ValueError, match="paired x mismatch"):
        score(bad_x, preds, targets)

    # 2) Paired actions differ on INSPECT_0 instead of SAVE/INSPECT_1
    bad_act = {k: v.copy() for k, v in data.items()}
    bad_act["actions"][1, 0] = SAVE
    with pytest.raises(ValueError, match="non-SAVE/INSPECT_1"):
        score(bad_act, preds, targets)

    # 3) Identical raw RETURN future across slots
    bad_ret = {k: v.copy() for k, v in data.items()}
    bad_ret["future"][1, 1] = bad_ret["future"][0, 1]
    with pytest.raises(ValueError, match="raw RETURN future must differ"):
        score(bad_ret, preds, targets)

    # 4) Raw SAVE future != current
    bad_save = {k: v.copy() for k, v in data.items()}
    bad_save["future"][0, 0, 0] += 0.5
    with pytest.raises(ValueError, match="SAVE.*current"):
        score(bad_save, preds, targets)

    # 5) Non-finite values
    bad_nan = preds.copy()
    bad_nan[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        score(data, bad_nan, targets)


def test_ties_fail_and_zero_prediction():
    data = _make_fixture(seeds=(0, 1), delays=(1,))
    targets = data["future"].copy()

    # Zero predictions -> zero cosine, margin == 0.0 -> ties fail, rank == 0.0
    zeros = np.zeros_like(targets)
    res = score(data, zeros, targets)
    entry = res["1"]
    assert entry["groups"] == 0
    assert entry["total"] == 2
    assert entry["accuracy"] == 0.0
    assert entry["margin"] == 0.0
    assert entry["save_cosine"] == 0.0
    assert entry["prediction_rank"] == 0.0


def test_degenerate_constant_prediction_collapse_rank_zero():
    data = _make_fixture(seeds=(0, 1), delays=(1,))
    targets = data["future"].copy()

    const_vec = np.ones((32,), dtype=np.float32)
    preds = np.broadcast_to(const_vec, targets.shape).copy()

    res = score(data, preds, targets)
    entry = res["1"]
    assert entry["prediction_rank"] == 0.0
    assert entry["total"] == 2
    # Identical predictions for both slots cannot strictly beat opposite slot on both
    assert entry["groups"] == 0


def test_decision_is_per_seed_and_separates_directional_fidelity():
    from experiments.return_score import decision

    def cells(groups):
        return {str(d): dict(groups=groups, total=64, margin=.15, rank=8,
                             prediction_rank=8, save_cosine=.1, return_cosine=.90)
                for d in (1, 2, 3)}

    scores = {"copy": cells(64)}
    for seed in (11, 12, 13):
        for arm in ("jepa", "supervised", "shuffled", "erased"):
            scores[f"{arm}-{seed}"] = cells(58 if arm == "jepa" else 38)
    assert decision(scores)["fidelity_pass"]
    scores["jepa-11"]["3"]["return_cosine"] = .707
    assert decision(scores)["discrimination_pass"]
    assert not decision(scores)["fidelity_pass"]
    scores["shuffled-12"]["2"]["groups"] += 1
    assert decision(scores)["discrimination_failures"] == ["12/2"]
    scores["erased-11"]["3"]["total"] = 63
    with pytest.raises(ValueError, match="Incomplete"):
        decision(scores)
