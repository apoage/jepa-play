"""Mocked unit tests for J541 delay_decode."""
import json

import numpy as np
import pytest

from experiments import delay_decode, late_goal_data, late_goal_probe, late_goal_readout, reverse_fit
from jepa_play import policy_step


def _mock_data(seeds, delay):
    n = len(list(seeds))
    rng = np.random.default_rng(100 + delay)
    obs = rng.normal(size=(n, 2, delay + 4, 78)).astype(np.float32)
    y_rng = np.random.default_rng(42)
    y0 = y_rng.normal(size=(n, 32)).astype(np.float32)
    y = np.stack([y0, -y0], axis=1)
    return obs, y


def _mock_states(params, frames):
    return frames[:, :, -1, :32].astype(np.float32)


def test_run_writes_expected_npz_and_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(delay_decode, "TRAIN_SEEDS", range(11, 14))
    monkeypatch.setattr(delay_decode, "TEST_SEEDS", range(11, 14))
    monkeypatch.setattr(reverse_fit, "load_all", lambda fit: {"p0": {"dummy": True}})
    monkeypatch.setattr(policy_step, "validate_alignment", lambda params: None)
    monkeypatch.setattr(late_goal_data, "build", _mock_data)
    monkeypatch.setattr(late_goal_probe, "states", _mock_states)

    out_dir = tmp_path / "out"
    report = delay_decode.run(tmp_path / "fit", out_dir)

    assert set(report.keys()) == {"p0"}
    assert set(report["p0"].keys()) == {"11", "13", "31", "33"}

    scores = json.loads((out_dir / "scores.json").read_text())
    assert scores == report
    for key in ("11", "13", "31", "33"):
        cell = scores["p0"][key]
        assert set(cell.keys()) == {"n", "paired", "shifted", "mean_cosine", "passed"}
        assert cell["n"] == 3
        assert cell["passed"] is False

    data = np.load(out_dir / "p0.npz")
    expected_keys = {
        "train_x1",
        "train_x3",
        "train_y",
        "x1",
        "x3",
        "y",
        "pred11",
        "pred13",
        "pred31",
        "pred33",
    }
    assert set(data.files) == expected_keys
    assert data["train_x1"].shape == (3, 2, 32)
    assert data["train_x3"].shape == (3, 2, 32)
    assert data["train_y"].shape == (3, 2, 32)
    assert data["x1"].shape == (3, 2, 32)
    assert data["x3"].shape == (3, 2, 32)
    assert data["y"].shape == (3, 2, 32)

    # Verify pred13 uses train_x1 and test x3 (not swapped).
    expected_pred13 = np.asarray(
        late_goal_readout.predict(data["train_x1"], data["train_y"], data["x3"])
    )
    expected_pred31 = np.asarray(
        late_goal_readout.predict(data["train_x3"], data["train_y"], data["x1"])
    )
    np.testing.assert_allclose(data["pred13"], expected_pred13)
    np.testing.assert_allclose(data["pred31"], expected_pred31)


def test_run_rejects_mismatched_delay_targets(tmp_path, monkeypatch):
    def bad_build(seeds, delay):
        obs, y = _mock_data(seeds, delay)
        if delay == 3:
            y = y + 1.0
        return obs, y

    monkeypatch.setattr(delay_decode, "TRAIN_SEEDS", range(11, 14))
    monkeypatch.setattr(delay_decode, "TEST_SEEDS", range(11, 14))
    monkeypatch.setattr(reverse_fit, "load_all", lambda fit: {"p0": {}})
    monkeypatch.setattr(policy_step, "validate_alignment", lambda params: None)
    monkeypatch.setattr(late_goal_data, "build", bad_build)
    monkeypatch.setattr(late_goal_probe, "states", _mock_states)

    with pytest.raises(ValueError, match="targets differ"):
        delay_decode.run(tmp_path / "fit", tmp_path / "out_bad")


def test_cell_passed_thresholds():
    ok = {"n": 256, "paired": 192, "shifted": 166, "mean_cosine": 0.15}
    assert delay_decode._cell_passed(ok) is True
    assert delay_decode._cell_passed({**ok, "n": 255}) is False
    assert delay_decode._cell_passed({**ok, "paired": 191, "shifted": 0}) is False
    assert delay_decode._cell_passed({**ok, "shifted": 167}) is False
    assert delay_decode._cell_passed({**ok, "mean_cosine": 0.149}) is False
