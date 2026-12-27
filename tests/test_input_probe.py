import numpy as np
import pytest

from experiments.input_probe import check_update


def test_protected_weights():
    before = {"w1": np.zeros((88, 110), np.float32), "h0": np.zeros(32, np.float32)}
    for name, index in [("w1", (63, 66)), ("w1", (64, 65)), ("w1", (87, 68)), ("h0", 0)]:
        after = {k: v.copy() for k, v in before.items()}
        after["w1"][64:, 66:68] = 1
        check_update(before, after)
        after[name][index] = 1
        with pytest.raises(ValueError):
            check_update(before, after)


def test_binary_labels_and_signed_inputs(monkeypatch, tmp_path):
    import json
    from experiments import input_probe as runner

    rows = [((1, 1, 1, 0), 0.625), ((0, 1, 0, 1), 0.625)]
    fake = {"w1": np.zeros((88, 110), np.float32)}
    monkeypatch.setattr(runner.reverse_fit, "load_all", lambda _: {"mock": fake})
    monkeypatch.setattr(runner.evidence_history, "cases", lambda _: rows)

    def fit(params, x, y):
        np.testing.assert_array_equal(y, [6, 5])
        np.testing.assert_array_equal(x[:, :4, 66], [[1, 1, 1, -1], [-1, 1, -1, 1]])
        return params

    monkeypatch.setattr(runner.input_fit, "fit", fit)
    monkeypatch.setattr(runner.input_fit, "logits", lambda *a, **kw: np.eye(7)[[6, 5]])
    monkeypatch.setattr(runner.stream_cases, "select", lambda _: range(720))
    monkeypatch.setattr(runner.stream_replay, "replay", lambda *a, **kw: None)
    root = tmp_path / "out"
    runner.run(None, None, root)
    for result in json.loads((root / "scores.json").read_text()).values():
        assert result["mock"]["tuned"]["correct"] == 2
