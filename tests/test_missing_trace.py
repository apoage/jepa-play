import numpy as np
import pytest

from demos import inspect_trace as demo


@pytest.mark.parametrize("mode", ["first", "second", "complete"])
def test_missing_replay_changes_only_after_failed_inspection(monkeypatch, mode):
    episode = demo.select_episode(11, 4, 2, 1, -1)

    def act(params, h, x, prev):
        sign = x[0, -1]
        if prev[0] == 1:
            action = 4 if not sign else (0 if sign == 1 else 3)
        else:
            action = int(x[0, :-1].sum() > .5)
        return h, np.eye(5)[[action]]

    monkeypatch.setattr(demo.model, "step", act)
    r = demo.replay({}, episode, lambda line: None, mode=mode)
    assert r["correct"] and r["done"]
    assert len(r["tiles"]) == len(r["actions"])
    assert r["actions"][-1] == (3 if mode == "complete" else 4)
    if mode != "complete":
        assert "ABSTAIN" in demo.page(r)
