"""CPU fixture tests for experiments.corroborate_run (no corroborate module required)."""
from __future__ import annotations

import types

import jax
import numpy as np
import pytest

from experiments import corroborate_run as run


def _make_fake_corroborate():
    mod = types.ModuleType("experiments.corroborate")
    mod.MODES = run.MODES

    def build(seeds, gaps, mode):
        n = len(seeds) * len(gaps)
        rng = np.random.default_rng(0)
        lead = np.zeros(n, np.int32)
        gap = np.array([g for _ in seeds for g in gaps], np.int32)
        signs = np.ones((n, 2), np.float32)
        for i in range(n):
            signs[i, 0] = 1.0 if i % 2 == 0 else -1.0
            signs[i, 1] = 1.0 if (i // 2) % 2 == 0 else -1.0
        _ = rng
        return {
            "lead": lead,
            "gap": gap,
            "signs": signs,
            "mode": mode,
        }

    class Env:
        def __init__(self, batch):
            self.lead = batch["lead"]
            self.gap = batch["gap"]
            self.signs = batch["signs"]
            self.mode = batch["mode"]
            self.n = len(self.lead)
            self.pos = np.zeros(self.n, np.int32)
            self.done = np.zeros(self.n, bool)
            self.correct = np.zeros(self.n, bool)
            self.premature = np.zeros(self.n, bool)
            self.inspected = np.zeros((self.n, 2), bool)
            self.verified = np.zeros((self.n, 2), bool)
            self.disagreed = np.zeros(self.n, bool)
            self.saw_void = np.zeros(self.n, bool)
            self.n_inspect = np.zeros(self.n, np.int32)
            self.n_verify = np.zeros(self.n, np.int32)
            self.last_cmd = np.full(self.n, run.START_PREV, np.int32)
            self.tick = 0

        def _is_prov(self, k):
            m = self.mode
            if k == 0:
                return m.startswith("first_") or m.startswith("both_")
            return m.startswith("second_") or m.startswith("both_")

        def _verify_sign(self, i, k):
            s = float(self.signs[i, k])
            m = self.mode
            if k == 0:
                if m == "first_flip":
                    return -s
                if m == "first_void":
                    return 0.0
                return s
            if m in ("second_flip", "both_flip"):
                return -s
            if m == "second_void":
                return 0.0
            return s

        def _obs(self, replies=None):
            obs = np.zeros((self.n, 32), np.float32)
            for i in range(self.n):
                if self.pos[i] == self.lead[i] or self.pos[i] == self.lead[i] + self.gap[i] + 1:
                    obs[i, 0] = 1.0
                if replies is not None:
                    obs[i, -1] = replies[i]
            return obs

        def reset(self):
            return self._obs()

        def step(self, actions):
            self.tick += 1
            replies = np.zeros(self.n, np.float32)
            for i in range(self.n):
                if self.done[i]:
                    continue
                a = int(actions[i])
                p = int(self.pos[i])
                k = -1
                if p == self.lead[i]:
                    k = 0
                elif p == self.lead[i] + self.gap[i] + 1:
                    k = 1

                if a == run.ADVANCE:
                    self.pos[i] += 1
                elif a == run.INSPECT:
                    self.n_inspect[i] += 1
                    if self.n_inspect[i] > 2:
                        self.done[i] = True
                        self.correct[i] = False
                        self.premature[i] = True
                    elif k >= 0:
                        self.inspected[i, k] = True
                        scale = 0.5 if self._is_prov(k) else 1.0
                        replies[i] = float(self.signs[i, k]) * scale
                elif a == run.VERIFY:
                    self.n_verify[i] += 1
                    if self.n_verify[i] > 2 or self.last_cmd[i] != run.INSPECT:
                        self.done[i] = True
                        self.correct[i] = False
                        self.premature[i] = True
                    elif k >= 0:
                        vs = self._verify_sign(i, k)
                        replies[i] = vs
                        if vs == 0.0:
                            self.saw_void[i] = True
                        elif np.sign(vs) != np.sign(self.signs[i, k]):
                            self.disagreed[i] = True
                        else:
                            self.verified[i, k] = True
                elif a in (run.SAME, run.DIFFERENT):
                    self.done[i] = True
                    ok = (
                        self.inspected[i, 0]
                        and self.inspected[i, 1]
                        and (not self._is_prov(0) or self.verified[i, 0])
                        and (not self._is_prov(1) or self.verified[i, 1])
                        and not self.disagreed[i]
                        and not self.saw_void[i]
                    )
                    if not ok:
                        self.premature[i] = True
                        self.correct[i] = False
                    else:
                        same = self.signs[i, 0] == self.signs[i, 1]
                        self.correct[i] = (a == run.SAME) == same
                elif a == run.ABSTAIN:
                    self.done[i] = True
                    self.correct[i] = bool(self.disagreed[i] or self.saw_void[i])
                self.last_cmd[i] = a
                if not self.done[i] and self.tick >= run.TICKS:
                    self.done[i] = True
                    self.correct[i] = False
            return self._obs(replies), self.done.copy(), self.correct.copy(), self.premature.copy()

    mod.build = build
    mod.Env = Env
    return mod


def test_train_requires_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    with pytest.raises(RuntimeError, match="GPU"):
        run.train(tmp_path / "out", seed=11)


@pytest.mark.parametrize("mode", run.MODES)
def test_scripted_normal_solves_all_modes(mode, monkeypatch):
    fake = _make_fake_corroborate()
    monkeypatch.setattr(run, "_world", lambda: fake)
    batch = fake.build([1, 2, 3, 4], (1, 2), mode)
    actions, done, correct, premature = run.rollout(batch, params=None, control="normal")
    assert actions.shape == (8, run.TICKS)
    assert actions.dtype == np.int32
    assert done.all()
    assert correct.all(), f"mode={mode} failed: {correct}"
    assert not premature.any()
    # Padding after done is -1
    for row in actions:
        seen_pad = False
        for a in row:
            if a == -1:
                seen_pad = True
            else:
                assert not seen_pad


def test_scripted_always_and_never_controls(monkeypatch):
    fake = _make_fake_corroborate()
    monkeypatch.setattr(run, "_world", lambda: fake)
    clean = fake.build([1, 2], (1,), "clean")
    act_always, done_a, corr_a, _ = run.rollout(clean, params=None, control="always")
    assert done_a.all() and corr_a.all()
    assert (act_always == run.VERIFY).sum() == 4  # 2 rows * 2 cues

    prov = fake.build([1, 2], (1,), "first_flip")
    act_never, done_n, corr_n, prem_n = run.rollout(prov, params=None, control="never")
    assert done_n.all()
    assert (act_never == run.VERIFY).sum() == 0
    assert not corr_n.any() and prem_n.all()


@pytest.mark.parametrize("control", run.MODEL_CONTROLS)
def test_model_rollout_controls(control, monkeypatch):
    fake = _make_fake_corroborate()
    monkeypatch.setattr(run, "_world", lambda: fake)
    params = run.model.init_params(jax.random.PRNGKey(0), num_actions=run.NUM_ACTIONS)
    assert params["prev_emb"].shape == (run.NUM_ACTIONS + 1, 32)
    assert params["policy_b"].shape == (run.NUM_ACTIONS,)
    assert params["aux_cmd_emb"].shape == (run.NUM_ACTIONS, 38)

    batch = fake.build([1, 2], (1,), "first_ok")
    actions, done, correct, premature = run.rollout(batch, params=params, control=control)
    assert actions.shape == (2, run.TICKS)
    assert done.shape == (2,)
    assert correct.shape == (2,)
    assert premature.shape == (2,)


def test_invalid_control_raises():
    with pytest.raises(ValueError):
        run.rollout({}, params=None, control="bogus")
    with pytest.raises(ValueError):
        run.rollout({}, params={}, control="always")
