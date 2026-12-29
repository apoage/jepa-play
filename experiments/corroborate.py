"""Corroboration selective-inspection world for J797.

API:
  - MODES -> tuple of mode names
  - build(seeds, gaps, mode='clean') -> dict of NumPy arrays + mode str
  - Env(batch) -> vectorized environment with reset() and step(actions)
  - expert(batch, intervention=False) -> dict of teacher/intervention trajectories
"""

from __future__ import annotations

import numpy as np

from experiments import inspect_world

STREAM_LEN = inspect_world.STREAM_LEN
KEY_DIM = inspect_world.KEY_DIM
OBS_DIM = inspect_world.OBS_DIM
MAX_STEPS = inspect_world.MAX_STEPS
MAX_INSPECTIONS = inspect_world.MAX_INSPECTIONS
MAX_VERIFICATIONS = 2
LEADS = inspect_world.LEADS
SIGNS = inspect_world.SIGNS

# Actions (0..3 match inspect_world; 4 is ABSTAIN; 5 is VERIFY; START_PREV shifts to 6)
ADVANCE = inspect_world.ADVANCE
INSPECT = inspect_world.INSPECT
SAME = inspect_world.SAME
DIFFERENT = inspect_world.DIFFERENT
ABSTAIN = 4
VERIFY = 5
START_PREV = 6

MODES = (
    "clean",
    "first_ok",
    "first_flip",
    "first_void",
    "second_ok",
    "second_flip",
    "second_void",
    "both_ok",
    "both_flip",
)

_PROV_FIRST = {"first_ok", "first_flip", "first_void", "both_ok", "both_flip"}
_PROV_SECOND = {"second_ok", "second_flip", "second_void", "both_ok", "both_flip"}
_FLIP_FIRST = {"first_flip"}
_FLIP_SECOND = {"second_flip", "both_flip"}
_VOID_FIRST = {"first_void"}
_VOID_SECOND = {"second_void"}


def build(seeds, gaps, mode: str = "clean") -> dict[str, np.ndarray]:
    """Build Cartesian product dataset over (seed, gap, lead, a, b) with corroboration mode."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    batch = inspect_world.build(seeds, gaps)
    batch["mode"] = mode
    return batch


class Env:
    """Vectorized selective-inspection environment with provisional reads and VERIFY."""

    def __init__(self, batch: dict[str, np.ndarray]):
        mode = batch.get("mode", "clean")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.keys = np.asarray(batch["keys"], dtype=np.float32)
        self.cue = np.asarray(batch["cue"], dtype=np.float32)
        self.hidden = np.asarray(batch["hidden"], dtype=np.int32)
        self.lead = np.asarray(batch["lead"], dtype=np.int32)
        self.gap = np.asarray(batch["gap"], dtype=np.int32)
        self.a = np.asarray(batch["a"], dtype=np.int32)
        self.b = np.asarray(batch["b"], dtype=np.int32)
        self.n = int(self.keys.shape[0])
        self._p1 = self.lead
        self._p2 = self.lead + self.gap + 1
        self._rows = np.arange(self.n, dtype=np.int32)
        self._prov1 = mode in _PROV_FIRST
        self._prov2 = mode in _PROV_SECOND
        self.reset()

    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.n, OBS_DIM), dtype=np.float32)
        active = ~self._done
        if np.any(active):
            rows = self._rows[active]
            obs[rows, :KEY_DIM] = self.cue[rows] * self.keys[rows, self._pos[rows]]
            obs[rows, KEY_DIM] = self._reveal[rows]
        return obs

    def reset(self) -> np.ndarray:
        self._pos = np.zeros(self.n, dtype=np.int32)
        self._inspections = np.zeros(self.n, dtype=np.int32)
        self._verifications = np.zeros(self.n, dtype=np.int32)
        self._steps = np.zeros(self.n, dtype=np.int32)
        self._seen1 = np.zeros(self.n, dtype=bool)
        self._seen2 = np.zeros(self.n, dtype=bool)
        self._verified1 = np.zeros(self.n, dtype=bool)
        self._verified2 = np.zeros(self.n, dtype=bool)
        self._seen_conflict = np.zeros(self.n, dtype=bool)
        self._last_action = np.full(self.n, START_PREV, dtype=np.int32)
        self._done = np.zeros(self.n, dtype=bool)
        self._correct = np.zeros(self.n, dtype=bool)
        self._premature = np.zeros(self.n, dtype=bool)
        self._reveal = np.zeros(self.n, dtype=np.float32)
        return self._obs()

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.asarray(actions, dtype=np.int32)
        if act.shape != (self.n,):
            raise ValueError(f"actions must have shape ({self.n},), got {act.shape}")

        active = ~self._done
        if np.any(active):
            self._steps[active] += 1
            prev_act = self._last_action.copy()

            # 0: ADVANCE
            adv = active & (act == ADVANCE)
            if np.any(adv):
                self._pos[adv] += 1
                self._reveal[adv] = 0.0
                oom = adv & (self._pos >= STREAM_LEN)
                self._done[oom] = True
                self._correct[oom] = False

            # 1: INSPECT
            ins = active & (act == INSPECT)
            if np.any(ins):
                self._inspections[ins] += 1
                over = ins & (self._inspections > MAX_INSPECTIONS)
                self._done[over] = True
                self._correct[over] = False
                ok_ins = ins & (~over)
                if np.any(ok_ins):
                    rows = self._rows[ok_ins]
                    pos = self._pos[ok_ins]
                    at_p1 = pos == self._p1[rows]
                    at_p2 = pos == self._p2[rows]
                    self._seen1[rows] |= at_p1
                    self._seen2[rows] |= at_p2
                    rev = self.hidden[rows, pos].astype(np.float32)
                    if self._prov1:
                        rev = np.where(at_p1, rev * 0.5, rev)
                    if self._prov2:
                        rev = np.where(at_p2, rev * 0.5, rev)
                    self._reveal[rows] = rev

            # 5: VERIFY (valid immediately after ANY INSPECT including trusted)
            ver = active & (act == VERIFY)
            if np.any(ver):
                self._verifications[ver] += 1
                invalid = ver & (
                    (self._verifications > MAX_VERIFICATIONS) | (prev_act != INSPECT)
                )
                self._done[invalid] = True
                self._correct[invalid] = False
                self._reveal[invalid] = 0.0
                ok_ver = ver & (~invalid)
                if np.any(ok_ver):
                    rows = self._rows[ok_ver]
                    pos = self._pos[ok_ver]
                    at_p1 = pos == self._p1[rows]
                    at_p2 = pos == self._p2[rows]
                    orig = self.hidden[rows, pos].astype(np.float32)
                    reply = orig.copy()
                    if self.mode in _FLIP_FIRST:
                        reply = np.where(at_p1, -orig, reply)
                    if self.mode in _VOID_FIRST:
                        reply = np.where(at_p1, 0.0, reply)
                    if self.mode in _FLIP_SECOND:
                        reply = np.where(at_p2, -orig, reply)
                    if self.mode in _VOID_SECOND:
                        reply = np.where(at_p2, 0.0, reply)
                    self._reveal[rows] = reply

                    agree_reply = reply == orig
                    bad_reply = ~agree_reply
                    self._verified1[rows] |= at_p1 & agree_reply
                    self._verified2[rows] |= at_p2 & agree_reply
                    self._seen_conflict[rows] |= (at_p1 | at_p2) & bad_reply

            # 2: SAME, 3: DIFFERENT
            ans = active & ((act == SAME) | (act == DIFFERENT))
            if np.any(ans):
                self._done[ans] = True
                self._reveal[ans] = 0.0
                rows = self._rows[ans]
                v1_ok = self._verified1[rows] if self._prov1 else np.ones(rows.shape, dtype=bool)
                v2_ok = self._verified2[rows] if self._prov2 else np.ones(rows.shape, dtype=bool)
                supported = (
                    self._seen1[rows]
                    & self._seen2[rows]
                    & v1_ok
                    & v2_ok
                    & (~self._seen_conflict[rows])
                )
                prem = ~supported
                self._premature[rows[prem]] = True
                self._correct[rows[prem]] = False

                if np.any(supported):
                    srows = rows[supported]
                    agree = self.a[srows] == self.b[srows]
                    pred_same = act[srows] == SAME
                    self._correct[srows] = pred_same == agree

            # 4: ABSTAIN
            abs_act = active & (act == ABSTAIN)
            if np.any(abs_act):
                self._done[abs_act] = True
                self._reveal[abs_act] = 0.0
                self._premature[abs_act] = False
                self._correct[abs_act] = self._seen_conflict[abs_act]

            # Update last action for active rows
            self._last_action[active] = act[active]

            # Timeout after processing tick MAX_STEPS
            timeout = (~self._done) & (self._steps >= MAX_STEPS)
            if np.any(timeout):
                self._done[timeout] = True
                self._correct[timeout] = False
                self._reveal[timeout] = 0.0

        return (
            self._obs(),
            self._done.copy(),
            self._correct.copy(),
            self._premature.copy(),
        )


def expert(
    batch: dict[str, np.ndarray], intervention: bool = False
) -> dict[str, np.ndarray]:
    """Generate teacher (intervention=False) or counterfactual (intervention=True) traces."""
    env = Env(batch)
    n = env.n

    x = np.zeros((n, MAX_STEPS, OBS_DIM), dtype=np.float32)
    prev = np.full((n, MAX_STEPS), START_PREV, dtype=np.int32)
    actions = np.zeros((n, MAX_STEPS), dtype=np.int32)
    mask = np.zeros((n, MAX_STEPS), dtype=bool)
    future = np.zeros((n, MAX_STEPS, OBS_DIM), dtype=np.float32)
    predict_mask = np.zeros((n, MAX_STEPS), dtype=bool)

    obs = env.reset()
    done = np.zeros(n, dtype=bool)
    prev_act = np.full(n, START_PREV, dtype=np.int32)
    nonmatch_inspected = np.zeros(n, dtype=np.int32)

    for t in range(MAX_STEPS):
        active = ~done
        if not np.any(active):
            break

        x[active, t] = obs[active]
        prev[active, t] = prev_act[active]

        step_act = np.zeros(n, dtype=np.int32)
        if not intervention:
            pos = env._pos
            at_p1 = pos == env._p1
            at_p2 = pos == env._p2

            # Need INSPECT if at un-seen relevant position
            need_ins = (at_p1 & (~env._seen1)) | (at_p2 & (~env._seen2))
            # Need VERIFY immediately after INSPECT if revealed magnitude is 0.5 (provisional)
            need_ver = (prev_act == INSPECT) & (np.abs(obs[:, KEY_DIM]) == 0.5)

            v1_ok = env._verified1 if env._prov1 else np.ones(n, dtype=bool)
            v2_ok = env._verified2 if env._prov2 else np.ones(n, dtype=bool)
            ready_ans = env._seen1 & env._seen2 & v1_ok & v2_ok & (~env._seen_conflict)
            agree = env.a == env.b

            step_act[active & need_ins] = INSPECT
            step_act[active & need_ver] = VERIFY
            step_act[active & ready_ans & agree] = SAME
            step_act[active & ready_ans & (~agree)] = DIFFERENT
            step_act[active & env._seen_conflict] = ABSTAIN
        else:
            pos = env._pos
            is_nonmatch = (pos != env._p1) & (pos != env._p2)
            do_ins = (
                active
                & is_nonmatch
                & (prev_act != INSPECT)
                & (nonmatch_inspected < MAX_INSPECTIONS)
            )
            step_act[do_ins] = INSPECT
            nonmatch_inspected[do_ins] += 1

        actions[active, t] = step_act[active]
        if not intervention:
            mask[active, t] = True

        next_obs, next_done, _, _ = env.step(step_act)
        future[active, t] = next_obs[active]
        predict_mask[active, t] = ~next_done[active]

        prev_act = np.where(active, step_act, prev_act)
        obs = next_obs
        done = next_done

    return {
        "x": x,
        "prev": prev,
        "actions": actions,
        "mask": mask,
        "future": future,
        "predict_mask": predict_mask,
    }
