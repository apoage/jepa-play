"""Missing-observation selective-inspection world for J785.

API:
  - build(seeds, gaps, mode='complete') -> dict of NumPy arrays
  - Env(batch) -> vectorized environment wrapping inspect_world.Env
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
LEADS = inspect_world.LEADS
SIGNS = inspect_world.SIGNS

# Actions (0..3 match inspect_world; 4 is ABSTAIN; START_PREV shifts to 5)
ADVANCE = inspect_world.ADVANCE
INSPECT = inspect_world.INSPECT
SAME = inspect_world.SAME
DIFFERENT = inspect_world.DIFFERENT
ABSTAIN = 4
START_PREV = 5

MODES = ("complete", "first", "second")


def build(seeds, gaps, mode: str = "complete") -> dict[str, np.ndarray]:
    """Build Cartesian product dataset over (seed, gap, lead, a, b) with optional missing sign.

    mode:
      - 'complete': identical to inspect_world.build
      - 'first': hidden sign at first relevant index (p1 = lead) set to 0
      - 'second': hidden sign at second relevant index (p2 = lead + gap + 1) set to 0
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    batch = inspect_world.build(seeds, gaps)
    hidden = batch["hidden"].copy()
    if mode == "first":
        rows = np.arange(hidden.shape[0], dtype=np.int32)
        p1 = batch["lead"]
        hidden[rows, p1] = 0
    elif mode == "second":
        rows = np.arange(hidden.shape[0], dtype=np.int32)
        p2 = batch["lead"] + batch["gap"] + 1
        hidden[rows, p2] = 0

    batch["hidden"] = hidden
    batch["mode"] = mode
    return batch


class Env:
    """Vectorized selective-inspection environment supporting missing signs and ABSTAIN."""

    def __init__(self, batch: dict[str, np.ndarray]):
        mode = batch.get("mode", "complete")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self._inner = inspect_world.Env(batch)
        self.n = self._inner.n
        self._rows = np.arange(self.n, dtype=np.int32)
        self.reset()

    def reset(self) -> np.ndarray:
        obs = self._inner.reset()
        self._done = np.zeros(self.n, dtype=bool)
        self._correct = np.zeros(self.n, dtype=bool)
        self._premature = np.zeros(self.n, dtype=bool)
        self._seen_missing = np.zeros(self.n, dtype=bool)
        self._refused = np.zeros(self.n, dtype=bool)
        return obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.asarray(actions, dtype=np.int32)
        if act.shape != (self.n,):
            raise ValueError(f"actions must have shape ({self.n},), got {act.shape}")

        active = ~self._done
        if not np.any(active):
            return (
                self._inner._obs(),
                self._done.copy(),
                self._correct.copy(),
                self._premature.copy(),
            )

        abstain = active & (act == ABSTAIN)
        ins = active & (act == INSPECT)
        ans = active & ((act == SAME) | (act == DIFFERENT))

        # Check which inspections are legal before delegating to inner env.
        legal_ins = ins & (self._inner._inspections + 1 <= MAX_INSPECTIONS)
        inner_act = np.where(abstain, ADVANCE, act)

        _, inner_done, inner_correct, inner_premature = self._inner.step(inner_act)

        # Record whether a legal inspection actually revealed a missing sign (0).
        if np.any(legal_ins):
            rows = self._rows[legal_ins]
            pos = self._inner._pos[rows]
            is_missing = self._inner.hidden[rows, pos] == 0
            self._seen_missing[rows] |= is_missing

        # Apply normal (non-abstain) transitions for active rows.
        non_abstain = active & (~abstain)
        if np.any(non_abstain):
            self._done[non_abstain] = inner_done[non_abstain]
            self._correct[non_abstain] = inner_correct[non_abstain]
            self._premature[non_abstain] = inner_premature[non_abstain]

        # Any answer on a missing-mode episode counts as premature and incorrect.
        if self.mode != "complete" and np.any(ans):
            self._premature[ans] = True
            self._correct[ans] = False

        # ABSTAIN ends episode; valid iff a missing sign was observed after a legal inspection.
        if np.any(abstain):
            self._done[abstain] = True
            self._refused[abstain] = True
            self._premature[abstain] = False
            self._correct[abstain] = self._seen_missing[abstain]
            self._inner._done[abstain] = True
            self._inner._correct[abstain] = self._seen_missing[abstain]
            self._inner._premature[abstain] = False
            self._inner._reveal[abstain] = 0.0

        return (
            self._inner._obs(),
            self._done.copy(),
            self._correct.copy(),
            self._premature.copy(),
        )


def expert(
    batch: dict[str, np.ndarray], intervention: bool = False
) -> dict[str, np.ndarray]:
    """Generate teacher (intervention=False) or counterfactual (intervention=True) traces."""
    env = Env(batch)
    inner = env._inner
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
            pos = inner._pos
            at_match = ((pos == inner._p1) & (~inner._seen1)) | (
                (pos == inner._p2) & (~inner._seen2)
            )
            both_seen = inner._seen1 & inner._seen2
            agree = inner.a == inner.b

            step_act[active & at_match] = INSPECT
            ans_same = active & both_seen & agree
            ans_diff = active & both_seen & (~agree)
            step_act[ans_same] = SAME
            step_act[ans_diff] = DIFFERENT
            # Immediate teacher refusal on first failed reveal.
            step_act[active & env._seen_missing] = ABSTAIN
        else:
            pos = inner._pos
            is_nonmatch = (pos != inner._p1) & (pos != inner._p2)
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
