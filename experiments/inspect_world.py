"""Causal minimal selective-inspection world for J779.

API:
  - build(seeds, gaps) -> dict of NumPy arrays
  - Env(batch) -> vectorized environment with reset() and step(actions)
  - expert(batch, intervention=False) -> dict of teacher/intervention trajectories
"""

from __future__ import annotations

import numpy as np

STREAM_LEN = 10
KEY_DIM = 31
OBS_DIM = KEY_DIM + 1  # 32: cue * key (31) + revealed sign (1)
MAX_STEPS = 12
MAX_INSPECTIONS = 2
LEADS = (0, 1, 2)
SIGNS = (-1, 1)

# Actions
ADVANCE = 0
INSPECT = 1
SAME = 2
DIFFERENT = 3
START_PREV = 4


def _unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim)
    norm = float(np.linalg.norm(v))
    while norm == 0.0:
        v = rng.standard_normal(dim)
        norm = float(np.linalg.norm(v))
    return (v / norm).astype(np.float64)


def _orthogonal_unit_vector(rng: np.random.Generator, ref: np.ndarray) -> np.ndarray:
    dim = ref.shape[0]
    while True:
        v = rng.standard_normal(dim)
        v = v - float(np.dot(v, ref)) * ref
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            return (v / norm).astype(np.float64)


def build(seeds, gaps) -> dict[str, np.ndarray]:
    """Build Cartesian product dataset over (seed, gap, lead, a, b).

    lead is in (0, 1, 2); a, b are each in (-1, +1).
    """
    seeds_list = [int(s) for s in seeds]
    gaps_list = [int(g) for g in gaps]
    for g in gaps_list:
        if g < 0:
            raise ValueError(f"gap must be >= 0, got {g}")
        if max(LEADS) + g + 1 >= STREAM_LEN:
            raise ValueError(
                f"gap={g} with max lead={max(LEADS)} exceeds STREAM_LEN={STREAM_LEN}"
            )

    n = len(seeds_list) * len(gaps_list) * len(LEADS) * len(SIGNS) * len(SIGNS)
    seed_arr = np.empty(n, dtype=np.int32)
    gap_arr = np.empty(n, dtype=np.int32)
    lead_arr = np.empty(n, dtype=np.int32)
    a_arr = np.empty(n, dtype=np.int32)
    b_arr = np.empty(n, dtype=np.int32)
    keys = np.empty((n, STREAM_LEN, KEY_DIM), dtype=np.float32)
    cue = np.empty((n, KEY_DIM), dtype=np.float32)
    hidden = np.empty((n, STREAM_LEN), dtype=np.int32)

    idx = 0
    for s in seeds_list:
        rng = np.random.default_rng(s + 7790000)
        c64 = _unit_vector(rng, KEY_DIM)
        ortho = np.stack(
            [_orthogonal_unit_vector(rng, c64) for _ in range(STREAM_LEN)], axis=0
        )
        d_match = rng.uniform(0.78, 0.92, size=STREAM_LEN)
        d_dist = rng.uniform(-0.35, 0.35, size=STREAM_LEN)
        h_dist = rng.choice(np.array([-1, 1], dtype=np.int32), size=STREAM_LEN)

        c32 = c64.astype(np.float32)
        k_match = (
            d_match[:, None] * c64[None, :]
            + np.sqrt(1.0 - d_match * d_match)[:, None] * ortho
        ).astype(np.float32)
        k_dist = (
            d_dist[:, None] * c64[None, :]
            + np.sqrt(1.0 - d_dist * d_dist)[:, None] * ortho
        ).astype(np.float32)

        for g in gaps_list:
            for lead in LEADS:
                p1 = lead
                p2 = lead + g + 1
                for a in SIGNS:
                    for b in SIGNS:
                        seed_arr[idx] = s
                        gap_arr[idx] = g
                        lead_arr[idx] = lead
                        a_arr[idx] = a
                        b_arr[idx] = b
                        cue[idx] = c32
                        keys[idx] = k_dist
                        keys[idx, p1] = k_match[p1]
                        keys[idx, p2] = k_match[p2]
                        hidden[idx] = h_dist
                        hidden[idx, p1] = a
                        hidden[idx, p2] = b
                        idx += 1

    return {
        "seed": seed_arr,
        "gap": gap_arr,
        "lead": lead_arr,
        "a": a_arr,
        "b": b_arr,
        "keys": keys,
        "cue": cue,
        "hidden": hidden,
    }


class Env:
    """Vectorized selective-inspection environment."""

    def __init__(self, batch: dict[str, np.ndarray]):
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
        self._steps = np.zeros(self.n, dtype=np.int32)
        self._seen1 = np.zeros(self.n, dtype=bool)
        self._seen2 = np.zeros(self.n, dtype=bool)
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
                    self._seen1[rows] |= pos == self._p1[rows]
                    self._seen2[rows] |= pos == self._p2[rows]
                    self._reveal[rows] = self.hidden[rows, pos].astype(np.float32)

            # 2: SAME, 3: DIFFERENT
            ans = active & ((act == SAME) | (act == DIFFERENT))
            if np.any(ans):
                self._done[ans] = True
                both = self._seen1[ans] & self._seen2[ans]
                prem = ans.copy()
                prem[ans] = ~both
                self._premature[prem] = True
                self._correct[prem] = False

                valid_ans = ans.copy()
                valid_ans[ans] = both
                if np.any(valid_ans):
                    agree = self.a[valid_ans] == self.b[valid_ans]
                    pred_same = act[valid_ans] == SAME
                    self._correct[valid_ans] = pred_same == agree

            # >12 actions terminate failure (for rows not already terminated)
            timeout = (~self._done) & (self._steps >= MAX_STEPS)
            if np.any(timeout):
                self._done[timeout] = True
                self._correct[timeout] = False

        return (
            self._obs(),
            self._done.copy(),
            self._correct.copy(),
            self._premature.copy(),
        )


def expert(batch: dict[str, np.ndarray], intervention: bool = False) -> dict[str, np.ndarray]:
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
            at_match = ((pos == env._p1) & (~env._seen1)) | (
                (pos == env._p2) & (~env._seen2)
            )
            both_seen = env._seen1 & env._seen2
            agree = env.a == env.b

            step_act[active & at_match] = INSPECT
            ans_same = active & both_seen & agree
            ans_diff = active & both_seen & (~agree)
            step_act[ans_same] = SAME
            step_act[ans_diff] = DIFFERENT
        else:
            pos = env._pos
            is_nonmatch = (pos != env._p1) & (pos != env._p2)
            do_ins = active & is_nonmatch & (prev_act != INSPECT) & (nonmatch_inspected < MAX_INSPECTIONS)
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
