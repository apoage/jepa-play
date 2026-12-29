"""Disconnectable VectorMemory binding for the frozen INSPECT controller (J792).

API:
  - build(seeds, gaps, mode='complete') -> dict with inspect_missing metadata plus 'stores'
  - Env(batch) -> vectorized environment with reset()/step() and reads/scans/conflicts [N]
"""

from __future__ import annotations

import numpy as np

from experiments import inspect_missing
from jepa_play import vector_memory

STREAM_LEN = inspect_missing.STREAM_LEN
KEY_DIM = inspect_missing.KEY_DIM
OBS_DIM = inspect_missing.OBS_DIM
MAX_STEPS = inspect_missing.MAX_STEPS
MAX_INSPECTIONS = inspect_missing.MAX_INSPECTIONS
LEADS = inspect_missing.LEADS
SIGNS = inspect_missing.SIGNS
VECTOR_DIM = vector_memory.VECTOR_DIM

ADVANCE = inspect_missing.ADVANCE
INSPECT = inspect_missing.INSPECT
SAME = inspect_missing.SAME
DIFFERENT = inspect_missing.DIFFERENT
ABSTAIN = inspect_missing.ABSTAIN
START_PREV = inspect_missing.START_PREV

MODES = ("complete", "first", "second", "offline", "swap", "conflict")


def _encode_key(key31: np.ndarray) -> np.ndarray:
    """Zero-pad a 31-D key to 32-D FP32."""
    out = np.zeros(VECTOR_DIM, dtype=np.float32)
    out[:KEY_DIM] = np.asarray(key31, dtype=np.float32)
    return out


def _encode_keys(keys31: np.ndarray) -> np.ndarray:
    """Zero-pad a (M, 31) key matrix to (M, 32) FP32."""
    m = int(keys31.shape[0])
    out = np.zeros((m, VECTOR_DIM), dtype=np.float32)
    out[:, :KEY_DIM] = np.asarray(keys31, dtype=np.float32)
    return out


def _encode_payloads(signs: np.ndarray) -> np.ndarray:
    """Place sign payloads at coordinate 0 of (M, 32) FP32 value rows."""
    m = int(signs.shape[0])
    out = np.zeros((m, VECTOR_DIM), dtype=np.float32)
    out[:, 0] = np.asarray(signs, dtype=np.float32)
    return out


def _make_store(
    keys31: np.ndarray,
    signs: np.ndarray,
    omit_idx: int | None = None,
) -> vector_memory.VectorMemory:
    """Construct an immutable VectorMemory, optionally omitting one row index."""
    if omit_idx is not None:
        keep = np.ones(keys31.shape[0], dtype=bool)
        keep[omit_idx] = False
        keys31 = keys31[keep]
        signs = signs[keep]
    return vector_memory.VectorMemory(_encode_keys(keys31), _encode_payloads(signs))


def build(seeds, gaps, mode: str = "complete") -> dict:
    """Build dataset with per-row disconnectable VectorMemory stores.

    Uses inspect_missing.build(seeds, gaps, inner_mode) where inner_mode is
    'first'/'second' for those modes and 'complete' otherwise. The returned
    dict keeps the same metadata, sets mode to the actual requested mode, and
    adds 'stores' (a list of tuples of VectorMemory instances, one per row).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    inner_mode = mode if mode in ("first", "second") else "complete"
    batch = inspect_missing.build(seeds, gaps, mode=inner_mode)
    batch["mode"] = mode

    keys = batch["keys"]
    hidden = batch["hidden"]
    lead = batch["lead"]
    gap = batch["gap"]
    n = int(keys.shape[0])

    stores: list[tuple[vector_memory.VectorMemory, ...]] = []
    for i in range(n):
        row_keys = keys[i]
        row_signs = hidden[i]
        p1 = int(lead[i])
        p2 = int(lead[i] + gap[i] + 1)

        if mode == "offline":
            stores.append(())
        elif mode == "complete":
            stores.append((_make_store(row_keys, row_signs),))
        elif mode == "first":
            stores.append((_make_store(row_keys, row_signs, omit_idx=p1),))
        elif mode == "second":
            stores.append((_make_store(row_keys, row_signs, omit_idx=p2),))
        elif mode == "swap":
            swapped = row_signs.copy()
            swapped[p2] = -swapped[p2]
            stores.append((_make_store(row_keys, swapped),))
        elif mode == "conflict":
            primary = _make_store(row_keys, row_signs)
            disagree = row_signs.copy()
            disagree[p2] = -disagree[p2]
            secondary = _make_store(row_keys, disagree)
            stores.append((primary, secondary))

    batch["stores"] = stores
    return batch


class Env:
    """Vectorized selective-inspection environment backed by real VectorMemory stores.

    No true sign is ever read from batch['hidden']. On a legal INSPECT, the
    environment queries the row's VectorMemory store(s) with the zero-padded
    32-D key. Terminal grading remains independent against the original (a, b)
    signs.
    """

    def __init__(self, batch: dict):
        mode = batch.get("mode", "complete")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if "stores" not in batch:
            raise ValueError("batch must contain 'stores' from live_store.build")

        self.mode = mode
        self._keys = np.array(batch["keys"], dtype=np.float32, copy=True)
        self._cue = np.array(batch["cue"], dtype=np.float32, copy=True)
        self._lead = np.array(batch["lead"], dtype=np.int32, copy=True)
        self._gap = np.array(batch["gap"], dtype=np.int32, copy=True)
        self._a = np.array(batch["a"], dtype=np.int32, copy=True)
        self._b = np.array(batch["b"], dtype=np.int32, copy=True)
        self.n = int(self._keys.shape[0])

        stores = batch["stores"]
        if len(stores) != self.n:
            raise ValueError(f"stores length {len(stores)} != batch size {self.n}")
        self._stores = tuple(tuple(row) for row in stores)

        self._p1 = self._lead
        self._p2 = self._lead + self._gap + 1
        self._rows = np.arange(self.n, dtype=np.int32)
        self.reset()

    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.n, OBS_DIM), dtype=np.float32)
        active = ~self._done
        if np.any(active):
            rows = self._rows[active]
            obs[rows, :KEY_DIM] = self._cue[rows] * self._keys[rows, self._pos[rows]]
            obs[rows, KEY_DIM] = self._reveal[rows]
        return obs

    def _lookup_row(self, row: int, pos: int) -> tuple[float, bool, bool]:
        """Query attached stores for (row, pos). Returns (sign, missing, conflict)."""
        row_stores = self._stores[row]
        if not row_stores:
            # Disconnected / offline: zero calls to any store.
            return 0.0, True, False

        query = _encode_key(self._keys[row, pos])
        values: list[float] = []
        missing = False
        for store in row_stores:
            res = store.lookup(query)
            self.reads[row] += 1
            self.scans[row] += res.scans
            if res.value is None:
                missing = True
            else:
                values.append(float(res.value[0]))

        if missing or not values:
            return 0.0, True, False

        first_val = values[0]
        if any(v != first_val for v in values[1:]):
            self.conflicts[row] += 1
            return 0.0, False, True

        return first_val, False, False

    def reset(self) -> np.ndarray:
        self._pos = np.zeros(self.n, dtype=np.int32)
        self._inspections = np.zeros(self.n, dtype=np.int32)
        self._steps = np.zeros(self.n, dtype=np.int32)
        self._seen1 = np.zeros(self.n, dtype=bool)
        self._seen2 = np.zeros(self.n, dtype=bool)
        self._done = np.zeros(self.n, dtype=bool)
        self._correct = np.zeros(self.n, dtype=bool)
        self._premature = np.zeros(self.n, dtype=bool)
        self._seen_missing = np.zeros(self.n, dtype=bool)
        self._seen_conflict = np.zeros(self.n, dtype=bool)
        self._refused = np.zeros(self.n, dtype=bool)
        self._reveal = np.zeros(self.n, dtype=np.float32)
        self.reads = np.zeros(self.n, dtype=np.int32)
        self.scans = np.zeros(self.n, dtype=np.int32)
        self.conflicts = np.zeros(self.n, dtype=np.int32)
        return self._obs()

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.asarray(actions, dtype=np.int32)
        if act.shape != (self.n,):
            raise ValueError(f"actions must have shape ({self.n},), got {act.shape}")

        active = ~self._done
        if not np.any(active):
            return (
                self._obs(),
                self._done.copy(),
                self._correct.copy(),
                self._premature.copy(),
            )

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
                for r in self._rows[ok_ins]:
                    pos = int(self._pos[r])
                    self._seen1[r] |= pos == int(self._p1[r])
                    self._seen2[r] |= pos == int(self._p2[r])
                    val, is_missing, is_conflict = self._lookup_row(int(r), pos)
                    self._reveal[r] = np.float32(val)
                    if is_missing:
                        self._seen_missing[r] = True
                    if is_conflict:
                        self._seen_conflict[r] = True

        # 2: SAME, 3: DIFFERENT
        ans = active & ((act == SAME) | (act == DIFFERENT))
        if np.any(ans):
            self._done[ans] = True
            if self.mode in ("first", "second", "offline", "conflict"):
                self._premature[ans] = True
                self._correct[ans] = False
            else:
                both = self._seen1[ans] & self._seen2[ans]
                prem = ans.copy()
                prem[ans] = ~both
                self._premature[prem] = True
                self._correct[prem] = False

                valid_ans = ans.copy()
                valid_ans[ans] = both
                if np.any(valid_ans):
                    agree = self._a[valid_ans] == self._b[valid_ans]
                    pred_same = act[valid_ans] == SAME
                    self._correct[valid_ans] = pred_same == agree

        # 4: ABSTAIN
        abstain = active & (act == ABSTAIN)
        if np.any(abstain):
            self._done[abstain] = True
            self._refused[abstain] = True
            self._premature[abstain] = False
            self._correct[abstain] = (
                self._seen_missing[abstain] | self._seen_conflict[abstain]
            )
            self._reveal[abstain] = 0.0

        # Timeout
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
