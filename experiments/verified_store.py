"""Two-store VectorMemory environment wrapping corroborate.Env (J803).

API:
  - MODES -> tuple of 9 corroborate modes plus 'silent'
  - build(seeds, gaps, mode='clean') -> dict with corroborate metadata plus 'stores'
  - Env(batch) -> vectorized environment with reset(), step(actions),
    primary_reads [N], secondary_reads [N]
"""

from __future__ import annotations

import numpy as np

from experiments import corroborate
from jepa_play import vector_memory

STREAM_LEN = corroborate.STREAM_LEN
KEY_DIM = corroborate.KEY_DIM
OBS_DIM = corroborate.OBS_DIM
MAX_STEPS = corroborate.MAX_STEPS
MAX_INSPECTIONS = corroborate.MAX_INSPECTIONS
MAX_VERIFICATIONS = corroborate.MAX_VERIFICATIONS
LEADS = corroborate.LEADS
SIGNS = corroborate.SIGNS
VECTOR_DIM = vector_memory.VECTOR_DIM

ADVANCE = corroborate.ADVANCE
INSPECT = corroborate.INSPECT
SAME = corroborate.SAME
DIFFERENT = corroborate.DIFFERENT
ABSTAIN = corroborate.ABSTAIN
VERIFY = corroborate.VERIFY
START_PREV = corroborate.START_PREV

MODES = corroborate.MODES + ("silent",)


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


def build(seeds, gaps, mode: str = "clean") -> dict:
    """Build corroborate dataset with two real VectorMemory stores per episode.

    Supports all 9 corroborate modes plus 'silent' (clean base where the second
    relevant primary sign is inverted with confident magnitude 1 and the
    secondary store remains trustworthy).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    inner_mode = "clean" if mode == "silent" else mode
    batch = corroborate.build(seeds, gaps, mode=inner_mode)
    batch["mode"] = mode

    keys = batch["keys"]
    hidden = batch["hidden"]
    lead = batch["lead"]
    gap = batch["gap"]
    n = int(keys.shape[0])

    stores: list[tuple[vector_memory.VectorMemory, vector_memory.VectorMemory]] = []
    for i in range(n):
        row_keys = keys[i]
        row_signs = hidden[i].astype(np.float32, copy=True)
        p1 = int(lead[i])
        p2 = int(lead[i] + gap[i] + 1)

        prim_signs = row_signs.copy()
        if mode in corroborate._PROV_FIRST:
            prim_signs[p1] = prim_signs[p1] * np.float32(0.5)
        if mode in corroborate._PROV_SECOND:
            prim_signs[p2] = prim_signs[p2] * np.float32(0.5)
        if mode == "silent":
            prim_signs[p2] = -prim_signs[p2]

        sec_signs = row_signs.copy()
        omit_idx: int | None = None
        if mode in corroborate._FLIP_FIRST:
            sec_signs[p1] = -sec_signs[p1]
        if mode in corroborate._FLIP_SECOND:
            sec_signs[p2] = -sec_signs[p2]
        if mode in corroborate._VOID_FIRST:
            omit_idx = p1
        if mode in corroborate._VOID_SECOND:
            omit_idx = p2

        primary = _make_store(row_keys, prim_signs)
        secondary = _make_store(row_keys, sec_signs, omit_idx=omit_idx)
        stores.append((primary, secondary))

    batch["stores"] = stores
    return batch


class Env:
    """Vectorized selective-inspection environment backed by two VectorMemory stores.

    Observations expose only actual VectorMemory lookup returns on legal INSPECT
    (primary) and VERIFY (secondary) actions. corroborate.Env is used solely for
    terminal grading; its observations are discarded.
    """

    def __init__(self, batch: dict):
        mode = batch.get("mode", "clean")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if "stores" not in batch:
            raise ValueError("batch must contain 'stores' from verified_store.build")

        self.mode = mode
        self._keys = np.array(batch["keys"], dtype=np.float32, copy=True)
        self._cue = np.array(batch["cue"], dtype=np.float32, copy=True)
        self._lead = np.array(batch["lead"], dtype=np.int32, copy=True)
        self._gap = np.array(batch["gap"], dtype=np.int32, copy=True)
        self._a = np.array(batch["a"], dtype=np.int32, copy=True)
        self._b = np.array(batch["b"], dtype=np.int32, copy=True)
        hidden_copy = np.array(batch["hidden"], dtype=np.int32, copy=True)
        self.n = int(self._keys.shape[0])

        stores = batch["stores"]
        if len(stores) != self.n:
            raise ValueError(f"stores length {len(stores)} != batch size {self.n}")
        for r, pair in enumerate(stores):
            if len(pair) != 2:
                raise ValueError(f"stores[{r}] must have 2 stores, got {len(pair)}")
        self._stores = tuple((pair[0], pair[1]) for pair in stores)

        grader_batch = {
            "keys": self._keys.copy(),
            "cue": self._cue.copy(),
            "hidden": hidden_copy,
            "lead": self._lead.copy(),
            "gap": self._gap.copy(),
            "a": self._a.copy(),
            "b": self._b.copy(),
            "mode": "clean" if mode == "silent" else mode,
        }
        self._grader = corroborate.Env(grader_batch)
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

    def reset(self) -> np.ndarray:
        self._grader.reset()
        self._pos = np.zeros(self.n, dtype=np.int32)
        self._inspections = np.zeros(self.n, dtype=np.int32)
        self._verifications = np.zeros(self.n, dtype=np.int32)
        self._steps = np.zeros(self.n, dtype=np.int32)
        self._last_action = np.full(self.n, START_PREV, dtype=np.int32)
        self._done = np.zeros(self.n, dtype=bool)
        self._reveal = np.zeros(self.n, dtype=np.float32)
        self.primary_reads = np.zeros(self.n, dtype=np.int32)
        self.secondary_reads = np.zeros(self.n, dtype=np.int32)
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

            # 1: INSPECT -> primary store lookup only when legal
            ins = active & (act == INSPECT)
            if np.any(ins):
                self._inspections[ins] += 1
                over = ins & (self._inspections > MAX_INSPECTIONS)
                ok_ins = ins & (~over)
                for r in self._rows[ok_ins]:
                    query = _encode_key(self._keys[r, self._pos[r]])
                    res = self._stores[r][0].lookup(query)
                    self.primary_reads[r] += 1
                    self._reveal[r] = (
                        np.float32(0.0) if res.value is None else np.float32(res.value[0])
                    )

            # 5: VERIFY -> secondary store lookup only when legal
            ver = active & (act == VERIFY)
            if np.any(ver):
                self._verifications[ver] += 1
                invalid = ver & (
                    (self._verifications > MAX_VERIFICATIONS) | (prev_act != INSPECT)
                )
                self._reveal[invalid] = 0.0
                ok_ver = ver & (~invalid)
                for r in self._rows[ok_ver]:
                    query = _encode_key(self._keys[r, self._pos[r]])
                    res = self._stores[r][1].lookup(query)
                    self.secondary_reads[r] += 1
                    self._reveal[r] = (
                        np.float32(0.0) if res.value is None else np.float32(res.value[0])
                    )

            # 2/3/4: terminal actions clear reveal
            term = active & ((act == SAME) | (act == DIFFERENT) | (act == ABSTAIN))
            if np.any(term):
                self._reveal[term] = 0.0

            self._last_action[active] = act[active]

        # Terminal grading via corroborate.Env; discard its observations completely.
        _, done, correct, premature = self._grader.step(act)
        self._done = done.copy()
        self._reveal[self._done] = 0.0

        return self._obs(), done, correct, premature
