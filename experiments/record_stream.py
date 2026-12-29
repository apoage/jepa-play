"""Run a frozen history controller on a stream of arbitrarily named events (J851)."""

from __future__ import annotations

import hashlib
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np

from experiments.inspect_core import step
from jepa_play.vector_memory import VECTOR_DIM, VectorMemory

ADVANCE = 0
INSPECT = 1
SAME = 2
DIFFERENT = 3
REFUSE = 4
VERIFY = 5
TERMINAL_ACTIONS = (SAME, DIFFERENT, REFUSE)
NUM_ACTIONS = 6
START_PREV = 6

KEY_DIM = VECTOR_DIM - 1  # 31
MAX_ROWS = 10
MAX_BODY_TICKS = 12
MAX_READS_PER_MEMORY = 2
VALID_SIGNS = (-1, 1)
NUM_REPORTS = 4
VALID_MODES = ("hard", "authored", "all")


def encode_name(text: str) -> np.ndarray:
    """Map a UTF-8 string to a deterministic 31D FP32 unit vector."""
    if not isinstance(text, str) or len(text) == 0:
        raise ValueError("event name and cue must be non-empty strings")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    vec = np.random.default_rng(seed).normal(size=KEY_DIM)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("encoded vector norm is invalid")
    return (vec / norm).astype(np.float32)


def _validate_sign(val: object, label: str, *, allow_none: bool = False) -> int | None:
    if val is None and allow_none:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{label} must be an integer in {VALID_SIGNS}" + (" or None" if allow_none else ""))
    ival = int(val)
    if ival not in VALID_SIGNS:
        raise ValueError(f"{label} must be in {VALID_SIGNS}, got {ival}")
    return ival


def _validate_reports(reports: Any) -> list[tuple[np.ndarray, int]]:
    if not isinstance(reports, list) or len(reports) != NUM_REPORTS:
        raise ValueError(f"reports must be a list of length {NUM_REPORTS}")
    parsed: list[tuple[np.ndarray, int]] = []
    for i, item in enumerate(reports):
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(f"reports[{i}] must be a 2-tuple (name, sign)")
        name, sign = item
        parsed.append((encode_name(name), _validate_sign(sign, f"reports[{i}][1]")))  # type: ignore[arg-type]
    return parsed


def _validate_rows(rows: Any) -> tuple[list[np.ndarray], list[tuple[int, int | None]]]:
    if not isinstance(rows, list) or not (1 <= len(rows) <= MAX_ROWS):
        raise ValueError(f"rows must be a list of 1..{MAX_ROWS} tuples")

    name_vecs: list[np.ndarray] = []
    parsed_rows: list[tuple[int, int | None]] = []
    for i, item in enumerate(rows):
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError(f"rows[{i}] must be a 3-tuple (name, primary, secondary)")
        name, primary, secondary = item
        name_vecs.append(encode_name(name))
        p_sign = _validate_sign(primary, f"rows[{i}][1]")
        s_sign = _validate_sign(secondary, f"rows[{i}][2]", allow_none=True)
        parsed_rows.append((p_sign, s_sign))  # type: ignore[arg-type]
    return name_vecs, parsed_rows


def _validate_common(
    params: dict[str, Any],
    cue: str,
    rows: list[tuple[str, int, int | None]],
    emit: Callable[..., Any] | None,
    reset: bool,
) -> tuple[np.ndarray, list[np.ndarray], list[tuple[int, int | None]]]:
    if not isinstance(params, dict) or "gru_w_hh" not in params:
        raise ValueError("params must be a parameter dict containing 'gru_w_hh'")
    if not isinstance(reset, bool):
        raise TypeError("reset must be a bool")
    if emit is not None and not callable(emit):
        raise TypeError("emit must be callable or None")
    cue_vec = encode_name(cue)
    name_vecs, parsed_rows = _validate_rows(rows)
    return cue_vec, name_vecs, parsed_rows


def _validate_inputs(
    params: dict[str, Any],
    cue: str,
    history: tuple[int, int],
    rows: list[tuple[str, int, int | None]],
    emit: Callable[..., Any] | None,
    reset: bool,
) -> tuple[np.ndarray, list[np.ndarray], tuple[int, int], list[tuple[int, int | None]]]:
    cue_vec, name_vecs, parsed_rows = _validate_common(params, cue, rows, emit, reset)

    if not isinstance(history, tuple) or len(history) != 2:
        raise ValueError("history must be a tuple of length 2")
    h_signs = (
        _validate_sign(history[0], "history[0]"),
        _validate_sign(history[1], "history[1]"),
    )

    return cue_vec, name_vecs, h_signs, parsed_rows  # type: ignore[return-value]


def _one_hot_key(row_index: int) -> np.ndarray:
    key = np.zeros((VECTOR_DIM,), dtype=np.float32)
    key[row_index] = np.float32(1.0)
    return key


def _build_memories(
    parsed_rows: list[tuple[int, int | None]],
) -> tuple[VectorMemory, VectorMemory | None]:
    n = len(parsed_rows)
    p_keys = np.zeros((n, VECTOR_DIM), dtype=np.float32)
    p_vals = np.zeros((n, VECTOR_DIM), dtype=np.float32)
    s_keys_list: list[np.ndarray] = []
    s_vals_list: list[np.ndarray] = []

    for i, (primary, secondary) in enumerate(parsed_rows):
        k = _one_hot_key(i)
        p_keys[i] = k
        p_vals[i, 0] = np.float32(primary)
        if secondary is not None:
            s_keys_list.append(k)
            sv = np.zeros((VECTOR_DIM,), dtype=np.float32)
            sv[0] = np.float32(secondary)
            s_vals_list.append(sv)

    primary_mem = VectorMemory(p_keys, p_vals)
    if s_keys_list:
        secondary_mem: VectorMemory | None = VectorMemory(
            np.stack(s_keys_list, axis=0).astype(np.float32),
            np.stack(s_vals_list, axis=0).astype(np.float32),
        )
    else:
        secondary_mem = None
    return primary_mem, secondary_mem


def _run_body(
    params: dict[str, Any],
    cue_vec: np.ndarray,
    name_vecs: list[np.ndarray],
    parsed_rows: list[tuple[int, int | None]],
    h: Any,
    prev: int,
    tick: int,
    record: Callable[[int, int, int | None, int | None, Any], None],
    *,
    reset: bool,
    width: int,
) -> None:
    primary_mem, secondary_mem = _build_memories(parsed_rows)
    if reset:
        h = jnp.zeros((1, width), dtype=jnp.float32)

    row_idx = 0
    last_read = 0
    primary_reads = 0
    secondary_reads = 0
    inspected_row: int | None = None

    for _ in range(MAX_BODY_TICKS):
        obs = np.zeros((1, VECTOR_DIM), dtype=np.float32)
        obs[0, :KEY_DIM] = cue_vec * name_vecs[row_idx]
        obs[0, KEY_DIM] = np.float32(last_read)

        h, logits = step(params, h, jnp.asarray(obs, dtype=jnp.float32), jnp.asarray([prev], dtype=jnp.int32))
        action = int(np.argmax(np.asarray(logits[0], dtype=np.float32)))
        prev_action = prev
        prev = action

        if action == ADVANCE:
            record(tick, action, row_idx, None, h)
            tick += 1
            inspected_row = None
            last_read = 0
            if row_idx + 1 >= len(parsed_rows):
                return
            row_idx += 1
            continue

        if action == INSPECT:
            if primary_reads >= MAX_READS_PER_MEMORY:
                record(tick, action, row_idx, None, h)
                return
            res = primary_mem.lookup(_one_hot_key(row_idx))
            primary_reads += 1
            reply = 0 if res.value is None else int(round(float(res.value[0])))
            last_read = reply
            inspected_row = row_idx
            record(tick, action, row_idx, reply, h)
            tick += 1
            continue

        if action == VERIFY:
            if prev_action != INSPECT or inspected_row != row_idx or secondary_reads >= MAX_READS_PER_MEMORY:
                record(tick, action, row_idx, None, h)
                return
            if secondary_mem is None:
                reply = 0
            else:
                res = secondary_mem.lookup(_one_hot_key(row_idx))
                reply = 0 if res.value is None else int(round(float(res.value[0])))
            secondary_reads += 1
            last_read = reply
            inspected_row = None
            record(tick, action, row_idx, reply, h)
            tick += 1
            continue

        if action in TERMINAL_ACTIONS:
            record(tick, action, row_idx, None, h)
            return

        # Any other illegal action index halts with event and no lookup.
        record(tick, action, row_idx, None, h)
        return


def run(
    params: dict[str, Any],
    cue: str,
    history: tuple[int, int],
    rows: list[tuple[str, int, int | None]],
    *,
    emit: Callable[[int, int, int | None, int | None, np.ndarray], Any] | None = None,
    reset: bool = False,
) -> list[tuple[int, int, int | None, int | None]]:
    """Run the frozen controller across a 2-tick history prefix and named event body.

    Returns a list of (tick, action, row_index, reply) tuples.
    """
    cue_vec, name_vecs, h_signs, parsed_rows = _validate_inputs(params, cue, history, rows, emit, reset)

    width = int(params["gru_w_hh"].shape[0])
    h = jnp.zeros((1, width), dtype=jnp.float32)
    prev = START_PREV
    events: list[tuple[int, int, int | None, int | None]] = []
    tick = 0

    def _record(
        t: int,
        action: int,
        row_idx: int | None,
        reply: int | None,
        h_state: Any,
    ) -> None:
        events.append((t, action, row_idx, reply))
        if emit is not None:
            latent = np.asarray(h_state[0], dtype=np.float32)
            emit(t, action, row_idx, reply, latent)

    # Prefix: 2 history sign ticks
    for sign in h_signs:
        obs = np.zeros((1, VECTOR_DIM), dtype=np.float32)
        obs[0, KEY_DIM] = np.float32(sign)
        h, logits = step(params, h, jnp.asarray(obs, dtype=jnp.float32), jnp.asarray([prev], dtype=jnp.int32))
        action = int(np.argmax(np.asarray(logits[0], dtype=np.float32)))
        prev = action
        _record(tick, action, None, sign, h)
        tick += 1
        if action != ADVANCE:
            return events

    _run_body(
        params,
        cue_vec,
        name_vecs,
        parsed_rows,
        h,
        prev,
        tick,
        _record,
        reset=reset,
        width=width,
    )
    return events


def run_keyed(
    params: dict[str, Any],
    gate: dict[str, Any],
    cue: str,
    reports: list[tuple[str, int]],
    rows: list[tuple[str, int, int | None]],
    *,
    emit: Callable[[int, int, int | None, int | None, np.ndarray, bool | None], Any] | None = None,
    reset: bool = False,
    mode: str = "hard",
) -> list[tuple[int, int, int | None, int | None]]:
    """Run the frozen controller with a learned selective write gate on four named reports."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    cue_vec, name_vecs, parsed_rows = _validate_common(params, cue, rows, emit, reset)
    parsed_reports = _validate_reports(reports)

    from experiments import report_gate

    width = int(params["gru_w_hh"].shape[0])
    h = jnp.zeros((1, width), dtype=jnp.float32)
    prev = START_PREV
    events: list[tuple[int, int, int | None, int | None]] = []
    tick = 0

    def _record_prefix(
        t: int,
        action: int,
        row_idx: int | None,
        reply: int | None,
        h_state: Any,
        written: bool,
    ) -> None:
        events.append((t, action, row_idx, reply))
        if emit is not None:
            latent = np.asarray(h_state[0], dtype=np.float32)
            emit(t, action, row_idx, reply, latent, written)

    def _record_body(
        t: int,
        action: int,
        row_idx: int | None,
        reply: int | None,
        h_state: Any,
    ) -> None:
        events.append((t, action, row_idx, reply))
        if emit is not None:
            latent = np.asarray(h_state[0], dtype=np.float32)
            emit(t, action, row_idx, reply, latent, None)

    for key_vec, sign in parsed_reports:
        obs = np.zeros((1, VECTOR_DIM), dtype=np.float32)
        obs[0, :KEY_DIM] = cue_vec * key_vec
        obs[0, KEY_DIM] = np.float32(sign)

        if mode == "hard":
            write = bool(np.asarray(report_gate.logits(gate, jnp.asarray(obs[0], dtype=jnp.float32))) > 0.0)
        elif mode == "authored":
            write = bool(float(np.sum(obs[0, :KEY_DIM])) > 0.5)
        else:  # "all"
            write = True

        sign_obs = np.zeros((1, VECTOR_DIM), dtype=np.float32)
        sign_obs[0, KEY_DIM] = np.float32(sign)
        h_cand, act_logits = step(
            params,
            h,
            jnp.asarray(sign_obs, dtype=jnp.float32),
            jnp.asarray([prev], dtype=jnp.int32),
        )
        action = int(np.argmax(np.asarray(act_logits[0], dtype=np.float32)))

        if write:
            h = h_cand
            prev = action

        _record_prefix(tick, action, None, sign, h, write)
        tick += 1
        if action != ADVANCE:
            return events

    _run_body(
        params,
        cue_vec,
        name_vecs,
        parsed_rows,
        h,
        prev,
        tick,
        _record_body,
        reset=reset,
        width=width,
    )
    return events
