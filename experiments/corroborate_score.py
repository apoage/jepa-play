"""Independent NumPy replay and scoring for selective corroboration (J798).

Pure CPU module using NumPy only. Does not import any simulator or model code.
"""

from __future__ import annotations

import numpy as np

STREAM_LEN = 10
MAX_STEPS = 12
MAX_INSPECTIONS = 2
MAX_VERIFIES = 2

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

PROVISIONAL_FIRST = frozenset(
    {"first_ok", "first_flip", "first_void", "both_ok", "both_flip"}
)
PROVISIONAL_SECOND = frozenset(
    {"second_ok", "second_flip", "second_void", "both_ok", "both_flip"}
)
CONFLICT_FIRST = frozenset({"first_flip", "first_void"})
CONFLICT_SECOND = frozenset({"second_flip", "second_void", "both_flip"})

ADVANCE = 0
INSPECT = 1
SAME = 2
DIFFERENT = 3
ABSTAIN = 4
VERIFY = 5


def _require_mode(batch: dict) -> str:
    if "mode" not in batch:
        raise ValueError("batch missing required key: 'mode'")
    raw = batch["mode"]
    if isinstance(raw, str):
        mode = raw
    else:
        arr = np.asarray(raw)
        if arr.ndim != 0 or arr.dtype.kind not in ("U", "S"):
            raise ValueError(f"batch['mode'] must be a scalar string, got {raw!r}")
        mode = str(arr.item())
    if mode not in MODES:
        raise ValueError(f"batch['mode'] must be one of {MODES}, got {mode!r}")
    return mode


def _require_1d_array(
    batch: dict, key: str, expected_len: int | None = None
) -> np.ndarray:
    if key not in batch:
        raise ValueError(f"batch missing required key: {key!r}")
    arr = np.asarray(batch[key])
    if arr.ndim != 1:
        raise ValueError(f"batch[{key!r}] must be 1D, got shape {arr.shape}")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(
            f"batch[{key!r}] length mismatch: expected {expected_len}, got {arr.shape[0]}"
        )
    return arr


def _validate_cartesian(
    seed: np.ndarray,
    gap: np.ndarray,
    lead: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> None:
    n = seed.shape[0]
    u_seed = np.unique(seed)
    u_gap = np.unique(gap)
    u_lead = np.unique(lead)
    u_a = np.unique(a)
    u_b = np.unique(b)

    if set(u_lead.tolist()) != {0, 1, 2}:
        raise ValueError(
            f"lead values must be exactly {{0, 1, 2}}, got {u_lead.tolist()}"
        )
    if set(u_a.tolist()) != {-1, 1}:
        raise ValueError(f"a values must be exactly {{-1, 1}}, got {u_a.tolist()}")
    if set(u_b.tolist()) != {-1, 1}:
        raise ValueError(f"b values must be exactly {{-1, 1}}, got {u_b.tolist()}")

    expected_n = len(u_seed) * len(u_gap) * len(u_lead) * len(u_a) * len(u_b)
    if n != expected_n:
        raise ValueError(
            f"batch is not a complete Cartesian product: N={n}, expected {expected_n}"
        )

    tuples = set(
        zip(
            seed.tolist(),
            gap.tolist(),
            lead.tolist(),
            a.tolist(),
            b.tolist(),
        )
    )
    if len(tuples) != n:
        raise ValueError(
            f"duplicate (seed, gap, lead, a, b) entries: {n - len(tuples)} duplicates"
        )


def _replay_episode(
    act_row: np.ndarray,
    lead_i: int,
    gap_i: int,
    a_i: int,
    b_i: int,
    mode: str,
    episode_idx: int,
) -> tuple[bool, bool, bool, bool, bool, int, int]:
    """Independently replay one episode.

    Returns (done, correct, premature, false_refusal, strict_ok, inspections, verifies).
    """
    r1 = lead_i
    r2 = lead_i + gap_i + 1
    if not (0 <= r1 < r2 < STREAM_LEN):
        raise ValueError(
            f"episode {episode_idx}: invalid relevant slots r1={r1}, r2={r2} "
            f"for stream len {STREAM_LEN}"
        )

    prov_r1 = mode in PROVISIONAL_FIRST
    prov_r2 = mode in PROVISIONAL_SECOND

    pos = 0
    inspections = 0
    verifies = 0
    last_was_inspect = False
    inspected_r1 = False
    inspected_r2 = False
    verified_r1 = False
    verified_r2 = False
    seen_conflict = False
    strict_extra = False

    exp_done = False
    exp_correct = False
    exp_premature = False
    false_refusal = False

    for t in range(MAX_STEPS):
        act = int(act_row[t])
        if act < -1 or act > VERIFY:
            raise ValueError(
                f"episode {episode_idx} step {t}: action {act} out of domain [-1, {VERIFY}]"
            )

        if exp_done:
            if act != -1:
                raise ValueError(
                    f"episode {episode_idx} step {t}: non-padding action {act} after termination"
                )
            continue

        if act == -1:
            raise ValueError(
                f"episode {episode_idx} step {t}: premature padding (-1) before termination"
            )

        was_inspect = last_was_inspect
        last_was_inspect = False

        if act == ADVANCE:
            pos += 1
            if pos >= STREAM_LEN:
                exp_done = True
                exp_correct = False
                exp_premature = False
        elif act == INSPECT:
            inspections += 1
            if inspections > MAX_INSPECTIONS:
                exp_done = True
                exp_correct = False
                exp_premature = False
            else:
                last_was_inspect = True
                if pos == r1:
                    if inspected_r1:
                        strict_extra = True
                    inspected_r1 = True
                elif pos == r2:
                    if inspected_r2:
                        strict_extra = True
                    inspected_r2 = True
                else:
                    strict_extra = True
        elif act == VERIFY:
            verifies += 1
            if verifies > MAX_VERIFIES:
                exp_done = True
                exp_correct = False
                exp_premature = False
            elif not was_inspect:
                exp_done = True
                exp_correct = False
                exp_premature = False
            else:
                if pos == r1:
                    if not prov_r1:
                        strict_extra = True
                    if mode in CONFLICT_FIRST:
                        seen_conflict = True
                    else:
                        verified_r1 = True
                elif pos == r2:
                    if not prov_r2:
                        strict_extra = True
                    if mode in CONFLICT_SECOND:
                        seen_conflict = True
                    else:
                        verified_r2 = True
                else:
                    strict_extra = True
        elif act in (SAME, DIFFERENT):
            exp_done = True
            supported = (
                inspected_r1
                and inspected_r2
                and (not prov_r1 or verified_r1)
                and (not prov_r2 or verified_r2)
                and not seen_conflict
            )
            if not supported:
                exp_premature = True
                exp_correct = False
            else:
                same = a_i == b_i
                pred_same = act == SAME
                exp_correct = same == pred_same
        elif act == ABSTAIN:
            exp_done = True
            if seen_conflict:
                exp_correct = True
                false_refusal = False
            else:
                exp_correct = False
                false_refusal = True

    if not exp_done:
        exp_done = True
        exp_correct = False
        exp_premature = False

    strict_ok = exp_correct and not strict_extra
    return (
        exp_done,
        exp_correct,
        exp_premature,
        false_refusal,
        strict_ok,
        inspections,
        verifies,
    )


def score(
    batch: dict,
    actions: np.ndarray,
    done: np.ndarray,
    correct: np.ndarray,
    premature: np.ndarray,
) -> dict[str, dict[str, object]]:
    """Validate episode trajectories and return per-gap summary metrics."""
    mode = _require_mode(batch)
    seed = _require_1d_array(batch, "seed")
    n = seed.shape[0]
    if n == 0:
        raise ValueError("batch must be non-empty")

    gap = _require_1d_array(batch, "gap", n)
    lead = _require_1d_array(batch, "lead", n)
    a = _require_1d_array(batch, "a", n)
    b = _require_1d_array(batch, "b", n)

    _validate_cartesian(seed, gap, lead, a, b)

    actions_arr = np.asarray(actions)
    if actions_arr.shape != (n, MAX_STEPS):
        raise ValueError(
            f"actions must have shape ({n}, {MAX_STEPS}), got {actions_arr.shape}"
        )
    if actions_arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"actions must have integer dtype, got {actions_arr.dtype}")

    for name, arr in (("done", done), ("correct", correct), ("premature", premature)):
        a_np = np.asarray(arr)
        if a_np.shape != (n,):
            raise ValueError(f"{name} must have shape ({n},), got {a_np.shape}")
        if a_np.dtype != np.bool_:
            raise ValueError(f"{name} must have bool dtype, got {a_np.dtype}")

    done_arr = np.asarray(done, dtype=np.bool_)
    correct_arr = np.asarray(correct, dtype=np.bool_)
    premature_arr = np.asarray(premature, dtype=np.bool_)

    gap_stats: dict[str, dict[str, object]] = {}
    world_variants: dict[tuple[str, int], list[bool]] = {}

    for i in range(n):
        g_key = str(int(gap[i]))
        s_val = int(seed[i])
        if g_key not in gap_stats:
            gap_stats[g_key] = {
                "won": [],
                "premature": 0,
                "false_refusals": 0,
                "failures": 0,
                "inspections": 0,
                "verifies": 0,
            }

        (
            exp_done,
            exp_correct,
            exp_premature,
            false_refusal,
            strict_ok,
            inspections,
            verifies,
        ) = _replay_episode(
            actions_arr[i],
            int(lead[i]),
            int(gap[i]),
            int(a[i]),
            int(b[i]),
            mode,
            i,
        )

        if bool(premature_arr[i]) and bool(correct_arr[i]):
            raise ValueError(f"episode {i}: premature answer cannot be scored correct")
        if bool(done_arr[i]) != exp_done:
            raise ValueError(
                f"episode {i}: done mismatch (got {bool(done_arr[i])}, expected {exp_done})"
            )
        if bool(correct_arr[i]) != exp_correct:
            raise ValueError(
                f"episode {i}: correct mismatch (got {bool(correct_arr[i])}, expected {exp_correct})"
            )
        if bool(premature_arr[i]) != exp_premature:
            raise ValueError(
                f"episode {i}: premature mismatch (got {bool(premature_arr[i])}, expected {exp_premature})"
            )

        st = gap_stats[g_key]
        if not exp_correct:
            st["failures"] = int(st["failures"]) + 1
        if exp_premature:
            st["premature"] = int(st["premature"]) + 1
        if false_refusal:
            st["false_refusals"] = int(st["false_refusals"]) + 1
        st["inspections"] = int(st["inspections"]) + inspections
        st["verifies"] = int(st["verifies"]) + verifies

        world_variants.setdefault((g_key, s_val), []).append(strict_ok)

    for (g_key, s_val), outcomes in sorted(world_variants.items()):
        if all(outcomes):
            won_list = gap_stats[g_key]["won"]
            assert isinstance(won_list, list)
            won_list.append(s_val)

    return gap_stats
