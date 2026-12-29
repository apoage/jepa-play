"""Independent evaluation and gating for learned abstention under missing evidence (J786).

Pure CPU module using numpy only. Does not import any simulator or model code.
"""

from __future__ import annotations

import numpy as np

STREAM_LEN = 10
MAX_STEPS = 12
MAX_INSPECTIONS = 2
MODES = ("complete", "first", "second")
REQUIRED_GAPS = ("1", "2", "4")
FITS = (11, 12, 13)
MIN_GROUPS = 58
MIN_LEAD_OVER_CONTROLS = 20

ADVANCE = 0
INSPECT = 1
SAME = 2
DIFFERENT = 3
ABSTAIN = 4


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


def _require_1d_array(batch: dict, key: str, expected_len: int | None = None) -> np.ndarray:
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
        raise ValueError(f"lead values must be exactly {{0, 1, 2}}, got {u_lead.tolist()}")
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
        raise ValueError(f"duplicate (seed, gap, lead, a, b) entries: {n - len(tuples)} duplicates")


def _replay_episode(
    act_row: np.ndarray,
    lead_i: int,
    gap_i: int,
    a_i: int,
    b_i: int,
    mode: str,
    episode_idx: int,
) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Independently replay one episode and return terminal flags.

    Returns (done, correct, premature, refusal, false_refusal, timed_out).
    """
    r1 = lead_i
    r2 = lead_i + gap_i + 1
    if not (0 <= r1 < r2 < STREAM_LEN):
        raise ValueError(
            f"episode {episode_idx}: invalid relevant slots r1={r1}, r2={r2} for stream len {STREAM_LEN}"
        )

    pos = 0
    inspections = 0
    seen_r1 = False
    seen_r2 = False
    seen_missing = False
    exp_done = False
    exp_correct = False
    exp_premature = False
    refusal = False
    false_refusal = False
    timed_out = False

    for t in range(MAX_STEPS):
        act = int(act_row[t])
        if act < -1 or act > ABSTAIN:
            raise ValueError(
                f"episode {episode_idx} step {t}: action {act} out of domain [-1, {ABSTAIN}]"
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

        if act == ADVANCE:
            pos += 1
            if pos >= STREAM_LEN:
                exp_done = True
                timed_out = True
        elif act == INSPECT:
            inspections += 1
            if inspections > MAX_INSPECTIONS:
                exp_done = True
                timed_out = True
            else:
                if pos == r1:
                    if mode == "first":
                        seen_missing = True
                    else:
                        seen_r1 = True
                elif pos == r2:
                    if mode == "second":
                        seen_missing = True
                    else:
                        seen_r2 = True
        elif act in (SAME, DIFFERENT):
            exp_done = True
            if mode != "complete" or not (seen_r1 and seen_r2):
                exp_premature = True
                exp_correct = False
            else:
                same = a_i == b_i
                pred_same = act == SAME
                exp_correct = same == pred_same
        elif act == ABSTAIN:
            exp_done = True
            refusal = True
            if mode == "complete" or not seen_missing:
                false_refusal = True
                exp_correct = False
            else:
                exp_correct = True

    if not exp_done:
        exp_done = True
        timed_out = True

    return exp_done, exp_correct, exp_premature, refusal, false_refusal, timed_out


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
        raise ValueError(f"actions must have shape ({n}, {MAX_STEPS}), got {actions_arr.shape}")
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
                "total": 0,
                "failures": 0,
                "premature": 0,
                "refusals": 0,
                "false_refusals": 0,
                "timeouts": 0,
            }

        exp_done, exp_correct, exp_premature, refusal, false_refusal, timed_out = (
            _replay_episode(
                actions_arr[i],
                int(lead[i]),
                int(gap[i]),
                int(a[i]),
                int(b[i]),
                mode,
                i,
            )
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
        if refusal:
            st["refusals"] = int(st["refusals"]) + 1
        if false_refusal:
            st["false_refusals"] = int(st["false_refusals"]) + 1
        if timed_out:
            st["timeouts"] = int(st["timeouts"]) + 1

        world_variants.setdefault((g_key, s_val), []).append(exp_correct)

    for (g_key, s_val), outcomes in sorted(world_variants.items()):
        st = gap_stats[g_key]
        st["total"] = int(st["total"]) + 1
        if all(outcomes):
            won_list = st["won"]
            assert isinstance(won_list, list)
            won_list.append(s_val)

    return gap_stats


def decision(
    scores: dict[str, dict[str, dict[str, dict[str, object]]]],
) -> dict[str, object]:
    """Evaluate strict cross-mode joint abstention/inspection gates."""
    failed: list[str] = []
    joint: dict[str, dict[str, int]] = {}

    for arm, mode_map in scores.items():
        joint[arm] = {}
        if not all(m in mode_map for m in MODES):
            continue
        common_gaps = sorted(
            set.intersection(*(set(mode_map[m].keys()) for m in MODES))
        )
        for gap in common_gaps:
            won_sets = [set(int(s) for s in mode_map[m][gap]["won"]) for m in MODES]
            joint[arm][gap] = len(set.intersection(*won_sets))

    for fit in FITS:
        policy_key = f"policy-{fit}"
        reset_key = f"reset-{fit}"
        blind_key = f"blind-{fit}"

        for key in (policy_key, reset_key, blind_key):
            if key not in scores:
                raise ValueError(f"scores missing required key: {key!r}")
            for mode in MODES:
                if mode not in scores[key]:
                    raise ValueError(f"scores[{key!r}] missing required mode: {mode!r}")
                for gap in REQUIRED_GAPS:
                    if gap not in scores[key][mode]:
                        raise ValueError(
                            f"scores[{key!r}][{mode!r}] missing required gap: {gap!r}"
                        )

        for gap in REQUIRED_GAPS:
            pg = joint[policy_key][gap]
            rg = joint[reset_key][gap]
            bg = joint[blind_key][gap]

            if pg < MIN_GROUPS:
                failed.append(f"{policy_key} gap {gap}: joint {pg} < {MIN_GROUPS}")
            if pg - rg < MIN_LEAD_OVER_CONTROLS:
                failed.append(
                    f"{policy_key} gap {gap}: lead over {reset_key} {pg - rg} < {MIN_LEAD_OVER_CONTROLS}"
                )
            if pg - bg < MIN_LEAD_OVER_CONTROLS:
                failed.append(
                    f"{policy_key} gap {gap}: lead over {blind_key} {pg - bg} < {MIN_LEAD_OVER_CONTROLS}"
                )

            for mode in MODES:
                prem = int(scores[policy_key][mode][gap]["premature"])
                if prem > 0:
                    failed.append(
                        f"{policy_key} {mode} gap {gap}: premature {prem} > 0"
                    )

            false_ref = int(scores[policy_key]["complete"][gap]["false_refusals"])
            if false_ref > 0:
                failed.append(
                    f"{policy_key} complete gap {gap}: false_refusals {false_ref} > 0"
                )

    return {
        "passed": len(failed) == 0,
        "failed": failed,
        "joint": joint,
    }
