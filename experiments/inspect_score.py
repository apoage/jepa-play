"""Independent evaluation and gating for the J779-J781 inspect task.

Pure CPU module using numpy only. Does not import any simulator or model code.
"""

from __future__ import annotations

import numpy as np

STREAM_LEN = 10
MAX_STEPS = 12
MAX_INSPECTIONS = 2
REQUIRED_GAPS = ("1", "2", "4")
FITS = (11, 12, 13)
MIN_GROUPS = 58
MIN_LEAD_OVER_CONTROLS = 20
MIN_ADVANTAGE_GAP4 = 5
MIN_EFFECTIVE_RANK = 8.0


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
    episode_idx: int,
) -> tuple[bool, bool, bool, int, int, bool]:
    """Independently replay one episode and return terminal flags + counts.

    Returns (done, correct, premature, inspections, moves, timed_out).
    """
    r1 = lead_i
    r2 = lead_i + gap_i + 1
    if not (0 <= r1 < r2 < STREAM_LEN):
        raise ValueError(
            f"episode {episode_idx}: invalid relevant slots r1={r1}, r2={r2} for stream len {STREAM_LEN}"
        )

    pos = 0
    inspections = 0
    moves = 0
    seen_r1 = False
    seen_r2 = False
    exp_done = False
    exp_correct = False
    exp_premature = False
    timed_out = False

    for t in range(MAX_STEPS):
        act = int(act_row[t])
        if act < -1 or act > 3:
            raise ValueError(f"episode {episode_idx} step {t}: action {act} out of domain [-1, 3]")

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

        if act == 0:  # ADVANCE
            moves += 1
            pos += 1
            if pos >= STREAM_LEN:
                exp_done = True
                timed_out = True
        elif act == 1:  # INSPECT
            inspections += 1
            if inspections > MAX_INSPECTIONS:
                exp_done = True
                timed_out = True
            else:
                if pos == r1:
                    seen_r1 = True
                elif pos == r2:
                    seen_r2 = True
        elif act in (2, 3):  # 2=SAME, 3=DIFFERENT
            exp_done = True
            if not (seen_r1 and seen_r2):
                exp_premature = True
                exp_correct = False
            else:
                same = a_i == b_i
                pred_same = act == 2
                exp_correct = same == pred_same

    if not exp_done:
        exp_done = True
        timed_out = True

    return exp_done, exp_correct, exp_premature, inspections, moves, timed_out


def score(
    batch: dict,
    actions: np.ndarray,
    done: np.ndarray,
    correct: np.ndarray,
    premature: np.ndarray,
) -> dict[str, dict[str, int]]:
    """Validate episode trajectories and return per-gap summary metrics."""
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

    # Track per-gap aggregates and per-(gap, seed) variant correctness
    gap_stats: dict[str, dict[str, int]] = {}
    world_variants: dict[tuple[str, int], list[bool]] = {}

    for i in range(n):
        g_key = str(int(gap[i]))
        s_val = int(seed[i])
        if g_key not in gap_stats:
            gap_stats[g_key] = {
                "groups": 0,
                "total": 0,
                "premature": 0,
                "failures": 0,
                "inspections": 0,
                "moves": 0,
                "timeouts": 0,
            }

        exp_done, exp_correct, exp_premature, insp, moves, timed_out = _replay_episode(
            actions_arr[i],
            int(lead[i]),
            int(gap[i]),
            int(a[i]),
            int(b[i]),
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
        if exp_premature:
            st["premature"] += 1
        if not exp_correct:
            st["failures"] += 1
        st["inspections"] += insp
        st["moves"] += moves
        if timed_out:
            st["timeouts"] += 1

        world_variants.setdefault((g_key, s_val), []).append(exp_correct)

    for (g_key, _s_val), outcomes in world_variants.items():
        st = gap_stats[g_key]
        st["total"] += 1
        if all(outcomes):
            st["groups"] += 1

    return gap_stats


def decision(
    scores: dict[str, dict[str, dict[str, int]]],
    ranks: dict[str, tuple[float, float] | list[float]],
) -> dict[str, object]:
    """Evaluate absolute control gates and learned predictive advantage gates."""
    failed: list[str] = []
    advantage_failed: list[str] = []

    if "fixed" not in scores:
        raise ValueError("scores missing required key: 'fixed'")
    fixed = scores["fixed"]

    for fit in FITS:
        jepa_key = f"jepa-{fit}"
        policy_key = f"policy-{fit}"
        shuffled_key = f"shuffled-{fit}"
        reset_key = f"reset-{fit}"

        for key in (jepa_key, policy_key, shuffled_key, reset_key):
            if key not in scores:
                raise ValueError(f"scores missing required key: {key!r}")
        if jepa_key not in ranks:
            raise ValueError(f"ranks missing required key: {jepa_key!r}")

        jepa = scores[jepa_key]
        policy = scores[policy_key]
        shuffled = scores[shuffled_key]
        reset = scores[reset_key]

        # Absolute control gates per gap
        for gap in REQUIRED_GAPS:
            jg = jepa[gap]["groups"]
            jp = jepa[gap]["premature"]
            fg = fixed[gap]["groups"]
            rg = reset[gap]["groups"]

            if jg < MIN_GROUPS:
                failed.append(f"{jepa_key} gap {gap}: groups {jg} < {MIN_GROUPS}")
            if jp > 0:
                failed.append(f"{jepa_key} gap {gap}: premature {jp} > 0")
            if jg - fg < MIN_LEAD_OVER_CONTROLS:
                failed.append(
                    f"{jepa_key} gap {gap}: lead over fixed {jg - fg} < {MIN_LEAD_OVER_CONTROLS}"
                )
            if jg - rg < MIN_LEAD_OVER_CONTROLS:
                failed.append(
                    f"{jepa_key} gap {gap}: lead over {reset_key} {jg - rg} < {MIN_LEAD_OVER_CONTROLS}"
                )

        # Effective rank check
        online_rank, target_rank = ranks[jepa_key]
        if online_rank < MIN_EFFECTIVE_RANK:
            advantage_failed.append(
                f"{jepa_key}: online rank {online_rank} < {MIN_EFFECTIVE_RANK}"
            )
        if target_rank < MIN_EFFECTIVE_RANK:
            advantage_failed.append(
                f"{jepa_key}: target rank {target_rank} < {MIN_EFFECTIVE_RANK}"
            )

        # Advantage over policy and shuffled on gap 4
        j4 = jepa["4"]["groups"]
        p4 = policy["4"]["groups"]
        s4 = shuffled["4"]["groups"]
        if j4 - p4 < MIN_ADVANTAGE_GAP4:
            advantage_failed.append(
                f"{jepa_key} gap 4: delta vs {policy_key} {j4 - p4} < {MIN_ADVANTAGE_GAP4}"
            )
        if j4 - s4 < MIN_ADVANTAGE_GAP4:
            advantage_failed.append(
                f"{jepa_key} gap 4: delta vs {shuffled_key} {j4 - s4} < {MIN_ADVANTAGE_GAP4}"
            )

        # No decline vs policy or shuffled on gaps 1 and 2
        for gap in ("1", "2"):
            jg = jepa[gap]["groups"]
            pg = policy[gap]["groups"]
            sg = shuffled[gap]["groups"]
            if jg < pg:
                advantage_failed.append(f"{jepa_key} gap {gap}: decline vs {policy_key} ({jg} < {pg})")
            if jg < sg:
                advantage_failed.append(
                    f"{jepa_key} gap {gap}: decline vs {shuffled_key} ({jg} < {sg})"
                )

    control_passed = len(failed) == 0
    if not control_passed:
        advantage_failed.insert(0, "absolute control gate failed")

    advantage_passed = control_passed and len(advantage_failed) == 0

    return {
        "control_passed": control_passed,
        "advantage_passed": advantage_passed,
        "failed": failed,
        "advantage_failed": advantage_failed,
    }
