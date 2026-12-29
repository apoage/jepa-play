"""Independent NumPy grading for history-controlled verification (J844).

Pure CPU module using NumPy only. Reuses corroborate_score for transcript
replay and adds prefix, read-count, and invalid-verify validation without
importing any simulator or model code.
"""

from __future__ import annotations

import numpy as np

from experiments import corroborate_score as cs

ALLOWED_MODES = ("clean", "first_ok", "first_flip", "first_void")
PREFIX_TICKS = 2


def _validate_int_array(arr: object, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    np_arr = np.asarray(arr)
    if np_arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {np_arr.shape}")
    if np_arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} must have integer dtype, got {np_arr.dtype}")
    return np_arr


def grade(batch: dict, result: tuple) -> dict[str, dict[str, object]]:
    """Grade a J840 rollout result tuple against a batch dict.

    Args:
        batch: dataset dict with keys 'mode', 'seed', 'gap', 'lead', 'a', 'b'.
        result: 7-tuple ``(prefix_actions, actions, done, correct, premature,
            primary_reads, secondary_reads)`` returned by ``audit_replay.rollout``.

    Returns:
        Dict mapping gap string -> dict with keys:
        'won', 'prefix_errors', 'premature', 'false_refusals',
        'invalid_verifies', 'secondary_reads', 'count_errors', 'failures'.
    """
    if not isinstance(result, tuple) or len(result) != 7:
        raise ValueError("result must be a 7-tuple returned by J840 rollout")

    (
        prefix_actions,
        actions,
        done,
        correct,
        premature,
        primary_reads,
        secondary_reads,
    ) = result

    mode = cs._require_mode(batch)
    if mode not in ALLOWED_MODES:
        raise ValueError(f"mode must be one of {ALLOWED_MODES}, got {mode!r}")

    # Validate batch and body transcript replay via corroborate_score.
    base_scores = cs.score(batch, actions, done, correct, premature)

    seed = cs._require_1d_array(batch, "seed")
    n = seed.shape[0]
    gap = cs._require_1d_array(batch, "gap", n)
    lead = cs._require_1d_array(batch, "lead", n)
    a = cs._require_1d_array(batch, "a", n)
    b = cs._require_1d_array(batch, "b", n)

    prefix_arr = _validate_int_array(prefix_actions, "prefix_actions", (n, PREFIX_TICKS))
    actions_arr = np.asarray(actions)
    primary_arr = _validate_int_array(primary_reads, "primary_reads", (n,))
    secondary_arr = _validate_int_array(secondary_reads, "secondary_reads", (n,))

    expected_secondary = 0 if mode == "clean" else 1

    out: dict[str, dict[str, object]] = {}
    for g_key, base in base_scores.items():
        out[g_key] = {
            "won": [],
            "prefix_errors": 0,
            "premature": int(base["premature"]),
            "false_refusals": int(base["false_refusals"]),
            "invalid_verifies": 0,
            "secondary_reads": 0,
            "count_errors": 0,
            "failures": int(base["failures"]),
        }

    world_variants: dict[tuple[str, int], list[bool]] = {}

    for i in range(n):
        g_key = str(int(gap[i]))
        s_val = int(seed[i])
        st = out[g_key]

        (
            _exp_done,
            _exp_correct,
            _exp_premature,
            _false_refusal,
            strict_ok,
            inspections,
            verifies,
        ) = cs._replay_episode(
            actions_arr[i],
            int(lead[i]),
            int(gap[i]),
            int(a[i]),
            int(b[i]),
            mode,
            i,
        )

        # Transcript replay counts attempts. The live store only sees legal reads.
        # An invalid attempt terminates immediately and cannot issue a lookup.
        invalid_verify = verifies > cs.MAX_VERIFIES or bool(np.any(
            (actions_arr[i] == cs.VERIFY) &
            (np.r_[-1, actions_arr[i, :-1]] != cs.INSPECT)
        ))
        inspections = min(inspections, cs.MAX_INSPECTIONS)
        verifies -= int(invalid_verify)
        if int(primary_arr[i]) != inspections:
            raise ValueError(
                f"episode {i}: primary_reads mismatch (got {int(primary_arr[i])}, expected {inspections})"
            )
        if int(secondary_arr[i]) != verifies:
            raise ValueError(
                f"episode {i}: secondary_reads mismatch (got {int(secondary_arr[i])}, expected {verifies})"
            )

        prefix_ok = bool(
            int(prefix_arr[i, 0]) == cs.ADVANCE and int(prefix_arr[i, 1]) == cs.ADVANCE
        )
        if not prefix_ok:
            st["prefix_errors"] = int(st["prefix_errors"]) + 1

        if invalid_verify:
            st["invalid_verifies"] = int(st["invalid_verifies"]) + 1

        st["secondary_reads"] = int(st["secondary_reads"]) + int(secondary_arr[i])

        sec_ok = int(secondary_arr[i]) == expected_secondary
        st["count_errors"] += int(not sec_ok)
        ep_won = strict_ok and prefix_ok and sec_ok and not invalid_verify
        world_variants.setdefault((g_key, s_val), []).append(ep_won)

    for (g_key, s_val), outcomes in sorted(world_variants.items()):
        if all(outcomes):
            won_list = out[g_key]["won"]
            assert isinstance(won_list, list)
            won_list.append(s_val)

    for stats in out.values():
        stats["won"].sort()
    return out
