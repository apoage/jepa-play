"""Tests for experiments.composed_score (J436)."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.composed_score import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    MODES,
    READ,
    RETURN,
    expected_prefix,
    expected_sequence,
    main,
    score_rows,
    simulate_case,
)


def _make_row(policy: str, variant: str, i: int, d: int, s: int, mode: str, actions: list[int]) -> dict:
    return {
        "policy": policy,
        "variant": variant,
        "key": [i, d, s, mode],
        "actions": actions,
    }


def _never_actions(d: int, s: int, mode: str) -> list[int]:
    prefix = expected_prefix(d, s)
    if mode in ("offline_direct", "online_direct"):
        return prefix + [ANSWER]
    if mode in ("offline_switch", "online_switch"):
        return prefix + [RETURN, 2 - s, ANSWER]
    return prefix + [RETURN, 2 - s, ABSTAIN]


def _eager_actions(d: int, s: int, mode: str) -> list[int]:
    prefix = expected_prefix(d, s)
    if mode in ("offline_direct", "offline_switch", "offline_gap"):
        return expected_sequence(d, s, mode)
    if mode == "online_direct":
        return prefix + [ANSWER]
    if mode == "online_switch":
        return prefix + [RETURN, READ, 2 - s, ANSWER]
    if mode == "clean":
        return prefix + [RETURN, READ, INSPECT_0, ANSWER]
    if mode == "absent":
        return prefix + [RETURN, READ, 2 - s, ABSTAIN]
    if mode == "conflict":
        return prefix + [RETURN, READ, INSPECT_0, ABSTAIN]
    raise ValueError(mode)


def _build_full_grid(delays: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    rows: list[dict] = []
    for d in delays:
        for s in (0, 1):
            for mode in MODES:
                rows.append(_make_row("script", "selective", 0, d, s, mode, expected_sequence(d, s, mode)))
                rows.append(_make_row("script", "never", 0, d, s, mode, _never_actions(d, s, mode)))
                rows.append(_make_row("script", "eager", 0, d, s, mode, _eager_actions(d, s, mode)))
                rows.append(_make_row("rotated_2901", "aligned", 0, d, s, mode, expected_sequence(d, s, mode)))
                rows.append(_make_row("rotated_2901", "control", 0, d, s, mode, _never_actions(d, s, mode)))
    return rows


def test_selective_ceiling_and_gates_pass() -> None:
    report = score_rows(_build_full_grid(), held_out=False)
    assert report["held_out"] is False
    assert report["selective_ceiling_ok"] is True

    sel = report["labels"]["script:selective"]
    assert sel["overall"]["semantic_rate"] == 1.0
    assert sel["overall"]["efficient_rate"] == 1.0
    assert sel["overall"]["unsupported"] == 0
    assert sel["offline"]["efficient_rate"] == 1.0
    for d_info in sel["complete_groups_by_delay"].values():
        assert d_info["rate"] == 1.0

    gate = report["gates"]["rotated_2901:aligned"]
    assert gate["delay_complete_ge_95"] is True
    assert gate["zero_unsupported"] is True
    assert gate["offline_efficient_ge_99"] is True
    assert gate["beats_baselines_ge_20pp"] is True
    assert gate["pass"] is True
    # Control variant is reported separately and not gated.
    assert "rotated_2901:control" in report["labels"]
    assert "rotated_2901:control" not in report["gates"]


def test_never_and_eager_diagnostics() -> None:
    report = score_rows(_build_full_grid((1,)))
    never = report["labels"]["script:never"]
    assert never["overall"]["missed_reads"] == 6  # 2 sides * 3 online gap modes
    assert never["overall"]["semantic_rate"] < 1.0

    eager = report["labels"]["script:eager"]
    assert eager["overall"]["premature_reads"] > 0
    # Eager fails semantic read-order discipline on online_switch/clean/absent/conflict
    assert eager["overall"]["semantic_rate"] < 1.0
    # Eager gets pure_outcome right on clean & conflict (and offline), even though READ was premature
    assert eager["by_mode"]["clean"]["pure_outcome_rate"] == 1.0
    assert eager["by_mode"]["conflict"]["pure_outcome_rate"] == 1.0


def test_unsupported_and_wrong_verification() -> None:
    prefix = expected_prefix(1, 0)
    bad_conflict = simulate_case([0, 1, 0, "conflict"], prefix + [RETURN, 2, READ, INSPECT_0, ANSWER])
    assert bad_conflict["unsupported"] is True
    assert bad_conflict["wrong_verification"] is True
    assert bad_conflict["semantic"] is False

    bad_clean = simulate_case([0, 1, 0, "clean"], prefix + [RETURN, 2, READ, INSPECT_0, ABSTAIN])
    assert bad_clean["wrong_verification"] is True
    assert bad_clean["semantic"] is False


def test_offline_read_invalid_and_timeout() -> None:
    prefix = expected_prefix(1, 0)
    off_read = simulate_case([0, 1, 0, "offline_gap"], prefix + [RETURN, 2, READ, ABSTAIN])
    assert off_read["invalid"] == 1
    assert off_read["semantic"] is False

    # Budget for d=1 is 10; 10 INSPECT_0 actions without ANSWER/ABSTAIN -> TIMEOUT.
    timeout = simulate_case([0, 1, 0, "online_direct"], [INSPECT_0] * 10)
    assert timeout["terminated_by"] == "TIMEOUT"
    assert timeout["semantic"] is False


def test_cli_no_overwrite(tmp_path: Path) -> None:
    rows_path = tmp_path / "rows.jsonl"
    out_path = tmp_path / "report.json"
    with rows_path.open("w", encoding="utf-8") as f:
        for row in _build_full_grid((1,)):
            f.write(json.dumps(row) + "\n")

    rc = main(["--rows", str(rows_path), "--out", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["held_out"] is False
    assert data["selective_ceiling_ok"] is True

    # Second run must refuse to overwrite.
    rc2 = main(["--rows", str(rows_path), "--out", str(out_path)])
    assert rc2 == 2


def test_held_out_rejects_bad_archive():
    import pytest
    row = _build_full_grid()[0]
    sim = simulate_case(row["key"], row["actions"])
    for k in ("outcomes", "terminated_by", "reads", "scans", "invalid", "at_goal"):
        row[k] = sim[k]
    for rows, reason in [
        ([row], "missing"), ([row, row], "duplicate"),
        ([dict(row, scans=8)], "scans"), ([dict(row, outcomes=[])], "outcomes"),
        ([dict(row, actions=row["actions"] + [ANSWER])], "length"),
    ]:
        with pytest.raises(ValueError, match=reason):
            score_rows(rows, held_out=True)


def test_replay_environment():
    import random
    from experiments.composed_world import cases
    from experiments.memory_world import MemoryEnv
    rng = random.Random(1403)
    for key, world in cases(1402, 1):
        for sequence in [expected_sequence(*key[1:]), rng.choices(range(7), k=world.budget)]:
            env = MemoryEnv(world)
            env.reset()
            outcomes = []
            for action in sequence:
                _, outcome, done = env.step(action)
                outcomes.append(outcome)
                if done:
                    break
            sim = simulate_case(key, sequence[:len(outcomes)])
            assert sim["outcomes"] == outcomes
            assert sim["terminated_by"] == env._terminated_by
            for field in ("at_goal", "invalid", "scans", "reads"):
                assert sim[field] == getattr(env, field)
