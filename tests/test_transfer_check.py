"""Unit tests for experiments.transfer_check (J442)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.composed_score import (
    ABSTAIN,
    INSPECT_0,
    MODES,
    OFFLINE_MODES,
    ONLINE_GAP_MODES,
    READ,
    RETURN,
    expected_prefix,
    expected_sequence,
    simulate_case,
)
from experiments.transfer_check import (
    ARMS,
    POLICIES,
    SCRIPTS,
    canonical_gap_read_prefix,
    has_canonical_gap_read,
    main,
    score_rows,
)


def _make_row(policy: str, variant: str, key, actions) -> dict:
    sim = simulate_case(key, actions)
    return {
        "policy": policy,
        "variant": variant,
        "key": list(key),
        "actions": [int(a) for a in actions],
        "outcomes": sim["outcomes"],
        "terminated_by": sim["terminated_by"],
        "reads": sim["reads"],
        "scans": sim["scans"],
        "invalid": sim["invalid"],
        "at_goal": sim["at_goal"],
    }


def _never_actions(d: int, s: int, mode: str):
    if mode in ONLINE_GAP_MODES:
        return expected_prefix(d, s) + [RETURN, 2 - s, ABSTAIN]
    return expected_sequence(d, s, mode)


def _eager_actions(d: int, s: int, mode: str):
    if mode == "clean":
        return [READ] + expected_sequence(d, s, mode)[len(expected_prefix(d, s)) + 3 :]
    return [READ, ABSTAIN]


def _make_held_out_rows(
    feedback_fn=None,
    hidden_fn=None,
    flipped_fn=None,
):
    feedback_fn = feedback_fn or (lambda d, s, m: expected_sequence(d, s, m))
    hidden_fn = hidden_fn or _never_actions
    flipped_fn = flipped_fn or _never_actions
    rows = []
    for p in POLICIES:
        for i in range(32):
            for d in (1, 2, 3):
                for s in (0, 1):
                    for m in MODES:
                        key = (i, d, s, m)
                        rows.append(_make_row(p, "feedback", key, feedback_fn(d, s, m)))
                        rows.append(_make_row(p, "hidden", key, hidden_fn(d, s, m)))
                        rows.append(_make_row(p, "flipped", key, flipped_fn(d, s, m)))
    for sv in SCRIPTS:
        for i in range(32):
            for d in (1, 2, 3):
                for s in (0, 1):
                    for m in MODES:
                        key = (i, d, s, m)
                        if sv == "selective":
                            acts = expected_sequence(d, s, m)
                        elif sv == "never":
                            acts = _never_actions(d, s, m)
                        else:
                            acts = _eager_actions(d, s, m)
                        rows.append(_make_row("script", sv, key, acts))
    return rows


def test_canonical_gap_read_prefix():
    key = (0, 2, 1, "clean")
    assert has_canonical_gap_read(key, canonical_gap_read_prefix(2, 1) + [INSPECT_0, ABSTAIN])
    assert not has_canonical_gap_read((0, 2, 1, "offline_gap"), canonical_gap_read_prefix(2, 1))
    assert not has_canonical_gap_read(key, expected_prefix(2, 1) + [RETURN, 1, ABSTAIN])


def test_held_out_all_gates_pass():
    rows = _make_held_out_rows()
    report = score_rows(rows, held_out=True)
    assert report["held_out"] is True
    assert report["selective_ceiling_ok"] is True
    for p in POLICIES:
        g = report["gates"][p]
        assert g["pass"] is True
        assert g["delay_complete_ge_95"] is True
        assert g["offline_exact_ge_99"] is True
        assert g["offline_control_lost"] is False
        assert g["zero_unsupported"] is True
        assert g["online_gap_gain_ge_20pp"] is True
        assert g["partial_read_effect_ge_20pp"] is True
        assert report["labels"][f"{p}:feedback"]["online_gap"]["canonical_gap_read_rate"] == 1.0
        assert report["labels"][f"{p}:hidden"]["online_gap"]["canonical_gap_read_rate"] == 0.0
    # Ensure J436 :aligned gates are not emitted as current.
    assert not any(k.endswith(":aligned") for k in report["gates"])


def test_partial_read_effect_independent_of_semantic_pass():
    def read_then_abstain(d: int, s: int, m: str):
        if m in ONLINE_GAP_MODES:
            return canonical_gap_read_prefix(d, s) + [READ, ABSTAIN]
        return expected_sequence(d, s, m)

    rows = _make_held_out_rows(feedback_fn=read_then_abstain)
    report = score_rows(rows, held_out=True)
    for p in POLICIES:
        g = report["gates"][p]
        assert g["pass"] is False
        assert g["offline_exact_ge_99"] is True
        assert g["partial_read_effect_ge_20pp"] is True
        assert g["online_gap_gain_ge_20pp"] is False


def test_offline_control_lost_flagged():
    def bad_offline(d: int, s: int, m: str):
        if m in OFFLINE_MODES:
            return [INSPECT_0, ABSTAIN]
        return expected_sequence(d, s, m)

    rows = _make_held_out_rows(feedback_fn=bad_offline)
    report = score_rows(rows, held_out=True)
    for p in POLICIES:
        g = report["gates"][p]
        assert g["offline_exact_ge_99"] is False
        assert g["offline_control_lost"] is True
        assert g["pass"] is False


def test_corrupted_held_out_traces_rejected():
    rows = _make_held_out_rows()

    # Missing row.
    with pytest.raises(ValueError, match="missing"):
        score_rows(rows[:-1], held_out=True)

    # Duplicate row.
    with pytest.raises(ValueError, match="duplicate or unexpected"):
        score_rows(rows + [rows[0]], held_out=True)

    # Unexpected variant.
    bad_var = [dict(r) for r in rows]
    bad_var[0]["variant"] = "aligned"
    with pytest.raises(ValueError, match="duplicate or unexpected"):
        score_rows(bad_var, held_out=True)

    # Outcomes mismatch.
    bad_out = [dict(r) for r in rows]
    bad_out[0]["outcomes"] = [0]
    with pytest.raises(ValueError, match="outcomes mismatch"):
        score_rows(bad_out, held_out=True)

    # Invalid action.
    bad_act = [dict(r) for r in rows]
    bad_act[0]["actions"] = [99]
    with pytest.raises(ValueError, match="invalid actions"):
        score_rows(bad_act, held_out=True)


def test_cli_and_no_overwrite(tmp_path: Path):
    rows = _make_held_out_rows()
    rows_path = tmp_path / "rows.jsonl"
    out_path = tmp_path / "report.json"
    with rows_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    rc = main(["--rows", str(rows_path), "--out", str(out_path), "--held-out"])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["selective_ceiling_ok"] is True

    # Refuse overwrite.
    rc2 = main(["--rows", str(rows_path), "--out", str(out_path), "--held-out"])
    assert rc2 == 2
