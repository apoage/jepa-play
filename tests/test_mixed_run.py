import pytest

from experiments import mixed_run


def test_separate_decisions(monkeypatch):
    cells = [f"d{d}_l{l}" for d in (1, 3) for l in (0, 1)]
    full = dict(total_groups=32, match_groups=32, choice_groups=32)
    blank = dict(total_groups=32, match_groups=0, choice_groups=0)
    controls = {name: {key: dict(row) for key in cells}
                for name, row in (("full_oracle", full), ("raw_copy", blank),
                                  ("same_side_oracle", blank))}
    report = dict(controls=controls, full_oracle_exact=True)
    monkeypatch.setattr(mixed_run.mixed_controls, "evaluate_audit", lambda _: report)
    monkeypatch.setattr(mixed_run.predictive_eval, "evaluate_gate_for_seed", lambda _: (True, []))
    scores = {"arms": {"jepa": {str(n): {k: full for k in cells} for n in (11, 12, 13)}}}
    assert mixed_run.decision(scores, {})["partner_passed"]
    controls["same_side_oracle"][cells[-1]]["choice_groups"] = 18
    result = mixed_run.decision(scores, {})
    assert result["primary_passed"] and not result["partner_passed"]
    for field in ("choice_groups", "match_groups"):
        controls["raw_copy"][cells[0]][field] = 18
        assert not mixed_run.decision(scores, {})["primary_passed"]
        controls["raw_copy"][cells[0]][field] = 0
    report["full_oracle_exact"] = False
    with pytest.raises(ValueError, match="law"):
        mixed_run.decision(scores, {})
