"""Tests for experiments.echo_pair_score."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments.echo_pair_score import main, score


def _make_row(
    policy: str,
    seed: int,
    order: int,
    goal: int,
    t: int,
    condition: str,
    logits: List[float],
    prefix: List[int] | None = None,
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "seed": seed,
        "order": order,
        "goal": goal,
        "t": t,
        "condition": condition,
        "logits": logits,
        "prefix": [0] * t if prefix is None else prefix,
    }


def _script_logits(order: int, goal: int, condition: str) -> List[float]:
    logits = [-1.0] * 7
    if condition == "echo":
        target = 1 + (order ^ goal)
        logits[target] = 1.0
    else:
        logits[0] = 1.0
    return logits


def _make_policy_rows(policy: str, seeds: List[int], fn) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for s in seeds:
        for o in (0, 1):
            for g in (0, 1):
                for t in (2, 3):
                    for c in ("echo", "new"):
                        logits, pref = fn(s, o, g, t, c)
                        rows.append(_make_row(policy, s, o, g, t, c, logits, pref))
    return rows


def test_perfect_script_and_controls() -> None:
    seeds = [10, 11, 12]
    rows: List[Dict[str, Any]] = []
    rows += _make_policy_rows(
        "script",
        seeds,
        lambda s, o, g, t, c: (_script_logits(o, g, c), [0] * t),
    )

    def fixed_fn(s, o, g, t, c):
        logits = [-1.0] * 7
        target = 1 + (o ^ g)
        if t == 2:
            logits[target] = 1.0
        else:
            logits[0] = 1.0
            logits[target] = 0.0
        return logits, [0] * t

    rows += _make_policy_rows("fixed", seeds, fixed_fn)
    rows += _make_policy_rows(
        "reset-2501",
        seeds,
        lambda s, o, g, t, c: ([1.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0], [0] * t),
    )

    out = score(rows, seeds=seeds, threshold=3)
    assert out["controls"]["script_perfect"] is True
    assert out["controls"]["fixed_side_perfect_zero_timing_action"] is True
    assert out["controls"]["reset_side_zero"] is True
    assert out["policies"]["script"]["t3"]["conditional_side"]["earlier_exit"] == {
        "count": 0,
        "side_ok": 0,
        "rate": None,
    }
    assert out["policies"]["script"]["t3"]["conditional_side"]["reached_echo_advance"] == {
        "count": 0,
        "side_ok": 0,
        "rate": None,
    }


def test_ties_and_wrong_side_fail() -> None:
    seeds = [1]
    rows = _make_policy_rows(
        "fit-2501",
        seeds,
        lambda s, o, g, t, c: ([0.0, 0.5, 0.5, -1.0, -1.0, -1.0, -1.0], [0] * t),
    )
    out = score(rows, seeds=seeds, threshold=1)
    t3 = out["policies"]["fit-2501"]["t3"]
    assert t3["groups"] == {"side": 0, "relative_timing": 0, "action": 0}
    assert t3["gates"] == {"side": False, "relative_timing": False, "action": False}

    # Wrong side but valid relative timing (side margin higher on echo than new)
    def wrong_side_rel_ok(s, o, g, t, c):
        other = 2 - (o ^ g)
        logits = [-1.0] * 7
        if c == "echo":
            logits[other] = 1.0
        else:
            logits[0] = 1.0
        return logits, [0] * t

    rows2 = _make_policy_rows("fit-2501", seeds, wrong_side_rel_ok)
    out2 = score(rows2, seeds=seeds, threshold=1)
    t3_2 = out2["policies"]["fit-2501"]["t3"]
    assert t3_2["groups"] == {"side": 0, "relative_timing": 1, "action": 0}


def test_duplicates_coverage_and_unequal_prefix_rejected() -> None:
    seeds = [1]
    base = _make_policy_rows(
        "fit-2501",
        seeds,
        lambda s, o, g, t, c: (_script_logits(o, g, c), [0] * t),
    )

    with pytest.raises(ValueError, match="duplicate"):
        score(base + [base[0]], seeds=seeds, threshold=1)

    with pytest.raises(ValueError, match="coverage"):
        score(base[:-1], seeds=seeds, threshold=1)

    bad_pref = [dict(r) for r in base]
    bad_pref[0]["prefix"] = [1] * bad_pref[0]["t"]
    with pytest.raises(ValueError, match="prefix mismatch"):
        score(bad_pref, seeds=seeds, threshold=1)

    bad_keys = [dict(r) for r in base]
    bad_keys[0]["truth"] = 1
    with pytest.raises(ValueError, match="invalid row keys"):
        score(bad_keys, seeds=seeds, threshold=1)


def test_cli_exclusive_write(tmp_path: Path, monkeypatch) -> None:
    seeds = [1402]
    monkeypatch.setattr("experiments.echo_pair_score.DEFAULT_SEEDS", seeds)
    rows = _make_policy_rows(
        "script",
        seeds,
        lambda s, o, g, t, c: (_script_logits(o, g, c), [0] * t),
    )
    traces = tmp_path / "traces.jsonl"
    with traces.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    with pytest.raises(ValueError, match="policy set"):
        main([str(tmp_path)])
    with traces.open("a") as fh:
        for policy in ["fixed"] + [f"{a}-{i}" for a in ("fit", "reset") for i in range(2501, 2504)]:
            for row in rows:
                fh.write(json.dumps(dict(row, policy=policy)) + "\n")
    assert main([str(tmp_path)]) == 0
    summary_path = tmp_path / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["n_seeds"] == 1
    assert data["controls"]["script_perfect"] is True

    with pytest.raises(FileExistsError):
        main([str(tmp_path)])
