"""Tests for experiments.tail_cross_score."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments import composed_score, hidden_tail, memory_world, tail_cross_score


def _logits_for(action: int, margin: float = 2.0) -> List[float]:
    vals = [0.0] * 7
    vals[action] = float(margin)
    return vals


def _run_episode_outcomes(world: Any, actions: List[int]) -> List[int]:
    env = memory_world.MemoryEnv(world)
    env.reset()
    outcomes: List[int] = []
    for a in actions:
        _, outcome, done = env.step(a)
        outcomes.append(int(outcome))
        if done:
            break
    return outcomes


def _make_eligible_miss_row(
    policy: str,
    key: tuple[int, int, int, str],
    world: Any,
    *,
    t1_action: int = composed_score.ABSTAIN,
    h1x2_action: int = composed_score.INSPECT_0,
    h2x1_action: int = composed_score.ABSTAIN,
    h0x2_action: int = composed_score.ABSTAIN,
) -> Dict[str, Any]:
    i, d, s, mode = key
    prefix = composed_score.expected_sequence(d, s, "clean")[:-1] + [composed_score.INSPECT_0]
    actions = prefix + [t1_action]
    outcomes = _run_episode_outcomes(world, actions)
    cells = {
        "h1x1": _logits_for(composed_score.INSPECT_0),
        "h2x2": _logits_for(t1_action),
        "h1x2": _logits_for(h1x2_action),
        "h2x1": _logits_for(h2x1_action),
        "h0x2": _logits_for(h0x2_action),
    }
    return {
        "policy": policy,
        "key": [i, d, s, mode],
        "actions": actions,
        "outcomes": outcomes,
        "cells": cells,
    }


def _make_ineligible_row(
    policy: str,
    key: tuple[int, int, int, str],
    world: Any,
) -> Dict[str, Any]:
    i, d, s, mode = key
    actions = [composed_score.ABSTAIN]
    outcomes = _run_episode_outcomes(world, actions)
    return {
        "policy": policy,
        "key": [i, d, s, mode],
        "actions": actions,
        "outcomes": outcomes,
        "cells": None,
    }


def _small_worlds_map(n: int = 2) -> Dict[tuple[int, int, int, str], Any]:
    return {
        k: w
        for k, w in hidden_tail.cases(459000, n, (1, 2, 3))
        if k[3] == "deep_hit"
    }


def test_attribution_state_vector_mixed_and_inconclusive() -> None:
    worlds = _small_worlds_map(n=6)
    keys = sorted(worlds.keys())[:36]  # 36 > 32
    rows: List[Dict[str, Any]] = []

    # rotated_2901: state_dominated (36/36 h1x2 recover, 0/36 h2x1)
    for k in keys:
        rows.append(
            _make_eligible_miss_row(
                "rotated_2901",
                k,
                worlds[k],
                h1x2_action=composed_score.INSPECT_0,
                h2x1_action=composed_score.ABSTAIN,
            )
        )
    # rotated_2902: vector_dominated (0/36 h1x2, 36/36 h2x1)
    for k in keys:
        rows.append(
            _make_eligible_miss_row(
                "rotated_2902",
                k,
                worlds[k],
                h1x2_action=composed_score.ABSTAIN,
                h2x1_action=composed_score.INSPECT_0,
            )
        )
    # rotated_2903: inconclusive (<32 misses)
    for k in keys[:31]:
        rows.append(_make_eligible_miss_row("rotated_2903", k, worlds[k]))

    report = tail_cross_score.score_rows(rows, held_out=False, worlds_map=worlds)
    assert report["per_fit"]["rotated_2901"]["verdict"] == "state_dominated"
    assert report["per_fit"]["rotated_2902"]["verdict"] == "vector_dominated"
    assert report["per_fit"]["rotated_2903"]["verdict"] == "inconclusive"
    # Disagreement between informative primary fits -> direct evidence intervention.
    assert report["agreed_verdict"] is None
    assert report["next_priority"] == "direct_evidence_intervention"
    assert report["per_fit"]["rotated_2901"]["misses"]["median_inspect_0_margin"]["h1x2"] == 2.0


def test_full_held_out_grid_576_and_cli_no_overwrite(tmp_path: Path) -> None:
    worlds = tail_cross_score._build_worlds_map()
    assert len(worlds) == 192  # 32 * 3 * 2
    rows: List[Dict[str, Any]] = []
    for p in tail_cross_score.EXPECTED_POLICIES:
        for k in sorted(worlds.keys()):
            rows.append(_make_eligible_miss_row(p, k, worlds[k]))
    assert len(rows) == 576

    rows_path = tmp_path / "rows.jsonl"
    out_path = tmp_path / "report.json"
    with rows_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    rc = tail_cross_score.main(["--rows", str(rows_path), "--out", str(out_path), "--held-out"])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["total_rows"] == 576
    assert report["total_misses"] == 576
    assert report["agreed_verdict"] == "state_dominated"
    assert report["next_priority"] == "state_dominated"

    # Refuse overwrite.
    rc2 = tail_cross_score.main(["--rows", str(rows_path), "--out", str(out_path), "--held-out"])
    assert rc2 == 2


def test_adversarial_rejections() -> None:
    worlds = _small_worlds_map(n=1)
    k = sorted(worlds.keys())[0]
    base = _make_eligible_miss_row("rotated_2901", k, worlds[k])

    # Duplicate row
    with pytest.raises(ValueError, match="duplicate"):
        tail_cross_score.score_rows([base, base], worlds_map=worlds)

    # Tampered outcome
    tampered = dict(base, outcomes=list(base["outcomes"]))
    tampered["outcomes"][0] ^= 1
    with pytest.raises(ValueError, match="outcome mismatch"):
        tail_cross_score.score_rows([tampered], worlds_map=worlds)

    # Truncated non-terminal episode
    trunc = dict(base, actions=base["actions"][:-1], outcomes=base["outcomes"][:-1])
    with pytest.raises(ValueError, match="truncated"):
        tail_cross_score.score_rows([trunc], worlds_map=worlds)

    # Non-finite logit
    bad_nan = dict(base, cells=dict(base["cells"]))
    bad_nan["cells"]["h1x2"] = [math.nan] + [0.0] * 6
    with pytest.raises(ValueError, match="non-finite"):
        tail_cross_score.score_rows([bad_nan], worlds_map=worlds)

    # Bool logit
    bad_bool = dict(base, cells=dict(base["cells"]))
    bad_bool["cells"]["h1x2"] = [True] + [0.0] * 6
    with pytest.raises(ValueError, match="non-numeric"):
        tail_cross_score.score_rows([bad_bool], worlds_map=worlds)

    # Argmax mismatch on h1x1
    bad_arg = dict(base, cells=dict(base["cells"]))
    bad_arg["cells"]["h1x1"] = _logits_for(composed_score.ABSTAIN)
    with pytest.raises(ValueError, match="h1x1 argmax mismatch"):
        tail_cross_score.score_rows([bad_arg], worlds_map=worlds)

    # Non-null cells on ineligible row
    inelig = _make_ineligible_row("rotated_2901", k, worlds[k])
    inelig_bad = dict(inelig, cells=base["cells"])
    with pytest.raises(ValueError, match="must be null"):
        tail_cross_score.score_rows([inelig_bad], worlds_map=worlds)

    # Missing row in held_out mode
    with pytest.raises(ValueError, match="missing"):
        tail_cross_score.score_rows([base], held_out=True, worlds_map=worlds)
