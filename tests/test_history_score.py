"""DEV fixture tests for experiments.history_score."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from experiments import history_score as hs


def _hash(tag: str) -> str:
    return (tag * 64)[:64].encode("ascii").hex()[:64]


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    logits: list[float] | None = None,
    reset_logits: list[float] | None = None,
    suffix_hash: str | None = None,
) -> dict:
    actions = hs.expected_actions(delay, order, goal, mode)
    outcomes = [1] * (delay + 4) + [3, 1, 1]
    witness = hs.expected_witness(mode)
    if logits is None:
        logits = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0] if mode == "clean" else [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]
    if reset_logits is None:
        reset_logits = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    if suffix_hash is None:
        suffix_hash = f"{seed:08x}{delay:02x}{order:02x}{goal:02x}" + "a" * 50
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "witness": witness,
        "logits": logits,
        "reset_logits": reset_logits,
        "suffix_hash": suffix_hash,
    }


def _make_grid(policies, seeds, **kwargs) -> list[dict]:
    rows = []
    for p in policies:
        for s in seeds:
            for d in hs.DELAYS:
                for o in hs.ORDERS:
                    for g in hs.GOALS:
                        for m in hs.MODES:
                            rows.append(_make_row(p, s, d, o, g, m, **kwargs))
    return rows


def test_passing_dev_grid():
    rows = _make_grid(["plain_1402"], [1402, 1403])
    report = hs.score_rows(rows, held_out=False)
    assert report["passed"] is True
    d1 = report["policies"]["plain_1402"]["delays"]["1"]
    assert d1["both_correct_pairs"] == 8
    assert d1["clean_answers"] == 8
    assert d1["conflict_abstentions"] == 8
    assert d1["conflict_answers"] == 0
    assert d1["other_actions"] == 0
    assert d1["mean_clean_minus_conflict_gap"] == pytest.approx(4.0)
    assert d1["fraction_positive_gap"] == pytest.approx(1.0)
    assert d1["controls"]["reset"]["both_correct_pairs"] == 0
    assert d1["controls"]["endpoint_only_answer"]["conflict_answers"] == 8
    assert d1["controls"]["witness"]["both_correct_pairs"] == 8


def test_first_tie_argmax():
    assert hs.argmax_first_tie([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]) == 4
    assert hs.argmax_first_tie([2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]) == 0


def test_rejects_suffix_hash_mismatch():
    rows = _make_grid(["plain_1402"], [1402])
    rows[0]["suffix_hash"] = "b" * 64
    with pytest.raises(ValueError, match="suffix_hash mismatch"):
        hs.score_rows(rows, held_out=False)


def test_rejects_reset_logits_mismatch():
    rows = _make_grid(["plain_1402"], [1402])
    rows[0]["reset_logits"] = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    with pytest.raises(ValueError, match="reset_logits mismatch"):
        hs.score_rows(rows, held_out=False)


def test_rejects_corrupt_actions_and_witness():
    rows = _make_grid(["plain_1402"], [1402])
    rows[0]["actions"] = rows[0]["actions"][:-1] + [2]
    with pytest.raises(ValueError, match="actions mismatch"):
        hs.score_rows(rows, held_out=False)

    rows = _make_grid(["plain_1402"], [1402])
    rows[0]["witness"] = 5
    with pytest.raises(ValueError, match="witness mismatch"):
        hs.score_rows(rows, held_out=False)


def test_rejects_non_finite_and_duplicate():
    rows = _make_grid(["plain_1402"], [1402])
    rows[0]["logits"] = [float("nan")] * 7
    with pytest.raises(ValueError, match="finite"):
        hs.score_rows(rows, held_out=False)

    rows = _make_grid(["plain_1402"], [1402])
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate row"):
        hs.score_rows(rows, held_out=False)


def test_fails_when_reset_pair_correct_or_conflict_answer():
    rows = _make_grid(["plain_1402"], [1402])
    rows[1]["logits"] = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    report = hs.score_rows(rows, held_out=False)
    assert report["passed"] is False
    assert report["policies"]["plain_1402"]["delays"]["1"]["conflict_answers"] == 1


def test_cli_no_overwrite(tmp_path: Path):
    rows = _make_grid(["plain_1402"], [1402])
    in_path = tmp_path / "rows.jsonl"
    out_path = tmp_path / "out.json"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    assert hs.main(["--rows", str(in_path), "--out", str(out_path)]) == 0
    assert out_path.is_file()
    with pytest.raises(FileExistsError):
        hs.main(["--rows", str(in_path), "--out", str(out_path)])


def test_held_out_grid_validation():
    rows = _make_grid(hs.EXPECTED_POLICIES, hs.HELD_OUT_SEEDS)
    report = hs.score_rows(rows, held_out=True)
    assert report["passed"] is True
    assert report["num_policies"] == 6
    assert report["num_seeds"] == 32
    assert report["num_rows"] == 6 * 32 * 3 * 2 * 2 * 2

    with pytest.raises(ValueError, match="unexpected seed"):
        hs.score_rows([_make_row("plain_2901", 1402, 1, 0, 0, "clean")], held_out=True)
