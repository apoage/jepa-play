"""Tests for experiments/chain_effects.py (J390)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from experiments.chain_effects import (
    main,
    score_paired_rows,
)


def _write_rows(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _make_error(episode: int, t: int, d: int, side: int, missing: int, actual: int | None = None) -> dict:
    if t == 0:
        phase = "root"
    elif t == 1:
        phase = "second_preview"
    elif 2 <= t <= d + 1:
        phase = "delay"
    elif t == d + 2:
        phase = "fork"
    elif t == d + 3:
        phase = "terminal"
    else:
        raise ValueError(t)

    if t <= d + 1:
        expected = 1
    elif t == d + 2:
        expected = 1 + side
    else:
        expected = 4 + missing

    if actual is None:
        actual = 0 if expected != 0 else 2
    return {
        "episode": episode,
        "t": t,
        "phase": phase,
        "expected": expected,
        "actual": actual,
    }


def _build_pair(
    arm: str,
    idx: int,
    *,
    orig_err: dict | None,
    short1_err: dict | None = None,
    short2_err: dict | None = None,
    both_err: dict | None = None,
    d1: int = 3,
    d2: int = 3,
    s1: int = 0,
    m1: int = 0,
    s2: int = 1,
    m2: int = 1,
) -> tuple[dict, list[dict]]:
    key = [idx, d1, d2, s1, m1, s2, m2]
    obs = {"arm": arm, "key": key, "variant": "original", "first_error": orig_err}
    ints = [
        {"arm": arm, "key": key, "variant": "original", "first_error": orig_err},
    ]
    if (d1, d2) == (3, 3):
        ints.extend(
            [
                {"arm": arm, "key": key, "variant": "short1", "first_error": short1_err},
                {"arm": arm, "key": key, "variant": "short2", "first_error": short2_err},
                {"arm": arm, "key": key, "variant": "both", "first_error": both_err},
            ]
        )
    return obs, ints


def test_first_history_sensitivity_and_induced_regressions(tmp_path: Path) -> None:
    obs_rows: list[dict] = []
    int_rows: list[dict] = []

    # 20 eligible E2 fork errors: short1 repairs 16/20 (80%), short2 repairs 4/20 (20%), both repairs 18/20
    for i in range(20):
        orig = _make_error(episode=2, t=5, d=3, side=1, missing=1)
        s1 = None if i < 16 else _make_error(episode=2, t=5, d=3, side=1, missing=1)
        s2 = None if i < 4 else _make_error(episode=2, t=4, d=2, side=1, missing=1)
        bo = None if i < 18 else _make_error(episode=2, t=4, d=2, side=1, missing=1)
        o, it = _build_pair("carry_2901", i, orig_err=orig, short1_err=s1, short2_err=s2, both_err=bo)
        obs_rows.append(o)
        int_rows.extend(it)

    # 5 originally correct pairs, 2 regress in short1, 1 in short2, 0 in both
    for j in range(5):
        s1 = _make_error(episode=1, t=0, d=2, side=0, missing=0) if j < 2 else None
        s2 = _make_error(episode=2, t=0, d=2, side=1, missing=1) if j == 0 else None
        o, it = _build_pair("carry_2901", 20 + j, orig_err=None, short1_err=s1, short2_err=s2, both_err=None)
        obs_rows.append(o)
        int_rows.extend(it)

    obs_path = _write_rows(tmp_path / "obs" / "rows.jsonl.gz", obs_rows)
    int_path = _write_rows(tmp_path / "int" / "rows.jsonl.gz", int_rows)
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="incomplete observed grid"):
        main(["--observed", str(obs_path), "--intervention", str(int_path), "--out", str(out_dir)])
    rc = main(["--allow-any-arm", "--observed", str(obs_path), "--intervention", str(int_path), "--out", str(out_dir)])
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    arm = summary["arms"]["carry_2901"]
    assert arm["n_33_total"] == 25
    assert arm["n_33_correct"] == 5
    assert arm["n_33_failed"] == 20
    assert arm["n_33_eligible_e2"] == 20
    assert arm["dominant_phase"] == "fork"
    assert arm["focus_hint"] == "memory"
    assert arm["e2_cause_classification"] == "first_history_sensitivity"
    assert arm["variants"]["short1"]["eligible_e2"]["repaired"] == 16
    assert arm["variants"]["short2"]["eligible_e2"]["repaired"] == 4
    assert arm["variants"]["both"]["eligible_e2"]["repaired"] == 18
    assert arm["variants"]["short1"]["overall"]["regressed"] == 2
    assert arm["variants"]["short2"]["overall"]["regressed"] == 1
    assert arm["variants"]["both"]["overall"]["regressed"] == 0


def test_local_e2_delay_direction() -> None:
    obs_rows: list[dict] = []
    int_rows: list[dict] = []
    for i in range(20):
        orig = _make_error(episode=2, t=6, d=3, side=1, missing=1)  # terminal
        s1 = None if i < 2 else _make_error(episode=2, t=6, d=3, side=1, missing=1)
        s2 = None if i < 15 else _make_error(episode=2, t=5, d=2, side=1, missing=1)
        bo = None if i < 15 else _make_error(episode=2, t=5, d=2, side=1, missing=1)
        o, it = _build_pair("carry_2902", i, orig_err=orig, short1_err=s1, short2_err=s2, both_err=bo)
        obs_rows.append(o)
        int_rows.extend(it)

    summary = score_paired_rows(obs_rows, int_rows)
    arm = summary["arms"]["carry_2902"]
    assert arm["dominant_phase"] == "terminal"
    assert arm["focus_hint"] == "phase_control"
    assert arm["e2_cause_classification"] == "local_e2_delay"


def test_insufficient_evidence_and_no_overwrite(tmp_path: Path) -> None:
    obs_rows: list[dict] = []
    int_rows: list[dict] = []
    for i in range(3):
        orig = _make_error(episode=2, t=5, d=3, side=1, missing=1)
        s2_err = _make_error(episode=2, t=4, d=2, side=1, missing=1)
        o, it = _build_pair("carry_2903", i, orig_err=orig, short1_err=None, short2_err=s2_err, both_err=None)
        obs_rows.append(o)
        int_rows.extend(it)

    summary = score_paired_rows(obs_rows, int_rows, min_eligible_e2=20)
    assert summary["arms"]["carry_2903"]["e2_cause_classification"] == "insufficient_evidence"

    obs_path = _write_rows(tmp_path / "obs.jsonl.gz", obs_rows)
    int_path = _write_rows(tmp_path / "int.jsonl.gz", int_rows)
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        main(["--observed", str(obs_path), "--intervention", str(int_path), "--out", str(out_dir)])


def test_original_mismatch_rejected() -> None:
    obs_rows: list[dict] = []
    int_rows: list[dict] = []
    o, it = _build_pair(
        "carry_2901",
        0,
        orig_err=_make_error(episode=1, t=0, d=3, side=0, missing=0),
    )
    obs_rows.append(o)
    it[0]["first_error"] = None  # mismatch on original row
    int_rows.extend(it)

    with pytest.raises(ValueError, match="Original row mismatch"):
        score_paired_rows(obs_rows, int_rows)


def test_exact_twenty_point_advantage():
    from experiments.chain_effects import _classify_e2_cause
    assert _classify_e2_cause(20, 12, 8, min_eligible=20, repair_threshold=.6,
                              margin_threshold=.2) == "first_history_sensitivity"


def test_dev_archive_matches_live_prefix(tmp_path):
    from experiments import chain_errors, chain_rollout, chain_shorten, memory_fit
    def load(root, arm, seed):
        return memory_fit.init_memory_params(seed)
    live = tmp_path / "live"
    chain_rollout.run_evaluation(tmp_path, live, fit_seeds=(2901,), load_frozen_fn=load)
    obs, intervention = tmp_path / "obs", tmp_path / "int"
    chain_errors.analyze_traces(live / "traces.jsonl.gz", obs, arms=("carry_2901",), n=2)
    result = chain_shorten.run_shorten(live / "inputs.json.gz", tmp_path,
                                        live / "summary.json", intervention,
                                        fit_seeds=(2901,), load_frozen_fn=load)
    assert result["num_rows"] == 160
    assert main(["--observed", str(obs), "--intervention", str(intervention),
                 "--out", str(tmp_path / "paired"), "--allow-any-arm"]) == 0


@pytest.mark.parametrize("field,value", [("episode", 1.0), ("episode", True),
                                         ("actual", 999), ("actual", -1)])
def test_bad_event(field, value):
    err = _make_error(1, 0, 2, 0, 0)
    err[field] = value
    obs, edits = _build_pair("carry_2901", 0, orig_err=None, short1_err=err)
    with pytest.raises(ValueError, match=field):
        score_paired_rows([obs], edits)


def test_cli_rejects_stray_edit(tmp_path):
    import itertools
    obs, edits = [], []
    for arm, i, (d, e), bits in itertools.product(
            ("carry_2901", "carry_2902", "carry_2903"), range(32),
            [(2, 1), (3, 3)], itertools.product(range(2), repeat=4)):
        row = dict(arm=arm, key=[i, d, e, *bits], variant="original", first_error=None)
        obs.append(row)
        edits.append(row)
        if d == 3:
            edits.extend(dict(row, variant=v) for v in ("short1", "short2", "both"))
    edits.append(dict(edits[-1], key=[99, 3, 3, 0, 0, 1, 1]))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unpaired"):
        main(["--observed", str(_write_rows(tmp_path / "o.gz", obs)),
              "--intervention", str(_write_rows(tmp_path / "i.gz", edits)), "--out", str(out)])
    assert not out.exists()
