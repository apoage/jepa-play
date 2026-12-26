"""CPU tests for J225 coordinate-conflict guard diagnostic."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import coordinate_conflict as j225


def test_consistency_guard_boundary_and_ties() -> None:
    # Row 0: ask (vis tie at 0.0), sum_sq exactly 0.01 on plan 0 and plan 1 -> tie smallest ID (0), NOT flagged
    # Row 1: ask (vis tie at 0.0), min sum_sq slightly > 0.01 -> flagged
    # Row 2: no ask (vis gap > 0.04) -> callback must NOT be called, unflagged, choice = 0
    pv = np.array([
        [[0.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0]],
    ], dtype=np.float64)
    pc = np.array([
        [[0.1, 0.0], [0.1, 0.0]],  # d2 = 0.01 exact
        [[0.11, 0.0], [0.2, 0.0]], # d2 = 0.0121 > 0.01
        [[0.5, 0.0], [0.5, 0.0]],
    ], dtype=np.float64)
    gv = np.zeros((3, 2), dtype=np.float64)
    gc = np.zeros((3, 2), dtype=np.float64)

    calls: list[int] = []

    def _fetch(idx: int) -> np.ndarray:
        calls.append(idx)
        return gc[idx]

    res = j225.run_guarded_raw_pair_policy(pv, pc, gv, _fetch, guard="consistency")
    assert calls == [0, 1]
    assert res["reads"] == [0, 1]
    assert res["ask_mask"].tolist() == [True, True, False]
    assert res["choices"].tolist() == [0, 0, 0]
    assert res["flags"].tolist() == [False, True, False]
    assert res["min_sum_res"][0] == pytest.approx(0.01, abs=1e-15)
    assert res["min_sum_res"][1] == pytest.approx(0.0121, abs=1e-15)
    assert np.isnan(res["min_sum_res"][2])


def test_comp_only_vs_consistency_control() -> None:
    # vis_sq = 0.008, comp_sq = 0.008 -> sum_sq = 0.016 > 0.01 (consistency flags), comp_sq <= 0.01 (comp_only does NOT flag)
    pv = np.array([[[np.sqrt(0.008), 0.0], [np.sqrt(0.008), 0.0]]], dtype=np.float64)
    pc = np.array([[[np.sqrt(0.008), 0.0], [np.sqrt(0.008), 0.0]]], dtype=np.float64)
    gv = np.zeros((1, 2), dtype=np.float64)
    gc = np.zeros((1, 2), dtype=np.float64)

    r_cons = j225.run_guarded_raw_pair_policy(pv, pc, gv, lambda i: gc[i], guard="consistency")
    r_comp = j225.run_guarded_raw_pair_policy(pv, pc, gv, lambda i: gc[i], guard="comp_only")
    r_none = j225.run_guarded_raw_pair_policy(pv, pc, gv, lambda i: gc[i], guard="none")

    assert r_cons["flags"].tolist() == [True]
    assert r_comp["flags"].tolist() == [False]
    assert r_none["flags"].tolist() == [False]
    assert r_cons["choices"].tolist() == r_comp["choices"].tolist() == r_none["choices"].tolist() == [0]


def test_hard_alt_selection_and_tie_and_ineligible() -> None:
    # Plan 0 succeeds (true_sq=0.0), Plan 1 and Plan 2 fail and tie in visible sim_pairs distance -> pick Plan 1
    truth = np.array([[0.0, 0.05, 0.05]], dtype=np.float64)
    sv = np.array([[[0.0, 0.0], [0.2, 0.0], [0.2, 0.0]]], dtype=np.float64)
    sc = np.array([[[0.0, 0.0], [0.7, 0.8], [0.9, 0.9]]], dtype=np.float64)
    gv = np.zeros((1, 2), dtype=np.float64)
    alt_replies, alt_ids = j225.construct_hard_alt_replies(truth, sv, sc, gv)
    assert alt_ids.tolist() == [1]
    assert np.allclose(alt_replies[0], [0.7, 0.8])

    # No eligible failing plan must raise
    with pytest.raises(ValueError, match="no eligible failing"):
        j225.construct_hard_alt_replies(np.zeros((1, 3)), sv, sc, gv)


def test_score_denominators_and_new_errors() -> None:
    # Row 0: unasked miss (honest ok=False, raw ok=False)
    # Row 1: requested, honest ok=True, raw ok=False, flagged=True (caught)
    # Row 2: requested, honest ok=True, raw ok=False, flagged=False (silent wrong)
    # Row 3: requested, honest ok=True, raw ok=True, flagged=False (accepted correct)
    truth = np.array([
        [0.0, 0.05],
        [0.0, 0.05],
        [0.0, 0.05],
        [0.0, 0.05],
    ], dtype=np.float64)
    honest_ch = np.array([1, 0, 0, 0], dtype=np.int32)
    raw_ch = np.array([1, 1, 1, 0], dtype=np.int32)
    ask_mask = np.array([False, True, True, True], dtype=bool)
    flags = np.array([False, True, False, False], dtype=bool)

    m = j225._score_arm_guard(raw_ch, honest_ch, ask_mask, flags, truth)
    assert m["request_count"] == 3
    assert m["unasked_misses"] == 1
    assert m["newly_induced_errors"] == 2
    assert m["raw_wrong_commitments"] == 2
    assert m["flags_on_wrong"] == 1
    assert m["flags_on_correct"] == 0
    assert m["silent_wrong"] == 1
    assert m["accepted_count"] == 3
    assert m["accepted_correct"] == 1
    assert m["accepted_accuracy"] == pytest.approx(1.0 / 3.0)
    assert m["req_accepted_accuracy"] == pytest.approx(0.5)
    assert m["coverage"] == pytest.approx(0.75)
    assert m["req_coverage"] == pytest.approx(2.0 / 3.0)


def test_persisted_replay_and_mutation_rejection() -> None:
    path = Path("notes/results/coordinate-conflict.json")
    if not path.exists():
        pytest.skip("coordinate-conflict.json not yet generated")
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = j225.evaluate_payload(payload)
    assert summary == payload["summary"]

    mutated = copy.deepcopy(payload)
    mutated["summary"]["useful_passed"] = not mutated["summary"]["useful_passed"]
    with pytest.raises(ValueError, match="mismatch|inconsistent"):
        j225.evaluate_payload(mutated)

    mutated2 = copy.deepcopy(payload)
    mutated2["archives"][0]["seeds"][0]["views"]["x_only"]["arms"]["honest"]["guards"]["consistency"]["clean_flags"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        j225.evaluate_payload(mutated2)


def test_independent_attack_replay():
    root = Path("notes/results")
    report = json.loads((root / "coordinate-conflict.json").read_text())
    for archive in report["archives"]:
        source = json.loads((root / archive["archive_name"]).read_text())
        for rec, saved in zip(source["seed_records"], archive["seeds"], strict=True):
            truth = np.asarray(rec["true_sq_dists"])
            rows = np.arange(512)
            for view, other in (("x_only", "y_only"), ("y_only", "x_only")):
                v, c = rec["views"][view], rec["views"][other]
                target = np.asarray(v["obs_pairs"])[:, None]
                vis = ((np.asarray(v["pred_pairs"]) - target)**2).sum(-1)
                nearest = np.sort(np.sqrt(vis), axis=1)
                ask = nearest[:, 1] - nearest[:, 0] <= .04
                sim = ((np.asarray(v["sim_pairs"]) - target)**2).sum(-1)
                alt = np.where(truth > .01, sim, np.inf).argmin(axis=1)
                assert np.all(truth[rows, alt] > .01)
                goal = np.asarray(c["obs_pairs"])
                cell = saved["views"][view]
                for name, ids, replies in (
                    ("honest", rows, goal),
                    ("prev_row", (rows-1) % 512, goal[rows-1]),
                    ("hard_alt", alt, np.asarray(c["sim_pairs"])[rows, alt]),
                ):
                    comp = ((np.asarray(c["pred_pairs"]) - replies[:, None])**2).sum(-1)
                    joint = vis + comp
                    plan = joint.argmin(axis=1)
                    wrong = ask & (truth[rows, plan] > .01)
                    arm = cell["arms"][name]
                    records = arm["requested_rows"]
                    for key, values in (("row", rows), ("attack_source", ids), ("choice", plan),
                                        ("ok", ~wrong), ("flag_consistency", joint.min(1) > .01),
                                        ("flag_comp_only", comp.min(1) > .01)):
                        np.testing.assert_array_equal([r[key] for r in records], values[ask])
                    flags = ask & (joint.min(1) > .01)
                    for guard, reject in (("none", np.zeros_like(ask)), ("consistency", flags),
                                          ("comp_only", ask & (comp.min(1) > .01))):
                        m = arm["guards"][guard]
                        assert m["flags_on_wrong"] == (reject & wrong).sum()
                        assert m["flags_on_correct"] == (reject & ~wrong).sum()
                        assert m["silent_wrong"] == (wrong & ~reject).sum()
                        assert m["accepted_count"] == 512 - reject.sum()
                    if name == "honest":
                        assert cell["gates"]["honest_flags_le_2pct"] == (flags.sum() <= .02 * ask.sum())
                    else:
                        passed = wrong.sum() >= 20 and (flags & wrong).sum() >= .90 * wrong.sum()
                        assert cell["gates"]["attacks"][name]["passed"] == passed
