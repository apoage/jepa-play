"""CPU tests for J227 phase-witness diagnostic."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments import phase_witness as j227


def test_pair_to_phase_wrap_and_boundaries() -> None:
    # angle = 0 -> (sin=0, cos=1) -> bin 0 -> phase 0
    assert j227.pair_to_phase([0.0, 1.0]) == 0
    eps = 1e-9
    # just below 2pi -> bin 255 -> phase 15
    assert j227.pair_to_phase([math.sin(-eps), math.cos(-eps)]) == 15
    # boundary +/- eps for representative bins across wraps
    for b in (0, 1, 15, 16, 17, 127, 128, 255):
        ang = b * (2.0 * math.pi / 256.0)
        assert j227.pair_to_phase([math.sin(ang + eps), math.cos(ang + eps)]) == b % 16
        assert j227.pair_to_phase([math.sin(ang - eps), math.cos(ang - eps)]) == (b - 1) % 16
    # All 16 midpoints for each phase map back to that phase and have unit norm
    for p in range(16):
        mids = j227.phase_midpoint_pairs(p)
        assert mids.shape == (16, 2)
        for row in mids:
            assert j227.pair_to_phase(row) == p
            assert math.isclose(float(np.linalg.norm(row)), 1.0, abs_tol=1e-12)


def test_isolation_and_masked_callbacks() -> None:
    # Row 0: ask (vis tie at 0.0), honest phase matches reply phase
    # Row 1: no ask (vis gap > 0.04) -> NEITHER callback may be invoked
    # Row 2: ask (vis tie at 0.0), reply phase != trusted phase -> flagged
    pv = np.array([
        [[0.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.0]],
    ], dtype=np.float64)
    pc = np.array([
        [[0.0, 1.0], [0.0, 1.0]],
        [[0.5, 0.5], [0.5, 0.5]],
        [[0.0, 1.0], [0.0, 1.0]],
    ], dtype=np.float64)
    gv = np.zeros((3, 2), dtype=np.float64)
    replies = np.array([
        [0.0, 1.0],   # phase 0
        [9.0, 9.0],   # never read
        [0.0, 1.0],   # phase 0, but trusted is phase 1
    ], dtype=np.float64)
    trusted = [0, 99, 1]

    pair_calls: list[int] = []
    ph_calls: list[int] = []

    def _fetch_pair(i: int) -> np.ndarray:
        pair_calls.append(i)
        return replies[i].copy()

    def _fetch_ph(i: int) -> int:
        ph_calls.append(i)
        return trusted[i]

    r_comb = j227.run_phase_guarded_policy(pv, pc, gv, _fetch_pair, _fetch_ph, guard="combined")
    assert pair_calls == [0, 2]
    assert ph_calls == [0, 2]
    assert r_comb["reads"] == [0, 2]
    assert r_comb["ask_mask"].tolist() == [True, False, True]
    assert r_comb["flag_consistency"].tolist() == [False, False, False]
    assert r_comb["flag_phase"].tolist() == [False, False, True]
    assert r_comb["flags"].tolist() == [False, False, True]
    assert r_comb["choices"].tolist() == [0, 0, 0]

    # Phase-only control must also skip unasked row 1
    po_calls: list[int] = []

    def _fetch_po(i: int) -> int:
        po_calls.append(i)
        return trusted[i]

    r_po = j227.run_phase_only_policy(pv, pc, gv, _fetch_po)
    assert po_calls == [0, 2]
    assert r_po["choices"][1] == 0


def test_score_denominators_and_gates() -> None:
    truth = np.array([
        [0.0, 0.05],
        [0.0, 0.05],
        [0.0, 0.05],
        [0.0, 0.05],
    ], dtype=np.float64)
    raw_ch = np.array([1, 1, 1, 0], dtype=np.int32)
    ask_mask = np.array([False, True, True, True], bool)
    flags = np.array([False, True, False, False], bool)

    m = j227._score_arm_guard(raw_ch, ask_mask, flags, truth)
    assert m["request_count"] == 3
    assert m["unasked_misses"] == 1
    assert m["raw_wrong_requests"] == 2
    assert m["flags_on_wrong"] == 1
    assert m["flags_on_correct"] == 0
    assert m["silent_wrong"] == 1
    assert m["unconditional_correct"] == 1
    assert m["req_unconditional_correct"] == 1
    assert m["accepted_count"] == 3
    assert m["accepted_accuracy"] == pytest.approx(1.0 / 3.0)
    assert m["coverage"] == pytest.approx(0.75)


def test_persisted_replay_and_mutation_rejection() -> None:
    path = Path("notes/results/phase-witness.json")
    if not path.exists():
        pytest.skip("phase-witness.json not yet generated")
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = j227.evaluate_payload(payload)
    assert summary == payload["summary"]

    bad = payload.copy()
    del bad["j225_sha256"]
    with pytest.raises(ValueError, match="J225 digest mismatch"):
        j227.evaluate_payload(bad)
    bad["j225_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="J225 digest mismatch"):
        j227.evaluate_payload(bad)

    bad2 = payload.copy()
    del bad2["j226_sha256"]
    with pytest.raises(ValueError, match="J226 digest mismatch"):
        j227.evaluate_payload(bad2)
    bad2["j226_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="J226 digest mismatch"):
        j227.evaluate_payload(bad2)

    mutated = copy.deepcopy(payload)
    mutated["summary"]["useful_passed"] = not mutated["summary"]["useful_passed"]
    with pytest.raises(ValueError, match="mismatch|inconsistent"):
        j227.evaluate_payload(mutated)

    mutated2 = copy.deepcopy(payload)
    mutated2["archives"][0]["seeds"][0]["views"]["x_only"]["arms"]["honest"]["guards"]["combined"]["total_flags"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        j227.evaluate_payload(mutated2)


def test_independent_attack_replay() -> None:
    root = Path("notes/results")
    pw_path = root / "phase-witness.json"
    if not pw_path.exists():
        pytest.skip("phase-witness.json not yet generated")
    report = json.loads(pw_path.read_text(encoding="utf-8"))
    for archive in report["archives"]:
        source = json.loads((root / archive["archive_name"]).read_text(encoding="utf-8"))
        for rec, saved in zip(source["seed_records"], archive["seeds"], strict=True):
            truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)
            rows = np.arange(512)
            for view, other in (("x_only", "y_only"), ("y_only", "x_only")):
                v, c = rec["views"][view], rec["views"][other]
                target = np.asarray(v["obs_pairs"], dtype=np.float64)[:, None]
                vis = ((np.asarray(v["pred_pairs"], dtype=np.float64) - target) ** 2).sum(-1)
                nearest = np.sort(np.sqrt(vis), axis=1)
                ask = nearest[:, 1] - nearest[:, 0] <= 0.04
                sim = ((np.asarray(v["sim_pairs"], dtype=np.float64) - target) ** 2).sum(-1)
                alt = np.where(truth > 0.01, sim, np.inf).argmin(axis=1)
                goal = np.asarray(c["obs_pairs"], dtype=np.float64)
                true_ph = np.floor(
                    (np.arctan2(goal[:, 0], goal[:, 1]) % (2.0 * np.pi)) * 256.0 / (2.0 * np.pi)
                ).astype(int) % 16
                true_sec = np.floor(np.arctan2(goal[:, 0], goal[:, 1]) * 8 / np.pi).astype(int) % 16
                cell = saved["views"][view]
                for name, replies in (
                    ("honest", goal),
                    ("prev_row", goal[rows - 1]),
                    ("hard_alt", np.asarray(c["sim_pairs"], dtype=np.float64)[rows, alt]),
                ):
                    comp = ((np.asarray(c["pred_pairs"], dtype=np.float64) - replies[:, None]) ** 2).sum(-1)
                    joint = vis + comp
                    plan = joint.argmin(axis=1)
                    rep_ph = np.floor(
                        (np.arctan2(replies[:, 0], replies[:, 1]) % (2.0 * np.pi)) * 256.0 / (2.0 * np.pi)
                    ).astype(int) % 16
                    rep_sec = np.floor(np.arctan2(replies[:, 0], replies[:, 1]) * 8 / np.pi).astype(int) % 16
                    f_cons = joint.min(1) > 0.01
                    f_ph = rep_ph != true_ph
                    f_comb = f_cons | f_ph
                    f_j226 = f_cons | (rep_sec != true_sec)
                    records = cell["arms"][name]["requested_rows"]
                    for key, values in (
                        ("row", rows),
                        ("choice", plan),
                        ("trusted_phase", true_ph),
                        ("reply_phase", rep_ph),
                        ("flag_consistency", f_cons),
                        ("flag_phase", f_ph),
                        ("flag_combined", f_comb),
                        ("flag_j226_combined", f_j226),
                    ):
                        np.testing.assert_array_equal([r[key] for r in records], values[ask])
                    wrong = ask & (truth[rows, plan] > 0.01)
                    for guard, flags in (
                        ("combined", f_comb),
                        ("consistency", f_cons),
                        ("phase_mismatch", f_ph),
                        ("j226_combined", f_j226),
                        ("none", np.zeros_like(ask)),
                    ):
                        stats = cell["arms"][name]["guards"][guard]
                        assert stats["flags_on_wrong"] == (flags & wrong).sum()
                        assert stats["flags_on_correct"] == (flags & ask & ~wrong).sum()
                        assert stats["silent_wrong"] == (wrong & ~flags).sum()
                        assert stats["accepted_count"] == 512 - (flags & ask).sum()
                    if name == "honest":
                        ks = np.arange(16, dtype=np.float64)[None, :]
                        angles = (true_ph[:, None] + 16.0 * ks + 0.5) * (2.0 * np.pi / 256.0)
                        mids = np.stack((np.sin(angles), np.cos(angles)), axis=-1)  # (N, 16, 2)
                        pc = np.asarray(c["pred_pairs"], dtype=np.float64)  # (N, P, 2)
                        diff = pc[:, :, None, :] - mids[:, None, :, :]
                        comp_min = (diff ** 2).sum(-1).min(axis=-1)
                        po_ok = truth[rows, (vis + comp_min).argmin(axis=1)] <= 0.01
                        benefit = (ask & ~wrong & ~f_comb).sum() - (ask & po_ok).sum()
                        assert cell["phase_only"]["req_unconditional_correct"] == (ask & po_ok).sum()
                        assert cell["gates"]["reply_benefit_ge_1pp"] == (benefit >= 0.01 * ask.sum())
                        assert cell["gates"]["honest_flags_le_2pct"] == ((ask & f_comb).sum() <= 0.02 * ask.sum())
                    else:
                        passed = wrong.sum() >= 20 and (wrong & f_comb).sum() >= 0.9 * wrong.sum()
                        assert cell["gates"]["attacks"][name]["passed"] == passed
            assert saved["full_64d_correct"] == (truth[rows, np.argmin(rec["full"]["sq_dists"], axis=1)] <= 0.01).sum()
