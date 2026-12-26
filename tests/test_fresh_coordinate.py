"""CPU unit tests for J224 prospective missing-coordinate requests (no training)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import fresh_coordinate as fc
from experiments import missing_coordinate as j223


def test_raw_pair_policy_synthetic_ties_and_threshold() -> None:
    # Row 0: exact tie at 0.0 between plan 1 and 2 -> gap=0.0 -> ask; comp picks plan 2
    # Row 1: exact gap == 0.04 between plan 0 (0.0) and 1 (0.04) -> ask; comp picks plan 0
    # Row 2: gap == 0.5 > 0.04 -> stop, choose plan 0 without reading missing pair
    pred_vis = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.04, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    pred_comp = np.array(
        [
            [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[9.0, 9.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    obs_vis = np.zeros((3, 2), dtype=np.float64)
    obs_comp = np.zeros((3, 2), dtype=np.float64)

    calls: list[int] = []

    def spy_fetch(idx: int) -> np.ndarray:
        assert idx in (0, 1), f"unrequested read for row {idx}"
        calls.append(idx)
        return obs_comp[idx].copy()

    choices, ask_mask, sep_gaps, reads = fc.run_raw_pair_policy(
        pred_vis, pred_comp, obs_vis, spy_fetch
    )
    assert calls == [0, 1]
    assert reads == [0, 1]
    assert ask_mask.tolist() == [True, True, False]
    assert choices.tolist() == [2, 0, 0]
    assert sep_gaps[0] == 0.0
    assert np.isclose(sep_gaps[1], 0.04, rtol=0.0, atol=1e-15)
    assert sep_gaps[2] == 0.5


def test_raw_pair_access_isolation_and_masked_perturbation() -> None:
    rng = np.random.default_rng(123)
    n, p = 8, 16
    pred_vis = rng.standard_normal((n, p, 2))
    pred_comp = rng.standard_normal((n, p, 2))
    obs_vis = rng.standard_normal((n, 2))
    obs_comp = rng.standard_normal((n, 2))

    # Force row 0 and row 3 to be clear stops (large gap)
    for idx in (0, 3):
        pred_vis[idx] = obs_vis[idx] + 2.0
        pred_vis[idx, 5] = obs_vis[idx]

    # Force row 1 to be an exact tie (must ask)
    pred_vis[1, 2] = obs_vis[1]
    pred_vis[1, 7] = obs_vis[1]

    def _run(gc: np.ndarray):
        seen: list[int] = []

        def _fetch(idx: int) -> np.ndarray:
            seen.append(idx)
            pair = gc[idx]
            assert pair.shape == (2,)
            return pair.copy()

        res = fc.run_raw_pair_policy(pred_vis, pred_comp, obs_vis, _fetch)
        return res, seen

    (ch1, mask1, gaps1, reads1), seen1 = _run(obs_comp)
    assert not mask1[0] and not mask1[3]
    assert mask1[1]
    assert seen1 == reads1
    assert len(set(seen1)) == len(seen1)
    assert set(seen1) == set(np.flatnonzero(mask1).tolist())

    # Massively perturb unrequested missing goal pairs
    obs_comp_perturbed = obs_comp.copy()
    for idx in range(n):
        if not mask1[idx]:
            obs_comp_perturbed[idx] += 1000.0

    (ch2, mask2, gaps2, reads2), seen2 = _run(obs_comp_perturbed)
    assert np.array_equal(ch1, ch2)
    assert np.array_equal(mask1, mask2)
    assert np.allclose(gaps1, gaps2, rtol=0.0, atol=0.0)
    assert reads1 == reads2 == seen2


@pytest.mark.parametrize("filename", ["fresh-coordinate.json", "fresh-coordinate-repeat.json"])
def test_saved_result_independent_replay_and_mutations_rejected(filename) -> None:
    out_path = Path("notes/results") / filename
    assert out_path.exists(), "fresh-coordinate.json must be generated first"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    summary = fc.evaluate_payload(payload)
    assert summary == payload["summary"]

    rows = np.arange(fc.TEST_TOTAL)
    for rec, res in zip(payload["seed_records"], payload["results"]):
        seed = int(rec["seed"])
        # Independently reconstruct simulator truth from seed
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, fc.TEST_TOTAL, 1))
        hidden = np.repeat(np.arange(fc.NUM_PLANS), fc.j222.TEST_PER_PLAN)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(fc.NUM_PLANS) >> shift) & 1) - 1).astype(np.float32)
            x, y = (
                x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                y + 0.45 + 0.30 * np.cos(x) - 0.3 * a,
            )
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)

        for view_name, comp_name in (("x_only", "y_only"), ("y_only", "x_only")):
            vr = res["views"][view_name]
            pv = np.asarray(rec["views"][view_name]["pred_pairs"], dtype=np.float64)
            pc = np.asarray(rec["views"][comp_name]["pred_pairs"], dtype=np.float64)
            gv = np.asarray(rec["views"][view_name]["obs_pairs"], dtype=np.float64)
            gc = np.asarray(rec["views"][comp_name]["obs_pairs"], dtype=np.float64)
            vis_sq = np.sum((pv - gv[:, None, :]) ** 2, axis=-1)
            comp_sq = np.sum((pc - gc[:, None, :]) ** 2, axis=-1)

            sorted_sq = np.sort(vis_sq, axis=1)
            expected_gaps = np.sqrt(sorted_sq[:, 1]) - np.sqrt(sorted_sq[:, 0])
            expected_ask = expected_gaps <= j223.ASK_THRESHOLD
            expected_ch = np.where(
                expected_ask,
                np.argmin(vis_sq + comp_sq, axis=1),
                np.argmin(vis_sq, axis=1),
            )
            np.testing.assert_array_equal(vr["ask_mask"], expected_ask)
            np.testing.assert_allclose(vr["sep_gaps"], expected_gaps, rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(vr["policy"]["choices"], expected_ch)
            np.testing.assert_array_equal(vr["policy"]["ok"], truth[rows, expected_ch] <= fc.TOL_SQ)
            assert vr["reads"] == np.flatnonzero(expected_ask).tolist()
            cols = q[:, :2] if view_name == "x_only" else q[:, 2:]
            np.testing.assert_allclose(gv, ends[rows, hidden] @ cols, atol=1e-12, rtol=0)
            assert j223.ASK_THRESHOLD == 0.04
            k = int(expected_ask.sum())
            never = vis_sq.argmin(axis=1)
            always = (vis_sq + comp_sq).argmin(axis=1)
            residual = never.copy()
            chosen = sorted(rows, key=lambda i: -min(vis_sq[i]))[:k]
            residual[chosen] = always[chosen]
            full = np.argmin(rec["full"]["sq_dists"], axis=1)
            rates = {}
            for arm, choices in (("never_ask", never), ("always_ask", always),
                                 ("residual_matched", residual), ("full_64d", full)):
                np.testing.assert_array_equal(vr[arm]["choices"], choices)
                outcomes = truth[rows, choices] <= 0.01
                np.testing.assert_array_equal(vr[arm]["ok"], outcomes)
                rates[arm] = outcomes.mean()
            rate = (truth[rows, expected_ch] <= 0.01).mean()
            uniform = ((512-k)*rates["never_ask"] + k*rates["always_ask"]) / 512
            useful = k <= 256 and rates["always_ask"] - rate <= .02 and rate - uniform >= .03
            strong = useful and rate - rates["residual_matched"] >= .01
            assert rates["full_64d"] >= .95
            assert vr["gates"]["useful_passed"] == useful
            assert vr["gates"]["stronger_passed"] == strong

    # Mutations rejected
    bad_choice = copy.deepcopy(payload)
    bad_choice["results"][0]["views"]["x_only"]["policy"]["choices"][0] = (
        bad_choice["results"][0]["views"]["x_only"]["policy"]["choices"][0] + 1
    ) % fc.NUM_PLANS
    with pytest.raises(ValueError, match="stored results mismatch"):
        fc.evaluate_payload(bad_choice)

    bad_summary = copy.deepcopy(payload)
    bad_summary["summary"]["useful_passed"] = not bad_summary["summary"]["useful_passed"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        fc.evaluate_payload(bad_summary)

    bad_fp = copy.deepcopy(payload)
    bad_fp["seed_records"][0]["planner"]["averaged_fingerprint_after_eval"] = "0" * 64
    with pytest.raises(ValueError, match="drifted"):
        fc.evaluate_payload(bad_fp)
