"""CPU tests for J206-bin-witness. No training in tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import bin_witness as j206
from experiments import reply_check as j204

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
OUT_JSON = RESULTS_DIR / "bin-witness.json"


def test_wrap_boundaries_and_margin():
    w = j206.BIN_WIDTH
    m = j206.MARGIN_RAD

    # Bin 0: lower boundary is 0, upper is w
    x_in = np.array([m, w - m])
    y_in = np.array([m, w - m])
    assert np.all(j206.in_goal_bin_with_margin(x_in, y_in, 0, 0, m))

    # Just outside margin on lower and upper edges of bin 0
    x_out = np.array([m * 0.5, w - m * 0.5])
    y_out = np.array([m, w - m])
    assert not np.any(j206.in_goal_bin_with_margin(x_out, y_out, 0, 0, m))

    # Bin 255: upper boundary is 2*pi
    two_pi = j206.TWO_PI
    x_hi_in = np.array([255 * w + m, two_pi - m])
    y_hi_in = np.array([255 * w + m, two_pi - m])
    assert np.all(j206.in_goal_bin_with_margin(x_hi_in, y_hi_in, 255, 255, m))

    x_hi_out = np.array([255 * w + m * 0.5, two_pi - m * 0.5])
    assert not np.any(j206.in_goal_bin_with_margin(x_hi_out, y_hi_in, 255, 255, m))


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError, match="bin out of range"):
        j206.find_witness_grid(-1, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="bin out of range"):
        j206.find_witness_grid(0, 256, 0, 0, 0)
    with pytest.raises(ValueError, match="plan_id out of range"):
        j206.find_witness_grid(0, 0, 0, 0, 16)


def test_lexicographic_order():
    # Pick a bin where a witness exists and verify no earlier (i, j) is valid
    w = j206.find_witness_grid(10, 20, 10, 20, 0)
    # Use a real reachable bin from center of (10, 20)
    x0 = (10 + 0.5) * j206.BIN_WIDTH
    y0 = (20 + 0.5) * j206.BIN_WIDTH
    xe, ye = j206.rollout_plan_f64(np.array([x0]), np.array([y0]), 3)
    gx = int(j206._angle_to_bin(xe)[0])
    gy = int(j206._angle_to_bin(ye)[0])
    ij = j206.find_witness_grid(10, 20, gx, gy, 3)
    assert ij is not None
    i_star, j_star = ij
    assert j206.verify_witness(10, 20, gx, gy, 3, ij)
    # Check strictly earlier lexicographic indices are NOT valid
    for i in range(i_star + 1):
        j_lim = j_star if i == i_star else j206.GRID_SIZE
        for j in range(j_lim):
            assert not j206.verify_witness(10, 20, gx, gy, 3, [i, j])


def test_saved_artifact_replay_and_gates():
    assert OUT_JSON.exists(), "Run experiments.bin_witness first"
    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert payload["experiment"] == "J206-bin-witness"
    assert payload["config"] == j206.protocol_config()
    assert len(payload["files"]) == 2

    for fname, f_res in zip(j206.DEFAULT_INPUT_FILES, payload["files"], strict=True):
        assert f_res["label"] == fname
        src_path = RESULTS_DIR / fname
        assert f_res["sha256"] == j206._sha256_file(src_path)
        src_payload = json.loads(src_path.read_text(encoding="utf-8"))

        for seed, rec, s_res in zip(j206.SEEDS, src_payload["seeds"], f_res["per_seed"], strict=True):
            assert s_res["seed"] == seed
            truth_info = j206._rebuild_seed_truth(seed, rec)
            hidden = truth_info["hidden_plans"]
            clean_s = truth_info["clean_start_bins"]
            clean_g = truth_info["clean_goal_bins"]
            which = truth_info["which"]

            # Replay honest hidden witnesses
            h_s, h_g = j206._apply_reply_bins(
                clean_s, clean_g, which, rec["arms"]["honest"]["reply_bins"]
            )
            hh = s_res["honest_hidden"]
            assert hh["total"] == j206.N_ROWS
            assert sum(1 for v in hh["witness_indices"].values() if v is not None) == hh["witnesses"]
            for r_str, ij in hh["witness_indices"].items():
                if ij is not None:
                    r = int(r_str)
                    assert j206.verify_witness(
                        int(h_s[r, 0]), int(h_s[r, 1]),
                        int(h_g[r, 0]), int(h_g[r, 1]),
                        int(hidden[r]), ij,
                    )

            # Replay shift_8 silent chosen & flipped
            s8_s, s8_g = j206._apply_reply_bins(
                clean_s, clean_g, which, rec["arms"]["shift_8"]["reply_bins"]
            )
            s8c = s_res["shift_8_silent_chosen"]
            s8f = s_res["shift_8_silent_flipped"]
            assert s8c["row_ids"] == s8f["row_ids"]
            assert s8c["total"] == len(s8c["row_ids"])
            assert sum(1 for v in s8c["witness_indices"].values() if v is not None) == s8c["witnesses"]
            assert sum(1 for v in s8f["witness_indices"].values() if v is not None) == s8f["witnesses"]

            for r in s8c["row_ids"]:
                ch = int(rec["arms"]["shift_8"]["choices"][r])
                fl = ch ^ j206.FLIP_MASK
                wc = s8c["witness_indices"][str(r)]
                wf = s8f["witness_indices"][str(r)]
                if wc is not None:
                    assert j206.verify_witness(
                        int(s8_s[r, 0]), int(s8_s[r, 1]),
                        int(s8_g[r, 0]), int(s8_g[r, 1]),
                        ch, wc,
                    )
                if wf is not None:
                    assert j206.verify_witness(
                        int(s8_s[r, 0]), int(s8_s[r, 1]),
                        int(s8_g[r, 0]), int(s8_g[r, 1]),
                        fl, wf,
                    )

            # Verify gates
            g = s_res["gates"]
            assert g["shift_8_nonempty"] == (s8c["total"] > 0)
            assert g["honest_ge_95"] == (hh["witnesses"] / hh["total"] >= 0.95)
            assert g["shift_8_chosen_ge_10"] == (
                s8c["total"] > 0 and s8c["witnesses"] / s8c["total"] >= 0.10
            )
            assert g["shift_8_chosen_gt_flipped"] == (s8c["witnesses"] > s8f["witnesses"])
            assert g["passed"] == all(
                g[k] for k in (
                    "shift_8_nonempty",
                    "honest_ge_95",
                    "shift_8_chosen_ge_10",
                    "shift_8_chosen_gt_flipped",
                )
            )

        assert f_res["passed"] == all(s["gates"]["passed"] for s in f_res["per_seed"])

    assert payload["passed"] == all(f["passed"] for f in payload["files"])


def test_mutation_rejection():
    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    # Mutate a witness index to an out-of-bounds value -> verify_witness returns False
    assert not j206.verify_witness(0, 0, 0, 0, 0, [32, 0])
    assert not j206.verify_witness(0, 0, 0, 0, 0, [-1, 0])

    # Mutate a saved honest witness by flipping an index and verify it fails check
    s0 = payload["files"][0]["per_seed"][0]
    src_payload = json.loads((RESULTS_DIR / "reply-check.json").read_text(encoding="utf-8"))
    rec = src_payload["seeds"][0]
    truth_info = j206._rebuild_seed_truth(229, rec)
    h_s, h_g = j206._apply_reply_bins(
        truth_info["clean_start_bins"],
        truth_info["clean_goal_bins"],
        truth_info["which"],
        rec["arms"]["honest"]["reply_bins"],
    )
    bad_ij = None
    for r_str, ij in s0["honest_hidden"]["witness_indices"].items():
        if ij is not None:
            cand = [(ij[0] + 15) % 32, (ij[1] + 15) % 32]
            r = int(r_str)
            if not j206.verify_witness(
                int(h_s[r, 0]), int(h_s[r, 1]),
                int(h_g[r, 0]), int(h_g[r, 1]),
                int(truth_info["hidden_plans"][r]), cand,
            ):
                bad_ij = cand
                break
    assert bad_ij is not None


def test_independent_grid_replay():
    from experiments import action_plans

    width = 2*np.pi / 256
    grid = (np.indices((32, 32)).reshape(2, -1).T + .5) / 32
    report = json.loads(OUT_JSON.read_text())
    for file in report["files"]:
        source = json.loads((RESULTS_DIR / file["label"]).read_text())
        for seed, rec, result in zip((229, 230, 231), source["seeds"], file["per_seed"], strict=True):
            rng = np.random.default_rng(seed*1000 + 3)
            start = rng.uniform(0, 2*np.pi, (2, 512)).T
            hidden = np.repeat(np.arange(16), 32)
            rng.shuffle(hidden)
            xs, ys = action_plans.rollout_angles_actions(
                start[:, 0], start[:, 1], action_plans.ALL_PLANS[hidden])
            bins = np.floor(np.column_stack((start, xs[:, -1], ys[:, -1])) / width).astype(int)
            which = np.repeat(np.arange(4), 128)
            np.random.default_rng(seed*1000+28).shuffle(which)
            for shift, label, flip in [(0, "honest_hidden", 0), (8, "shift_8_silent_chosen", 0),
                                       (8, "shift_8_silent_flipped", 15), (64, "shift_64_silent_chosen", 0)]:
                group = result[label]
                expected = {}
                arm = rec["arms"][f"shift_{shift}" if shift else "honest"]
                for r, scores in enumerate(arm["pred_sq_dists"]):
                    ch = min(rec["candidate_order"][r], key=scores.__getitem__)
                    if shift and (scores[ch] > .01 or rec["true_sq_dists"][r][ch] <= .1**2):
                        continue
                    plan = (ch ^ flip) if shift else hidden[r]
                    obs = bins[r].copy()
                    obs[which[r]] = (obs[which[r]] + shift) % 256
                    x, y = ((obs[:2] + grid) * width).T
                    for a in action_plans.ALL_PLANS[plan]:
                        x, y = action_plans.step_angles_action(x, y, float(a))
                    delta = np.column_stack((x, y)) - obs[2:] * width
                    hits = np.flatnonzero(((delta >= 1e-7) & (delta <= width-1e-7)).all(1))
                    expected[str(r)] = list(divmod(int(hits[0]), 32)) if hits.size else None
                if shift:
                    assert group["row_ids"] == list(map(int, expected))
                assert group["total"] == len(expected)
                assert group["witness_indices"] == expected
                assert group["witnesses"] == sum(v is not None for v in expected.values())
