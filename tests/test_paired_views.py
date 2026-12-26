"""CPU-only unit tests for J188 paired_views experiment (no training)."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import latent_time as j171
from experiments import paired_views as j188


def _make_synthetic_paired_views(seed: int = 42, n: int = 2048):
    q = j171.make_projection(np.random.default_rng(seed + 1), j188.STATE_DIM)
    mix = j188.make_mixing_matrix(np.random.default_rng(seed + 2), j188.OBS_DIM)
    rng = np.random.default_rng(seed + 3)
    x = rng.uniform(0.0, 2.0 * np.pi, size=n)
    y = rng.uniform(0.0, 2.0 * np.pi, size=n)
    z = j171.project_angles(x, y, q)
    v1 = j188.render_observations(z, mix, np.random.default_rng(seed + 4), j188.NOMINAL_NOISE_STD)
    v2 = j188.render_observations(z, mix, np.random.default_rng(seed + 5), j188.NOMINAL_NOISE_STD)
    return z, v1, v2


def test_fitter_signature_is_training_views_only():
    sig = inspect.signature(j188.fit_paired_view_encoder)
    assert list(sig.parameters.keys()) == ["v1_flat", "v2_flat", "data_span_dim", "bottleneck_dim"]


def test_synthetic_view_invariance_signal_preservation_and_pca_contrast():
    z, v1, v2 = _make_synthetic_paired_views(seed=7, n=4096)
    enc_proj, pca_proj = j188.fit_paired_view_encoder(v1, v2)

    assert enc_proj.shape == (j188.OBS_DIM, j188.BOTTLENECK_DIM)
    assert pca_proj.shape == (j188.OBS_DIM, j188.BOTTLENECK_DIM)

    # View invariance: matched pairs encoded by E are virtually identical
    e1, e2 = v1 @ enc_proj, v2 @ enc_proj
    p1, p2 = v1 @ pca_proj, v2 @ pca_proj
    perm = np.random.default_rng(99).permutation(len(v1))

    e_matched = j188.rms_distance(e1, e2)
    e_shuffled = j188.rms_distance(e1, e2[perm])
    p_matched = j188.rms_distance(p1, p2)

    assert e_matched < 1e-10
    assert e_shuffled > 1.0
    # PCA captures high-variance nuisance channels instead of invariant signal
    assert p_matched > 1.0
    assert p_matched > e_matched * 1e6

    # Signal preservation: linear regression from E-codes recovers clean z with near-zero error
    coef, _, _, _ = np.linalg.lstsq(e1, z.astype(np.float64), rcond=None)
    recon = e1 @ coef
    max_err = float(np.max(np.abs(recon - z.astype(np.float64))))
    assert max_err < 1e-6
    assert j188.numerical_rank(e1) == j188.BOTTLENECK_DIM


def _make_synthetic_seed_record(seed: int = 199) -> dict:
    rng = np.random.default_rng(seed)
    n = j188.TEST_TOTAL
    m = j188.NUM_PLANS
    hidden = np.repeat(np.arange(m, dtype=np.int32), j188.TEST_PER_PLAN)
    rng.shuffle(hidden)

    true_sq = np.ones((n, m), dtype=np.float64) * 2.0
    true_sq[np.arange(n), hidden] = 0.0
    cand_order = np.stack([rng.permutation(m) for _ in range(n)], axis=0).astype(np.int32)
    greedy_choices = np.zeros(n, dtype=np.int32)
    greedy_ties = np.zeros(n, dtype=np.int32)

    return {
        "seed": seed,
        "train_sequences": j188.TRAIN_SEQUENCES,
        "train_plan_counts": [j188.TRAIN_PER_PLAN] * m,
        "split_check": {
            "tolerance": 1e-6,
            "train_frames": 5,
            "test_plans": 16,
            "test_frames": 5,
            "min_train_test_linf": 0.1,
            "min_train_start_dup_linf": 0.1,
            "min_test_start_dup_linf": 0.1,
            "passed": True,
        },
        "diagnostics": {
            "obs_rank": 12,
            "diff_rank": 8,
            "bottleneck_rank": 4,
            "projected_rank": 4,
            "learned_matched_rms": 0.0,
            "learned_shuffled_rms": 2.0,
            "pca_matched_rms": 4.0,
            "pca_shuffled_rms": 5.0,
        },
        "hidden_plans": hidden.tolist(),
        "candidate_order": cand_order.tolist(),
        "true_sq_dists": true_sq.tolist(),
        "clean": {
            "trainable_param_count": j188.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "0" * 64,
            "final_fingerprint": f"{seed * 2:064x}",
            "losses": {"final_train_mse": 0.001, "mean_last_50_train_mse": 0.0012, "all_losses_finite": True},
            "pred_sq_dists": true_sq.tolist(),
        },
        "learned": {
            "trainable_param_count": j188.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "0" * 64,
            "final_fingerprint": f"{seed * 2 + 1:064x}",
            "losses": {"final_train_mse": 0.001, "mean_last_50_train_mse": 0.0012, "all_losses_finite": True},
            "nominal_pred_sq_dists": true_sq.tolist(),
            "shifted_pred_sq_dists": true_sq.tolist(),
            "shifted_greedy_choices": greedy_choices.tolist(),
            "shifted_greedy_step_tie_counts": greedy_ties.tolist(),
        },
    }


@pytest.mark.parametrize("damage", [
    lambda p: p.pop("config"),
    lambda p: p["seeds"].pop(),
    lambda p: p["seeds"][0]["clean"].update(trainable_param_count=100),
    lambda p: p["seeds"][0]["learned"].update(init_fingerprint="f" * 64),
    lambda p: p["seeds"][0]["train_plan_counts"].__setitem__(0, 63),
    lambda p: p["seeds"][0]["hidden_plans"].__setitem__(0, (p["seeds"][0]["hidden_plans"][0] + 1) % 16),
    lambda p: p["seeds"][0]["split_check"].update(min_train_test_linf=0.0),
    lambda p: p["seeds"][0]["diagnostics"].update(bottleneck_rank=73),
    lambda p: p["seeds"][0]["diagnostics"].update(learned_matched_rms=float("nan")),
    lambda p: p["seeds"][0]["clean"]["losses"].update(final_train_mse=float("nan")),
    lambda p: p["seeds"][0]["learned"]["shifted_pred_sq_dists"][0].__setitem__(0, -0.1),
    lambda p: p["seeds"][0]["candidate_order"][0].__setitem__(0, p["seeds"][0]["candidate_order"][0][1]),
    lambda p: p["seeds"][0]["learned"]["shifted_greedy_choices"].__setitem__(0, 16),
    lambda p: p["seeds"][0]["learned"]["shifted_greedy_step_tie_counts"].__setitem__(0, 5),
])
def test_mutation_rejection(damage):
    payload = {
        "experiment": "J188-paired-views",
        "config": j188.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in j188.SEEDS],
    }
    damage(payload)
    with pytest.raises(ValueError):
        j188.summarize_and_gate(payload)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_paired_views_independent_replay(suffix):
    path = Path(__file__).resolve().parents[1] / "notes" / "results" / f"paired-views{suffix}.json"
    assert path.exists(), "Run experiments.paired_views before running saved-file replay test"
    payload = json.loads(path.read_text())
    summary = payload["summary"]

    assert payload["experiment"] == "J188-paired-views"
    assert payload["config"] == j188.protocol_config()
    assert [r["seed"] for r in payload["seeds"]] == [199, 200, 201]
    assert j188.summarize_and_gate(payload) == summary

    all_passed = []
    agree_total = 0
    for row, report in zip(payload["seeds"], summary["per_seed"], strict=True):
        seed = row["seed"]
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16, dtype=np.int32), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, row["hidden_plans"])

        for shift in (3, 2, 1, 0):
            action = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + 0.65 + 0.35 * np.sin(y) + 0.4 * action, y + 0.45 + 0.30 * np.cos(x) - 0.3 * action)
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).standard_normal((64, 4)))[0]
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        idx = np.arange(512)
        truth = ((endpoints - endpoints[idx, hidden][:, None]) ** 2).sum(axis=-1)
        np.testing.assert_allclose(truth, row["true_sq_dists"], rtol=0, atol=5.1e-9)


        order = np.asarray(row["candidate_order"], dtype=np.int32)
        truth = np.asarray(row["true_sq_dists"], dtype=np.float64)
        idx = np.arange(512)

        def pick(mat):
            out = np.empty(len(mat), dtype=np.int32)
            for i in range(len(mat)):
                best = np.min(mat[i])
                for pid in order[i]:
                    if mat[i, pid] == best:
                        out[i] = pid
                        break
            return out

        clean_ch = pick(np.asarray(row["clean"]["pred_sq_dists"], dtype=np.float64))
        nom_ch = pick(np.asarray(row["learned"]["nominal_pred_sq_dists"], dtype=np.float64))
        sh_ch = pick(np.asarray(row["learned"]["shifted_pred_sq_dists"], dtype=np.float64))
        sg_ch = np.asarray(row["learned"]["shifted_greedy_choices"], dtype=np.int32)
        ora_ch = pick(truth)

        choices = {
            "clean": clean_ch,
            "learned_nominal": nom_ch,
            "learned_shifted": sh_ch,
            "shifted_greedy": sg_ch,
            "oracle": ora_ch,
        }
        ok_map = {}
        for name, ids in choices.items():
            ok = truth[idx, ids] <= 0.1 ** 2
            ok_map[name] = ok
            assert report["methods"][name]["success_count"] == int(ok.sum())
            assert report["methods"][name]["hidden_top1_count"] == int((ids == hidden).sum())

        for label, a, b in (
            ("nominal_vs_clean", "learned_nominal", "clean"),
            ("shifted_vs_clean", "learned_shifted", "clean"),
            ("shifted_vs_nominal", "learned_shifted", "learned_nominal"),
            ("shifted_vs_greedy", "learned_shifted", "shifted_greedy"),
        ):
            assert report["paired"][label] == {
                "wins": int((ok_map[a] & ~ok_map[b]).sum()),
                "losses": int((~ok_map[a] & ok_map[b]).sum()),
            }
        assert ok_map["oracle"].all()
        agree_cnt = int((nom_ch == sh_ch).sum())
        agree_total += agree_cnt
        assert report["nominal_shifted_agreement_count"] == agree_cnt

        diag = row["diagnostics"]
        c_cnt = int(ok_map["clean"].sum())
        n_cnt = int(ok_map["learned_nominal"].sum())
        s_cnt = int(ok_map["learned_shifted"].sum())
        g_rate = float(ok_map["shifted_greedy"].mean())
        seed_pass = (
            row["split_check"]["passed"] is True
            and row["clean"]["init_fingerprint"] == row["learned"]["init_fingerprint"]
            and diag["bottleneck_rank"] == 4
            and diag["projected_rank"] == 4
            and c_cnt / 512 >= 0.90
            and n_cnt / 512 >= 0.90
            and s_cnt / 512 >= 0.90
            and n_cnt >= 0.95 * c_cnt
            and s_cnt >= 0.95 * c_cnt
            and agree_cnt / 512 >= 0.95
            and (s_cnt / 512 - g_rate) >= 0.15
        )
        assert report["gates"]["passed"] == seed_pass
        all_passed.append(seed_pass)

    assert summary["pooled_nominal_shifted_agreement_count"] == agree_total
    assert summary["overall_pass"] == all(all_passed)
