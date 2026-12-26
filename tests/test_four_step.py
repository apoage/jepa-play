"""CPU-only unit tests for J182 four_step experiment (no training)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import four_step as j182
from experiments import latent_time as j171
from jepa_play import core


def _make_tiny_core(seed: int = 0) -> core.Core:
    cfg = core.Config(state=j182.STATE_DIM)
    return core.Core(cfg, jax.random.key(seed))


def test_matched_batch_indices_deterministic():
    key = jax.random.key(187 * 1000 + 4)
    idx_a = [
        jax.random.randint(jax.random.fold_in(key, s), (j182.BATCH_SEQUENCES,), 0, j182.TRAIN_SEQUENCES)
        for s in range(5)
    ]
    idx_b = [
        jax.random.randint(jax.random.fold_in(key, s), (j182.BATCH_SEQUENCES,), 0, j182.TRAIN_SEQUENCES)
        for s in range(5)
    ]
    for a, b in zip(idx_a, idx_b):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_no_future_input_in_recurrent_predictions():
    model = _make_tiny_core(1)
    rng = np.random.default_rng(42)
    z_seq_a = rng.standard_normal((4, 5, j182.STATE_DIM)).astype(np.float32)
    z_seq_b = z_seq_a.copy()
    z_seq_b[:, 1:, :] = rng.standard_normal((4, 4, j182.STATE_DIM)).astype(np.float32)

    pred_a = np.asarray(j182.predict_four_step_batch(model, jnp.asarray(z_seq_a)))
    pred_b = np.asarray(j182.predict_four_step_batch(model, jnp.asarray(z_seq_b)))
    assert np.allclose(pred_a, pred_b, atol=0.0, rtol=0.0)

    # Baseline does use z_seq[:, 1..3]
    base_a = np.asarray(j182.predict_baseline_batch(model, jnp.asarray(z_seq_a)))
    base_b = np.asarray(j182.predict_baseline_batch(model, jnp.asarray(z_seq_b)))
    assert not np.allclose(base_a[:, 1:, :], base_b[:, 1:, :])


def test_gradient_flows_through_earlier_predictions():
    model = _make_tiny_core(2)
    spec = j171.make_predictor_filter_spec(model)
    params, frozen = eqx.partition(model, spec)
    z_seq = jnp.asarray(np.random.default_rng(7).standard_normal((2, 5, j182.STATE_DIM)).astype(np.float32))

    # Gradient w.r.t. z0 on step-4 output must be nonzero and differ from 1-step
    def step4_from_z0(z0):
        return jnp.sum(model.think(z0, 4)[3] ** 2)

    grad_z0 = jax.grad(step4_from_z0)(z_seq[0, 0])
    assert np.all(np.isfinite(np.asarray(grad_z0)))
    assert float(jnp.linalg.norm(grad_z0)) > 0.0

    def int_loss_step4_only(p):
        m = eqx.combine(p, frozen)
        preds = j182.predict_four_step_batch(m, z_seq)
        return jnp.mean((preds[:, 3, :] - z_seq[:, 4, :]) ** 2)

    grads = jax.grad(int_loss_step4_only)(params)
    grad_norm = sum(float(jnp.sum(g ** 2)) for g in jax.tree.leaves(grads) if eqx.is_inexact_array(g))
    assert np.isfinite(grad_norm) and grad_norm > 0.0


def test_ties_counted_wrong():
    sq = np.array([[1.0, 1.0, 2.0, 3.0], [5.0, 2.0, 3.0, 4.0]])
    pred = j171.select_time(sq)
    assert int(pred[0]) == -1
    assert int(pred[1]) == 2


def _make_synthetic_seed_record(seed: int = 187) -> dict:
    """Build a valid synthetic replay record matching J182 schema."""
    tp = np.repeat(np.arange(1, 9, dtype=np.int32), 64)
    te = np.repeat(np.arange(9, 13, dtype=np.int32), 128)
    n = len(tp)

    oracle_p = np.ones((n, 8), dtype=np.float64) * 2.0
    oracle_p[np.arange(n), tp - 1] = 0.0
    oracle_e = np.ones((n, 12), dtype=np.float64) * 2.0
    oracle_e[np.arange(n), te - 1] = 0.0

    # Baseline gets early right, late wrong (50% late)
    base_p = oracle_p.copy()
    for i in range(n):
        if tp[i] >= 5 and i % 2 == 0:
            base_p[i, tp[i] - 1] = 5.0
            base_p[i, 0] = 0.1
    # Intervention gets all right
    int_p = oracle_p.copy()

    return {
        "seed": seed,
        "trainable_param_count": 16704,
        "train_sequences": 1024,
        "train_transitions": 4096,
        "init_fingerprint": {"baseline": f"init-{seed}", "intervention": f"init-{seed}"},
        "final_fingerprint": {"baseline": f"base-{seed}", "intervention": f"int-{seed}"},
        "losses": {
            "baseline": {"final_train_mse": 0.01, "mean_last_50_train_mse": 0.01, "all_losses_finite": True},
            "intervention": {"final_train_mse": 0.005, "mean_last_50_train_mse": 0.005, "all_losses_finite": True},
        },
        "split_check": {
            "tolerance": 1e-6,
            "train_frames": 5,
            "test_frames": 13,
            "min_train_test_linf": 0.1,
            "min_train_start_dup_linf": 0.1,
            "min_test_start_dup_linf": 0.1,
            "passed": True,
        },
        "true_times_primary": tp.tolist(),
        "true_times_extrap": te.tolist(),
        "sq_dist_primary": {
            "baseline": base_p.tolist(),
            "intervention": int_p.tolist(),
            "oracle": oracle_p.tolist(),
        },
        "sq_dist_extrap": {
            "baseline": oracle_e.tolist(),
            "intervention": oracle_e.tolist(),
            "oracle": oracle_e.tolist(),
        },
        "per_step_mse": {k: [0.01] * 12 for k in j182.ALL_METHODS},
        "mean_latent_norm": {k: [1.0] * 12 for k in j182.ALL_METHODS},
    }


def _independent_replay(rec: dict) -> dict:
    """Recompute counts, paired W/L, and gates without producer scoring helpers."""
    tp = np.asarray(rec["true_times_primary"], dtype=np.int32)
    te = np.asarray(rec["true_times_extrap"], dtype=np.int32)
    early = (tp >= 1) & (tp <= 4)
    late = (tp >= 5) & (tp <= 8)

    def argmin_strict(d: np.ndarray) -> np.ndarray:
        out = np.full(len(d), -1, dtype=np.int32)
        for i, row in enumerate(d):
            m = np.min(row)
            hits = np.where(row == m)[0]
            if len(hits) == 1:
                out[i] = hits[0] + 1
        return out

    ok_p = {
        k: argmin_strict(np.asarray(rec["sq_dist_primary"][k], dtype=np.float64)) == tp
        for k in ("baseline", "intervention", "oracle")
    }
    ok_e = {
        k: argmin_strict(np.asarray(rec["sq_dist_extrap"][k], dtype=np.float64)) == te
        for k in ("baseline", "intervention", "oracle")
    }
    wins_late = int(np.sum(ok_p["intervention"][late] & ~ok_p["baseline"][late]))
    losses_late = int(np.sum(~ok_p["intervention"][late] & ok_p["baseline"][late]))
    return {
        "int_early": float(np.mean(ok_p["intervention"][early])),
        "int_late": float(np.mean(ok_p["intervention"][late])),
        "base_late": float(np.mean(ok_p["baseline"][late])),
        "oracle_p": int(np.sum(ok_p["oracle"])),
        "oracle_e": int(np.sum(ok_e["oracle"])),
        "wins_late": wins_late,
        "losses_late": losses_late,
    }


def test_independent_replay_and_gates():
    rec = _make_synthetic_seed_record(187)
    ind = _independent_replay(rec)
    prod = j182.summarize_seed_replay(rec)

    assert prod["methods"]["intervention"]["acc_early"] == ind["int_early"]
    assert prod["methods"]["intervention"]["acc_late"] == ind["int_late"]
    assert prod["methods"]["baseline"]["acc_late"] == ind["base_late"]
    assert prod["methods"]["oracle"]["exact_primary"] == ind["oracle_p"] == 512
    assert prod["methods"]["oracle"]["exact_extrap"] == ind["oracle_e"] == 512
    assert prod["paired"]["intervention_vs_baseline"]["late"]["wins"] == ind["wins_late"]
    assert prod["paired"]["intervention_vs_baseline"]["late"]["losses"] == ind["losses_late"]
    assert prod["gates"]["passed"] is True


def test_mutation_rejection():
    base = _make_synthetic_seed_record(187)

    # Unbalanced primary times
    bad = copy.deepcopy(base)
    bad["true_times_primary"][0] = 2
    with pytest.raises(ValueError, match="unbalanced primary"):
        j182.summarize_seed_replay(bad)

    # Nonfinite distance
    bad = copy.deepcopy(base)
    bad["sq_dist_primary"]["intervention"][0][0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        j182.summarize_seed_replay(bad)

    # Bad shape
    bad = copy.deepcopy(base)
    bad["sq_dist_extrap"]["baseline"] = bad["sq_dist_extrap"]["baseline"][:-1]
    with pytest.raises(ValueError, match="bad sq_dist_extrap shape"):
        j182.summarize_seed_replay(bad)

    # Mismatched init fingerprint fails gate
    bad = copy.deepcopy(base)
    bad["init_fingerprint"]["intervention"] = "different"
    res = j182.summarize_seed_replay(bad)
    assert res["gates"]["matching_init"] is False
    assert res["gates"]["passed"] is False

    # Identical final fingerprints fail gate
    bad = copy.deepcopy(base)
    bad["final_fingerprint"]["intervention"] = bad["final_fingerprint"]["baseline"]
    res = j182.summarize_seed_replay(bad)
    assert res["gates"]["distinct_fitted_arms"] is False
    assert res["gates"]["passed"] is False

    # Failed split check fails gate
    bad = copy.deepcopy(base)
    bad["split_check"]["passed"] = False
    res = j182.summarize_seed_replay(bad)
    assert res["gates"]["split_ok"] is False
    assert res["gates"]["passed"] is False


def saved_run(suffix):
    path = Path(__file__).resolve().parents[1] / "notes" / "results" / f"four-step{suffix}.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_replay(suffix):
    payload = saved_run(suffix)
    summary = payload["summary"]
    rows = payload["seeds"]
    assert [r["seed"] for r in rows] == [187, 188, 189]
    assert len({fp for r in rows for fp in r["final_fingerprint"].values()}) == 6
    assert j182.summarize_and_gate(payload) == summary
    methods = ("baseline", "intervention", "oracle")
    parts = ("early", "late", "primary", "extrap")
    pooled = {part: {m: [] for m in methods} for part in parts}

    def check_counts(stats, paired, part, hits):
        for m, ok in hits.items():
            assert stats[m]["exact_" + part] == ok.sum()
            assert stats[m]["total_" + part] == len(ok)
            assert stats[m]["acc_" + part] == pytest.approx(ok.mean())
        b, i = hits["baseline"], hits["intervention"]
        key = "primary_all" if part == "primary" else part
        assert paired["intervention_vs_baseline"][key] == {
            "wins": int((i & ~b).sum()), "losses": int((b & ~i).sum())}

    passes, ceilings = [], []
    for r, report in zip(rows, summary["per_seed"], strict=True):
        assert min(v for k, v in r["split_check"].items() if k.startswith("min_")) >= 1e-6
        assert len(set(r["init_fingerprint"].values())) == 1
        assert set(r["init_fingerprint"].values()).isdisjoint(r["final_fingerprint"].values())
        for part in parts:
            task = "extrap" if part == "extrap" else "primary"
            times = np.asarray(r["true_times_" + task])
            expected = np.repeat(np.arange(9, 13), 128) if task == "extrap" else np.repeat(np.arange(1, 9), 64)
            np.testing.assert_array_equal(np.sort(times), expected)
            mask = {"early": times <= 4, "late": times > 4}.get(part, np.ones(512, bool))
            for m in methods:
                d = np.asarray(r["sq_dist_" + task][m])
                chosen = d[np.arange(512), times - 1]
                ok = ((d <= chosen[:, None]).sum(axis=1) == 1)[mask]
                pooled[part][m].append(ok)
            hits = {m: pooled[part][m][-1] for m in methods}
            assert hits["oracle"].all()
            check_counts(report["methods"], report["paired"], part, hits)
        be, bl, ie, il = [int(pooled[p][m][-1].sum())
                          for m in methods[:2] for p in ("early", "late")]
        passed = ie >= 231 and il >= 231 and il - bl >= 13 and be - ie <= 2
        assert report["gates"]["passed"] is passed
        assert report["gates"]["baseline_late_ceiling"] is (bl >= 244)
        passes.append(passed)
        ceilings.append(bl >= 244)
    for part in parts:
        check_counts(summary["pooled"], summary["paired_pooled"], part,
                     {m: np.concatenate(pooled[part][m]) for m in methods})
    assert summary["overall_pass"] is all(passes)
    assert summary["gates"]["any_baseline_late_ceiling"] is any(ceilings)


@pytest.mark.parametrize("damage", [
    lambda p: p.pop("config"),
    lambda p: p["seeds"].pop(),
    lambda p: p["seeds"][0].update(trainable_param_count=12),
    lambda p: p["seeds"][0]["split_check"].update(min_train_test_linf=0),
    lambda p: p["seeds"][0]["losses"]["baseline"].update(final_train_mse=float("nan")),
    lambda p: p["seeds"][0]["sq_dist_primary"]["baseline"][0].__setitem__(0, -1),
])
def test_bad_saved_run(damage):
    payload = saved_run("")
    damage(payload)
    with pytest.raises(ValueError):
        j182.summarize_and_gate(payload)
