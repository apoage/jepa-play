"""CPU-only unit tests for J185 action_gain experiment (no training)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import action_gain as j185
from experiments import action_plans as j183
from jepa_play import core


def _make_tiny_core(seed: int = 0) -> core.Core:
    cfg = core.Config(state=j185.STATE_DIM)
    return core.Core(cfg, jax.random.key(seed))


def test_zero_vector_parity_and_additive_parity_with_j183():
    model = _make_tiny_core(3)
    z0 = jnp.asarray(np.random.default_rng(1).standard_normal((j185.STATE_DIM,)).astype(np.float32))
    v_zero = jnp.zeros((2 * j185.STATE_DIM,), dtype=jnp.float32)

    s_think = np.asarray(model.think(z0, 1)[0])
    for arm in j185.ARMS:
        for a in (-1.0, 1.0):
            s = np.asarray(j185.action_step(model, v_zero, z0, jnp.float32(a), arm))
            np.testing.assert_allclose(s, s_think, atol=1e-6)

    v_nz = jnp.asarray(np.random.default_rng(2).standard_normal((2 * j185.STATE_DIM,)).astype(np.float32) * 0.2)
    for a in (-1.0, 1.0):
        s_j185 = np.asarray(j185.action_step(model, v_nz, z0, jnp.float32(a), "additive"))
        s_j183 = np.asarray(j183.action_step(model, v_nz, z0, jnp.float32(a)))
        np.testing.assert_allclose(s_j185, s_j183, atol=1e-6)


def test_multiplicative_formula():
    model = _make_tiny_core(5)
    z0 = jnp.asarray(np.random.default_rng(3).standard_normal((j185.STATE_DIM,)).astype(np.float32))
    v = jnp.asarray(np.random.default_rng(4).standard_normal((2 * j185.STATE_DIM,)).astype(np.float32) * 0.3)

    h = model.step_up(model.step_norm(z0))
    for a in (-1.0, 1.0):
        expected = np.asarray(z0 + model.step_down(jax.nn.gelu(h * (1.0 + a * v))))
        got = np.asarray(j185.action_step(model, v, z0, jnp.float32(a), "gain"))
        np.testing.assert_allclose(got, expected, atol=1e-6)


def test_no_teacher_forcing_and_greedy_consistency():
    model = _make_tiny_core(4)
    v = jnp.asarray(np.random.default_rng(2).standard_normal((2 * j185.STATE_DIM,)).astype(np.float32) * 0.1)
    rng = np.random.default_rng(9)
    z0 = jnp.asarray(rng.standard_normal((4, j185.STATE_DIM)).astype(np.float32))
    acts = jnp.asarray(j183.ALL_PLANS[:4])

    for arm in j185.ARMS:
        out_a = np.asarray(j185.predict_action_batch(model, v, z0, acts, arm))
        out_b = np.asarray(j185.predict_action_batch(model, v, z0, acts, arm))
        assert np.all(np.isfinite(out_a))
        np.testing.assert_array_equal(out_a, out_b)

        all_end = np.asarray(j185.predict_all_plans(model, v, z0[:1], arm))[0]
        for p in range(j185.NUM_PLANS):
            single = np.asarray(
                j185.predict_action_rollout(model, v, z0[0], jnp.asarray(j183.ALL_PLANS[p]), arm)
            )[-1]
            np.testing.assert_allclose(all_end[p], single, atol=1e-5)

        goals = jnp.asarray(all_end[:4])
        gc, ties = j185.greedy_rollout_batch(model, v, z0, goals, arm)
        gc_np, ties_np = np.asarray(gc), np.asarray(ties)
        assert gc_np.shape == (4,) and ties_np.shape == (4,)
        assert np.all((gc_np >= 0) & (gc_np < j185.NUM_PLANS))
        assert np.all((ties_np >= 0) & (ties_np <= j185.HORIZON))

    # Zero vector gives identical s_neg and s_pos, so all 4 greedy steps tie and break to -1 (plan 0)
    v_zero = jnp.zeros((2 * j185.STATE_DIM,), dtype=jnp.float32)
    gc_z, ties_z = j185.greedy_rollout_batch(model, v_zero, z0, z0, "gain")
    np.testing.assert_array_equal(np.asarray(gc_z), np.zeros(4, dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(ties_z), np.full(4, j185.HORIZON, dtype=np.int32))


def test_permutation_and_ties():
    sq = np.array([
        [0.05, 0.05, 0.5, 1.0],
        [0.2, 0.001, 0.3, 0.4],
    ], dtype=np.float64)
    order = np.array([
        [1, 0, 2, 3],
        [3, 2, 1, 0],
    ], dtype=np.int32)
    chosen, is_tie = j183.select_plan_with_order(sq, order)
    assert list(chosen) == [1, 1]
    assert list(is_tie) == [True, False]


def _make_synthetic_seed_record(seed: int = 193) -> dict:
    rng = np.random.default_rng(seed)
    n = j185.TEST_TOTAL
    m = j185.NUM_PLANS
    hidden = np.repeat(np.arange(m, dtype=np.int32), j185.TEST_PER_PLAN)
    rng.shuffle(hidden)

    true_sq = np.ones((n, m), dtype=np.float64) * 2.0
    true_sq[np.arange(n), hidden] = 0.0
    alt = (int(hidden[0]) + 1) % m
    true_sq[0, alt] = 0.005

    pred_sq_gain = true_sq.copy()
    pred_sq_add = true_sq.copy()
    # Make additive miss first 40 queries so gain beats additive by >= 3pp
    for i in range(40):
        wrong = (int(hidden[i]) + 2) % m
        pred_sq_add[i, wrong] = -0.0 if False else 0.0
        pred_sq_add[i, hidden[i]] = 1.0
        if i == 0:
            pred_sq_add[i, alt] = 1.0

    cand_order = np.stack([rng.permutation(m) for _ in range(n)], axis=0).astype(np.int32)
    shuf_perm = np.stack([np.roll(np.arange(m, dtype=np.int32), -1) for _ in range(n)], axis=0)
    greedy_choices = np.zeros(n, dtype=np.int32)
    greedy_ties = np.zeros(n, dtype=np.int32)

    return {
        "seed": seed,
        "train_sequences": j185.TRAIN_SEQUENCES,
        "train_plan_counts": [j185.TRAIN_PER_PLAN] * m,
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
        "hidden_plans": hidden.tolist(),
        "candidate_order": cand_order.tolist(),
        "shuffled_perm": shuf_perm.tolist(),
        "true_sq_dists": true_sq.tolist(),
        "arms": {
            "additive": {
                "trainable_param_count": 16832,
                "init_fingerprint": "0" * 64,
                "final_fingerprint": f"{seed * 2:064x}",
                "losses": {
                    "final_train_mse": 0.002,
                    "mean_last_50_train_mse": 0.0022,
                    "all_losses_finite": True,
                },
                "greedy_choices": greedy_choices.tolist(),
                "greedy_step_tie_counts": greedy_ties.tolist(),
                "pred_sq_dists": pred_sq_add.tolist(),
            },
            "gain": {
                "trainable_param_count": 16832,
                "init_fingerprint": "0" * 64,
                "final_fingerprint": f"{seed * 2 + 1:064x}",
                "losses": {
                    "final_train_mse": 0.001,
                    "mean_last_50_train_mse": 0.0012,
                    "all_losses_finite": True,
                },
                "greedy_choices": greedy_choices.tolist(),
                "greedy_step_tie_counts": greedy_ties.tolist(),
                "pred_sq_dists": pred_sq_gain.tolist(),
            },
        },
    }


def test_independent_replay_and_gates_synthetic():
    payload = {
        "experiment": "J185-action-gain",
        "config": j185.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in j185.SEEDS],
    }
    summary = j185.summarize_and_gate(payload)
    assert summary["overall_pass"] is True
    assert summary["gates"]["roadmap03_passed"] is True
    assert summary["paired_pooled"]["gain_vs_additive"]["wins"] == 3 * 40


@pytest.mark.parametrize("damage", [
    lambda p: p.pop("config"),
    lambda p: p["seeds"].pop(),
    lambda p: p["seeds"][0]["arms"]["gain"].update(trainable_param_count=100),
    lambda p: p["seeds"][0]["arms"]["gain"].update(init_fingerprint="f" * 64),
    lambda p: p["seeds"][0]["train_plan_counts"].__setitem__(0, 63),
    lambda p: p["seeds"][0]["hidden_plans"].__setitem__(0, (p["seeds"][0]["hidden_plans"][0] + 1) % 16),
    lambda p: p["seeds"][0]["split_check"].update(min_train_test_linf=0.0),
    lambda p: p["seeds"][0]["arms"]["additive"]["losses"].update(final_train_mse=float("nan")),
    lambda p: p["seeds"][0]["arms"]["gain"]["pred_sq_dists"][0].__setitem__(0, -0.1),
    lambda p: p["seeds"][0]["candidate_order"][0].__setitem__(0, p["seeds"][0]["candidate_order"][0][1]),
    lambda p: p["seeds"][0]["shuffled_perm"][0].__setitem__(0, p["seeds"][0]["shuffled_perm"][0][1]),
    lambda p: p["seeds"][0]["arms"]["gain"]["greedy_choices"].__setitem__(0, 16),
    lambda p: p["seeds"][0]["arms"]["gain"]["greedy_step_tie_counts"].__setitem__(0, 5),
])
def test_mutation_rejection(damage):
    payload = {
        "experiment": "J185-action-gain",
        "config": j185.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in j185.SEEDS],
    }
    damage(payload)
    with pytest.raises(ValueError):
        j185.summarize_and_gate(payload)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_action_gain(suffix):
    path = Path(__file__).resolve().parents[1] / "notes" / "results" / f"action-gain{suffix}.json"
    payload = json.loads(path.read_text())
    summary = payload["summary"]
    assert j185.summarize_and_gate(payload) == summary

    all_fps = [
        r["arms"][arm]["final_fingerprint"] for r in payload["seeds"] for arm in j185.ARMS
    ]
    assert len(set(all_fps)) == 6

    passed = []
    roadmap03_all = []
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
        shuf_perm = np.asarray(row["shuffled_perm"], dtype=np.int32)

        def pick(mat):
            out = np.empty(len(mat), dtype=np.int32)
            for i in range(len(mat)):
                best = np.min(mat[i])
                for pid in order[i]:
                    if mat[i, pid] == best:
                        out[i] = pid
                        break
            return out

        arm_ok = {}
        for arm in j185.ARMS:
            a_rec = row["arms"][arm]
            assert a_rec["init_fingerprint"] == row["arms"]["additive"]["init_fingerprint"]
            pred = np.asarray(a_rec["pred_sq_dists"], dtype=np.float64)
            shuf = np.take_along_axis(pred, shuf_perm, axis=1)
            choices = {
                "learned": pick(pred),
                "shuffled": pick(shuf),
                "greedy": np.asarray(a_rec["greedy_choices"], dtype=np.int32),
                "oracle": pick(truth),
            }
            arm_ok[arm] = {}
            for name, ids in choices.items():
                selected = truth[idx, ids]
                ok = selected <= 0.1 ** 2
                arm_ok[arm][name] = ok
                stats = report["arms"][arm]["methods"][name]
                assert stats["success_count"] == int(ok.sum())
                assert stats["hidden_top1_count"] == int((ids == hidden).sum())
                assert stats["mean_true_rank"] == pytest.approx(float(1 + (truth < selected[:, None]).sum(axis=1).mean()))
            assert arm_ok[arm]["oracle"].all()

        gl, gs, gg, al = (
            arm_ok["gain"]["learned"],
            arm_ok["gain"]["shuffled"],
            arm_ok["gain"]["greedy"],
            arm_ok["additive"]["learned"],
        )
        for key, other in (
            ("gain_vs_additive", al),
            ("gain_vs_shuffled", gs),
            ("gain_vs_greedy", gg),
        ):
            assert report["paired"][key] == {
                "wins": int((gl & ~other).sum()),
                "losses": int((~gl & other).sum()),
            }
        rm03 = (gl.mean() >= 0.90) and ((gl.mean() - gs.mean()) >= 0.15) and ((gl.mean() - gg.mean()) >= 0.15)
        ok_seed = rm03 and ((gl.mean() - al.mean()) >= 0.03)
        assert report["gates"]["roadmap03_passed"] == bool(rm03)
        assert report["gates"]["passed"] == bool(ok_seed)
        roadmap03_all.append(bool(rm03))
        passed.append(bool(ok_seed))

    assert summary["gates"]["roadmap03_passed"] == all(roadmap03_all)
    assert summary["overall_pass"] == all(passed)
