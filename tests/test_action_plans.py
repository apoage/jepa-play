"""CPU-only unit tests for J183 action_plans experiment (no training)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import action_plans as j183
from experiments import latent_time as j171
from jepa_play import core


def _make_tiny_core(seed: int = 0) -> core.Core:
    cfg = core.Config(state=j183.STATE_DIM)
    return core.Core(cfg, jax.random.key(seed))


def test_action_dynamics_effect():
    x = np.array([0.2, 6.1], dtype=np.float64)
    y = np.array([1.0, 0.1], dtype=np.float64)
    bx, by = j171.step_angles(x, y)
    px, py = j183.step_angles_action(x, y, 1.0)
    mx, my = j183.step_angles_action(x, y, -1.0)

    two_pi = 2.0 * np.pi
    np.testing.assert_allclose(px, np.mod(bx + 0.4, two_pi))
    np.testing.assert_allclose(py, np.mod(by - 0.3, two_pi))
    np.testing.assert_allclose(mx, np.mod(bx - 0.4, two_pi))
    np.testing.assert_allclose(my, np.mod(by + 0.3, two_pi))
    assert not np.allclose(px, mx)
    assert not np.allclose(py, my)


def test_action_vector_effect_and_zero_init():
    model = _make_tiny_core(3)
    z0 = jnp.asarray(np.random.default_rng(1).standard_normal((j183.STATE_DIM,)).astype(np.float32))
    v_zero = jnp.zeros((2 * j183.STATE_DIM,), dtype=jnp.float32)

    s_neg_0 = np.asarray(j183.action_step(model, v_zero, z0, jnp.float32(-1.0)))
    s_pos_0 = np.asarray(j183.action_step(model, v_zero, z0, jnp.float32(1.0)))
    s_think = np.asarray(model.think(z0, 1)[0])
    np.testing.assert_allclose(s_neg_0, s_think, atol=1e-6)
    np.testing.assert_allclose(s_pos_0, s_think, atol=1e-6)

    v_nz = jnp.ones((2 * j183.STATE_DIM,), dtype=jnp.float32) * 0.25
    s_neg_1 = np.asarray(j183.action_step(model, v_nz, z0, jnp.float32(-1.0)))
    s_pos_1 = np.asarray(j183.action_step(model, v_nz, z0, jnp.float32(1.0)))
    assert not np.allclose(s_neg_1, s_pos_1)


def test_no_teacher_forcing_and_finite_outputs():
    model = _make_tiny_core(4)
    v = jnp.asarray(np.random.default_rng(2).standard_normal((2 * j183.STATE_DIM,)).astype(np.float32) * 0.1)
    rng = np.random.default_rng(9)
    z0 = jnp.asarray(rng.standard_normal((4, j183.STATE_DIM)).astype(np.float32))
    acts = jnp.asarray(j183.ALL_PLANS[:4])

    out_a = np.asarray(j183.predict_action_batch(model, v, z0, acts))
    out_b = np.asarray(j183.predict_action_batch(model, v, z0, acts))
    assert np.all(np.isfinite(out_a))
    np.testing.assert_array_equal(out_a, out_b)

    # All 16 plans from z0 only match individual rollout terminal states
    all_end = np.asarray(j183.predict_all_plans(model, v, z0[:1]))[0]  # (16, 64)
    for p in range(j183.NUM_PLANS):
        single = np.asarray(j183.predict_action_rollout(model, v, z0[0], jnp.asarray(j183.ALL_PLANS[p])))[-1]
        np.testing.assert_allclose(all_end[p], single, atol=1e-5)

    # Greedy chooses valid plan IDs without simulator access
    goals = jnp.asarray(all_end[:4])
    gc = np.asarray(j183.greedy_rollout_batch(model, v, z0, goals))
    assert gc.shape == (4,)
    assert np.all((gc >= 0) & (gc < j183.NUM_PLANS))


def test_equivalence_and_tie_breaking():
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

    # Candidate permutation equivariance when unique min
    perm = np.array([2, 0, 3, 1], dtype=np.int32)
    inv_perm = np.argsort(perm)
    sq_perm = sq[1:2, perm]
    order_perm = inv_perm[order[1:2]]
    chosen_perm, _ = j183.select_plan_with_order(sq_perm, order_perm)
    assert int(perm[chosen_perm[0]]) == int(chosen[1])


def test_split_check_detects_overlap_and_dups():
    rng = np.random.default_rng(11)
    tr = rng.standard_normal((16, 5, j183.STATE_DIM)).astype(np.float64)
    te = rng.standard_normal((8, 16, 5, j183.STATE_DIM)).astype(np.float64)
    res_ok = j183.check_split_disjoint(tr, te, tol=1e-6)
    assert res_ok["passed"] is True

    te_leak = te.copy()
    te_leak[3, 7, 2] = tr[5, 4] + 1e-8
    res_leak = j183.check_split_disjoint(tr, te_leak, tol=1e-6)
    assert res_leak["passed"] is False

    tr_dup = tr.copy()
    tr_dup[2, 0] = tr_dup[0, 0]
    res_dup = j183.check_split_disjoint(tr_dup, te, tol=1e-6)
    assert res_dup["passed"] is False


def _make_synthetic_seed_record(seed: int = 190) -> dict:
    rng = np.random.default_rng(seed)
    n = j183.TEST_TOTAL
    m = j183.NUM_PLANS
    hidden = np.repeat(np.arange(m, dtype=np.int32), j183.TEST_PER_PLAN)
    rng.shuffle(hidden)

    true_sq = np.ones((n, m), dtype=np.float64) * 2.0
    true_sq[np.arange(n), hidden] = 0.0
    # Make plan 0 equivalent to hidden for query 0 if hidden[0] != 0
    alt = (int(hidden[0]) + 1) % m
    true_sq[0, alt] = 0.005  # L2 < 0.10

    pred_sq = true_sq.copy()
    # Shuffled perm that shifts every index by +1 mod 16 so shuffled fails
    cand_order = np.stack([rng.permutation(m) for _ in range(n)], axis=0).astype(np.int32)
    shuf_perm = np.stack([np.roll(np.arange(m, dtype=np.int32), -1) for _ in range(n)], axis=0)
    # Greedy always picks plan 0 (so succeeds only ~1/16)
    greedy_choices = np.zeros(n, dtype=np.int32)

    return {
        "seed": seed,
        "trainable_param_count": 16832,
        "train_sequences": j183.TRAIN_SEQUENCES,
        "train_plan_counts": [j183.TRAIN_PER_PLAN] * m,
        "init_fingerprint": "0" * 64,
        "final_fingerprint": f"{seed:064x}",
        "losses": {
            "final_train_mse": 0.001,
            "mean_last_50_train_mse": 0.0012,
            "all_losses_finite": True,
        },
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
        "greedy_choices": greedy_choices.tolist(),
        "pred_sq_dists": pred_sq.tolist(),
        "true_sq_dists": true_sq.tolist(),
    }


def _independent_replay_seed(rec: dict) -> dict:
    """Independently score a seed record without calling producer helpers."""
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    order = np.asarray(rec["candidate_order"], dtype=np.int32)
    shuf = np.asarray(rec["shuffled_perm"], dtype=np.int32)
    greedy = np.asarray(rec["greedy_choices"], dtype=np.int32)
    pred_sq = np.asarray(rec["pred_sq_dists"], dtype=np.float64)
    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    tol_sq = 0.10 ** 2

    def pick(mat):
        out = np.empty(len(mat), dtype=np.int32)
        for i in range(len(mat)):
            best = np.min(mat[i])
            for pid in order[i]:
                if mat[i, pid] == best:
                    out[i] = pid
                    break
        return out

    shuf_sq = np.array([pred_sq[i, shuf[i]] for i in range(len(pred_sq))])
    l_ch = pick(pred_sq)
    s_ch = pick(shuf_sq)
    o_ch = pick(true_sq)
    idx = np.arange(len(pred_sq))
    return {
        "learned_ok": int(np.sum(true_sq[idx, l_ch] <= tol_sq)),
        "shuffled_ok": int(np.sum(true_sq[idx, s_ch] <= tol_sq)),
        "greedy_ok": int(np.sum(true_sq[idx, greedy] <= tol_sq)),
        "oracle_ok": int(np.sum(true_sq[idx, o_ch] <= tol_sq)),
        "equiv_multi": int(np.sum(np.sum(true_sq <= tol_sq, axis=1) > 1)),
    }


def test_independent_replay_and_gates():
    payload = {
        "experiment": "J183-action-plans",
        "config": j183.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in j183.SEEDS],
    }
    summary = j183.summarize_and_gate(payload)
    assert summary["overall_pass"] is True

    for raw, sr in zip(payload["seeds"], summary["per_seed"]):
        ind = _independent_replay_seed(raw)
        assert sr["methods"]["learned"]["success_count"] == ind["learned_ok"] == 512
        assert sr["methods"]["shuffled"]["success_count"] == ind["shuffled_ok"]
        assert sr["methods"]["greedy"]["success_count"] == ind["greedy_ok"]
        assert sr["methods"]["oracle"]["success_count"] == ind["oracle_ok"] == 512
        assert sr["equiv_plan_multi_count"] == ind["equiv_multi"] == 1


@pytest.mark.parametrize("damage", [
    lambda p: p.pop("config"),
    lambda p: p["seeds"].pop(),
    lambda p: p["seeds"][0].update(trainable_param_count=100),
    lambda p: p["seeds"][0]["train_plan_counts"].__setitem__(0, 63),
    lambda p: p["seeds"][0]["hidden_plans"].__setitem__(0, (p["seeds"][0]["hidden_plans"][0] + 1) % 16),
    lambda p: p["seeds"][0]["split_check"].update(min_train_test_linf=0.0),
    lambda p: p["seeds"][0]["losses"].update(final_train_mse=float("nan")),
    lambda p: p["seeds"][0]["pred_sq_dists"][0].__setitem__(0, -0.1),
    lambda p: p["seeds"][0]["candidate_order"][0].__setitem__(0, p["seeds"][0]["candidate_order"][0][1]),
    lambda p: p["seeds"][0]["shuffled_perm"][0].__setitem__(0, p["seeds"][0]["shuffled_perm"][0][1]),
    lambda p: p["seeds"][0]["greedy_choices"].__setitem__(0, 16),
])
def test_mutation_rejection(damage):
    payload = {
        "experiment": "J183-action-plans",
        "config": j183.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in j183.SEEDS],
    }
    damage(payload)
    with pytest.raises(ValueError):
        j183.summarize_and_gate(payload)


def test_prefilter_minimum_uses_full_coordinates():
    a = np.array([[0., 0.], [1., 0.]])
    b = np.array([[0.01, 1.], [1.1, 0.2]])
    for chunk in (1, 2):
        got = j183.min_pairwise_linf_prefilter(a, b, chunk=chunk, pre_dims=1)
        assert got == pytest.approx(0.2)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_plans(suffix):
    path = Path(__file__).resolve().parents[1] / "notes" / "results" / f"action-plans{suffix}.json"
    payload = json.loads(path.read_text())
    summary = payload["summary"]
    assert j183.summarize_and_gate(payload) == summary
    assert len({r["final_fingerprint"] for r in payload["seeds"]}) == 3
    passed = []
    pooled = {k: [] for k in ("learned", "shuffled", "greedy", "oracle")}
    for row, report in zip(payload["seeds"], summary["per_seed"], strict=True):
        seed = row["seed"]
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2*np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16, dtype=np.int32), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, row["hidden_plans"])
        # Execute all plans independently, including the selected and hidden ones.
        for shift in (3, 2, 1, 0):
            action = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + .65 + .35*np.sin(y) + .4*action, y + .45 + .30*np.cos(x) - .3*action)
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        q = np.linalg.qr(np.random.default_rng(seed*1000+1).standard_normal((64, 4)))[0]
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        idx = np.arange(512)
        truth = ((endpoints - endpoints[idx, hidden][:, None])**2).sum(axis=-1)
        np.testing.assert_allclose(truth, row["true_sq_dists"], rtol=0, atol=5.1e-9)
        pred = np.array(row["pred_sq_dists"])
        shuffled = np.take_along_axis(pred, np.array(row["shuffled_perm"]), axis=1)
        choices = {"greedy": np.array(row["greedy_choices"])}
        for name, distances in (("learned", pred), ("shuffled", shuffled), ("oracle", truth)):
            assert (np.sort(distances)[:, 1] > distances.min(axis=1)).all()
            choices[name] = distances.argmin(axis=1)
        success = {}
        for name, ids in choices.items():
            selected = truth[idx, ids]
            success[name] = selected <= .1**2
            pooled[name].append(success[name])
            stats = report["methods"][name]
            assert stats["success_count"] == success[name].sum()
            assert stats["hidden_top1_count"] == (ids == hidden).sum()
            assert stats["mean_true_rank"] == 1 + (truth < selected[:, None]).sum(axis=1).mean()
        assert report["equiv_plan_multi_count"] == ((truth <= .1**2).sum(axis=1) > 1).sum()
        assert success["oracle"].all()
        learned = success["learned"]
        ok = learned.sum() >= 461
        for arm in ("greedy", "shuffled"):
            other = success[arm]
            assert report["paired"]["learned_vs_" + arm] == {
                "wins": int((learned & ~other).sum()), "losses": int((~learned & other).sum())}
            ok &= learned.sum() - other.sum() >= 77
        assert report["gates"]["passed"] == ok
        passed.append(ok)
    for name, masks in pooled.items():
        assert summary["pooled"][name]["success_count"] == np.sum(masks)
    assert summary["overall_pass"] == all(passed)
