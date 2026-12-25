"""CPU unit tests and independent replay verification for experiments/latent_time.py."""
import copy
import json

import equinox as eqx
import jax
import numpy as np
import pytest

from experiments import latent_time as lt
from jepa_play import core


def test_simultaneous_update():
    x = np.array([0.3, 1.7, 5.9])
    y = np.array([2.1, 4.4, 0.2])
    nx, ny = lt.step_angles(x, y)
    exp_x = np.mod(x + 0.65 + 0.35 * np.sin(y), 2.0 * np.pi)
    exp_y = np.mod(y + 0.45 + 0.30 * np.cos(x), 2.0 * np.pi)
    np.testing.assert_allclose(nx, exp_x, atol=1e-12)
    np.testing.assert_allclose(ny, exp_y, atol=1e-12)
    # Ensure y' uses old x, not nx
    wrong_y = np.mod(y + 0.45 + 0.30 * np.cos(exp_x), 2.0 * np.pi)
    assert np.max(np.abs(ny - wrong_y)) > 1e-2


def test_projection_orthonormal_rows():
    rng = np.random.default_rng(171)
    q = lt.make_projection(rng, state_dim=64)
    assert q.shape == (4, 64)
    np.testing.assert_allclose(q @ q.T, np.eye(4), atol=1e-12)
    z = lt.project_angles(np.array([0.5]), np.array([1.2]), q)
    assert z.shape == (1, 64)
    # Norm squared of [sin x, cos x, sin y, cos y] is 2.0
    np.testing.assert_allclose(np.sum(z**2, axis=-1), [2.0], atol=1e-5)


def test_select_time_ties_are_wrong():
    dists = np.array([
        [5.0, 2.0, 0.5, 1.0, 3.0, 4.0, 6.0, 7.0],  # unique min at t=3
        [1.0, 0.5, 0.5, 2.0, 3.0, 4.0, 5.0, 6.0],  # tie at t=2,3 -> -1
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # all tied -> -1
        [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0],  # unique min at t=8
    ])
    got = lt.select_time(dists)
    np.testing.assert_array_equal(got, np.array([3, -1, -1, 8]))


def test_leakage_check_detects_overlap_and_duplicates():
    rng = np.random.default_rng(42)
    tr0 = rng.normal(size=(32, 64)).astype(np.float32)
    tr1 = rng.normal(size=(32, 64)).astype(np.float32)
    te_traj = rng.normal(size=(16, 9, 64)).astype(np.float32)

    ok = lt.check_disjoint_leakage(tr0, tr1, te_traj, tol=1e-6)
    assert ok["passed"] is True

    # Inject overlap within tolerance at t=5
    te_bad = te_traj.copy()
    te_bad[3, 5, :] = tr1[7, :] + 5e-7
    bad = lt.check_disjoint_leakage(tr0, tr1, te_bad, tol=1e-6)
    assert bad["passed"] is False

    # Inject duplicate test start
    te_dup = te_traj.copy()
    te_dup[4, 0, :] = te_dup[1, 0, :]
    bad_dup = lt.check_disjoint_leakage(tr0, tr1, te_dup, tol=1e-6)
    assert bad_dup["passed"] is False


def test_only_predictor_leaves_trainable():
    cfg = core.Config(state=64)
    model = core.Core(cfg, jax.random.key(0))
    spec = lt.make_predictor_filter_spec(model)
    trainable, _ = eqx.partition(model, spec)
    # LayerNorm(64)=128, Linear(64,128)=8320, Linear(128,64)=8256 -> 16704
    assert lt.count_array_leaves(trainable) == 16704
    # Non-predictor leaves must be None in trainable partition
    assert trainable.words is None
    assert trainable.start is None
    assert trainable.head.weight is None
    assert trainable.to_state.weight is None


def test_replay_json_and_tamper_rejection():
    if not lt.OUT_JSON.exists():
        pytest.skip("latent-time.json not generated yet")
    payload = json.loads(lt.OUT_JSON.read_text())
    assert payload["experiment"] == "J171-latent-time"
    assert payload["config"]["seeds"] == list(lt.SEEDS)
    assert len(payload["seeds"]) == 3

    replayed = lt.summarize_and_gate(payload)
    assert replayed == payload["summary"]

    # Coverage check: 512 queries, 64 per time 1..8
    for s in payload["seeds"]:
        tt = np.asarray(s["true_times"])
        assert len(tt) == lt.TEST_TOTAL
        counts = [int(np.sum(tt == t)) for t in range(1, lt.HORIZON + 1)]
        assert counts == [lt.TEST_PER_TIME] * lt.HORIZON
        assert s["trainable_param_count"] == 16704
        assert s["leakage"]["passed"] is True
        # No vectors, weights, or absolute paths in JSON keys
        raw_text = json.dumps(s)
        assert "/home/" not in raw_text and "/run/" not in raw_text

    # Tamper rejection: flipping one query's true_time breaks summary match
    tampered = copy.deepcopy(payload)
    orig = tampered["seeds"][0]["true_times"][0]
    tampered["seeds"][0]["true_times"][0] = 1 if orig != 1 else 2
    tampered_summary = lt.summarize_and_gate(tampered)
    assert tampered_summary != payload["summary"]


def test_independent_timing_replay():
    """Rebuild the world, split and decisions without producer helpers."""
    payload = json.loads(lt.OUT_JSON.read_text())
    summary = payload["summary"]
    assert payload["config"] == dict(seeds=[171, 172, 173], batch_size=128, horizon=8,
        leak_tol=1e-6, learning_rate=.001, ridge_alpha=.0001, state_dim=64,
        test_per_time=64, test_total=512, train_starts=4096, train_steps=2000)
    outcomes = []
    for seed, row, report in zip(range(171, 174), payload["seeds"], summary["per_seed"], strict=True):
        assert seed == row["seed"] == report["seed"]
        rng = np.random.default_rng(seed * 1000 + 1)
        projection = np.linalg.qr(rng.standard_normal((64, 4)))[0].T

        def trajectory(stream, n, steps):
            rng = np.random.default_rng(seed * 1000 + stream)
            x, y = rng.uniform(0, 2*np.pi, (2, n))
            states = []
            for _ in range(steps + 1):
                features = np.array([np.sin(x), np.cos(x), np.sin(y), np.cos(y)])
                states.append((features.T @ projection).astype(np.float32))
                x, y = (x+.65+.35*np.sin(y)) % (2*np.pi), (y+.45+.30*np.cos(x)) % (2*np.pi)
            return np.stack(states, axis=1), rng

        train, _ = trajectory(2, 4096, 1)
        test, rng = trajectory(3, 512, 8)
        times = np.repeat(np.arange(1, 9), 64)
        rng.shuffle(times)
        np.testing.assert_array_equal(times, row["true_times"])
        # Any pair close in L-infinity must also be close on coordinate zero.
        points = np.vstack([train.reshape(-1, 64), test.reshape(-1, 64)]).astype(float)
        points = points[points[:, 0].argsort()]
        ends = np.searchsorted(points[:, 0], points[:, 0]+1e-6, side="right")
        for i in np.flatnonzero(ends > np.arange(len(points))+1):
            assert (np.abs(points[i+1:ends[i]]-points[i]).max(axis=1) > 1e-6).all()

        goals = test[np.arange(512), times]
        expected = np.square(test[:, 1:] - goals[:, None]).sum(axis=2)
        np.testing.assert_allclose(row["sq_dist_curves"]["oracle"], expected, atol=1e-6)
        results = {}
        for method in ("core", "linear_extrap", "affine_ridge", "oracle"):
            dist = np.asarray(row["sq_dist_curves"][method])
            errors = np.asarray(row["step_sq_errors"][method])
            assert dist.shape == errors.shape == (512, 8)
            assert np.isfinite(dist).all() and (dist >= 0).all()
            assert np.isfinite(errors).all() and (errors >= 0).all()
            np.testing.assert_allclose(dist[np.arange(512), times-1]/64,
                                       errors[np.arange(512), times-1], atol=6e-9)
            ordered = np.sort(dist, axis=1)
            assert (ordered[:, 1] > ordered[:, 0]).all()
            correct = dist[np.arange(512), times-1] == ordered[:, 0]
            m = report["methods"][method]
            assert m["exact_by_time"] == [correct[times == t].sum() for t in range(1, 9)]
            np.testing.assert_allclose(m["per_time_mse"], errors.mean(axis=0))
            results[method] = correct
        early = times <= 4
        late = ~early
        ok = results["core"]
        passed = results["oracle"].all() and ok[early].sum() >= 231 and ok[late].sum() >= 231
        for other in ("linear_extrap", "affine_ridge"):
            ref = results[other]
            passed = passed and ok[late].sum() - ref[late].sum() >= 39
            assert report["paired"]["core_vs_"+other]["t_5_8"] == dict(
                wins=(ok & ~ref & late).sum(), losses=(ref & ~ok & late).sum())
        assert report["gates"]["passed"] == bool(passed)
        outcomes.append(passed)
    assert summary["overall_pass"] == all(outcomes)
