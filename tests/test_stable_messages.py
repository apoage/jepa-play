"""Unit tests for J46 stability-regularized message passing (no training or checkpoint runs)."""
import json
import numpy as np

from experiments import chain_messages as j45
from experiments import stable_messages as j46


def test_j45_endpoint_state_matches_forward_one():
    params = j45.init_params(2)
    edges = [("a", "b"), ("b", "c"), ("c", "d")]
    A, x, y = j45.build_adjacency_matrix(edges, "a", "d")
    h = np.asarray(j45.endpoint_state(params, A, x, y, 3))
    logits_from_h = h @ np.asarray(params["V"]) + np.asarray(params["b"])
    logits_direct = np.asarray(j45.forward_one(params, A, x, y, 3))
    assert h.shape == (j45.CHANNELS,)
    assert np.allclose(logits_from_h, logits_direct, atol=1e-6)


def test_stability_regularizer_fixtures():
    # Exact fixed points and zero mixed states -> R == 0
    h = np.zeros((6, j45.CHANNELS), dtype=np.float32)
    h[0, :] = 0.5
    h[2, :] = 0.5
    h[1, :] = -0.3
    h[3, :] = -0.3
    assert np.isclose(float(j46.stability_regularizer(h)), 0.0, atol=1e-7)

    # All four residual rows equal to 1.0 -> mean(square) == 1.0
    h2 = np.zeros((6, j45.CHANNELS), dtype=np.float32)
    h2[2, :] = 1.0  # h_ff - h_f = 1
    h2[3, :] = 1.0  # h_rr - h_r = 1
    h2[4, :] = 1.0  # h_fr = 1
    h2[5, :] = 1.0  # h_rf = 1
    assert np.isclose(float(j46.stability_regularizer(h2)), 1.0, atol=1e-6)


def test_saved_j46_counts_and_gate_independent():
    report = json.loads(j46.RESULT_JSON.read_text())
    j45_ref = json.loads(j46.J45_RESULT_JSON.read_text())
    j44_ref = json.loads(j46.J44_RESULT_JSON.read_text())

    passes = []
    for ref44 in j44_ref["seeds"]:
        seed_str = str(ref44["seed"])
        s = report["seeds"][seed_str]
        s45 = j45_ref["seeds"][seed_str]
        assert s["leakage"]["passed"]
        assert s["n_params"] == 563
        base44 = {r["card_idx"]: r for r in ref44["cards"]}
        base45 = {r["card_idx"]: r for r in s45["records"]}
        assert len(s["records"]) == 480
        assert len(base44) == len(ref44["cards"]) == len(base45) == len(s45["records"]) == 480
        assert s["seed"] == s45["seed"] == ref44["seed"]
        assert {r["card_idx"] for r in s["records"]} == set(base44) == set(base45)
        for r in s["records"]:
            b44 = base44[r["card_idx"]]
            b45 = base45[r["card_idx"]]
            assert all(r[k] == b44[k] for k in ("edges", "truth", "direct"))
            assert r["bfs"] == b44["primary"]
            assert r["j45_primary"] == b45["primary"]
        for length in (3, 4):
            rows = [r for r in s["records"] if r["edges"] == length]
            m = s["by_length"][str(length)]
            assert len(rows) == 240
            counts = {}
            for arm in ("primary", "two_step", "transposed", "direct", "bfs", "j45_primary"):
                counts[arm] = sum(r[arm] == r["truth"] for r in rows)
                assert m["methods"][arm]["correct"] == counts[arm]
            per_class = [sum(r["primary"] == r["truth"] == k for r in rows) for k in range(3)]
            gain = counts["primary"] - counts["j45_primary"]
            assert m["paired_primary_minus"]["j45_primary"]["net"] == gain
            ok = (
                counts["primary"] >= 192
                and min(per_class) >= 60
                and counts["primary"] >= max(counts["two_step"], counts["transposed"]) + 24
                and gain >= 12
            )
            assert m["gate"]["passed"] == ok
            passes.append(ok)
    assert report["overall_passed"] == all(passes)


def test_regularizer_gradients_flow_to_both_path_lengths():
    import jax

    h = np.zeros((6, 16), dtype=np.float32)
    h[:, 0] = [1, 2, 4, -3, 6, -7]
    loss, grad = jax.value_and_grad(j46.stability_regularizer)(h)
    np.testing.assert_allclose(loss, (9 + 25 + 36 + 49) / 64)
    np.testing.assert_allclose(grad[:, 0], np.array([-3, 5, 3, -5, 6, -7]) / 32)
    np.testing.assert_array_equal(grad[:, 1:], 0)
