"""Unit tests for J45 learned directed message passing (no training or checkpoint runs)."""
import numpy as np

from experiments import chain_messages as j45


def test_training_patterns_all_six():
    pat = j45.make_training_patterns()
    assert pat["A"].shape == (6, j45.MAX_NODES, j45.MAX_NODES)
    assert pat["x"].tolist() == [0, 0, 0, 0, 0, 0]
    assert pat["y"].tolist() == [1, 1, 2, 2, 2, 2]
    assert pat["steps"].tolist() == [1, 1, 2, 2, 2, 2]
    assert pat["targets"].tolist() == [0, 1, 0, 1, 2, 2]
    assert len(pat["names"]) == 6
    # Edge counts match step counts
    assert [int(pat["A"][i].sum()) for i in range(6)] == [1, 1, 2, 2, 2, 2]
    # No self-loops
    for i in range(6):
        assert np.trace(pat["A"][i]) == 0.0


def test_init_params_count():
    params = j45.init_params(0)
    assert params["Wf"].shape == (16, 16)
    assert params["Wr"].shape == (16, 16)
    assert params["V"].shape == (16, 3)
    assert params["b"].shape == (3,)
    assert j45.count_params(params) == 16 * 16 + 16 * 16 + 16 * 3 + 3
    assert np.allclose(np.asarray(params["b"]), 0.0)


def test_node_permutation_invariance():
    params = j45.init_params(7)
    edges = [("a", "b"), ("b", "c"), ("c", "d")]
    A, x, y = j45.build_adjacency_matrix(edges, "a", "d")
    perm = np.array([3, 0, 4, 1, 2], dtype=np.int32)
    inv_perm = np.argsort(perm)
    A_perm = A[np.ix_(perm, perm)]
    x_perm = int(inv_perm[x])
    y_perm = int(inv_perm[y])

    logits_orig = np.asarray(j45.forward_one(params, A, x, y, 3))
    logits_perm = np.asarray(j45.forward_one(params, A_perm, x_perm, y_perm, 3))
    assert np.allclose(logits_orig, logits_perm, atol=1e-6)


def test_directed_orientation_sensitive():
    params = j45.init_params(1)
    edges = [("a", "b"), ("b", "c")]
    A, x, y = j45.build_adjacency_matrix(edges, "a", "c")
    logits_fwd = np.asarray(j45.forward_one(params, A, x, y, 2))
    logits_rev = np.asarray(j45.forward_one(params, A.T, x, y, 2))
    assert not np.allclose(logits_fwd, logits_rev, atol=1e-4)


def test_no_signal_before_distance():
    params = j45.init_params(3)
    edges = [("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "n4")]
    A, x, y = j45.build_adjacency_matrix(edges, "n0", "n4")
    b = np.asarray(params["b"])
    for steps in (0, 1, 2, 3):
        logits = np.asarray(j45.forward_one(params, A, x, y, steps))
        assert np.allclose(logits, b, atol=1e-7)
    logits_at_dist = np.asarray(j45.forward_one(params, A, x, y, 4))
    assert not np.allclose(logits_at_dist, b, atol=1e-5)


def test_predict_from_logits_exact_tie_is_wrong():
    logits = np.array([
        [1.0, 1.0, 0.0],
        [0.0, 2.0, 1.0],
        [0.5, 0.5, 0.5],
        [3.0, -1.0, 0.0],
    ], dtype=np.float32)
    assert j45.predict_from_logits(logits).tolist() == [-1, 1, -1, 0]


def test_compute_metrics_and_gate():
    records = []
    # 240 records: 80 per class; primary gets 200 (80, 60, 60), two_step gets 170, transposed gets 170
    idx = 0
    for cid in range(3):
        for k in range(80):
            p_ok = (cid == 0) or (k < 60)
            records.append({
                "card_idx": idx,
                "edges": 3,
                "truth": cid,
                "primary": cid if p_ok else (cid + 1) % 3,
                "two_step": cid if (k < 56) else (cid + 1) % 3,
                "transposed": cid if (k < 56) else (cid + 1) % 3,
                "direct": cid if (k < 50) else (cid + 1) % 3,
                "bfs": cid,
            })
            idx += 1
    m = j45.compute_metrics(records, {"correct": 720, "total": 720, "ties": 0})
    assert m["methods"]["primary"]["correct"] == 200
    assert m["methods"]["two_step"]["correct"] == 168
    assert m["paired_primary_minus"]["two_step"]["net"] == 32
    assert m["paired_primary_minus"]["transposed"]["net"] == 32
    assert m["gate"]["passed_without_leakage"] is True
    # Flip one class-1 primary correct -> 59 < 60 -> gate fails
    records[80]["primary"] = 2
    m_fail = j45.compute_metrics(records, {"correct": 720, "total": 720, "ties": 0})
    assert m_fail["gate"]["classes_ge_60"]["right"] is False
    assert m_fail["gate"]["passed_without_leakage"] is False


def test_saved_cards_against_j44_and_prespecified_gate():
    import json
    report = json.loads(j45.RESULT_JSON.read_text())
    reference = json.loads(j45.J44_RESULT_JSON.read_text())
    passes = []
    for ref in reference["seeds"]:
        s = report["seeds"][str(ref["seed"])]
        assert s["leakage"]["passed"]
        assert s["n_params"] == 563
        baseline = {r["card_idx"]: r for r in ref["cards"]}
        assert len(s["records"]) == 480
        assert {r["card_idx"] for r in s["records"]} == set(baseline)
        for r in s["records"]:
            b = baseline[r["card_idx"]]
            assert all(r[k] == b[k] for k in ("edges", "truth", "direct"))
            assert r["bfs"] == b["primary"]
        for length in (3, 4):
            rows = [r for r in s["records"] if r["edges"] == length]
            m = s["by_length"][str(length)]
            assert len(rows) == 240
            counts = {}
            for arm in ("primary", "two_step", "transposed", "direct", "bfs"):
                counts[arm] = sum(r[arm] == r["truth"] for r in rows)
                assert m["methods"][arm]["correct"] == counts[arm]
            per_class = [sum(r["primary"] == r["truth"] == k for r in rows)
                         for k in range(3)]
            ok = (counts["primary"] >= 192 and min(per_class) >= 60 and
                  counts["primary"] >= max(counts["two_step"], counts["transposed"]) + 24)
            assert m["gate"]["passed"] == ok
            passes.append(ok)
    assert report["overall_passed"] == all(passes)
