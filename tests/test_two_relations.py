"""Independent replay and gate verification for J243 two relations."""

import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import two_relations as tr


def _parse_graph(clauses):
    succ = [{}, {}]
    for row in clauses:
        t0, t1, t2 = int(row[0]), int(row[1]), int(row[2])
        if t0 >= 24:
            v, a, b = t0, t1, t2
        elif t1 >= 24:
            v, a, b = t1, t0, t2
        else:
            v, a, b = t2, t0, t1
        v_off = v - 24
        r, d = v_off // 2, v_off % 2
        src, dst = (a, b) if d == 0 else (b, a)
        succ[r][src] = dst
    return succ


def _reconstruct_targets(seen_clauses, starts, actions):
    n = len(starts)
    targets = np.empty((2, n, tr.STEPS), dtype=np.int32)
    for i in range(n):
        succ = _parse_graph(seen_clauses[i])
        for arm in range(2):
            cur = int(starts[i])
            for k in range(tr.STEPS):
                cur = succ[int(actions[arm, i, k])][cur]
                targets[arm, i, k] = cur
    return targets


def _replay(row):
    seen = np.array(row["seen_clauses"], dtype=np.int32)
    held = np.array(row["held_clauses"], dtype=np.int32)
    starts = np.array(row["starts"], dtype=np.int32)
    actions = np.array(row["actions"], dtype=np.int32)
    targets = _reconstruct_targets(seen, starts, actions)
    np.testing.assert_array_equal(targets, row["targets"])
    assert np.all(actions[0, :, 0] != actions[1, :, 0])
    np.testing.assert_array_equal(actions[0, :, 1:], actions[1, :, 1:])
    assert np.all(targets[0] != targets[1])
    for first, second in zip(seen, held):
        edges = _parse_graph(first)
        assert edges == _parse_graph(second)
        assert all(edges[0][u] != edges[1][u] for u in edges[0])
        for succ in edges:
            assert len(succ) == 12 and set(succ) == set(succ.values())
            assert sum(u < 12 for u in succ) == 6
            node = next(iter(succ))
            visited = set()
            for _ in range(12):
                visited.add(node)
                node = succ[node]
            assert len(visited) == 12
    assert row["transition_calls"] == 2 * 512 * 8 * 4

    assert tr.digest(seen) == row["sha256"]["seen_clauses"]
    assert tr.digest(held) == row["sha256"]["held_clauses"]
    assert tr.digest(starts) == row["sha256"]["starts"]
    assert tr.digest(actions) == row["sha256"]["actions"]
    assert tr.digest(targets) == row["sha256"]["targets"]

    metrics = {}
    for name in tr.CONDITIONS:
        pred = np.array(row["predictions"][name], dtype=np.int32)
        assert pred.shape == targets.shape and ((pred >= 0) & (pred < 24)).all()
        assert tr.digest(pred) == row["sha256"]["predictions"][name]
        metrics[name] = tr.condition_metrics(pred, targets)
        assert metrics[name]["paired_k8"] == np.all(pred[:, :, -1] == targets[:, :, -1], axis=0).mean()
        assert row["metrics"][name] == metrics[name]

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    targets_differ = bool(np.all(targets[0] != targets[1]))
    expected_gates = tr.evaluate_gates(
        metrics,
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
        targets_differ,
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_router_param_count_and_uniform():
    params = tr.init_params(269)
    assert params["w"].shape == (64, 4)
    assert params["w"].dtype == jnp.float32
    assert params["w"].size == 256

    zero_params = {"w": jnp.zeros((64, 4), dtype=jnp.float32)}
    tokens = jnp.ones((5, 3, 64), dtype=jnp.float32)
    probs = tr.routing_probs(zero_params, tokens)
    assert probs.shape == (5, 3, 2, 2)
    np.testing.assert_allclose(probs, np.full((5, 3, 2, 2), 1.0 / 12.0), atol=1e-6)
    _, _, rel_probs = tr.encode_clauses(zero_params, tokens)
    assert rel_probs.shape == (5, 2)
    np.testing.assert_allclose(rel_probs, np.full((5, 2), 0.5), atol=1e-6)


def test_gates_logic_and_mutation_rejection():
    targets = np.zeros((2, 20, tr.STEPS), dtype=np.int32)
    targets[1] = 1
    good = targets.copy()
    bad = (targets + 2) % 24
    cm = {
        "seen": tr.condition_metrics(good, targets),
        "held": tr.condition_metrics(good, targets),
        "zero_bonus": tr.condition_metrics(bad, targets),
        "flip_actions": tr.condition_metrics(bad, targets),
    }
    g = tr.evaluate_gates(cm, True, True, True, True)
    assert g["passed"] is True

    g_bad = tr.evaluate_gates(cm, True, False, True, True)
    assert g_bad["prerequisites_passed"] is False
    assert g_bad["passed"] is False

    cm_narrow = dict(cm)
    cm_narrow["zero_bonus"] = dict(by_step={}, paired_k1=0.0, paired_k8=0.65)
    assert tr.evaluate_gates(cm_narrow, True, True, True, True)["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/two-relations{suffix}.json")
    assert path.exists(), "Run experiments.two_relations first"
    payload = json.loads(path.read_text())
    assert payload["config"] == tr.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(tr.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [269, 270, 271]
    for row in payload["results"]:
        assert row["training"]["n_params"] == 256
        assert row["training"]["train_cells_ok"] is True
        counts = row["training"]["train_cell_counts"]
        assert all(counts[k] > 0 for k in tr.ALLOWED_CELLS)
        assert all(counts[k] == 0 for k in tr.HELD_CELLS)
        _replay(row)

    # Mutation rejection
    row = json.loads(json.dumps(payload["results"][0]))
    row["predictions"]["held"][0][0][0] ^= 1
    with pytest.raises(AssertionError):
        _replay(row)
    row = json.loads(json.dumps(payload["results"][0]))
    row["gates"]["transfer"]["checks"]["beats_zero_bonus_40pp"] = not row["gates"]["transfer"]["checks"]["beats_zero_bonus_40pp"]
    with pytest.raises(AssertionError):
        _replay(row)


def test_all_twelve_operator_relation_direction_choices():
    tokens = jnp.eye(64)[:3]
    for slot in range(3):
        others = [i for i in range(3) if i != slot]
        for relation in range(2):
            for direction in range(2):
                w = jnp.zeros((64, 4)).at[slot, 2 * relation + direction].set(10.)
                key, value, probs = tr.encode_clauses({"w": w}, tokens)
                np.testing.assert_allclose(key, tokens[others[direction]], atol=1e-6)
                np.testing.assert_allclose(value, tokens[others[1-direction]], atol=1e-6)
                np.testing.assert_allclose(probs, jnp.eye(2)[relation], atol=1e-6)


@pytest.mark.parametrize("seed", [269, 270, 271])
def test_training_graphs(seed):
    train = tr.generate_train(seed)
    reports = [json.loads(Path(f"notes/results/two-relations{s}.json").read_text())
               for s in ("", "-repeat")]
    for report in reports:
        fit = report["results"][seed-269]["training"]
        assert tr.digest(train["clauses"]) == fit["train_clauses_sha256"]
        assert train["cell_counts"] == fit["train_cell_counts"]
    for i, clauses in enumerate(train["clauses"]):
        edges = _parse_graph(clauses)
        assert len({u // 12 for group in edges for u in group}) == 1
        assert edges[train["actions"][i]][train["starts"][i]] == train["targets"][i]
