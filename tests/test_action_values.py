"""Independent replay and unit verification for J249 action-values."""

import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import action_values as av
from experiments import converging_paths as cp
from experiments import goal_rollout as gr


def _symbolic_exec(clauses: np.ndarray, starts: np.ndarray) -> np.ndarray:
    out = np.empty((len(starts), 16), dtype=np.int32)
    for i, graph in enumerate(clauses):
        edges = {}
        for clause in graph:
            verb, = [int(v) for v in clause if v >= 24]
            a, b = [int(v) for v in clause if v < 24]
            relation, reverse = divmod(verb - 24, 2)
            src, dst = (b, a) if reverse else (a, b)
            edges[src, relation] = dst
        assert len(edges) == 24
        for code in range(16):
            state = int(starts[i])
            for bit in format(code, "04b"):
                state = edges[state, int(bit)]
            out[i, code] = state
    return out


def _replay(row: dict):
    orig = np.array(row["original_clauses"], dtype=np.int32)
    merged = np.array(row["merged_clauses"], dtype=np.int32)
    starts = np.array(row["starts"], dtype=np.int32)
    goals = np.array(row["goals"], dtype=np.int32)

    assert orig.shape == (512, 24, 3)
    assert merged.shape == (512, 24, 3)
    assert starts.shape == (512,)
    assert goals.shape == (512, 12)

    assert av.digest(orig) == row["sha256"]["original_clauses"]
    assert av.digest(merged) == row["sha256"]["merged_clauses"]
    assert av.digest(starts) == row["sha256"]["starts"]
    assert av.digest(goals) == row["sha256"]["goals"]

    regenerated = av.tr.generate_test(row["seed"])
    np.testing.assert_array_equal(orig, regenerated["held_clauses"])
    np.testing.assert_array_equal(starts, regenerated["starts"])
    expected_goals = np.stack([gr.graph_nodes_from_clauses(c) for c in orig], axis=0)
    np.testing.assert_array_equal(goals, expected_goals)
    np.testing.assert_array_equal(merged, cp.build_merged_clauses(orig, row["seed"]))
    assert cp.verify_paired_intervention(orig, merged) is True

    orig_sym = _symbolic_exec(orig, starts)
    merged_sym = _symbolic_exec(merged, starts)
    np.testing.assert_array_equal(orig_sym, gr.symbolic_endpoints(orig, starts))
    np.testing.assert_array_equal(merged_sym, gr.symbolic_endpoints(merged, starts))

    expected_metrics = {}
    expected_ctrls = {}
    for v, sym in (("original", orig_sym), ("merged", merged_sym)):
        q = np.array(row["variants"][v]["q"], dtype=np.float32)
        c = np.array(row["variants"][v]["choices"], dtype=np.int32)
        assert q.shape == (512, 12, 2)
        assert c.shape == (512, 12)
        assert av.digest(q) == row["sha256"]["variants"][v]["q"]
        assert av.digest(c) == row["sha256"]["variants"][v]["choices"]
        _, exp_c = av.predict_from_q(q, threshold=av.THRESHOLD)
        np.testing.assert_array_equal(c, exp_c)
        expected_metrics[v] = av.compute_metrics(q, goals, sym)
        assert row["metrics"][v] == expected_metrics[v]
        truth = (sym.reshape(512, 1, 2, 8) == goals[:, :, None, None]).any(-1)
        assert np.isfinite(q).all() and ((0 <= q) & (q <= 1)).all()
        np.testing.assert_array_equal(c, np.where(q.max(-1) >= .5, q[..., 1] > q[..., 0], -1))
        m = row["metrics"][v]
        assert m["exact_set_correct"] == ((q >= .5) == truth).all(-1).sum()
        assert m["false_abstention"] == ((c == -1) & truth.any(-1)).sum()
        assert m["unreachable_accepted"] == ((c != -1) & ~truth.any(-1)).sum()
        assert m["reachable_chosen_valid"] == sum(((c == a) & truth[..., a]).sum() for a in range(2))

        expected_ctrls[v] = {}
        for ctrl_name in av.CONTROLS:
            qc = np.array(row["variants"][v]["controls"][ctrl_name]["q"], dtype=np.float32)
            cc = np.array(row["variants"][v]["controls"][ctrl_name]["choices"], dtype=np.int32)
            assert av.digest(qc) == row["sha256"]["variants"][v]["controls"][f"{ctrl_name}_q"]
            assert av.digest(cc) == row["sha256"]["variants"][v]["controls"][f"{ctrl_name}_choices"]
            _, exp_cc = av.predict_from_q(qc, threshold=av.THRESHOLD)
            np.testing.assert_array_equal(cc, exp_cc)
            expected_ctrls[v][ctrl_name] = av.compute_metrics(qc, goals, sym)
            assert row["controls"][v][ctrl_name] == expected_ctrls[v][ctrl_name]

    r_fit = row["router_training"]
    h_fit = row["head_training"]
    frozen_router = r_fit["fp_init"] != r_fit["fp_trained"] == row["router_fp_after"]
    frozen_head = h_fit["fp_init"] != h_fit["fp_trained"] == row["head_fp_after"]
    expected_gates = av.evaluate_gates(
        expected_metrics,
        expected_ctrls,
        row["gates"]["prerequisites"]["split"],
        frozen_router,
        frozen_head,
        r_fit["train_cells_ok"],
        True,
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_head_param_count_and_init():
    p = av.init_head_params(284)
    assert av.count_params(p) == 65
    assert p["w1"].shape == (2, 16)
    assert p["b1"].shape == (16,)
    assert p["w2"].shape == (16, 1)
    assert p["b2"].shape == (1,)
    np.testing.assert_allclose(p["b1"], 0.0)
    np.testing.assert_allclose(p["b2"], 0.0)


def test_tie_break_and_threshold():
    q = np.array(
        [
            [0.5, 0.5],     # tie at threshold -> both feasible, choose 0
            [0.499, 0.499], # below threshold -> empty, abstain (-1)
            [0.4, 0.5],     # only 1 feasible -> choose 1
            [0.6, 0.9],     # both feasible, 1 higher -> choose 1
            [0.9, 0.6],     # both feasible, 0 higher -> choose 0
        ],
        dtype=np.float32,
    )
    pred_set, choice = av.predict_from_q(q, threshold=0.5)
    np.testing.assert_array_equal(
        pred_set,
        np.array([[True, True], [False, False], [False, True], [True, True], [True, True]]),
    )
    np.testing.assert_array_equal(choice, np.array([0, -1, 1, 1, 0], dtype=np.int32))


def test_message_orientation():
    # Directed 2-step chain: start -> mid (clause 0, action 0), mid -> goal (clause 1, action 1)
    # Using orthogonal basis vectors: start=e0, mid=e1, goal=e2
    # Clause 0: K_0 = e0, V_0 = e1, R_0 = [1, 0]
    # Clause 1: K_1 = e1, V_1 = e2, R_1 = [0, 1]
    # So cos(V_0, K_1) = 1.0, cos(V_1, K_0) = 0.0, cos(start, K_0) = 1.0, cos(V_1, goal) = 1.0.
    cos_vk = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    cos_sk = jnp.array([1.0, 0.0], dtype=jnp.float32)
    cos_vg = jnp.array([0.0, 1.0], dtype=jnp.float32)
    rel_probs = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)

    # Construct linear-ish head where g(c, p) is high iff both c and p are high.
    params = dict(
        w1=jnp.zeros((2, 16), dtype=jnp.float32).at[0, 0].set(5.0).at[1, 1].set(5.0),
        b1=jnp.full((16,), -2.5, dtype=jnp.float32),
        w2=jnp.zeros((16, 1), dtype=jnp.float32).at[0, 0].set(5.0).at[1, 0].set(5.0),
        b2=jnp.array([-5.0], dtype=jnp.float32),
    )
    q_fwd = np.asarray(av.forward_features(params, cos_vk, cos_sk, cos_vg, rel_probs, horizon=2))
    q_rev = np.asarray(av.forward_features(params, cos_vk.T, cos_sk, cos_vg, rel_probs, horizon=2))
    assert q_fwd[0] > 0.8 and q_fwd[1] < 0.2
    assert q_rev[0] < 0.2


def test_training_labels_match_symbolic():
    train = av.tr.generate_train(284)
    clauses = train["clauses"][:16]
    starts = train["starts"][:16]
    goals = av.sample_train_goals(clauses, 284)
    for h in (1, 2, 3):
        got = av.symbolic_feasibility_for_horizon(clauses, starts, goals, h)
        assert got.shape == (16, 2)
        for i in range(16):
            succ = gr.parse_graph_tokens(clauses[i])
            exp = [False, False]
            for code in range(1 << h):
                cur = int(starts[i])
                bits = [(code >> (h - 1 - k)) & 1 for k in range(h)]
                for b in bits:
                    cur = succ[b][cur]
                if cur == int(goals[i]):
                    exp[bits[0]] = True
            np.testing.assert_array_equal(got[i], exp)


def test_gates_mutation_rejection():
    def _m(reach=4000, unreach=2000, exact=0.98, rv=0.98, f0=0.98, f1=0.98, ua=0.0):
        return dict(
            denominators=dict(total_queries=6144, reachable=reach, unreachable=unreach, forced_0=500, forced_1=500, both=3000),
            exact_set_correct=int(6144 * exact),
            exact_set_acc=exact,
            reachable_chosen_valid=int(reach * rv),
            reachable_chosen_valid_rate=rv,
            false_abstention=0,
            false_abstention_rate=0.0,
            wrong_actions=0,
            wrong_actions_rate=0.0,
            unreachable_accepted=int(unreach * ua),
            unreachable_accepted_rate=ua,
            forced_0_correct=int(500 * f0),
            forced_0_acc=f0,
            forced_1_correct=int(500 * f1),
            forced_1_acc=f1,
        )

    vm = {"original": _m(), "merged": _m()}
    cm = {
        "original": {"untrained": _m(exact=0.3), "h1_only": _m(exact=0.4)},
        "merged": {"untrained": _m(exact=0.3), "h1_only": _m(exact=0.4)},
    }
    assert av.evaluate_gates(vm, cm, True, True, True, True, True)["passed"] is True
    assert av.evaluate_gates(vm, cm, False, True, True, True, True)["passed"] is False
    assert av.evaluate_gates(vm, cm, True, False, True, True, True)["passed"] is False
    assert av.evaluate_gates(vm, cm, True, True, False, True, True)["passed"] is False
    assert av.evaluate_gates({"original": _m(), "merged": _m(ua=0.02)}, cm, True, True, True, True, True)["passed"] is False
    assert av.evaluate_gates(vm, {"original": {"untrained": _m(exact=0.80), "h1_only": _m(exact=0.4)}, "merged": cm["merged"]}, True, True, True, True, True)["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/action-values{suffix}.json")
    assert path.exists(), "Run experiments.action_values first"
    payload = json.loads(path.read_text())
    assert payload["config"] == av.CONFIG
    assert payload["passed"] == all(row["passed"] for row in payload["results"])
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(av.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [284, 285, 286]
    for row in payload["results"]:
        assert row["router_training"]["n_params"] == 256
        assert row["head_training"]["n_params"] == 65
        assert row["router_training"]["train_cells_ok"] is True
        _replay(row)

    # Mutation rejection
    bad = json.loads(json.dumps(payload["results"][0]))
    bad["variants"]["merged"]["choices"][0][0] = 0 if bad["variants"]["merged"]["choices"][0][0] != 0 else 1
    with pytest.raises(AssertionError):
        _replay(bad)
