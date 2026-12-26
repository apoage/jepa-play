"""Tests for J254 authored conjunction rule (no training)."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import action_values as av
from experiments import authored_rule as ar
from experiments import goal_rollout as gr

def _reachable_by_first(rows, start, goals):
    # Decode the raw verb and propagate sets instead of enumerating plans.
    edges = {}
    for row in rows.tolist():
        verb = next(token for token in row if token >= 24)
        source, dest = [token for token in row if token < 24]
        action, reverse = divmod(verb - 24, 2)
        if reverse:
            source, dest = dest, source
        edges[source, action] = dest
    result = []
    for first in (0, 1):
        nodes = {edges[start, first]}
        for _ in range(3):
            nodes = {edges[node, a] for node in nodes for a in (0, 1)}
        result.append([goal in nodes for goal in goals])
    return np.asarray(result).T


def test_authored_builder_exact_values_and_sparsity():
    h1 = ar.build_authored_head()
    h2 = ar.build_authored_head()

    assert av.params_fingerprint(h1) == av.params_fingerprint(h2)
    assert av.count_params(h1) == av.HEAD_PARAMS == 65
    assert ar.count_nonzero_params(h1) == 7

    assert h1["w1"].shape == (2, av.HEAD_HIDDEN)
    assert h1["b1"].shape == (av.HEAD_HIDDEN,)
    assert h1["w2"].shape == (av.HEAD_HIDDEN, 1)
    assert h1["b2"].shape == (1,)
    for v in h1.values():
        assert v.dtype == jnp.float32

    w1 = np.asarray(h1["w1"])
    b1 = np.asarray(h1["b1"])
    w2 = np.asarray(h1["w2"])
    b2 = np.asarray(h1["b2"])

    exp_w1 = np.zeros_like(w1)
    exp_w1[0, 0] = 12.0
    exp_w1[1, 1] = 12.0
    exp_b1 = np.zeros_like(b1)
    exp_b1[0:2] = -6.0
    exp_w2 = np.zeros_like(w2)
    exp_w2[0:2, 0] = 8.0
    exp_b2 = np.array([-8.0], dtype=np.float32)

    assert np.array_equal(w1, exp_w1)
    assert np.array_equal(b1, exp_b1)
    assert np.array_equal(w2, exp_w2)
    assert np.array_equal(b2, exp_b2)


def test_truth_table_authored_and_hard():
    head = ar.build_authored_head()
    c = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
    p = jnp.array([0.0, 1.0, 0.0, 1.0], dtype=jnp.float32)

    g_auth = np.asarray(av.message_g(head, c, p))
    g_hard = np.asarray(ar.hard_message_g(c, p))

    assert np.array_equal(g_hard, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    assert (g_auth >= av.THRESHOLD).tolist() == [False, False, False, True]
    assert g_auth[0] < 0.01
    assert g_auth[1] < 0.5
    assert g_auth[2] < 0.5
    assert g_auth[3] > 0.99


def test_hard_reference_and_authored_match_on_binary_features():
    head = ar.build_authored_head()
    # 3 clauses: 0 -> 1 (rel 0), 1 -> 2 (rel 1), 2 -> 0 (rel 0)
    cos_vk = jnp.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    cos_sk = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    cos_vg = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)
    rel_probs = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)

    q_auth = np.asarray(av.forward_features(head, cos_vk, cos_sk, cos_vg, rel_probs, horizon=2))
    q_hard = np.asarray(ar.forward_features_hard(cos_vk, cos_sk, cos_vg, rel_probs, horizon=2))
    assert np.array_equal(q_hard, np.array([1.0, 0.0], dtype=np.float32))
    assert np.array_equal(q_auth >= av.THRESHOLD, q_hard >= av.THRESHOLD)


def test_gates_and_mutation_rejection():
    good_m = dict(
        denominators=dict(reachable=200, unreachable=150, forced_0=110, forced_1=110, both=0),
        exact_set_acc=0.98,
        reachable_chosen_valid_rate=0.98,
        forced_0_acc=0.98,
        forced_1_acc=0.98,
        unreachable_accepted_rate=0.0,
    )
    bad_c = dict(exact_set_acc=0.30)
    vm = {"original": good_m, "merged": good_m}
    cm = {"original": {"untrained": bad_c, "h1_only": bad_c}, "merged": {"untrained": bad_c, "h1_only": bad_c}}

    ok = ar.evaluate_authored_gates(vm, cm, True, True, True, True, True)
    assert ok["passed"] is True

    # Mutate each prerequisite -> must fail.
    for kw in (
        dict(split=False, frozen_router=True, frozen_head=True, train_cells_ok=True, valid_paired=True),
        dict(split=True, frozen_router=False, frozen_head=True, train_cells_ok=True, valid_paired=True),
        dict(split=True, frozen_router=True, frozen_head=False, train_cells_ok=True, valid_paired=True),
        dict(split=True, frozen_router=True, frozen_head=True, train_cells_ok=False, valid_paired=True),
        dict(split=True, frozen_router=True, frozen_head=True, train_cells_ok=True, valid_paired=False),
    ):
        assert ar.evaluate_authored_gates(vm, cm, **kw)["passed"] is False

    # Mutate count below MIN_COUNT -> inconclusive.
    low_m = dict(good_m, denominators=dict(good_m["denominators"], unreachable=99))
    low_g = ar.evaluate_authored_gates({"original": low_m, "merged": good_m}, cm, True, True, True, True, True)
    assert low_g["prerequisites_passed"] is False
    assert low_g["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_results_integrity(suffix):
    payload = json.loads(Path(f"notes/results/authored-rule{suffix}.json").read_text())
    fixture = next(r for r in json.loads(ar.DEFAULT_J249_PATH.read_text())["results"] if r["seed"] == 284)
    for field in ("starts", "goals", "original_clauses", "merged_clauses"):
        assert payload[field] == fixture[field]
    assert payload["experiment"] == "J254-authored-rule"
    assert payload["seed"] == 284
    assert payload["authored_head"]["n_params"] == 65
    assert payload["authored_head"]["n_nonzero"] == 7
    assert payload["authored_head"]["fp_before"] == payload["authored_head"]["fp_after"]
    assert payload["j249_input_check"]["matched"] is True

    starts = np.asarray(payload["starts"], dtype=np.int32)
    goals = np.asarray(payload["goals"], dtype=np.int32)
    s = payload["sha256"]

    for v in ("original", "merged"):
        clauses = np.asarray(payload[f"{v}_clauses"], dtype=np.int32)
        sym_end = gr.symbolic_endpoints(clauses, starts)
        vd = payload["variants"][v]

        expected = np.stack([_reachable_by_first(*args) for args in zip(clauses, starts, goals)])
        for name, arm in (("authored", vd["authored"]), ("hard_ref", vd["hard_ref"]), *vd["controls"].items()):
            q = np.asarray(arm["q"], dtype=np.float32)
            if name in ("authored", "hard_ref"):
                np.testing.assert_array_equal(q >= .5, expected)
            choices = np.where(q.max(axis=-1) >= .5, q.argmax(axis=-1), -1).astype(np.int32)
            np.testing.assert_array_equal(choices, arm["choices"])
            assert av.digest(choices) == s["variants"][v][f"{name}_choices"]

        q_auth = np.asarray(vd["authored"]["q"], dtype=np.float32)
        c_auth = np.asarray(vd["authored"]["choices"], dtype=np.int32)
        assert av.digest(q_auth) == s["variants"][v]["authored_q"]
        assert av.digest(c_auth) == s["variants"][v]["authored_choices"]
        _, exp_c_auth = av.predict_from_q(q_auth, threshold=av.THRESHOLD)
        assert np.array_equal(c_auth, exp_c_auth)
        assert av.compute_metrics(q_auth, goals, sym_end) == payload["metrics"][v]

        q_hard = np.asarray(vd["hard_ref"]["q"], dtype=np.float32)
        assert av.digest(q_hard) == s["variants"][v]["hard_ref_q"]
        assert av.compute_metrics(q_hard, goals, sym_end) == payload["hard_reference_metrics"][v]

        for ctrl in ("untrained", "h1_only"):
            q_c = np.asarray(vd["controls"][ctrl]["q"], dtype=np.float32)
            assert av.digest(q_c) == s["variants"][v][f"{ctrl}_q"]
            assert av.compute_metrics(q_c, goals, sym_end) == payload["controls"][v][ctrl]

    recomputed = ar.evaluate_authored_gates(
        payload["metrics"],
        payload["controls"],
        **{
            "split": payload["gates"]["prerequisites"]["split"],
            "frozen_router": payload["gates"]["prerequisites"]["frozen_router"],
            "frozen_head": payload["gates"]["prerequisites"]["frozen_head"],
            "train_cells_ok": payload["gates"]["prerequisites"]["train_cells_ok"],
            "valid_paired": payload["gates"]["prerequisites"]["valid_paired_intervention"],
        },
    )
    assert recomputed == payload["gates"]
