"""Tests and independent verification for J256 fresh-actions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_values as av
from experiments import authored_rule as ar
from experiments import converging_paths as cp
from experiments import fresh_actions as fa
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


def test_train_head_initial_params_mutually_exclusive():
    authored = ar.build_authored_head()
    with pytest.raises(ValueError):
        av.train_head(298, None, init_seed=1, initial_params=authored)
    with pytest.raises(ValueError):
        av.train_head(298, None, flip_similarity=True, initial_params=authored)
    with pytest.raises(ValueError):
        av.train_head(298, None, align_inputs=True, initial_params=authored)


def test_f32_b64_roundtrip():
    rng = np.random.default_rng(0)
    arr = rng.random((4, 12, 2), dtype=np.float32)
    b64 = fa.encode_f32_b64(arr)
    dec = fa.decode_f32_b64(b64, arr.shape)
    assert dec.dtype == np.float32
    np.testing.assert_array_equal(arr, dec)


def test_gates_mutation_rejection():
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
    cm = {
        "original": {"untrained": bad_c, "h1_only": bad_c},
        "merged": {"untrained": bad_c, "h1_only": bad_c},
    }
    ok = fa.evaluate_arm_gates(vm, cm, True, True, True, True, True, True)
    assert ok["passed"] is True

    # Each prerequisite flag false -> must fail.
    for idx in range(6):
        flags = [True] * 6
        flags[idx] = False
        assert fa.evaluate_arm_gates(vm, cm, *flags)["passed"] is False

    # Count below MIN_COUNT -> inconclusive.
    low_m = dict(good_m, denominators=dict(good_m["denominators"], forced_0=99))
    low_g = fa.evaluate_arm_gates({"original": low_m, "merged": good_m}, cm, True, True, True, True, True, True)
    assert low_g["prerequisites_passed"] is False
    assert low_g["passed"] is False

    # Margin below 20pp -> must fail.
    close_c = dict(exact_set_acc=0.80)
    close_cm = {"original": {"untrained": close_c, "h1_only": bad_c}, "merged": cm["merged"]}
    assert fa.evaluate_arm_gates(vm, close_cm, True, True, True, True, True, True)["passed"] is False


def _replay_seed(row: dict):
    seed = row["seed"]
    orig = np.asarray(row["original_clauses"], dtype=np.int32)
    merged = np.asarray(row["merged_clauses"], dtype=np.int32)
    starts = np.asarray(row["starts"], dtype=np.int32)
    goals = np.asarray(row["goals"], dtype=np.int32)

    assert av.digest(orig) == row["sha256"]["original_clauses"]
    assert av.digest(merged) == row["sha256"]["merged_clauses"]
    assert av.digest(starts) == row["sha256"]["starts"]
    assert av.digest(goals) == row["sha256"]["goals"]

    regenerated = av.tr.generate_test(seed)
    np.testing.assert_array_equal(orig, regenerated["held_clauses"])
    np.testing.assert_array_equal(starts, regenerated["starts"])
    expected_goals = np.stack([gr.graph_nodes_from_clauses(c) for c in orig], axis=0)
    np.testing.assert_array_equal(goals, expected_goals)
    np.testing.assert_array_equal(merged, cp.build_merged_clauses(orig, seed))
    assert cp.verify_paired_intervention(orig, merged) is True

    assert row["shared_train_inputs"]["matched"] is True
    assert row["authored_head"]["n_params"] == 65
    assert row["authored_head"]["n_nonzero"] == 7
    assert row["authored_head"]["fp_before"] == row["authored_head"]["fp_after"]

    r_fit = row["router_training"]
    assert r_fit["fp_init"] != r_fit["fp_trained"] == row["router_fp_after"]
    assert row["plain_head_training"]["fp_init"] != row["plain_head_training"]["fp_trained"] == row["plain_head_fp_after"]
    assert row["authored_head_training"]["fp_init"] != row["authored_head_training"]["fp_trained"] == row["authored_head_fp_after"]
    assert row["authored_head_training"]["fp_init"] == row["authored_head"]["fp_before"]

    for v, clauses in (("original", orig), ("merged", merged)):
        sym_end = _symbolic_exec(clauses, starts)
        vd = row["variants"][v]
        vs = row["sha256"]["variants"][v]

        q_untr = fa.decode_f32_b64(vd["untrained_q_b64"], (512, 12, 2))
        c_untr = np.asarray(vd["untrained_choices"], dtype=np.int32)
        assert av.digest(q_untr) == vs["untrained_q_sha256"]
        assert av.digest(c_untr) == vs["untrained_choices_sha256"]
        _, exp_c_untr = av.predict_from_q(q_untr, threshold=av.THRESHOLD)
        np.testing.assert_array_equal(c_untr, exp_c_untr)
        m_untr = av.compute_metrics(q_untr, goals, sym_end)

        for arm in fa.ARMS:
            ad = vd["arms"][arm]
            as_ = vs[arm]
            q_a = fa.decode_f32_b64(ad["q_b64"], (512, 12, 2))
            c_a = np.asarray(ad["choices"], dtype=np.int32)
            assert av.digest(q_a) == as_["q_sha256"]
            assert av.digest(c_a) == as_["choices_sha256"]
            _, exp_c_a = av.predict_from_q(q_a, threshold=av.THRESHOLD)
            np.testing.assert_array_equal(c_a, exp_c_a)
            assert av.compute_metrics(q_a, goals, sym_end) == row["metrics"][arm][v]

            q_h1 = fa.decode_f32_b64(ad["h1_q_b64"], (512, 12, 2))
            c_h1 = np.asarray(ad["h1_choices"], dtype=np.int32)
            assert av.digest(q_h1) == as_["h1_q_sha256"]
            assert av.digest(c_h1) == as_["h1_choices_sha256"]
            _, exp_c_h1 = av.predict_from_q(q_h1, threshold=av.THRESHOLD)
            np.testing.assert_array_equal(c_h1, exp_c_h1)
            assert row["controls"][arm][v]["untrained"] == m_untr
            assert row["controls"][arm][v]["h1_only"] == av.compute_metrics(q_h1, goals, sym_end)

    for arm in fa.ARMS:
        recomputed = fa.evaluate_arm_gates(
            row["metrics"][arm],
            row["controls"][arm],
            split=row["gates"][arm]["prerequisites"]["split"],
            frozen_router=row["gates"][arm]["prerequisites"]["frozen_router"],
            frozen_arm=row["gates"][arm]["prerequisites"]["frozen_arm"],
            train_cells_ok=row["gates"][arm]["prerequisites"]["train_cells_ok"],
            valid_paired=row["gates"][arm]["prerequisites"]["valid_paired_intervention"],
            shared_train_inputs=row["gates"][arm]["prerequisites"]["shared_train_inputs"],
        )
        assert recomputed == row["gates"][arm]
        assert row["passed"][arm] == recomputed["passed"]


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_fresh_actions_integrity(suffix):
    path = Path(f"notes/results/fresh-actions{suffix}.json")
    assert path.exists(), "Run experiments.fresh_actions first"
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J256-fresh-actions"
    assert payload["config"] == fa.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(fa.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [298, 299, 300]
    for row in payload["results"]:
        _replay_seed(row)
    assert payload["arm_passed"] == {
        arm: all(r["passed"][arm] for r in payload["results"]) for arm in fa.ARMS
    }
    assert payload["passed"] == payload["arm_passed"]["authored"]

    # Mutation rejection
    bad = json.loads(json.dumps(payload["results"][0]))
    bad["variants"]["merged"]["arms"]["authored"]["choices"][0][0] = (
        0 if bad["variants"]["merged"]["arms"]["authored"]["choices"][0][0] != 0 else 1
    )
    with pytest.raises(AssertionError):
        _replay_seed(bad)
