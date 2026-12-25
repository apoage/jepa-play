"""Tests for experiments/own_reads.py (Rung 5)."""
import json
from pathlib import Path

import numpy as np

from experiments import own_reads as mod
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]


TOY_TRIPLES = [
    ["A1", "B1", "C1"],
    ["A2", "B2", "C2"],
    ["A3", "B3", "C3"],
]


def test_observation_order_invariance():
    perm = np.array([2, 0, 3, 1])
    obs1 = mod.build_training_observations(TOY_TRIPLES, perm, seed=1)
    obs2 = list(reversed(obs1))

    nav1, n2s1, sigs1, acts1, miss1 = mod.fit_anonymous_navigator(obs1, seed=23)
    nav2, n2s2, sigs2, acts2, miss2 = mod.fit_anonymous_navigator(obs2, seed=23)

    assert sigs1 == sigs2
    assert n2s1 == n2s2
    assert acts1 == acts2
    assert miss1 == miss2
    np.testing.assert_allclose(nav1.codes, nav2.codes)
    np.testing.assert_allclose(nav1.maps, nav2.maps)


def test_operation_relabel_invariance():
    perm_a = np.array([0, 1, 2, 3])
    perm_b = np.array([3, 1, 0, 2])
    obs_a = mod.build_training_observations(TOY_TRIPLES, perm_a, seed=23)
    obs_b = mod.build_training_observations(TOY_TRIPLES, perm_b, seed=23)

    nav_a, n2s_a, _, _, miss_a = mod.fit_anonymous_navigator(obs_a, seed=23)
    nav_b, n2s_b, _, _, miss_b = mod.fit_anonymous_navigator(obs_b, seed=23)

    for src, dst in mod.PAIRS_6:
        s_name, g_name = TOY_TRIPLES[0][src], TOY_TRIPLES[0][dst]
        plan_a = mod.plan_sequence(nav_a, n2s_a[s_name], n2s_a[g_name], miss_a)
        plan_b = mod.plan_sequence(nav_b, n2s_b[s_name], n2s_b[g_name], miss_b)
        assert plan_a == mod.oracle_scrambled_plan(src, dst, perm_a)
        assert plan_b == mod.oracle_scrambled_plan(src, dst, perm_b)


def test_second_key_from_actual_first_answer():
    seen = []

    def lookup(action, key):
        seen.append((action, key))
        if action == 1 and key == "Paris":
            return "ACTUAL_FIRST"
        if action == 2 and key == "ACTUAL_FIRST":
            return "SECOND_ANS"
        return None

    ans, calls = mod.execute_plan(lookup, "Paris", (1, 2))
    assert ans == "SECOND_ANS"
    assert seen == [(1, "Paris"), (2, "ACTUAL_FIRST")]
    assert mod.verify_trace((1, 2), calls, "Paris")


def test_stop_on_missing():
    seen = []

    def lookup(action, key):
        seen.append((action, key))
        return None

    ans, calls = mod.execute_plan(lookup, "Paris", (1, 2))
    assert ans is None
    assert len(calls) == 1
    assert seen == [(1, "Paris")]
    assert mod.verify_trace((1, 2), calls, "Paris")


def test_verify_trace_rejects_off_plan():
    assert not mod.verify_trace((1, 2), [[1, "Paris", "France"], [0, "France", "X"]], "Paris")
    assert not mod.verify_trace((1, 2), [[1, "Paris", "France"], [2, "WRONG_KEY", "X"]], "Paris")
    assert not mod.verify_trace(None, [[0, "Paris", "X"]], "Paris")


def test_empty_plan_same_state_abstains():
    perm = np.array([2, 0, 3, 1])
    obs = mod.build_training_observations(TOY_TRIPLES, perm, seed=23)
    nav_m, n2s, _, _, miss = mod.fit_anonymous_navigator(obs, seed=23)
    s = n2s["A1"]
    assert mod.plan_sequence(nav_m, s, s, miss, depth=2) is None
    ans, calls = mod.execute_plan(lambda a, k: "BAD", "A1", None)
    assert ans is None and calls == []


def test_estimate_state_tie_and_unknown_abstain():
    import jax.numpy as jnp
    centroids = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    vecs = {
        "tie": np.asarray([1.0, 1.0], dtype=np.float32) / np.sqrt(2.0),
        "c0": np.asarray([1.0, 0.0], dtype=np.float32),
    }
    assert mod.estimate_state("missing", vecs, centroids) is None
    assert mod.estimate_state("tie", vecs, centroids) is None
    assert mod.estimate_state("c0", vecs, centroids) == 0


def test_recount_saved_results():
    from itertools import permutations
    from tools.ro02_probe.fresh import FRESH
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    folder = ROOT / "notes/results"
    data = json.loads((folder / "own-reads.json").read_text())
    memory = nav.Memory(json.loads((folder / "atlas-facts.json").read_text()))
    perm = np.random.default_rng(23).permutation(4).tolist()
    assert data["perm_scrambled_ids"] == perm
    tasks = [(i, s, d, row.split()[:3]) for i, row in enumerate(FRESH)
             for s, d in permutations(range(3), 2)]
    exemplar = [*PAIRS[0].split(), DEMONYMS[0]]
    assert len(tasks) == 330
    assert data["typed_answers"] == [t[d] for _, _, d, t in tasks]
    assert data["arms"]["typed_oracle"]["folded"] == 330
    for arm in ("main", "disconnected", "depth1", "wrong_exemplar"):
        rows = data["predictions" if arm == "main" else arm + "_predictions"]
        correct = two = matched = missing = 0
        for row, (i, s, d, triple) in zip(rows, tasks, strict=True):
            target = 3 - s - d if arm == "wrong_exemplar" else d
            assert row[:5] == [i, s, d, triple[s], exemplar[target]]
            plan, calls, answer, truth, ok, match = row[7:]
            assert truth == triple[d]
            expected = ([perm[2*s-1]] if s else []) + ([perm[2*d-2]] if d else [])
            assert match == (plan == expected)
            assert len(plan or []) <= (1 if arm == "depth1" else 2)
            key = triple[s]
            replay = []
            for op in plan or []:
                result = None if arm == "disconnected" else memory.lookup(perm.index(op), key)
                replay.append([op, key, result])
                key = result
                if key is None:
                    break
            assert replay == calls
            assert answer == (key if plan else None)
            assert ok == (answer is not None and nav.key(answer) == nav.key(truth))
            correct += ok
            two += ok * (s != 0 and d != 0)
            matched += match
            missing += answer is None
        stats = data["arms"][arm]
        assert stats["no_off_plan_reads"]
        assert (correct, two, matched, missing) == (
            stats["folded"], stats["two_hop_folded"], stats["exact_plan_matches"], stats["missing"])
        if arm == "main":
            assert correct >= 280 and two >= 90 and matched >= 280
        elif arm == "disconnected":
            assert missing == 330
        elif arm == "depth1":
            assert two == 0
        else:
            assert correct <= 10
    assert data["gates"]["passed"]
