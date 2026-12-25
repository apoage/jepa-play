"""Tests for experiments/name_context.py."""
import json
from math import comb

import numpy as np
import pytest

from experiments.name_context import (
    SEED,
    center_context,
    concat_norm,
    load_context,
    permute_within_splits,
)
from experiments.piece_length import unit
from experiments.relations import ROOT


def test_center_context_uses_training_only():
    train_names = ["A", "B"]
    ctx1 = {
        "A": np.array([1.0, 0.0], dtype=np.float32),
        "B": np.array([0.0, 1.0], dtype=np.float32),
        "C": np.array([1.0, 1.0], dtype=np.float32),
        "D": np.array([-1.0, 1.0], dtype=np.float32),
    }
    ctx2 = dict(ctx1)
    ctx2["C"] = np.array([100.0, -50.0], dtype=np.float32)

    out1 = center_context(ctx1, train_names)
    out2 = center_context(ctx2, train_names)
    for name in ("A", "B", "D"):
        np.testing.assert_allclose(out1[name], out2[name], atol=1e-6)
    for v in out1.values():
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-6)


def test_load_context_order_invariance_and_checks(tmp_path):
    names = ["Alpha", "Beta", "Gamma"]
    vecs = np.array(
        [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]],
        dtype=np.float32,
    )
    p1 = tmp_path / "a.npz"
    p2 = tmp_path / "b.npz"
    np.savez(p1, names=np.array(names), vectors=vecs)
    np.savez(p2, names=np.array(names[::-1]), vectors=vecs[::-1])

    m1 = load_context(p1, names)
    m2 = load_context(p2, names)
    assert set(m1) == set(m2) == set(names)
    for n in names:
        np.testing.assert_array_equal(m1[n], m2[n])

    p_bad = tmp_path / "bad.npz"
    np.savez(p_bad, names=np.array(["Alpha", "Beta"]), vectors=vecs[:2])
    with pytest.raises(ValueError):
        load_context(p_bad, names)


def test_permute_within_splits_no_crossover():
    train = ["t1", "t2", "t3", "t4"]
    eval_ = ["e1", "e2", "e3", "e4"]
    ctx = {name: np.array([float(i), 1.0], dtype=np.float32) for i, name in enumerate(train + eval_)}
    perm = permute_within_splits(ctx, train, eval_, seed=SEED)

    train_vals = {tuple(ctx[n]) for n in train}
    eval_vals = {tuple(ctx[n]) for n in eval_}
    assert {tuple(perm[n]) for n in train} == train_vals
    assert {tuple(perm[n]) for n in eval_} == eval_vals
    assert train_vals.isdisjoint(eval_vals)


def test_concat_norm_unit_length():
    u = {"A": unit(np.array([1.0, 2.0], dtype=np.float32))}
    c = {"A": unit(np.array([3.0, -4.0], dtype=np.float32))}
    out = concat_norm(u, c)["A"]
    assert out.shape == (4,)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, atol=1e-6)


def test_context_breaks_a_static_tie():
    u = {name: np.array([1., 0.]) for name in "ABC"}
    c = {name: np.array([value, 0.]) for name, value in zip("ABC", [1., -1., 1.])}
    mixed = concat_norm(u, c)
    assert mixed["A"] @ mixed["C"] > mixed["A"] @ mixed["B"]


def test_recompute_saved_outcomes():
    from tools.ro02_probe.fresh import FRESH

    data = json.loads((ROOT / "notes/results/name-context.json").read_text())
    mt = json.loads((ROOT / "notes/results/multitoken.json").read_text())
    lengths = mt["lengths"]
    baseline = mt["standard"]["results"]["routed"]["answers"]
    assert data["arms"]["uniform"]["routed_answers"] == baseline
    assert (data["seed"], data["training"], data["groups"], data["candidates"]) == (SEED, 40, 55, 156)
    for arm, pairs in data["paired_vs_uniform"].items():
        answers = data["arms"][arm]["routed_answers"]
        assert set(answers) == set(baseline)
        routed = data["arms"][arm]["results"]["routed"]
        for split, expected in pairs.items():
            idx = 1 if split.startswith("capital") else 2
            diffs = []
            hits = 0
            for line in FRESH:
                words = line.split()
                x, y = words[0], words[idx]
                multi = max(lengths[x], lengths[y]) > 1
                if (split.endswith("multiple") and not multi) or (split.endswith("single") and multi):
                    continue
                hit = answers[x][idx-1] == y
                hits += hit
                diffs.append(hit - (baseline[x][idx-1] == y))
            if split.endswith("_all"):
                assert hits == routed[split[:-4]]
            else:
                assert [hits, len(diffs)] == routed["by_length"][split]
            gains, losses = diffs.count(1), diffs.count(-1)
            n = gains + losses
            p = sum(comb(n,k) for k in range(n+1) if abs(2*k-n) >= abs(gains-losses)) / 2**n
            assert expected == dict(gains=gains, losses=losses, discordances=n, sign_test_p=p)
