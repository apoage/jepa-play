"""Independent surface and score replay for synthetic paths."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments import crossed_paths as cp


def paths(tokens, start):
    links = {}
    for x, v, y in tokens:
        assert v in (24, 25)
        if v == 25:
            x, y = y, x
        links[x] = y
    assert len(links) == len(set(links.values())) == 22
    heads = set(links) - set(links.values())
    assert len(heads) == 2
    heads.remove(start)
    a, b = [start], [heads.pop()]
    for path in (a, b):
        for _ in range(11):
            path.append(links[path[-1]])
        assert path[-1] not in links
    assert sorted(a + b) == list(range(24))
    return a, b


def replay(row):
    seen = set()
    tokens = np.array(row["clauses"], np.int32)
    starts = np.array(row["starts"], np.int32)
    targets = np.empty((2, len(starts), 8), np.int32)
    for i, start in enumerate(starts):
        original, crossed = tokens[:, i]
        for surface in (original, crossed):
            key = tuple(sorted(map(tuple, surface)))
            assert key not in seen
            seen.add(key)
        a, b = paths(original, start)
        c, d = paths(crossed, start)
        assert c == a[:4] + b[4:] and d == b[:4] + a[4:]
        assert (original != crossed).sum() == 2
        np.testing.assert_array_equal(np.sort(original.ravel()), np.sort(crossed.ravel()))
        targets[:, i] = a[1:9], c[1:9]
    np.testing.assert_array_equal(targets, row["targets"])
    scores = np.array(row["scores"], np.float32)
    assert scores.shape == (*targets.shape, 24)
    assert np.all(np.abs(scores) <= 1.001)  # Same GPU rounding allowance as J232.
    for name, array in (("clauses", tokens), ("starts", starts), ("targets", targets), ("scores", scores)):
        assert hashlib.sha256(array.tobytes()).hexdigest() == row["sha256"][name]
    predictions = scores.argmax(-1)
    np.testing.assert_array_equal(predictions, row["predictions"])
    left, right = predictions
    old, new = targets
    paired = (left == old) & (right == new)
    rate = lambda mask: np.count_nonzero(mask) / len(starts)
    prefix = rate(paired[:, :3].all(1))
    fourth, eighth = rate(paired[:, 3]), rate(paired[:, 7])
    stale, single = rate(left[:, 7] == new[:, 7]), rate(right[:, 0] == new[:, 7])
    final = rate(right[:, 7] == new[:, 7])
    assert row["metrics"] == dict(
        by_step=dict(control=(left == old).mean(0).tolist(), crossed=(right == new).mean(0).tolist()),
        prefix_both=prefix, both4=fourth, both8=eighth, stale8=stale, single8=single,
        switch_correct8=rate((right[:, 7] != left[:, 7]) & (right[:, 7] == new[:, 7])),
    )
    fit = row["training"]
    assert row["checks"] == dict(
        split=True, frozen=fit["fp_init"] != fit["fp_trained"] == row["fp_after"],
        prefix=prefix >= .95, paired4=fourth >= .95, paired8=eighth >= .90,
        stale_margin=final - stale >= .4, single_margin=final - single >= .4,
    )
    assert row["passed"] == all(row["checks"].values())


def test_persisted_replay(tmp_path, monkeypatch):
    log = []
    generate = cp.generate

    def fake_fit(seed):
        log.append(seed)
        params = {"dummy": np.array([seed])}
        return dict(
            params=params, fp_init="initial", fp_trained=cp.tt.params_fingerprint(params),
            n_params=50950, first_loss=1., last_loss=0., batch_sha256="", tables_sha256="",
            train_row_hashes=set(range(72000)),
        )

    def small(seed):
        assert log == [247, 248, 249]
        return generate(seed, 12)

    def fake_infer(params, vocab, clauses, starts):
        assert clauses.shape == (12, 22, 3)
        return np.random.default_rng(42).uniform(-1, 1, (12, 8, 24)).astype(np.float32)

    monkeypatch.setattr(cp.routing, "train_seed", fake_fit)
    monkeypatch.setattr(cp, "generate", small)
    monkeypatch.setattr(cp, "infer", fake_infer)
    monkeypatch.setattr(sys, "argv", ["crossed_paths", "--output-dir", str(tmp_path)])
    cp.main()
    payload = json.loads((tmp_path / "crossed-paths.json").read_text())
    assert not payload["passed"]
    assert [r["seed"] for r in payload["results"]] == log
    for row in payload["results"]:
        replay(row)
    for field in ("scores", "predictions", "targets", "clauses"):
        cell = row[field][0][0]
        if field in ("scores", "clauses"):
            cell = cell[0]
        cell[0] += 1
        with pytest.raises(AssertionError):
            replay(row)
        cell[0] -= 1
    row["checks"]["prefix"] = True
    with pytest.raises(AssertionError):
        replay(row)


def test_rollout_sees_embeddings_only(monkeypatch):
    clauses, starts, _ = cp.generate(11, 3)
    vocab, _ = cp.tt.make_embeddings(11)

    def rollout(params, inputs, initial, steps):
        assert steps == 8
        np.testing.assert_array_equal(inputs, vocab[clauses[0]].reshape(3, 22, 192))
        np.testing.assert_allclose(initial, vocab[starts], atol=1e-6)
        return np.zeros((3, 8, 64), np.float32)

    monkeypatch.setattr(cp.routing, "rollout_continuous", rollout)
    monkeypatch.setattr(cp.tt, "symbolic_traverse", lambda *args: pytest.fail("symbolic leakage"))
    assert cp.infer({}, vocab, clauses[0], starts).shape == (3, 8, 24)


def test_controls_and_gates():
    _, _, targets = cp.generate(17, 512)
    pred = targets.copy()
    m = cp.metrics(pred, targets)
    assert m["switch_correct8"] == 1 and m["single8"] == m["stale8"] == 0
    assert all(cp.gate(m, True, True).values())
    assert not all(cp.gate(m, False, True).values())
    assert not all(cp.gate(m, True, False).values())
    for key, value in (("prefix_both", .949), ("both4", .949), ("both8", .899),
                       ("stale8", .601), ("single8", .601)):
        assert not all(cp.gate({**m, key: value}, True, True).values())
    pred[0, :3, 7] = targets[1, :3, 7]
    pred[1, :9, 0] = targets[1, :9, 7]
    m = cp.metrics(pred, targets)
    assert m["stale8"] == 3/512 and m["single8"] == 9/512
    assert m["both8"] == m["switch_correct8"] == 509/512
    assert m["prefix_both"] == 503/512


@pytest.mark.parametrize("filename", ["crossed-paths.json", "crossed-paths-repeat.json"])
def test_scored_reports(filename):
    payload = json.loads((Path("notes/results") / filename).read_text())
    assert payload["config"] == cp.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(cp.CONFIG, sort_keys=True).encode()).hexdigest()
    results = payload["results"]
    assert [r["seed"] for r in results] == [247, 248, 249]
    assert len({r["fp_after"] for r in results}) == 3
    for row in results:
        replay(row)
        seed = row["seed"]
        vocab, _ = cp.tt.make_embeddings(seed)
        _, bank = cp.un.make_new_embeddings(seed, vocab)
        assert cp.digest(bank) == row["sha256"]["bank"]
        assert cp.digest(vocab[24:]) == row["sha256"]["verbs"]
        fit = row["training"]
        assert fit["n_params"] == 50950
        indices = np.random.default_rng(seed * 1000 + 4).integers(4096, size=(3000, 64))
        assert cp.digest(indices)[:16] == fit["batch_sha256"]
        rng = np.random.default_rng(seed * 1000 + 7)
        tables = hashlib.sha256()
        held_out = {v.tobytes() for v in bank}
        for _ in range(3000):
            samples = rng.standard_normal((24, 64)).astype(np.float32)
            codes = samples / np.linalg.norm(samples, axis=1, keepdims=True)
            assert held_out.isdisjoint(v.tobytes() for v in codes)
            tables.update(codes.tobytes())
        assert tables.hexdigest()[:16] == fit["tables_sha256"]
        for arr, key in zip(cp.generate(seed), ("clauses", "starts", "targets"), strict=True):
            np.testing.assert_array_equal(arr, row[key])
    assert payload["passed"] == all(row["passed"] for row in results)
