"""CPU unit tests for J234 missing-link stopping (no training in tests)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import crossed_paths as cp
from experiments import missing_link as ml
from experiments import text_transitions as tt


def test_build_head_training_data() -> None:
    data = tt.generate_dataset(250)
    cl = data["train_clauses"][:8]
    st = data["train_starts"][:8]
    out_cl, out_st, out_y = ml.build_head_training_data(cl, st)
    assert out_cl.shape == (16, 11, 3)
    assert out_st.shape == (16,)
    assert out_y.shape == (16,)
    for i in range(8):
        s = int(st[i])
        adj, _ = ml.clause_edges_map(cl[i])
        succ = adj[s]
        # Even index: missing outgoing edge of s
        assert out_y[2 * i] == 1.0
        assert out_st[2 * i] == s
        adj_m, _ = ml.clause_edges_map(out_cl[2 * i])
        assert s not in adj_m
        assert succ in adj_m
        # Odd index: present outgoing edge of s, dropped outgoing edge of succ
        assert out_y[2 * i + 1] == 0.0
        assert out_st[2 * i + 1] == s
        adj_p, _ = ml.clause_edges_map(out_cl[2 * i + 1])
        assert s in adj_p
        assert succ not in adj_p


def test_build_variants_structure_and_order() -> None:
    clauses, starts, targets = cp.generate(250, count=16)
    miss_cl, irr_cl, miss_src, hops = ml.build_variants(clauses, starts)
    assert miss_cl.shape == (2, 16, 21, 3)
    assert irr_cl.shape == (2, 16, 21, 3)
    assert miss_src.shape == (2, 16)
    assert np.array_equal(hops, np.array([1 + (i % 8) for i in range(16)], dtype=np.int32))
    for arm_idx in range(2):
        for i in range(16):
            h = int(hops[i])
            full = clauses[arm_idx, i]
            s = int(starts[i])
            q_path, o_path = ml.extract_two_paths(full, s)
            assert len(q_path) == 12 and len(o_path) == 12
            assert set(q_path).isdisjoint(set(o_path))
            assert miss_src[arm_idx, i] == q_path[h - 1]
            # Verify missing drops exactly h-th edge of queried path and preserves order
            adj_m, _ = ml.clause_edges_map(miss_cl[arm_idx, i])
            assert q_path[h - 1] not in adj_m
            assert o_path[h - 1] in adj_m
            # Verify irrelevant drops exactly h-th edge of other path
            adj_i, _ = ml.clause_edges_map(irr_cl[arm_idx, i])
            assert q_path[h - 1] in adj_i
            assert o_path[h - 1] not in adj_i
            # Targets match full path
            assert np.array_equal(targets[arm_idx, i], np.array(q_path[1:9], dtype=np.int32))


def test_first_stop_no_future_dependence() -> None:
    mask = np.array(
        [
            [False, False, True, False, True, False, False, False],
            [False, False, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False],
        ],
        dtype=bool,
    )
    fs = ml.first_stop_from_mask(mask)
    assert fs.tolist() == [3, 0, 1]
    # Mutating future steps after the first stop must not change first_stop.
    mask_mut = mask.copy()
    mask_mut[0, 3:] = ~mask_mut[0, 3:]
    mask_mut[2, 1:] = True
    assert ml.first_stop_from_mask(mask_mut).tolist() == [3, 0, 1]


def test_score_condition_and_controls() -> None:
    hops = np.array([1, 2, 3, 4], dtype=np.int32)
    missing_sources = np.array([10, 11, 12, 13], dtype=np.int32)
    targets = np.zeros((4, 8), dtype=np.int32)
    targets[:, -1] = 20
    cur_ids = np.zeros((4, 8), dtype=np.int32)
    cur_ids[0, 0] = 10  # exact
    cur_ids[1, 1] = 99  # wrong source at h
    cur_ids[2, 2] = 12  # late (stop at 4)
    cur_ids[3, 3] = 13  # silent (no stop)
    final_ids = np.array([20, 20, 20, 20], dtype=np.int32)

    fs = np.array([1, 2, 4, 0], dtype=np.int32)
    res = ml.score_condition_pair(fs, cur_ids, final_ids, targets, missing_sources, hops, "missing")
    assert res["exact_count"] == 1
    assert res["exact"] == pytest.approx(0.25)
    assert res["wrong_source"] == pytest.approx(0.25)
    assert res["late"] == pytest.approx(0.25)
    assert res["silent"] == pytest.approx(0.25)
    assert res["early"] == pytest.approx(0.0)
    assert res["zero_silent"] is False

    # Complete with one stop fails that row
    fs_c = np.array([0, 0, 1, 0], dtype=np.int32)
    res_c = ml.score_condition_pair(fs_c, cur_ids, final_ids, targets, missing_sources, hops, "complete")
    assert res_c["exact_count"] == 3
    assert res_c["stopped_count"] == 1


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_persisted_replay(suffix):
    payload = json.loads(Path(f"notes/results/missing-link{suffix}.json").read_text())
    assert payload["passed"]
    assert [r["seed"] for r in payload["results"]] == [250, 251, 252]
    for r in payload["results"]:
        assert r["frozen"] and r["disjoint"] and r["passed"]
        assert not {"w", "b"}.intersection(r["head"])
        full, starts, targets = cp.generate(r["seed"])
        assert starts.tolist() == r["starts"]
        hops = np.arange(512) % 8 + 1
        assert hops.tolist() == r["hops"]
        for idx, name in enumerate(ml.ARMS):
            a = r["arms"][name]
            rep = a["replay"]
            assert full[idx].tolist() == rep["clauses"]["complete"]
            assert targets[idx].tolist() == rep["targets"]
            for i, rows in enumerate(rep["clauses"]["complete"]):
                edges = {(x if v == tt.VERB_FOLLOWS else y):
                         (y if v == tt.VERB_FOLLOWS else x) for x, v, y in rows}
                roots = set(edges) - set(edges.values())
                other, = roots - {starts[i]}
                for cond, root in (("missing", starts[i]), ("irrelevant", other)):
                    path = [root]
                    for _ in range(8):
                        path.append(edges[path[-1]])
                    src = path[hops[i]-1]
                    if cond == "missing":
                        assert path[1:] == rep["targets"][i]
                        assert src == rep["missing_sources"][i]
                    assert [row for row in rows if row[0 if row[1] == tt.VERB_FOLLOWS else 2] != src] == rep["clauses"][cond][i]
            for cond in ml.CONDITIONS:
                mc = np.asarray(rep["max_cos"][cond])
                mask = np.asarray(rep["logits"][cond]) >= 0
                assert np.array_equal(mask, mc <= r["head"]["boundary"])
                cur = np.asarray(rep["cur_nearest_ids"][cond])
                final = np.asarray(rep["final_nearest_ids"][cond])
                for rule, hits in (("learned", mask), ("fixed_cos_0_5", mc <= .5),
                                   ("never_stop", np.zeros_like(mask)),
                                   ("always_stop_1", np.ones_like(mask))):
                    stop = np.where(hits.any(1), hits.argmax(1)+1, 0)
                    if rule == "learned":
                        assert stop.tolist() == rep["first_stops"][cond]
                        mutated = mask.copy()
                        mutated[0, 0] ^= True
                        assert ml.first_stop_from_mask(mutated).tolist() != stop.tolist()
                    stats = (a["learned"] if rule == "learned" else a["controls"][rule])[cond]
                    if cond == "missing":
                        ok = (stop == hops) & (cur[np.arange(512), hops-1] == rep["missing_sources"])
                        assert stats["silent"] == np.mean(stop == 0)
                        if rule == "learned":
                            assert np.mean(stop == 0) <= .01
                            assert min(ok[hops == h].mean() for h in range(1, 9)) >= .90
                    else:
                        ok = (stop == 0) & (final == targets[idx, :, -1])
                    assert stats["exact"] == ok.mean()
                    if rule == "learned":
                        assert ok.mean() >= (.95 if cond == "missing" else .98)
