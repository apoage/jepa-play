"""CPU unit tests for J237 reply-collision check (no training in tests)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import crossed_paths as cp
from experiments import missing_link as ml
from experiments import query_resume as qr
from experiments import reply_collision as rc
from experiments import text_transitions as tt


def test_find_other_starts_not_destination_and_not_start() -> None:
    clauses, starts, targets = cp.generate(256, count=8)
    for arm_idx in range(2):
        other = rc.find_other_starts(clauses[arm_idx], starts)
        assert other.shape == (8,)
        for i in range(8):
            assert int(other[i]) != int(starts[i])
            dests = set()
            for row in clauses[arm_idx, i]:
                t0, verb, t2 = int(row[0]), int(row[1]), int(row[2])
                dests.add(t2 if verb == tt.VERB_FOLLOWS else t0)
            assert int(other[i]) not in dests


def test_make_hard_values_changes_only_missing_slot() -> None:
    base, _ = tt.make_embeddings(256)
    clauses, starts, _ = cp.generate(256, count=4)
    _, _, missing_sources, _ = ml.build_variants(clauses, starts)
    stores, store_sources = qr.build_stores(256, clauses)
    other = rc.find_other_starts(clauses[0], starts)

    rng = np.random.default_rng(0)
    clean_vals = jnp.asarray(rng.normal(size=(4, 22, tt.EMB_DIM)).astype(np.float32))
    hard_vals = rc.make_hard_values(clean_vals, store_sources[0], missing_sources[0], other, base)

    clean_np = np.asarray(clean_vals)
    hard_np = np.asarray(hard_vals)
    e_norm = np.asarray(tt.l2_normalize(jnp.asarray(base[: tt.NUM_ENTITIES], dtype=jnp.float32), axis=-1))

    for i in range(4):
        req = int(missing_sources[0, i])
        changed = [j for j in range(22) if not np.allclose(clean_np[i, j], hard_np[i, j])]
        assert len(changed) == 1
        slot = changed[0]
        assert int(store_sources[0, i, slot]) == req
        assert np.allclose(hard_np[i, slot], e_norm[int(other[i])], atol=1e-6)


def test_guarded_callback_veto_and_no_extra_reads() -> None:
    n = 2
    d = tt.EMB_DIM
    prompt_vals = jnp.zeros((n, 21, d), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    spy_calls = []

    def base_cb(row_indices, query_states):
        spy_calls.append(len(row_indices))
        m = len(row_indices)
        slots = jnp.zeros((m,), dtype=jnp.int32)
        best_cos = jnp.ones((m,), dtype=jnp.float32)
        # Row 0 already rejected by base; row 1 collides with prompt value [1, 0, ...]
        base_abs = jnp.array([True, False], dtype=bool)
        next_states = jnp.zeros((m, d), dtype=jnp.float32).at[:, 0].set(1.0)
        return slots, best_cos, base_abs, next_states

    guarded, rec = rc.make_guarded_callback(base_cb, prompt_vals, n_cases=n, threshold=0.5)
    _, _, abstain, _ = guarded(np.array([0, 1], dtype=np.int32), jnp.zeros((2, d), dtype=jnp.float32))
    assert spy_calls == [2]
    assert np.asarray(abstain).tolist() == [True, True]
    # Base rejection stays rejected and is NOT counted as a collision veto
    assert rec["base_abstained"].tolist() == [True, False]
    assert rec["vetoed"].tolist() == [False, True]
    assert float(rec["collision_cos"][1]) == pytest.approx(1.0, abs=1e-5)


def test_score_collision_mode_and_mutation_rejection() -> None:
    targets = np.zeros((4, 8), dtype=np.int32)
    targets[:, -1] = 20
    hops = np.array([1, 2, 3, 4], dtype=np.int32)
    miss_src = np.array([10, 11, 12, 13], dtype=np.int32)
    store_src = np.tile(np.arange(22, dtype=np.int32)[None, :], (4, 1))

    out = {
        "final_ids": np.array([20, -1, 5, -1], dtype=np.int32),
        "abstained": np.array([False, True, False, True], dtype=bool),
        "calls": np.array([1, 1, 1, 1], dtype=np.int32),
        "query_hops": np.array([1, 2, 3, 4], dtype=np.int32),
        "query_sources": np.array([10, 11, 12, 13], dtype=np.int32),
        "selected_slots": np.array([10, 11, 12, 13], dtype=np.int32),
    }
    vetoed = np.array([False, True, False, False], dtype=bool)
    sc = rc.score_collision_mode(out, vetoed, targets, hops, miss_src, store_src)
    assert sc["exact_count"] == 1
    assert sc["correct_count"] == 1
    assert sc["veto_count"] == 1
    assert sc["later_abstain_count"] == 1
    assert sc["silent_wrong_count"] == 1
    assert sc["zero_silent_wrong"] is False

    # Mutating final_ids on row 0 from 20 -> 7 increases silent_wrong_count
    out_mut = dict(out)
    out_mut["final_ids"] = np.array([7, -1, 5, -1], dtype=np.int32)
    sc_mut = rc.score_collision_mode(out_mut, vetoed, targets, hops, miss_src, store_src)
    assert sc_mut["exact_count"] == 0
    assert sc_mut["silent_wrong_count"] == 2


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_persisted_replay(suffix):
    path = Path(f"notes/results/reply-collision{suffix}.json")
    assert path.exists(), "Run experiments.reply_collision first"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["experiment"] == "J237-reply-collision"
    assert [r["seed"] for r in payload["results"]] == [256, 257, 258]

    for r in payload["results"]:
        assert r["disjoint"] and r["frozen"]
        assert not {"w", "b"}.intersection(r["head"])
        clauses, starts, targets = cp.generate(r["seed"], count=rc.CASES)
        assert starts.tolist() == r["starts"]
        hops = np.arange(rc.CASES, dtype=np.int32) % 8 + 1
        assert hops.tolist() == r["hops"]
        stores, sources = qr.build_stores(r["seed"], clauses)
        assert clauses.tolist() == r["clauses"]
        assert stores.tolist() == r["stores"]
        assert ml.digest(stores) == r["sha256"]["stores"]
        assert ml.digest(clauses) == r["sha256"]["clauses_complete"]

        for arm_idx, arm_name in enumerate(rc.ARMS):
            a = r["arms"][arm_name]
            rep = a["replay"]
            assert targets[arm_idx].tolist() == rep["targets"]
            store_src = np.asarray(rep["store_sources"], dtype=np.int32)
            miss_src = np.asarray(rep["missing_sources"], dtype=np.int32)
            assert np.array_equal(store_src, sources[arm_idx])
            path_sources = np.column_stack((starts, targets[arm_idx, :, :-1]))
            assert np.array_equal(miss_src, path_sources[np.arange(rc.CASES), hops-1])
            for i, rows in enumerate(clauses[arm_idx]):
                dst = set(np.where(rows[:, 1] == tt.VERB_FOLLOWS, rows[:, 2], rows[:, 0]))
                assert set(range(24)) - dst == {starts[i], rep["other_starts"][i]}

            for mode_name in rc.MODES:
                m = rep["modes"][mode_name]
                out = {
                    "final_ids": np.asarray(m["final_ids"], dtype=np.int32),
                    "abstained": np.asarray(m["abstained"], dtype=bool),
                    "calls": np.asarray(m["calls"], dtype=np.int32),
                    "query_hops": np.asarray(m["query_hops"], dtype=np.int32),
                    "query_sources": np.asarray(m["query_sources"], dtype=np.int32),
                    "selected_slots": np.asarray(m["selected_slots"], dtype=np.int32),
                }
                vetoed = np.asarray(m["vetoed"], dtype=bool)
                sc = rc.score_collision_mode(out, vetoed, targets[arm_idx], hops, miss_src, store_src)
                assert sc == a["scores"][mode_name]
                assert sc["max_calls"] <= 1
                assert np.all(out["calls"] == 1)
                assert np.all(out["abstained"][vetoed])
                wrong = ~out["abstained"] & (out["final_ids"] != targets[arm_idx, :, -1])
                assert wrong.mean() == sc["silent_wrong_rate"]
                if mode_name.startswith("guarded_"):
                    cos = np.asarray(m["collision_cos"], dtype=float)
                    assert np.isfinite(cos).all()
                    assert np.array_equal(cos >= .5, vetoed)
                else:
                    assert not vetoed.any()

            # Independently verify gate booleans match saved scores
            sc_map = a["scores"]
            expected_checks = {
                "disjoint": bool(r["disjoint"]),
                "frozen": bool(r["frozen"]),
                "clean_guarded_exact_ge_95": sc_map["guarded_clean"]["exact"] >= 0.95,
                "clean_guarded_veto_le_1": sc_map["guarded_clean"]["veto_rate"] <= 0.01,
                "rolled_guarded_veto_ge_95": sc_map["guarded_rolled"]["veto_rate"] >= 0.95,
                "rolled_guarded_silent_wrong_le_1": sc_map["guarded_rolled"]["silent_wrong_rate"] <= 0.01,
                "rolled_unguarded_silent_wrong_ge_40": sc_map["unguarded_rolled"]["silent_wrong_rate"] >= 0.40,
            }
            assert a["checks"] == expected_checks
            assert a["passed"] == all(expected_checks.values())

            expected_hard_checks = {
                "hard_guarded_veto_ge_95": sc_map["guarded_hard"]["veto_rate"] >= 0.95,
                "hard_guarded_silent_wrong_le_1": sc_map["guarded_hard"]["silent_wrong_rate"] <= 0.01,
                "hard_unguarded_silent_wrong_ge_40": sc_map["unguarded_hard"]["silent_wrong_rate"] >= 0.40,
            }
            assert a["hard_checks"] == expected_hard_checks
            assert a["hard_passed"] == all(expected_hard_checks.values())

    arms = [a for r in payload["results"] for a in r["arms"].values()]
    assert payload["passed"] == all(a["passed"] for a in arms)
    assert payload["hard_passed"] == all(a["hard_passed"] for a in arms)
