"""Unit and saved-trace tests for J35 adaptive stop-early retrieval."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.horizon import ABSTAIN, TIE
from experiments.stop_early import (
    INTERLEAVED_SCHEDULE,
    MAX_CALLS,
    SETS_ORDER,
    run_stop_early_arms,
)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "notes/results/stop-early.json"


class _SpyStore:
    """Minimal store spy supporting scripted returns and post-accept guard."""

    def __init__(self, returns: list[tuple[str, np.ndarray] | None]) -> None:
        self._returns = list(returns)
        self.lookup_calls = 0
        self.fail_on_call = False

    def lookup(self, desired_in: np.ndarray, desired_out: np.ndarray) -> tuple[str, np.ndarray] | None:
        if self.fail_on_call:
            raise AssertionError("store.lookup called unexpectedly after acceptance or on local hit")
        idx = self.lookup_calls
        self.lookup_calls += 1
        if idx < len(self._returns):
            return self._returns[idx]
        return None


def _tiny_ortho_maps() -> tuple[np.ndarray, np.ndarray]:
    """Two simple 4x4 orthogonal local maps and one orthogonal external map."""
    w0 = np.eye(4, dtype=np.float64)
    w1 = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    w_ext = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return np.stack([w0, w1], axis=0), w_ext


def test_schedule_is_interleaved_12() -> None:
    assert len(INTERLEAVED_SCHEDULE) == MAX_CALLS == 12
    assert INTERLEAVED_SCHEDULE[:3] == (((0, 0), "middle"), ((0, 0), "first"), ((0, 0), "last"))
    assert INTERLEAVED_SCHEDULE[3:6] == (((0, 1), "middle"), ((0, 1), "first"), ((0, 1), "last"))
    assert INTERLEAVED_SCHEDULE[-3:] == (((1, 1), "middle"), ((1, 1), "first"), ((1, 1), "last"))


def test_spy_stops_immediately_no_extra_lookup_and_skips_local() -> None:
    with jax.enable_x64():
        local, w_ext = _tiny_ortho_maps()
        cutoffs = dict.fromkeys(range(1, 6), 0.05)

        # Check local hit makes zero store calls.
        s_loc = np.array([0.6, 0.5, 0.4, 0.5], dtype=np.float64)
        s_loc /= np.linalg.norm(s_loc)
        # Use a local map that moves [1,0,0,0] cleanly without identity ties.
        w0_rot = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        local_no_id = np.stack([w0_rot, local[1]], axis=0)
        g_loc = s_loc @ local_no_id[1]  # H=1 local
        loc_store = _SpyStore([])
        loc_store.fail_on_call = True
        out_loc = run_stop_early_arms(
            s_loc[None, :],
            g_loc[None, :],
            jnp.asarray(local_no_id),
            cutoffs,
            loc_store,
        )
        assert loc_store.lookup_calls == 0
        assert out_loc["primary"]["calls"] == [0]
        assert out_loc["control"]["calls"] == [0]
        assert out_loc["primary"]["routes"] == ["H2"]

        # Check miss + duplicate + accept behavior on primary vs control.
        # Note: run_stop_early_arms runs primary then control on same store.
        # Here we verify duplicate ID consumes a call without extra rerank.
        w_bad = w0_rot
        primary_script = [
            None,             # call 0: miss
            ("bad", w_bad),   # call 1: new bad map -> rerank 1
            ("bad", w_bad),   # call 2: duplicate -> NO rerank
            ("good", w_ext),  # call 3: new good map -> rerank 2, accept & stop!
        ]
        # Control gets 12 calls starting right after primary stops at call 4.
        control_script = primary_script + [None] * 8
        g_ext = s_loc @ w_ext @ local_no_id[0] @ local_no_id[0]
        from experiments.action_position import placement_lookup_key

        class GuardedStore(_SpyStore):
            def lookup(self, desired_in, desired_out):
                step = self.lookup_calls
                if step >= 16:
                    raise AssertionError("extra lookup after both arms")
                # Immediately after accepting, only a restart at control key zero is legal.
                (a, b), pos = INTERLEAVED_SCHEDULE[step if step < 4 else step - 4]
                x, y = placement_lookup_key(s_loc, g_ext, local_no_id[a], local_no_id[b], pos)
                np.testing.assert_allclose(desired_in, x, atol=1e-10)
                np.testing.assert_allclose(desired_out, y, atol=1e-10)
                return super().lookup(desired_in, desired_out)

        dup_store = GuardedStore(primary_script + control_script)
        out = run_stop_early_arms(
            s_loc[None, :],
            g_ext[None, :],
            jnp.asarray(local_no_id),
            cutoffs,
            dup_store,
        )
        assert out["primary"]["calls"] == [4]
        assert out["primary"]["per_call_ids"] == [[None, "bad", "bad", "good"]]
        assert out["primary"]["rerank_calls"] == [2]
        assert out["primary"]["cand_evals"] == [12 + 24]
        assert out["control"]["calls"] == [12]
        assert out["primary"]["picks"][0] not in (ABSTAIN, TIE)
        assert out["primary"]["picks"][0] == out["control"]["picks"][0]
        assert dup_store.lookup_calls == 16  # 4 primary + 12 control

        # Verify tie behavior: two identical good maps with different opaque IDs
        # trigger TIE on rerank, so control refuses with TIE.
        tie_script = [("t1", w_ext), ("t2", w_ext)] + [None] * 10
        tie_store = _SpyStore(tie_script[:1] + tie_script)
        out_tie = run_stop_early_arms(
            s_loc[None, :],
            g_ext[None, :],
            jnp.asarray(local_no_id),
            cutoffs,
            tie_store,
        )
        # Note: t1 alone is accepted at call 1 because there is no second ID yet!
        assert out_tie["primary"]["calls"] == [1]
        assert out_tie["control"]["calls"] == [12]
        assert out_tie["control"]["picks"] == [TIE]


        # Identity local maps make all placements of a returned action tie.
        for script, expected in (([], ABSTAIN), ([("same", w_ext)] * 24, TIE)):
            out = run_stop_early_arms(
                s_loc[None, :], (s_loc @ w_ext)[None, :],
                jnp.stack([jnp.eye(4)] * 2), cutoffs, _SpyStore(script))
            assert out["primary"]["calls"] == [12]
            assert out["primary"]["picks"] == [expected]



def test_saved_trace_independent_recount() -> None:
    size = RESULTS_JSON.stat().st_size
    assert size < 800 * 1024, f"results JSON too large: {size} bytes"
    raw = RESULTS_JSON.read_text(encoding="utf-8")
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    data = json.loads(raw)
    assert data["seeds"] == [41, 42, 43]
    for r in data["results"]:
        rows: list[dict[str, Any]] = r["rows"]
        assert len(rows) == 448

        # Balanced sets check
        for sname in SETS_ORDER:
            assert sum(1 for row in rows if row["set"] == sname) == 64

        p_calls_total = 0
        c_calls_total = 0
        p_wrong = 0
        c_wrong = 0
        p_abs_abstain = 0
        c_abs_abstain = 0

        for row in rows:
            # Independent prefix and length checks
            assert row["primary_calls"] <= MAX_CALLS
            assert row["control_calls"] <= MAX_CALLS
            assert len(row["primary_call_ids"]) == row["primary_calls"]
            assert len(row["control_call_ids"]) == row["control_calls"]
            assert row["primary_call_ids"] == row["control_call_ids"][: row["primary_calls"]]

            # Local stages make zero store calls
            if row["primary_route"] in ("H2", "H5"):
                assert row["primary_calls"] == 0
            if row["control_route"] in ("H2", "H5"):
                assert row["control_calls"] == 0

            p_calls_total += row["primary_calls"]
            c_calls_total += row["control_calls"]

            if row["primary_pick"] not in (ABSTAIN, TIE, row["truth"]):
                p_wrong += 1
            if row["control_pick"] not in (ABSTAIN, TIE, row["truth"]):
                c_wrong += 1
            if row["set"].startswith("abs_"):
                if row["primary_pick"] in (ABSTAIN, TIE):
                    p_abs_abstain += 1
                if row["control_pick"] in (ABSTAIN, TIE):
                    c_abs_abstain += 1

        assert p_calls_total == r["physical_lookup_calls"]["primary"] == r["primary"]["total_calls"]
        assert c_calls_total == r["physical_lookup_calls"]["control"] == r["control"]["total_calls"]
        assert p_wrong == r["primary"]["total_wrong"]
        assert c_wrong == r["control"]["total_wrong"]
        assert p_abs_abstain == r["primary"]["absent_abstain"]
        assert c_abs_abstain == r["control"]["absent_abstain"]
        assert p_calls_total * 4 <= c_calls_total * 3
        assert p_wrong == c_wrong == 0
        assert p_abs_abstain == c_abs_abstain == 192
        assert all(row["primary_pick"] == row["control_pick"] for row in rows)
        assert not any(r["disjoint_check"].values())
        assert not any(r["alternative_check"].values())
        for arm in ("primary", "control"):
            for name in SETS_ORDER:
                group = [row for row in rows if row["set"] == name]
                exact = sum(row[arm + "_pick"] == row["truth"] for row in group)
                assert exact == r[arm]["by_set"][name]["exact"]
                if name.startswith("ext_"):
                    assert exact >= 58
                if name == "local_l3":
                    assert exact >= 60
            distinct = [len(set(row[arm + "_call_ids"]) - {None}) for row in rows]
            # Early stopping reranks every prefix of distinct IDs. Full scan reranks once.
            work = sum(n * (n + 1) // 2 if arm == "primary" else n for n in distinct)
            assert 12 * work == r[arm]["total_cand_evals"]
            assert 8 * r[arm]["total_calls"] == r[arm]["total_map_comparisons"]
        assert all(r["gates"].values()) and r["all_gates_pass"]
