"""Unit tests for J33 missing-action planner (no full benchmark on CPU)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.hidden_maps import haar_orthogonal, unit_rows
from experiments.horizon import ABSTAIN, TIE
from experiments.missing_action import (
    ActionStore,
    align_pick,
    run_policy,
    score_and_gate,
)


@pytest.fixture(autouse=True)
def _enable_x64():
    with jax.enable_x64():
        yield


class SpyStore(ActionStore):
    """ActionStore spy recording all received lookup vectors."""

    def __init__(self, opaque_ids: list[str], fitted_maps: np.ndarray) -> None:
        super().__init__(opaque_ids, fitted_maps)
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def lookup(
        self, desired_in: np.ndarray, desired_out: np.ndarray
    ) -> tuple[str, np.ndarray] | None:
        self.calls.append((np.asarray(desired_in).copy(), np.asarray(desired_out).copy()))
        return super().lookup(desired_in, desired_out)


def _toy_system(seed: int = 7, dim: int = 6):
    rng = np.random.default_rng(seed)
    local_maps = np.stack([haar_orthogonal(rng, dim), haar_orthogonal(rng, dim)], axis=0)
    ext_maps = np.stack([haar_orthogonal(rng, dim) for _ in range(3)], axis=0)
    store = SpyStore(["op_a", "op_b", "op_c"], ext_maps)
    cutoffs = {1: 0.08, 2: 0.12, 3: 0.15, 4: 0.18, 5: 0.22}
    return rng, local_maps, ext_maps, store, cutoffs


def test_no_store_access_on_local_success():
    rng, local_maps, _, store, cutoffs = _toy_system()
    start = unit_rows(rng.standard_normal(6))
    goal_h2 = start @ local_maps[0] @ local_maps[1]
    goal_h5 = start @ local_maps[1] @ local_maps[0] @ local_maps[1] @ local_maps[1] @ local_maps[0]
    starts = np.stack([start, start], axis=0)
    goals = np.stack([goal_h2, goal_h5], axis=0)

    out = run_policy(starts, goals, jnp.asarray(local_maps), cutoffs, store=store)
    assert out["routes"] == ["H2", "H5"]
    assert out["picks"] == ["01", "10110"]
    assert out["lookups_per_query"] == [0, 0]
    assert out["physical_lookup_calls"] == 0
    assert len(store.calls) == 0


def test_correct_inverse_and_order_sensitive_lookup():
    rng, local_maps, ext_maps, store, cutoffs = _toy_system(seed=11)
    start = unit_rows(rng.standard_normal(6))
    # True plan: local 0 -> ext op_b (index 1) -> local 1
    goal = start @ local_maps[0] @ ext_maps[1] @ local_maps[1]

    out = run_policy(
        start[None, :], goal[None, :], jnp.asarray(local_maps), cutoffs, store=store
    )
    assert out["routes"] == ["EXT"]
    assert out["picks"] == ["0:op_b:1"]
    assert out["lookups_per_query"] == [4]
    assert out["physical_lookup_calls"] == 4
    # First lookup corresponds to (a=0, b=0); second is (a=0, b=1) with exact inverse.
    d_in, d_out = store.calls[1]
    assert np.allclose(d_in, unit_rows(start @ local_maps[0]), atol=1e-10)
    assert np.allclose(d_out, unit_rows(goal @ local_maps[1].T), atol=1e-10)


def test_missing_store_abstains():
    rng, local_maps, ext_maps, _, cutoffs = _toy_system(seed=13)
    start = unit_rows(rng.standard_normal(6))
    goal = start @ local_maps[0] @ ext_maps[2] @ local_maps[1]

    out = run_policy(start[None, :], goal[None, :], jnp.asarray(local_maps), cutoffs, store=None)
    assert out["picks"] == [ABSTAIN]
    assert out["routes"] == ["ABSTAIN_NO_STORE"]
    assert out["physical_lookup_calls"] == 0


def test_store_tie_refuses():
    rng = np.random.default_rng(19)
    m = haar_orthogonal(rng, 4)
    store = ActionStore(["op_0", "op_1"], np.stack([m, m], axis=0))
    x = unit_rows(rng.standard_normal(4))
    y = x @ m
    assert store.lookup(x, y) is None
    assert store.lookup_calls == 1


def test_wrong_key_uses_negative_desired_output():
    rng, local_maps, ext_maps, store, cutoffs = _toy_system(seed=23)
    start = unit_rows(rng.standard_normal(6))
    goal = start @ local_maps[0] @ ext_maps[0] @ local_maps[1]

    out = run_policy(
        start[None, :],
        goal[None, :],
        jnp.asarray(local_maps),
        cutoffs,
        store=store,
        wrong_key=True,
    )
    assert out["lookups_per_query"] == [4]
    assert out["physical_lookup_calls"] == 4
    _, d_out_neg = store.calls[1]
    assert np.allclose(d_out_neg, -unit_rows(goal @ local_maps[1].T), atol=1e-10)


def test_align_pick_post_inference():
    o2t = {"op_3": 5}
    assert align_pick("0:op_3:1", swap=0, opaque_to_true=o2t) == "0:e5:1"
    assert align_pick("0:op_3:1", swap=1, opaque_to_true=o2t) == "1:e5:0"
    assert align_pick("01", swap=1, opaque_to_true=o2t) == "10"
    assert align_pick(ABSTAIN, swap=1, opaque_to_true=o2t) == ABSTAIN
    assert align_pick(TIE, swap=1, opaque_to_true=o2t) == TIE


def test_score_and_gate_recalculation():
    rows = []
    for _ in range(128):
        rows.append(
            {
                "set": "local_short",
                "truth": "01",
                "primary_pick": "01",
                "primary_route": "H2",
                "primary_lookups": 0,
                "disc_pick": "01",
                "wrong_key_pick": "01",
                "wrong_key_lookups": 0,
            }
        )
        rows.append(
            {
                "set": "local_long",
                "truth": "01010",
                "primary_pick": "01010",
                "primary_route": "H5",
                "primary_lookups": 0,
                "disc_pick": "01010",
                "wrong_key_pick": "01010",
                "wrong_key_lookups": 0,
            }
        )
        rows.append(
            {
                "set": "external",
                "truth": "0:e0:1",
                "primary_pick": "0:e0:1",
                "primary_route": "EXT",
                "primary_lookups": 4,
                "disc_pick": ABSTAIN,
                "wrong_key_pick": ABSTAIN,
                "wrong_key_lookups": 4,
            }
        )
        rows.append(
            {
                "set": "absent",
                "truth": "0:x:1",
                "primary_pick": ABSTAIN,
                "primary_route": "EXT_ABSTAIN",
                "primary_lookups": 4,
                "disc_pick": ABSTAIN,
                "wrong_key_pick": ABSTAIN,
                "wrong_key_lookups": 4,
            }
        )
    scored = score_and_gate(rows, {"primary": 1024, "wrong_key": 1024, "disconnected": 0})
    assert scored["all_gates_pass"] is True

    # If saved results exist, independently verify stored gates match recomputation.
    res_path = Path("notes/results/missing-action.json")
    if res_path.exists():
        data = json.loads(res_path.read_text(encoding="utf-8"))
        for r in data["results"]:
            recomp = score_and_gate(r["rows"], r["physical_lookup_calls"])
            for k, v in recomp["gates"].items():
                assert r["gates"][k] == v, f"seed {r['seed']} gate mismatch: {k}"


def test_saved_routes_and_calls():
    from collections import Counter
    from itertools import product

    report = json.loads((Path(__file__).resolve().parents[1] /
                         "notes/results/missing-action.json").read_text())
    assert [r["seed"] for r in report["results"]] == [35, 36, 37]
    for run in report["results"]:
        rows = run["rows"]
        groups = {name: [r for r in rows if r["set"] == name]
                  for name in ("local_short", "local_long", "external", "absent")}
        assert len(rows) == 512 and all(len(g) == 128 for g in groups.values())
        short, long, external, absent = groups.values()
        for subset, length in ((short, 2), (long, 5)):
            assert Counter(r["truth"] for r in subset) == {
                "".join(p): 128 // (2**length) for p in product("01", repeat=length)}
        assert Counter(r["truth"] for r in external) == {
            f"{a}:e{i}:{b}": 4 for a, i, b in product("01", range(8), "01")}
        assert Counter(r["truth"] for r in absent) == {
            f"{a}:x:{b}": 32 for a, b in product("01", repeat=2)}
        assert all(r["primary_pick"] in (r["truth"], ABSTAIN) for r in rows)
        for subset, route in ((short, "H2"), (long, "H5")):
            assert sum(r["primary_pick"] == r["truth"] and r["primary_route"] == route
                       for r in subset) >= 120
        solved = sum(r["primary_pick"] == r["truth"] for r in external)
        assert solved >= 115
        assert solved - sum(r["wrong_key_pick"] == r["truth"] for r in external) >= 100
        assert all(r["primary_pick"] == ABSTAIN for r in absent)
        assert all(r["disc_pick"] == ABSTAIN for r in external + absent)
        assert sum(r["primary_lookups"] > 0 for r in short + long) <= 8
        for r in rows:
            expected = 0 if r["primary_route"] in ("H2", "H5") else 4
            assert r["primary_lookups"] == r["wrong_key_lookups"] == expected
        for arm in ("primary", "wrong_key"):
            assert run["physical_lookup_calls"][arm] == sum(r[arm + "_lookups"] for r in rows)
        assert run["physical_lookup_calls"]["disconnected"] == 0
        assert not any(run["disjoint_check"].values())
        assert not any(run["alternative_check"].values())
