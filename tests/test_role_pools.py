"""Unit and saved-replay tests for J150 role_pools (no .data required)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from experiments import role_pools as rp

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tqi_module():
    spec = importlib.util.spec_from_file_location(
        "test_quarantine_impact_j149",
        REPO_ROOT / "tests" / "test_quarantine_impact.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tqi = _load_tqi_module()


def test_synthetic_reciprocal_intersection_and_unchanged_pairs() -> None:
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    forward_actions = [0, 2]
    # Hub "h1" has reversed pair: raw has (0, h1)->d2 and (2, h1)->d1, J98 says (h1, d2)->2 and (h1, d1)->0.
    # Hub "h2" is unchanged: raw has (0, h2)->x1 and (2, h2)->y1, J98 agrees.
    raw_store = {
        (0, "h1"): "D2",
        (1, "d2"): "H1",
        (2, "h1"): "D1",
        (3, "d1"): "H1",
        (0, "h2"): "X1",
        (1, "x1"): "H2",
        (2, "h2"): "Y1",
        (3, "y1"): "H2",
    }
    raw_before = dict(raw_store)
    reassigned_by_pair = {
        ("h1", "d2"): 2,
        ("h1", "d1"): 0,
        ("h2", "x1"): 0,
        ("h2", "y1"): 2,
    }
    # Unit vectors making (h1, d1), (h2, x1) match under action 0 and (h1, d2), (h2, y1) match under action 2.
    by_key = {
        "h1": np.array([1.0, 0.0, 0.0, 0.0]),
        "d1": np.array([1.0, 0.0, 0.0, 0.0]),
        "h2": np.array([0.0, 0.8, 0.0, 0.6]),
        "x1": np.array([0.0, 1.0, 0.0, 0.0]),
        "d2": np.array([0.0, 0.0, 1.0, 0.0]),
        "y1": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    collisions: dict[str, list[str]] = {}

    scratch, info = rp.build_role_pool_scratch_store(
        raw_store, inverse_map, forward_actions, reassigned_by_pair
    )
    assert raw_store == raw_before
    assert info["reassigned_hubs"] == ["h1"]
    assert scratch[(0, "h1")] == "D1"
    assert scratch[(2, "h1")] == "D2"
    assert scratch[(1, "d1")] == "H1"
    assert scratch[(3, "d2")] == "H1"
    assert len(scratch) == len(raw_before)
    assert (1, "d2") not in scratch and (3, "d1") not in scratch
    for (act, src), dst in scratch.items():
        assert rp.nav.key(scratch[inverse_map[act], rp.nav.key(dst)]) == src
    assert scratch[(0, "h2")] == "X1"
    assert scratch[(2, "h2")] == "Y1"

    filtered, accepted_ids, audit = rp.filter_store_j102_with_role_pools(
        raw_store, inverse_map, forward_actions, by_key, collisions, reassigned_by_pair
    )
    assert raw_store == raw_before
    assert audit["n_reassigned_hubs"] == 1
    assert audit["reassigned_withheld_ok"] is True
    assert audit["scratch_only_excluded_ok"] is True
    # Reassigned hub h1 must be withheld in BOTH directions.
    for ek in ((0, "h1"), (2, "h1"), (1, "d2"), (3, "d1")):
        assert ek not in filtered
    # Unchanged hub h2 edges are preserved in filtered store.
    assert (0, "h2") in filtered and (1, "x1") in filtered
    assert (2, "h2") in filtered and (3, "y1") in filtered
    assert "0:h2->x1" in accepted_ids
    assert "2:h2->y1" in accepted_ids
    assert "0:h1->d1" not in accepted_ids
    assert "2:h1->d2" not in accepted_ids


def test_saved_replay_reuses_j149_verifier() -> None:
    rp_path = REPO_ROOT / "notes" / "results" / "role-pools.json"
    text = rp_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < rp.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data = json.loads(text)
    _j149, j148, atlas, j107_raw, j102 = tqi._load_fixtures()

    # Reuse J149 replay_and_verify on a view containing the shared J149 gate keys.
    j149_gate_keys = set(_j149["gates"].keys())
    view = dict(data)
    view["gates"] = {k: data["gates"][k] for k in j149_gate_keys if k != "pass"}
    view["gates"]["pass"] = all(view["gates"].values())

    expected_j149_gates = tqi.replay_and_verify(view, j148, atlas, j107_raw, j102)
    assert data["gates"]["no_scratch_only_edges_served"] is True
    assert data["gates"]["reassigned_edges_withheld_both_directions"] is True
    assert data["gates"]["pass"] == (
        expected_j149_gates["pass"]
        and data["gates"]["no_scratch_only_edges_served"]
        and data["gates"]["reassigned_edges_withheld_both_directions"]
    )

    from collections import Counter

    def responses(run, key):
        rows = run["clean_records"].copy()
        for row in run["worlds"][key]["overrides"]:
            rows[row["i"]] = row
        return rows

    total = Counter()
    changes = 0
    assert set(data["pool_changes_per_world"]) == set(_j149["worlds"])
    for key, audit in data["pool_changes_per_world"].items():
        assert audit["reassigned_withheld_ok"] and audit["scratch_only_excluded_ok"]
        assert audit["n_intersection"] == audit["n_accepted_fwd"]
        assert audit["n_eligible_scratch"] == audit["n_intersection"] + audit["n_scratch_only"]
        assert len(audit["reassigned_fwd_ids"]) == 2 * audit["n_reassigned_hubs"]
        transitions = Counter()
        changed = 0
        for old, new in zip(responses(_j149, key), responses(data, key), strict=True):
            assert old["qid"] == new["qid"]
            transitions[old["out"] + "->" + new["out"]] += 1
            changed += any(old[f] != new[f] for f in ("ans", "rsn", "txt", "tk", "cb"))
        assert transitions == audit["transitions_vs_j149"]
        assert changed == audit["changed_vs_j149"]
        total.update(transitions)
        changes += changed
    assert total == data["aggregate"]["transitions_vs_j149"]
    assert changes == data["aggregate"]["changed_vs_j149"]
