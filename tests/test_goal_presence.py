"""Synthetic and saved-replay tests for experiments.goal_presence (no .data required)."""
from __future__ import annotations

import io
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import goal_presence as gp
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]


class _KeysOnlyMapping(Mapping):
    """Mapping whose values must never be accessed."""

    def __init__(self, keys: list[tuple[int, str]]) -> None:
        self._keys = set(keys)
        self.probes = []

    def __contains__(self, key):
        self.probes.append(key)
        return key in self._keys

    def __iter__(self):
        raise AssertionError("Unexpected enumeration")

    def __len__(self) -> int:
        return len(self._keys)

    def __getitem__(self, key):
        raise AssertionError(f"Value access forbidden for key={key!r}")


def test_hit_miss_mismatch_both_ways() -> None:
    presence = frozenset({(1, nav.key("Alpha"))})

    def raw_lookup(act: int, ent: str) -> str | None:
        if (act, nav.key(ent)) == (2, nav.key("Beta")):
            return "Gamma"  # raw hit, table miss
        return None  # raw miss; for (1, Alpha) that's a table hit

    guarded = gp.GuardedGoalLookup(raw_lookup, presence)

    # Raw miss, table hit -> conflict
    with pytest.raises(gp.GoalPresenceConflict) as exc_info:
        guarded(1, "Alpha")
    assert exc_info.value.raw_present is False
    assert exc_info.value.table_present is True
    assert guarded.raw_reads == 1
    assert guarded.membership_checks == 1

    # Raw hit, table miss -> conflict
    with pytest.raises(gp.GoalPresenceConflict) as exc_info2:
        guarded(2, "Beta")
    assert exc_info2.value.raw_present is True
    assert exc_info2.value.table_present is False
    assert guarded.raw_reads == 2
    assert guarded.membership_checks == 2

    # Raw miss, table miss -> OK, returns None
    assert guarded(3, "Delta") is None
    assert guarded.raw_reads == 3
    assert guarded.membership_checks == 3


def test_rejected_tombstone_counts_present_without_value_access() -> None:
    tombstones = _KeysOnlyMapping([(1, nav.key("WithheldEntity"))])
    presence = gp.live_presence_keys(tombstones)

    guarded = gp.GuardedGoalLookup(
        lambda act, ent: "dummy_target" if (act, nav.key(ent)) == (1, nav.key("WithheldEntity")) else None,
        presence,
    )
    assert guarded(1, "WithheldEntity") == "dummy_target"
    assert guarded.raw_reads == 1
    assert guarded.membership_checks == 1
    assert guarded.trace[-1] == [1, nav.key("WithheldEntity"), True, True]
    assert guarded(0, "Other") is None
    tombstones._keys.add((0, nav.key("Other")))
    with pytest.raises(gp.GoalPresenceConflict):
        guarded(0, "Other")
    assert tombstones.probes == [(1, "withheldentity"), (0, "other"), (0, "other")]
    assert guarded.raw_reads == guarded.membership_checks == 3


def test_conflict_emits_text_before_drain_and_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    def fake_run_menu_demo(*args, **kwargs):
        # Trigger the wrapped lookup directly to raise GoalPresenceConflict.
        lookup = kwargs["connected_ctx"]["goal_lookup_raw"]
        lookup(1, "Alpha")
        raise AssertionError("Should have raised GoalPresenceConflict")

    def fake_render(vec: np.ndarray) -> np.ndarray:
        events.append("render")
        return np.zeros((16, 16, 3), dtype=np.uint8)

    class _TrackingOut(io.StringIO):
        def write(self, s: str) -> int:
            events.append("text")
            return super().write(s)

    monkeypatch.setattr(gp.md, "run_menu_demo", fake_run_menu_demo)
    fake_system = SimpleNamespace(renderer=SimpleNamespace(render=fake_render))
    ctx = {
        "goal_lookup_raw": lambda a, e: "Target",
        "missing_code": np.zeros(4, dtype=np.float32),
    }
    out = _TrackingOut()
    res = gp.run_guarded_menu_demo(
        fake_system,
        "Source",
        "Alpha",
        ctx,
        presence_keys=frozenset(),
        render_fn=fake_render,
        out=out,
    )
    assert res["conflict_flagged"] is True
    assert res["answer"] is None
    assert res["final_reason"] == "goal_index_conflict"
    assert res["callback_asked"] is False
    assert res["seg_ids"] == [[0, 0]]
    assert res["tile_keys"] == [[0, 0]]
    assert len(res["seg_texts"]) == 1
    assert "goal-index conflict" in res["seg_texts"][0]
    assert "text" in events
    assert "render" in events
    # Text is written before the render call finishes/drains.
    assert events == ["text", "render", "text"]
    assert out.getvalue().count("[tile q=0 s=0") == 1


def test_saved_replay_against_j138_and_j102() -> None:
    json_path = REPO_ROOT / "notes" / "results" / "goal-presence.json"
    assert json_path.exists(), "Run experiments.goal_presence first"
    raw_bytes = json_path.stat().st_size
    assert raw_bytes < gp.JSON_SIZE_LIMIT

    res = json.loads(json_path.read_text(encoding="utf-8"))
    j138 = json.loads((REPO_ROOT / "notes" / "results" / "goal-swap.json").read_text(encoding="utf-8"))
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))

    # Reconstruct full raw presence keys from J102 clean_links (both directions).
    hub_a, hub_b = res["config"]["hub_actions"]
    inv_a, inv_b = res["config"]["leaf_inverses"]
    # Identify inverse pairs from j138/j102: we can verify count matches 166.
    assert res["config"]["n_presence_keys"] == 2 * len(j102["clean_links"])

    # Clean arm parity vs J138 (330/330).
    j138_clean = {int(c["qid"]): c for c in j138["clean_cases"]}
    assert len(res["clean_cases"]) == 330
    clean_correct = 0
    clean_wrong = 0
    clean_raw = 0
    clean_chk = 0
    for c in res["clean_cases"]:
        ref = j138_clean[c["qid"]]
        assert c["answer"] == ref["answer"]
        assert c["final_reason"] == ref["final_reason"]
        assert c["seg_texts"] == ref["seg_texts"]
        assert c["tile_keys"] == ref["tile_keys"]
        assert c["callback_asked"] == ref["callback_asked"]
        assert c["visuals_ok"] is True
        assert c["conflict_flagged"] is False
        assert c["raw_reads"] == c["membership_checks"]
        clean_raw += c["raw_reads"]
        clean_chk += c["membership_checks"]
        for entry in c["trace"]:
            assert len(entry) == 4
            assert entry[2] == entry[3]
        if c["answer"] is not None:
            if nav.key(c["answer"]) == nav.key(c["expected"]):
                clean_correct += 1
            else:
                clean_wrong += 1
    assert clean_correct == 144
    assert clean_wrong == 0
    assert clean_raw == clean_chk == res["clean_summary"]["raw_reads"] == res["clean_summary"]["membership_checks"]

    # Isolated fault arm: all 166 flagged before callbacks or facts, single visual each.
    assert len(res["fault_cases"]) == 166
    f_raw = 0
    f_chk = 0
    for f in res["fault_cases"]:
        assert f["conflict_flagged"] is True
        assert f["answer"] is None
        assert f["callback_asked"] is False
        assert f["n_facts"] == 0
        assert f["wrong_facts"] == 0
        assert f["seg_ids"] == [[0, 0]]
        assert f["tile_keys"] == [[0, 0]]
        assert f["visuals_ok"] is True
        assert f["raw_reads"] == f["membership_checks"]
        f_raw += f["raw_reads"]
        f_chk += f["membership_checks"]
        # Last trace entry must show raw_present != table_present.
        assert len(f["trace"]) >= 1
        assert f["trace"][-1][2] != f["trace"][-1][3]
    assert f_raw == f_chk == res["fault_summary"]["raw_reads"] == res["fault_summary"]["membership_checks"]

    # Matched-corruption control arm: reproduces J138 49 wrong and 117 abstentions case-by-case.
    j138_fault = {int(c["qid"]): c for c in j138["fault_cases"]}
    assert len(res["control_cases"]) == 166
    k_wrong = 0
    k_abstain = 0
    k_raw = 0
    k_chk = 0
    for k in res["control_cases"]:
        ref = j138_fault[k["qid"]]
        assert k["answer"] == ref["fault_answer"]
        assert k["final_reason"] == ref["fault_reason"]
        assert k["seg_texts"] == ref["seg_texts"]
        assert k["tile_keys"] == ref["tile_keys"]
        assert k["callback_asked"] == ref["callback_asked"]
        assert k["conflict_flagged"] is False
        assert k["visuals_ok"] is True
        assert k["raw_reads"] == k["membership_checks"]
        k_raw += k["raw_reads"]
        k_chk += k["membership_checks"]
        if k["answer"] is None:
            k_abstain += 1
        elif nav.key(k["answer"]) != nav.key(k["expected"]):
            k_wrong += 1
    assert k_wrong == 49
    assert k_abstain == 117
    assert k_raw == k_chk == res["control_summary"]["raw_reads"] == res["control_summary"]["membership_checks"]

    # All gates pass.
    assert res["gates"]["pass"] is True
    assert all(res["gates"].values())

    # Recover both sides of each lookup from the pre-intervention links.
    perm = json.loads((json_path.parent / "outer-agreement.json").read_text())["scorer_only"]["trusted_perm"]
    a, b, c, d = perm
    inverse = {a: b, b: a, c: d, d: c}
    support = set()
    for link in j102["clean_links"]:
        x, y = map(nav.key, link["pair"])
        act = link["action"]
        support.update(((act, x), (inverse[act], y)))
    assert len(support) == 166
    for arm in ("clean", "fault", "control"):
        rows = res[arm + "_cases"]
        refs = j138_clean if arm == "clean" else j138_fault
        assert sorted(r["qid"] for r in rows) == sorted(refs)
        for row in rows:
            ref = refs[row["qid"]]
            for field in ("source", "exemplar", "expected"):
                assert row[field] == ref[field]
            swap = {}
            if arm != "clean":
                assert row["partner"] == ref["partner"]
                x, y = map(nav.key, (ref["exemplar"], ref["partner"]))
                swap = {x: y, y: x}
            trace = row["trace"]
            assert len(trace) == row["raw_reads"] == row["membership_checks"] > 0
            for i, (op, entity, raw, present) in enumerate(trace):
                mapped = swap.get(entity, entity)
                assert raw == ((op, mapped) in support)
                assert present == ((op, mapped if arm == "control" else entity) in support)
                assert (raw != present) == (arm == "fault" and i == len(trace)-1)
            assert row["tile_keys"] == row["seg_ids"] == [[0, j] for j in range(len(row["seg_texts"]))]
            assert row["wrong_facts"] == 0
            if arm == "fault":
                assert row["final_reason"] == "goal_index_conflict"
                assert "goal-index conflict" in row["seg_texts"][0]
        summary = res[arm + "_summary"]
        for field in ("callbacks", "conflicts_flagged", "wrong_facts"):
            key = {"callbacks": "callback_asked", "conflicts_flagged": "conflict_flagged"}.get(field, field)
            assert summary[field] == sum(row[key] for row in rows)
    assert res["control_summary"]["transitions"] == j138["fault_summary"]["transitions"]
