"""Tests for J157-goal-bits (no .data required)."""
from __future__ import annotations

import json

from experiments import compact_store as cs
from experiments import goal_bits as gb

_INVERSE_MAP = {0: 2, 2: 0, 1: 3, 3: 1}
_FORWARD_ACTIONS = [2, 3]


def _synthetic_payload():
    raw_store = {
        (2, "france"): "Paris",
        (0, "paris"): "France",
    }
    tombstone_table = {
        (2, "france"): ("Paris", False),
        (0, "paris"): ("France", False),
    }
    return cs.build_snapshot_payload(raw_store, tombstone_table, frozenset(), _INVERSE_MAP, _FORWARD_ACTIONS)


def test_derive_goal_bit_set_immutable_and_value_free() -> None:
    payload = _synthetic_payload()
    bits = gb.derive_goal_bit_set(payload, _INVERSE_MAP, _FORWARD_ACTIONS)
    assert isinstance(bits, frozenset)
    assert bits == frozenset({(2, "france"), (0, "paris")})
    assert all(isinstance(a, int) and isinstance(k, str) for a, k in bits)


def test_bit_goal_adapter_hit_miss_and_trace() -> None:
    bits = frozenset({(2, "france")})
    adapter = gb.BitGoalAdapter(bits)
    assert adapter(2, "France") == "present"
    assert adapter(2, "Germany") is None
    assert adapter.hits == 1
    assert adapter.misses == 1
    assert adapter.dest_reads == 0
    assert adapter.trace == [[2, "france", True], [2, "germany", False]]
    assert not hasattr(adapter, "_raw_lookup")

    adapter.reset()
    assert adapter.trace == []
    assert adapter.hits == 0
    assert adapter.misses == 0


def test_make_inverted_goal_bits_isolated() -> None:
    orig = frozenset({(2, "france")})
    removed = gb.make_inverted_goal_bits(orig, (2, "France"))
    assert removed == frozenset()
    assert orig == frozenset({(2, "france")})

    added = gb.make_inverted_goal_bits(orig, (2, "Germany"))
    assert added == frozenset({(2, "france"), (2, "germany")})
    assert orig == frozenset({(2, "france")})


def test_saved_replay_and_gates() -> None:
    raw_text = gb.DEFAULT_JSON_OUT.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) <= gb.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    result = json.loads(raw_text)
    j156 = json.loads(gb.DEFAULT_J156_PATH.read_text(encoding="utf-8"))

    full_rows = result["records"]["full"]
    j156_rows = j156["isolated_records"]
    assert len(full_rows) == 330
    assert full_rows == j156_rows
    assert result["parity"]["j156_mismatches"] == 0

    # Negative result retained faithfully.
    assert result["all_pass"] is False
    assert result["gates"]["complete_coverage_330"] is True
    assert result["gates"]["full_matches_j156"] is True
    assert result["gates"]["bit_row_parity"] is False
    assert result["gates"]["bit_trace_parity"] is False
    assert result["gates"]["positive_hits_and_misses"] is True
    assert result["gates"]["zero_bit_dest_reads"] is True
    assert result["gates"]["inverted_controls_conflict_and_abstain"] is True
    assert result["gates"]["zero_wrong_answers_and_facts"] is True
    assert result["gates"]["visuals_complete"] is True
    assert result["gates"]["one_membership_check_per_probe"] is True

    # Parity counts match stored overrides.
    assert len(result["records"]["bit_overrides"]) == result["parity"]["full_vs_bit_row_mismatches"] == 179
    assert len(result["traces"]["bit_overrides"]) == result["parity"]["full_vs_bit_trace_mismatches"] == 220

    # Inverted controls.
    inv_rows = result["records"]["inverted_control"]
    assert len(inv_rows) == result["parity"]["n_inverted_eligible"] == 292
    assert all(
        r["cf"] == 1 and r["out"] == "abstain" and r["ans"] is None and r["vo"] == 1 and r["wf"] == 0
        for r in inv_rows
    )

    # Full & inverted ordered visuals and one membership check per probe.
    full_traces = result["traces"]["full"]
    inv_traces = result["traces"]["inverted_control"]
    for r, tr in zip(full_rows, full_traces):
        assert r["wf"] == 0 and r["vo"] == 1 and r["rr"] == r["mc"] == len(tr)
        assert r["txt"] and r["tk"] == [[0, i] for i in range(len(r["txt"]))]
    for r, tr in zip(inv_rows, inv_traces):
        assert r["wf"] == 0 and r["vo"] == 1 and r["rr"] == r["mc"] == len(tr)
        assert r["txt"] and r["tk"] == [[0, i] for i in range(len(r["txt"]))]

    def reconstruct(group):
        rows = list(group["full"])
        indices = set()
        for change in group["bit_overrides"]:
            i = change["index"]
            assert 0 <= i < len(rows) and i not in indices and rows[i] != change["bit"]
            indices.add(i)
            rows[i] = change["bit"]
        return rows

    bits = reconstruct(result["records"])
    probes = reconstruct(result["traces"])
    vocab = result["probe_vocab"]
    for row, tr, full in zip(bits, probes, full_rows, strict=True):
        assert (row["qid"], row["exp"]) == (full["qid"], full["exp"])
        assert row["rr"] == row["mc"] == len(tr)
        assert row["vo"] and row["txt"] and row["tk"] == [[0, i] for i in range(len(row["txt"]))]
        assert row["out"] == "abstain" and row["ans"] is None and row["wf"] == row["nf"] == 0
    assert sum(vocab[p][2] for tr in probes for p in tr) == 294
    assert sum(len(tr) for tr in probes) == 1462
    eligible = [(r["qid"], tr[0]) for r, tr in zip(full_rows, full_traces, strict=True) if tr]
    for (qid, first), row, tr in zip(eligible, inv_rows, inv_traces, strict=True):
        act, key, hit = vocab[first]
        assert row["qid"] == qid and len(tr) == 1 and vocab[tr[0]] == [act, key, not hit]
        assert row["rsn"] == "goal_index_conflict" and row["nf"] == 0
        assert len(row["txt"]) == 1 and row["txt"][0].startswith("abstained: goal-index conflict")
