"""Tests for J158-goal-ids (no .data required)."""
from __future__ import annotations

import json

from experiments import compact_store as cs
from experiments import goal_ids as gi

_INVERSE_MAP = {0: 2, 2: 0, 1: 3, 3: 1}
_FORWARD_ACTIONS = [2, 3]


def _synthetic_payload():
    raw_store = {
        (2, "france"): "Paris",
        (0, "paris"): "France",
        (2, "germany"): "Berlin",
        (0, "berlin"): "Germany",
    }
    tombstone_table = {
        (2, "france"): ("Paris", False),
        (0, "paris"): ("France", False),
        (2, "germany"): ("Berlin", False),
        (0, "berlin"): ("Germany", False),
    }
    return cs.build_snapshot_payload(
        raw_store, tombstone_table, frozenset(), _INVERSE_MAP, _FORWARD_ACTIONS
    )


def test_opaque_id_map_bijective_and_collision_free() -> None:
    payload = _synthetic_payload()
    name_to_id_a, map_a, id_to_name_a = gi.build_opaque_id_map(
        payload, _INVERSE_MAP, _FORWARD_ACTIONS, seed=158
    )
    name_to_id_b, map_b, id_to_name_b = gi.build_opaque_id_map(
        payload, _INVERSE_MAP, _FORWARD_ACTIONS, seed=159
    )
    assert len(name_to_id_a) == len(id_to_name_a) == 4
    assert len(set(name_to_id_a.values())) == 4
    assert len(name_to_id_b) == len(id_to_name_b) == 4
    assert len(map_a) == len(map_b) == 4
    tokens = [gi.opaque_token(eid) for eid in name_to_id_a.values()]
    assert len(set(tokens)) == len(tokens)
    for tok in tokens:
        assert gi.parse_opaque_token(tok) is not None


def test_adapter_miss_matched_inverse_and_wrong_backlink_no_echo() -> None:
    name_to_id = {"france": 10, "paris": 20, "berlin": 30}
    # Normal link: (2, france) -> paris, (0, paris) -> france
    # Wrong back-link: (0, berlin) -> berlin (does NOT match exemplar "france")
    id_goal_map = {
        (2, 10): 20,
        (0, 20): 10,
        (0, 30): 30,
    }
    adapter = gi.OpaqueGoalIdAdapter(id_goal_map, name_to_id, exemplar="France")
    assert not hasattr(adapter, "_raw_lookup")
    assert not hasattr(adapter, "_id_to_name")

    # Hit returning non-exemplar yields opaque token.
    tok = adapter(2, "France")
    assert tok == gi.opaque_token(20)
    # Matched inverse returns normalized input exemplar.
    assert adapter(0, tok) == "france"
    # Wrong back-link must NOT echo exemplar.
    wrong = adapter(0, gi.opaque_token(30))
    assert wrong == gi.opaque_token(30)
    assert wrong != "france"
    # Miss returns None.
    assert adapter(2, "Spain") is None
    assert adapter.hits == 3
    assert adapter.misses == 1
    assert adapter.opaque_returns == 2
    assert adapter.matched_inverse_returns == 1
    assert adapter.dest_reads == 0


def test_make_inverted_id_goal_map_isolated() -> None:
    orig = {(2, 10): 20}
    removed = gi.make_inverted_id_goal_map(orig, (2, 10))
    assert removed == {}
    assert orig == {(2, 10): 20}

    added = gi.make_inverted_id_goal_map(orig, (2, 99), sentinel_id=0)
    assert added == {(2, 10): 20, (2, 99): 0}
    assert orig == {(2, 10): 20}


def test_dual_presence_keys_contains_name_and_opaque_alias() -> None:
    tombstone_table = {(2, "france"): ("Paris", False)}
    name_to_id = {"france": 7}
    keys = gi.build_dual_presence_keys(tombstone_table, name_to_id)
    assert keys == frozenset({(2, "france"), (2, gi.opaque_token(7))})


def test_saved_replay_and_gates() -> None:
    raw_text = gi.DEFAULT_JSON_OUT.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) <= gi.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    result = json.loads(raw_text)
    j157 = json.loads(gi.DEFAULT_J157_PATH.read_text(encoding="utf-8"))

    full_rows = result["records"]["full"]
    j157_rows = j157["records"]["full"]
    assert len(full_rows) == 330
    assert full_rows == j157_rows
    assert result["parity"]["j157_mismatches"] == 0

    assert result["all_pass"] is True
    for gate_name, passed in result["gates"].items():
        assert passed is True, f"gate failed: {gate_name}"

    assert result["records"]["id158_overrides"] == []
    assert result["records"]["id159_overrides"] == []
    assert result["traces"]["id158_overrides"] == []
    assert result["traces"]["id159_overrides"] == []

    for arm_key in ("id_158", "id_159"):
        s = result["summaries"][arm_key]
        assert s["opaque_returns"] > 0
        assert s["matched_inverse_returns"] > 0
        assert s["wrong"] == 0
        assert s["wrong_facts"] == 0
        assert s["dest_reads"] == 0

    full_traces = result["traces"]["full"]
    inv_rows = result["records"]["inverted_control"]
    inv_traces = result["traces"]["inverted_control"]
    vocab = result["probe_vocab"]
    assert len(inv_rows) == result["parity"]["n_inverted_eligible"] == 292

    for r, tr in zip(full_rows, full_traces, strict=True):
        assert r["wf"] == 0 and r["vo"] == 1 and r["rr"] == r["mc"] == len(tr)
        assert r["txt"] and r["tk"] == [[0, i] for i in range(len(r["txt"]))]

    eligible = [(r["qid"], tr[0]) for r, tr in zip(full_rows, full_traces, strict=True) if tr]
    for (qid, first), row, tr in zip(eligible, inv_rows, inv_traces, strict=True):
        act, key, hit = vocab[first]
        assert row["qid"] == qid
        assert len(tr) == 1 and vocab[tr[0]] == [act, key, not hit]
        assert row["cf"] == 1 and row["out"] == "abstain" and row["ans"] is None
        assert row["vo"] == 1 and row["wf"] == 0 and row["nf"] == 0
        assert row["rr"] == row["mc"] == 1
        assert row["rsn"] == "goal_index_conflict"
        assert len(row["txt"]) == 1 and row["txt"][0].startswith("abstained: goal-index conflict")
        assert row["tk"] == [[0, 0]]


def test_reserved_namespace():
    import pytest
    names = {"france": 10, "paris": 20, "gid20": 30}
    with pytest.raises(ValueError, match="Reserved"):
        gi.OpaqueGoalIdAdapter({(2, 30): 10}, names, "france")
    with pytest.raises(ValueError, match="Reserved"):
        gi.OpaqueGoalIdAdapter({}, {"france": 10}, "GID010")
    with pytest.raises(ValueError, match="Reserved"):
        gi.build_dual_presence_keys({(2, "gid20"): ("France", False)}, names)
    with pytest.raises(ValueError, match="Reserved"):
        gi.normalize_trace([[2, "gid20", True]], {20: "paris", 30: "gid20"})


def _audit(data):
    import re
    root = gi.DEFAULT_JSON_OUT.parent
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    fixture = read("blind-goals")
    requests = [dict(zip(fixture["case_schema"], r, strict=True))
                for r in fixture["cases"]["primary_empty"]]
    assert len({r["qid"] for r in requests}) == len(requests) == 330
    a, b, c, d = read("outer-agreement")["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    graph = {}
    for link in read("coherent-store")["clean_links"]:
        src, dst = map(gi.nav.key, link["pair"])
        act = link["action"]
        graph[act, src] = dst
        graph[inverse[act], dst] = src
    assert len(graph) == 166

    def decode(report, traces):
        return [[report["probe_vocab"][i] for i in tr] for tr in traces]

    prior = read("goal-bits")
    rows = data["records"]["full"]
    traces = data["traces"]["full"]
    assert rows == prior["records"]["full"]
    assert decode(data, traces) == decode(prior, prior["traces"]["full"])
    assert data["traces"]["inverted_flipped"] == [tr[0] for tr in traces if tr]
    assert sum(bool(t) for t in traces) == 292

    def expand(group, key, field):
        result = list(group["full"])
        for override in group[key]:
            result[override["index"]] = override[field]
        return result

    for arm in ("full", "id_158", "id_159", "inverted_control"):
        subset = requests
        if arm.startswith("id"):
            key = arm.replace("_", "") + "_overrides"
            records = expand(data["records"], key, "row")
            probes = expand(data["traces"], key, "trace")
            assert records == rows and probes == traces
        else:
            records, probes = data["records"][arm], data["traces"][arm]
        if arm == "inverted_control":
            subset = [r for r, tr in zip(requests, traces, strict=True) if tr]
        hits = 0
        for req, row, trace in zip(subset, records, decode(data, probes), strict=True):
            assert (req["qid"], req["expected"]) == (row["qid"], row["exp"])
            assert row["rr"] == row["mc"] == len(trace)
            hits += sum(t[2] for t in trace)
            assert row["txt"] and row["tk"] == [[0, i] for i in range(len(row["txt"]))]
            assert row["vo"] and row["wf"] == 0
            steps = [t for t in row["txt"] if t.startswith("step ")]
            assert row["nf"] == len(steps)
            current = gi.nav.key(req["source"])
            for i, step in enumerate(steps):
                m = re.fullmatch(rf"step {i}: op (\d+) on (.+) -> (.+)", step)
                assert m and gi.nav.key(m[2]) == current
                current = graph[int(m[1]), current]
                assert current == gi.nav.key(m[3])
            if row["ans"] is None:
                assert not steps and row["out"] == "abstain"
            else:
                assert steps and row["out"] == "correct"
                assert current == gi.nav.key(row["ans"]) == gi.nav.key(req["expected"])
        summary = cs._summarize(records)
        summary.update(probe_hits=hits, probe_misses=summary["raw_reads"] - hits, dest_reads=0)
        if arm != "full":
            counts = data["return_counts"][arm]
            for (opaque, matched), trace in zip(counts, decode(data, probes), strict=True):
                assert opaque + matched == sum(t[2] for t in trace)
                assert matched == (0 if arm == "inverted_control" else opaque)
            summary.update(opaque_returns=sum(x for x, _ in counts),
                           matched_inverse_returns=sum(y for _, y in counts))
        assert summary == data["summaries"][arm]


def test_recount_and_reject_tampering():
    import pytest
    data = json.loads(gi.DEFAULT_JSON_OUT.read_text())
    _audit(data)
    for field in ("correct", "opaque_returns"):
        data["summaries"]["id_158"][field] -= 1
        with pytest.raises(AssertionError):
            _audit(data)
        data["summaries"]["id_158"][field] += 1
    data["traces"]["inverted_flipped"].pop()
    with pytest.raises(AssertionError):
        _audit(data)
