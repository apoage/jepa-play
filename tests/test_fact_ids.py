"""Tests for J159-fact-ids (no .data required)."""
from __future__ import annotations

import json
import re

import pytest

from experiments import compact_store as cs
from experiments import fact_ids as fi
from experiments import goal_ids as gi


def test_opaque_tombstone_table_inverse_unknown_tombstone_and_wrong_link() -> None:
    name_to_id = {"france": 10, "paris": 20, "berlin": 30, "germany": 40}
    tombstone_table = {
        (2, "france"): ("Paris", False),
        (0, "paris"): ("France", False),
        (2, "germany"): (None, True),  # tombstone
        (0, "berlin"): ("Berlin", False),  # wrong link (not source)
    }
    out = fi.build_opaque_tombstone_table(tombstone_table, name_to_id, source_name="France")

    # Source key preserved as normalized input name; non-source value is opaque.
    assert out[(2, "france")] == (gi.opaque_token(20), False)
    # Non-source key is opaque; inverse value equal to source preserves original input spelling.
    assert out[(0, gi.opaque_token(20))] == ("France", False)
    # Tombstone preserved with opaque key.
    assert out[(2, gi.opaque_token(40))] == (None, True)
    # Wrong link remains opaque on both key and value (no echo of source).
    assert out[(0, gi.opaque_token(30))] == (gi.opaque_token(30), False)
    # Unknown source remains a miss.
    assert (2, "spain") not in out
    assert (2, gi.opaque_token(999)) not in out


def test_opaque_tombstone_table_unknown_source_stays_miss() -> None:
    name_to_id = {"france": 10, "paris": 20}
    tombstone_table = {(2, "france"): ("Paris", False)}
    out = fi.build_opaque_tombstone_table(tombstone_table, name_to_id, source_name="Atlantis")
    assert (2, "atlantis") not in out
    assert out[(2, gi.opaque_token(10))] == (gi.opaque_token(20), False)


def test_reserved_namespace_rejected() -> None:
    name_to_id = {"france": 10, "gid20": 20}
    tombstone_table = {(2, "france"): ("gid20", False)}
    with pytest.raises(ValueError, match="Reserved"):
        fi.build_opaque_tombstone_table(tombstone_table, name_to_id, source_name="France")
    with pytest.raises(ValueError, match="Reserved"):
        fi.build_opaque_tombstone_table({}, {"france": 10}, source_name="GID010")
    with pytest.raises(ValueError, match="Reserved"):
        fi.build_snapshot_spelling_map({}, tombstone_table, {"france": 10, "gid20": 20})


def test_decode_live_result_preserves_raw_evidence() -> None:
    spelling_map = {gi.opaque_token(20): "Paris", gi.opaque_token(30): "Eiffel"}
    raw_res = {
        "answer": gi.opaque_token(30),
        "seg_texts": [
            f"step 0: op 2 on France -> {gi.opaque_token(20)}",
            f"step 1: op 3 on {gi.opaque_token(20)} -> {gi.opaque_token(30)}",
            f"answer: {gi.opaque_token(30)}",
        ],
    }
    decoded, raw_ev = fi.decode_live_result(raw_res, spelling_map)
    assert raw_ev["raw_answer"] == gi.opaque_token(30)
    assert len(raw_ev["raw_steps"]) == 2
    assert decoded["answer"] == "Eiffel"
    assert decoded["seg_texts"] == [
        "step 0: op 2 on France -> Paris",
        "step 1: op 3 on Paris -> Eiffel",
        "answer: Eiffel",
    ]


def _audit(data: dict) -> None:
    root = fi.DEFAULT_JSON_OUT.parent

    def read(name: str) -> dict:
        return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))

    fixture = read("blind-goals")
    requests = [
        dict(zip(fixture["case_schema"], r, strict=True))
        for r in fixture["cases"]["primary_empty"]
    ]
    assert len({r["qid"] for r in requests}) == len(requests) == 330

    a, b, c, d = read("outer-agreement")["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    graph: dict[tuple[int, str], str] = {}
    for link in read("coherent-store")["clean_links"]:
        src, dst = map(gi.nav.key, link["pair"])
        act = link["action"]
        graph[act, src] = dst
        graph[inverse[act], dst] = src
    assert len(graph) == 166

    j158 = read("goal-ids")
    rows = data["records"]["full"]
    traces = data["traces"]["full"]
    assert rows == j158["records"]["full"]
    assert data["parity"]["j158_mismatches"] == 0
    assert data["all_pass"] is True
    for gate_name, passed in data["gates"].items():
        assert passed is True, f"gate failed: {gate_name}"

    def decode_traces(report: dict, trs: list) -> list:
        return [[report["probe_vocab"][i] for i in tr] for tr in trs]

    assert decode_traces(data, traces) == decode_traces(j158, j158["traces"]["full"])
    assert data["traces"]["inverted_flipped"] == [tr[0] for tr in traces if tr]
    assert sum(bool(t) for t in traces) == 292

    def expand(group: dict, key: str, field: str) -> list:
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
        for req, row, trace in zip(subset, records, decode_traces(data, probes), strict=True):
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
            for (opaque, matched), trace in zip(counts, decode_traces(data, probes), strict=True):
                assert opaque + matched == sum(t[2] for t in trace)
                assert matched == (0 if arm == "inverted_control" else opaque)
            summary.update(
                opaque_returns=sum(x for x, _ in counts),
                matched_inverse_returns=sum(y for _, y in counts),
            )
        assert summary == data["summaries"][arm]

    # Verify raw opaque evidence and post-call decoding match decoded rows.
    for arm in ("id_158", "id_159"):
        sp_map = data["scorer_only"]["spelling_maps"][arm]
        raw_evs = data["raw_evidence"][arm]
        assert len(raw_evs) == 130
        answered = [i for i, row in enumerate(rows) if row["ans"] is not None]
        assert sorted(ev["index"] for ev in raw_evs) == answered
        assert set(sp_map) == {f"gid{i}" for i in range(129)}
        assert len({gi.nav.key(v) for v in sp_map.values()}) == 129
        n_two_step = 0
        for ev in raw_evs:
            row = rows[ev["index"]]
            assert fi._is_opaque_token(ev["ans"])
            assert sp_map[ev["ans"]] == row["ans"]
            assert len(ev["steps"]) in (1, 2)
            if len(ev["steps"]) == 2:
                n_two_step += 1
            current = requests[ev["index"]]["source"]
            decoded = []
            for n, raw_step in enumerate(ev["steps"]):
                m = re.fullmatch(rf"step {n}: op (\d+) on (.+) -> (gid[0-9]+)", raw_step)
                assert m and m[2] == current and m[3] in sp_map
                source = current if n == 0 else sp_map[current]
                current = m[3]
                decoded.append(f"step {n}: op {m[1]} on {source} -> {sp_map[current]}")
            assert current == ev["ans"]
            assert decoded == [line for line in row["txt"] if line.startswith("step ")]
        assert n_two_step == 29


def test_saved_replay_and_tamper_rejection() -> None:
    raw_text = fi.DEFAULT_JSON_OUT.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) <= fi.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    data = json.loads(raw_text)
    _audit(data)

    # Tamper rejection checks.
    for field in ("correct", "opaque_returns"):
        data["summaries"]["id_158"][field] -= 1
        with pytest.raises(AssertionError):
            _audit(data)
        data["summaries"]["id_158"][field] += 1

    data["raw_evidence"]["id_158"][0]["ans"] = "plain_name"
    with pytest.raises(AssertionError):
        _audit(data)


@pytest.mark.parametrize("damage", ["source", "action", "unknown", "duplicate", "missing", "final", "chain"])
def test_reject_raw_path_damage(damage):
    data = json.loads(fi.DEFAULT_JSON_OUT.read_text())
    evidence = data["raw_evidence"]["id_159"]
    ev = next(item for item in evidence if len(item["steps"]) == 2)
    first, second = ev["steps"]
    if damage == "source":
        ev["steps"][0] = first.replace(" on ", " on Wrong")
    elif damage == "action":
        ev["steps"][0] = first.replace("op ", "op 999")
    elif damage == "unknown":
        ev["steps"][0] = first.split(" -> ")[0] + " -> gid999999"
    elif damage == "duplicate":
        evidence[1] = evidence[0]
    elif damage == "missing":
        evidence.pop()
    elif damage == "final":
        ev["steps"][1] = second.split(" -> ")[0] + " -> " + first.split(" -> ")[1]
    else:
        ev["steps"][1] = second.replace(" on ", " on gid99")
    with pytest.raises(AssertionError):
        _audit(data)
