"""Tests for J161-opaque-goals (no .data required)."""
from __future__ import annotations

import json
import re
from types import MappingProxyType

import pytest

from experiments import compact_store as cs
from experiments import fact_ids as fi
from experiments import goal_ids as gi
from experiments import opaque_goals as og


def test_encode_both_inputs_distinct_absent_ids_and_alias_rejection() -> None:
    name_to_id = {"france": 10, "paris": 20}
    assert og.encode_source_token("France", name_to_id) == gi.opaque_token(10)
    assert og.encode_exemplar_token("Paris", name_to_id) == gi.opaque_token(20)

    src_abs = og.encode_source_token("Atlantis", name_to_id)
    ex_abs = og.encode_exemplar_token("ElDorado", name_to_id)
    assert src_abs != ex_abs
    assert gi.parse_opaque_token(src_abs) == 21
    assert gi.parse_opaque_token(ex_abs) == 22
    assert gi.parse_opaque_token(src_abs) not in name_to_id.values()
    assert gi.parse_opaque_token(ex_abs) not in name_to_id.values()

    with pytest.raises(ValueError, match="Reserved"):
        og.encode_source_token("gid10", name_to_id)
    with pytest.raises(ValueError, match="Reserved"):
        og.encode_exemplar_token("GID020", name_to_id)


def test_opaque_goal_map_presence_veto_and_adapter_inverse_no_echo() -> None:
    name_to_id = {"france": 10, "paris": 20, "berlin": 30}
    id_goal_map = {(2, 10): 20, (0, 20): 10}
    adapter = og.AllOpaqueGoalAdapter(id_goal_map)
    assert isinstance(adapter._id_goal_map, MappingProxyType)
    with pytest.raises(TypeError):
        adapter._id_goal_map[(9, 9)] = 1  # type: ignore[index]

    # Forward hit returns opaque token.
    assert adapter(2, gi.opaque_token(10)) == gi.opaque_token(20)
    # Inverse/back-link hit ALSO returns opaque token (no input echo special case).
    assert adapter(0, gi.opaque_token(20)) == gi.opaque_token(10)
    # Unknown token misses.
    assert adapter(2, gi.opaque_token(99)) is None
    assert adapter.hits == 2
    assert adapter.misses == 1
    assert adapter.opaque_returns == 2

    presence = og.build_opaque_presence_keys(
        {(2, "france"): ("Paris", False), (0, "paris"): ("France", False)},
        name_to_id,
    )
    assert presence == frozenset({(2, gi.opaque_token(10)), (0, gi.opaque_token(20))})
    assert (2, "france") not in presence

    veto = og.build_opaque_vetoed_dest_keys({"berlin"}, name_to_id)
    assert veto == frozenset({gi.opaque_token(30)})
    assert "berlin" not in veto

    with pytest.raises(ValueError, match="Unmapped factual key"):
        og.build_opaque_presence_keys({(2, "unknown"): (None, True)}, name_to_id)
    with pytest.raises(ValueError, match="Unmapped vetoed destination"):
        og.build_opaque_vetoed_dest_keys({"unknown"}, name_to_id)


def test_decode_live_result_echoed_inputs_and_veto_text() -> None:
    spelling_map = {gi.opaque_token(10): "France", gi.opaque_token(20): "Paris"}
    unk_src = gi.opaque_token(21)
    unk_ex = gi.opaque_token(22)

    res = {
        "answer": gi.opaque_token(20),
        "seg_texts": [
            f"step 0: op 2 on {gi.opaque_token(10)} -> {gi.opaque_token(20)}",
            f"answer: {gi.opaque_token(20)}",
        ],
    }
    dec, raw_ev = og.decode_live_result(
        res,
        spelling_map,
        source_name="France",
        source_token=gi.opaque_token(10),
        exemplar_name="Paris",
        exemplar_token=gi.opaque_token(20),
    )
    assert dec["answer"] == "Paris"
    assert dec["seg_texts"] == ["step 0: op 2 on France -> Paris", "answer: Paris"]
    assert raw_ev["raw_answer"] == gi.opaque_token(20)

    veto_res = {
        "answer": None,
        "seg_texts": [f"abstained: unverified goal role for {unk_ex}"],
    }
    dec_v, _ = og.decode_live_result(
        veto_res,
        spelling_map,
        source_name="Atlantis",
        source_token=unk_src,
        exemplar_name="ElDorado",
        exemplar_token=unk_ex,
    )
    assert dec_v["seg_texts"] == ["abstained: unverified goal role for ElDorado"]

    echo_res = {"answer": unk_src, "seg_texts": [f"answer: {unk_src}"]}
    dec_e, _ = og.decode_live_result(
        echo_res,
        spelling_map,
        source_name="Atlantis",
        source_token=unk_src,
        exemplar_name="ElDorado",
        exemplar_token=unk_ex,
    )
    assert dec_e["answer"] == "Atlantis"
    assert dec_e["seg_texts"] == ["answer: Atlantis"]


def _audit(data: dict) -> None:
    root = og.DEFAULT_JSON_OUT.parent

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

    j160 = read("static-ids")
    rows = data["records"]["full"]
    traces = data["traces"]["full"]
    assert rows == j160["records"]["full"]
    assert data["parity"]["j160_mismatches"] == 0
    assert data["all_pass"] is True
    for gate_name, passed in data["gates"].items():
        assert passed is True, f"gate failed: {gate_name}"

    assert data["config"]["absent_source_id"] != data["config"]["absent_exemplar_id"]
    assert data["config"]["n_static_table_keys"] == {"id_158": 166, "id_159": 166}
    assert data["config"]["single_unchanged_table"] == {"id_158": True, "id_159": True}

    def decode_traces(report: dict, trs: list) -> list:
        return [[report["probe_vocab"][i] for i in tr] for tr in trs]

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
            assert records == rows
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
            for opq, trace in zip(counts, decode_traces(data, probes), strict=True):
                assert opq == sum(t[2] for t in trace)
            summary["opaque_returns"] = sum(counts)
        assert summary == data["summaries"][arm]

    full = decode_traces(data, traces)
    assert full == decode_traces(j160, j160["traces"]["full"])
    diag = data["diagnostics"]
    total = sum(map(len, full))
    assert diag["raw_reads_full"] == total
    by_seed = {}
    for seed in (158, 159):
        arm = f"id_{seed}"
        spellings = data["scorer_only"]["spelling_maps"][arm]
        tokens = {gi.nav.key(v): k for k, v in spellings.items()}
        expected = [[r["qid"], tokens.get(gi.nav.key(r["source"]), "gid129"),
                     tokens.get(gi.nav.key(r["exemplar"]), "gid130")] for r in requests]
        assert data["live_inputs"][arm] == expected
        actual = decode_traces(data, expand(data["traces"], f"id{seed}_overrides", "trace"))
        by_seed[seed] = actual
        assert all(sorted(a) == sorted(b) for a, b in zip(full, actual, strict=True))
        assert diag[f"trace_diffs_vs_full_{seed}"] == sum(a != b for a, b in zip(full, actual))
        assert diag[f"raw_reads_id_{seed}"] == sum(map(len, actual))
        assert diag[f"raw_reads_delta_{seed}_vs_full"] == sum(map(len, actual)) - total
    assert diag["trace_diffs_between_seeds"] == sum(a != b for a,b in zip(*by_seed.values(), strict=True))
    assert diag["raw_reads_delta_159_vs_158"] == diag["raw_reads_id_159"] - diag["raw_reads_id_158"]

    # Verify raw ALL-opaque evidence (sources, destinations, answers) and post-call decoding.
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
            current_tok: str | None = None
            decoded = []
            for n, raw_step in enumerate(ev["steps"]):
                m = re.fullmatch(rf"step {n}: op (\d+) on (gid[0-9]+) -> (gid[0-9]+)", raw_step)
                assert m and m[2] in sp_map and m[3] in sp_map
                if n == 0:
                    assert gi.nav.key(sp_map[m[2]]) == gi.nav.key(requests[ev["index"]]["source"])
                else:
                    assert m[2] == current_tok
                current_tok = m[3]
                decoded.append(
                    f"step {n}: op {m[1]} on {sp_map[m[2]]} -> {sp_map[m[3]]}"
                )
            assert current_tok == ev["ans"]
            assert decoded == [line for line in row["txt"] if line.startswith("step ")]
        assert n_two_step == 29


def test_saved_replay_and_tamper_rejection() -> None:
    raw_text = og.DEFAULT_JSON_OUT.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) <= og.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    data = json.loads(raw_text)
    _audit(data)

    for field in ("correct", "opaque_returns"):
        data["summaries"]["id_158"][field] -= 1
        with pytest.raises(AssertionError):
            _audit(data)
        data["summaries"]["id_158"][field] += 1

    data["raw_evidence"]["id_158"][0]["ans"] = "plain_name"
    with pytest.raises(AssertionError):
        _audit(data)


@pytest.mark.parametrize(
    "damage", ["source", "action", "unknown", "duplicate", "missing", "final", "chain"]
)
def test_reject_raw_path_damage(damage: str) -> None:
    data = json.loads(og.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    evidence = data["raw_evidence"]["id_159"]
    ev = next(item for item in evidence if len(item["steps"]) == 2)
    first, second = ev["steps"]
    if damage == "source":
        ev["steps"][0] = re.sub(r" on gid\d+", " on Wrong", first)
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
        ev["steps"][1] = re.sub(r" on gid\d+", " on gid999999", second)
    with pytest.raises(AssertionError):
        _audit(data)


@pytest.mark.parametrize("source,goal,expected", [
    ("Paris", "Berlin", ("gid0", "gid1")),
    ("Other", "Berlin", ("gid2", "gid1")),
    ("Paris", "Other", ("gid0", "gid3")),
])
def test_preencoded_live_boundary(monkeypatch, source, goal, expected):
    class Observed(Exception):
        pass

    def observe(system, src, ex, ctx, **kwargs):
        assert (src, ex) == expected
        assert kwargs["vetoed_dest_keys"] == frozenset({"gid1"})
        raise Observed

    monkeypatch.setattr(og.lrg, "run_live_role_guarded_demo", observe)
    with pytest.raises(Observed):
        og._run_one_opaque_goal(None, {"ctx": {}}, {}, frozenset(), frozenset({"gid1"}),
                                {}, {"paris": 0, "berlin": 1}, {},
                                {"source": source, "exemplar": goal}, {}, {})


def test_reject_input_and_diagnostic_damage():
    data = json.loads(og.DEFAULT_JSON_OUT.read_text())
    data["diagnostics"]["trace_diffs_vs_full_158"] += 1
    with pytest.raises(AssertionError):
        _audit(data)
    data["diagnostics"]["trace_diffs_vs_full_158"] -= 1
    data["live_inputs"]["id_159"][0][2] = "Tirana"
    with pytest.raises(AssertionError):
        _audit(data)
