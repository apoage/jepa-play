"""Tests for J162-factual-cost (no .data required)."""
from __future__ import annotations

import json
from types import MappingProxyType

import pytest

from experiments import compact_store as cs
from experiments import factual_cost as fc
from experiments import goal_ids as gi


def test_tracing_factual_table_repeated_miss_withheld_and_absent_alias() -> None:
    inner = MappingProxyType(
        {
            (2, "gid10"): ("gid20", False),
            (3, "gid10"): (None, True),
        }
    )
    table = fc.TracingFactualTable(inner)
    assert len(table) == 2
    assert (2, "gid10") in table
    assert list(table) == [(2, "gid10"), (3, "gid10")]
    assert table[(2, "gid10")] == ("gid20", False)

    # Hit, repeated hit, miss, withheld, absent alias miss.
    assert table.get((2, "gid10")) == ("gid20", False)
    assert table.get((2, "gid10")) == ("gid20", False)
    assert table.get((2, "gid99")) is None
    assert table.get((3, "gid10")) == (None, True)
    assert table.get((2, "gid129")) is None

    id_to_name = {10: "France", 20: "Paris"}
    absent_tokens = {"gid129": "Atlantis"}
    norm = fc.normalize_factual_trace(
        table.trace, id_to_name=id_to_name, absent_tokens=absent_tokens
    )
    assert norm == [
        [2, "france", "hit", "paris"],
        [2, "france", "hit", "paris"],
        [2, "gid99", "miss", None],
        [3, "france", "withheld", None],
        [2, "atlantis", "miss", None],
    ]
    summary = fc._summarize_factual([norm])
    assert summary == {
        "total_gets": 5,
        "hits": 2,
        "misses": 2,
        "withheld": 1,
        "repeats": 1,
        "unique_keys": 4,
        "unique_hits": 1,
        "unique_misses": 2,
        "unique_withheld": 1,
    }

    with pytest.raises(ValueError, match="Invalid factual status"):
        fc.normalize_factual_trace([[2, "france", "bogus", None]])


def _audit(data: dict) -> None:
    root = fc.DEFAULT_JSON_OUT.parent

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

    j161 = read("opaque-goals")
    assert data["all_pass"] is True
    for gate_name, passed in data["gates"].items():
        assert passed is True, f"gate failed: {gate_name}"

    def decode(vocab: list, trs: list) -> list:
        return [[vocab[i] for i in tr] for tr in trs]

    def expand(group: dict, key: str, field: str) -> list:
        result = list(group["full"])
        for ov in group[key]:
            result[ov["index"]] = ov[field]
        return result

    mask = read("foreign-pools")
    oracle = {}
    for link, f, r in zip(mask["orig_fwd_links"], mask["clean"]["fwd_mask"], mask["clean"]["rev_mask"], strict=True):
        act, rest = link.split(":")
        src, dst = rest.split("->")
        for key, bit in (((int(act), src), f), ((inverse[int(act)], dst), r)):
            oracle[key] = ("hit", graph[key]) if bit == "1" else ("withheld", None)
    assert graph.keys() == oracle.keys()
    assert sum(v[0] == "withheld" for v in oracle.values()) == 38
    for act, src, status, dst in data["fact_vocab"]:
        assert (status, dst) == oracle.get((act, src), ("miss", None))
    meta = read("compact-store")["snapshot_meta"]
    assert data["config"] == dict(j91_seeds=[23,25,31], shuffle_seed=96, perm_seeds=[158,159],
        query_mode="cold_no_reply", snapshot_bytes=meta["bytes"], snapshot_sha256=meta["sha256"])

    def recount(traces):
        entries = [tuple(e) for tr in traces for e in tr]
        result = dict(total_gets=len(entries), unique_keys=len({e[:2] for e in entries}),
                      repeats=len(entries)-sum(len({tuple(e[:2]) for e in tr}) for tr in traces))
        for status, label in (("hit", "hits"), ("miss", "misses"), ("withheld", "withheld")):
            keys = [e[:2] for e in entries if e[2] == status]
            result[label] = len(keys)
            result["unique_" + label] = len(set(keys))
        return result

    parity, metrics, costs = {}, {}, {}
    coverage, checks, two_step = [], [], []
    fact_by_arm: dict[str, list] = {}
    for arm in ("full", "id_158", "id_159"):
        if arm == "full":
            rows = data["records"]["full"]
            goals = decode(data["goal_vocab"], data["goal_traces"]["full"])
            facts = decode(data["fact_vocab"], data["fact_traces"]["full"])
            j161_rows = j161["records"]["full"]
            j161_goals = decode(j161["probe_vocab"], j161["traces"]["full"])
        else:
            key = arm.replace("_", "") + "_overrides"
            rows = expand(data["records"], key, "row")
            goals = decode(data["goal_vocab"], expand(data["goal_traces"], key, "trace"))
            facts = decode(data["fact_vocab"], expand(data["fact_traces"], key, "trace"))
            j161_rows = expand(j161["records"], key, "row")
            j161_goals = decode(
                j161["probe_vocab"], expand(j161["traces"], key, "trace")
            )

        assert rows == j161_rows
        assert goals == j161_goals
        assert len(facts) == 330

        for req, row, gtr in zip(requests, rows, goals, strict=True):
            assert (req["qid"], req["expected"]) == (row["qid"], row["exp"])
            assert row["rr"] == row["mc"] == len(gtr)
            assert row["txt"] and row["tk"] == [[0, i] for i in range(len(row["txt"]))]
            assert row["vo"] and row["wf"] == 0

        label = arm.removeprefix("id_")
        parity["row_mismatch_" + label] = sum(x != y for x,y in zip(rows,j161_rows,strict=True))
        parity["goal_mismatch_" + label] = sum(x != y for x,y in zip(goals,j161_goals,strict=True))
        coverage.append(len(rows) == 330)
        checks.extend(r["mc"] == len(t) == r["rr"] for r,t in zip(rows, goals, strict=True))
        two_step.append(sum(r["out"] == "correct" and r["nf"] == 2 for r in rows))
        hits = sum(e[2] for tr in goals for e in tr)
        summary = cs._summarize(rows)
        summary.update(probe_hits=hits, probe_misses=sum(map(len, goals))-hits, dest_reads=0)
        if arm != "full":
            summary["opaque_returns"] = hits
        metrics[arm] = summary
        costs[arm] = recount(facts)
        for outcome in ("correct", "abstain"):
            group = [tr for tr, row in zip(facts, rows, strict=True) if row["out"] == outcome]
            assert data["by_outcome"][arm][outcome] == recount(group)
        fact_by_arm[arm] = facts

    assert data["goal_summaries"] == metrics
    assert data["factual_summaries"] == costs
    assert data["parity_vs_j161"] == parity
    comparisons = {}
    for base, arm in (("full","id_158"), ("full","id_159"), ("id_158","id_159")):
        pairs = list(zip(fact_by_arm[base], fact_by_arm[arm], strict=True))
        delta = [len(y)-len(x) for x,y in pairs]
        up = [i for i,n in enumerate(delta) if n>0]
        down = [i for i,n in enumerate(delta) if n<0]
        comparisons[arm+"_vs_"+base] = dict(
            delta_total_gets=sum(delta), ordered_diffs=sum(x!=y for x,y in pairs),
            multiset_diffs=sum(sorted(x)!=sorted(y) for x,y in pairs),
            requests_increased=len(up), requests_decreased=len(down),
            max_increase=max([0]+delta), max_decrease=-min([0]+delta),
            increase_indices=up, decrease_indices=down)
    assert data["factual_comparisons"] == comparisons
    gates = dict(
        exact_coverage_330=all(coverage),
        j161_row_parity=not any(v for k,v in parity.items() if k.startswith("row")),
        j161_goal_trace_parity=not any(v for k,v in parity.items() if k.startswith("goal")),
        correct_130_and_29_two_step=set(two_step)=={29} and all(s["correct"]==130 for s in metrics.values()),
        zero_wrong_answers_and_facts=all(s["wrong"]==s["wrong_facts"]==0 for s in metrics.values()),
        visuals_complete=all(s["visuals_ok"] for s in metrics.values()),
        one_membership_check_per_goal_read=all(checks),
        positive_factual_hits_misses_withheld=all(s[k]>0 for s in costs.values() for k in ("hits","misses","withheld")),
        both_id_arms_le_full_factual_gets=max(s["total_gets"] for s in costs.values())<=costs["full"]["total_gets"])
    assert data["gates"] == gates and data["all_pass"] == all(gates.values())


def test_saved_replay_and_tamper_rejection() -> None:
    raw_text = fc.DEFAULT_JSON_OUT.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) <= fc.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    data = json.loads(raw_text)
    _audit(data)

    # Tamper summary total.
    data["factual_summaries"]["id_158"]["total_gets"] += 1
    with pytest.raises(AssertionError):
        _audit(data)
    data["factual_summaries"]["id_158"]["total_gets"] -= 1

    # Tamper comparison delta.
    data["factual_comparisons"]["id_158_vs_full"]["ordered_diffs"] += 1
    with pytest.raises(AssertionError):
        _audit(data)
    data["factual_comparisons"]["id_158_vs_full"]["ordered_diffs"] -= 1

    # Tamper factual vocab status.
    old_status = data["fact_vocab"][0][2]
    data["fact_vocab"][0][2] = "invalid"
    with pytest.raises(AssertionError):
        _audit(data)
    data["fact_vocab"][0][2] = old_status


@pytest.mark.parametrize("damage", ["withheld", "hit", "summary", "parity", "seed", "gates"])
def test_audit_rejects_bad_metadata_and_masks(damage):
    data = json.loads(fc.DEFAULT_JSON_OUT.read_text())
    entry = next(e for e in data["fact_vocab"] if e[2] == "withheld")
    if damage == "withheld":
        entry[1] = "nonexistent"
    elif damage == "hit":
        entry[2:] = ["hit", "invented"]
    elif damage == "summary":
        data["goal_summaries"]["full"]["correct"] = 999
    elif damage == "parity":
        data["parity_vs_j161"]["row_mismatch_full"] = 1
    elif damage == "seed":
        data["config"]["shuffle_seed"] += 1
    else:
        data["gates"] = {}
    with pytest.raises(AssertionError):
        _audit(data)
