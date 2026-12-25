"""Tests for J163-action-index (no .data required)."""
from __future__ import annotations

import json
from types import MappingProxyType

import pytest

from experiments import action_index as ai
from experiments import compact_store as cs
from experiments import goal_ids as gi


def test_action_mask_synthetic_repeat_reset_absent_withheld() -> None:
    inner = MappingProxyType(
        {
            (1, "gid10"): ("gid20", False),
            (3, "gid10"): (None, True),
        }
    )
    mask_index, stats = ai.build_action_mask_index(inner)
    assert stats == {"keys_scanned": 2, "entities_indexed": 1}
    assert mask_index["gid10"] == ((1 << 1) | (1 << 3))
    assert "gid99" not in mask_index

    table = ai.ActionMaskFactualTable(inner, mask_index)
    assert len(table) == 2
    assert (1, "gid10") in table
    assert list(table) == [(1, "gid10"), (3, "gid10")]
    assert table[(1, "gid10")] == ("gid20", False)

    # First hit (index miss -> backing hit)
    assert table.get((1, "gid10")) == ("gid20", False)
    # Repeat hit on same entity (cache hit -> backing hit)
    assert table.get((1, "gid10")) == ("gid20", False)
    # Absent action on present entity (cache hit -> no backing get)
    assert table.get((2, "gid10")) is None
    # Withheld action on present entity (cache hit -> backing withheld)
    assert table.get((3, "gid10")) == (None, True)
    # Absent entity (index miss -> mask 0 -> no backing get)
    assert table.get((1, "gid99")) is None
    # Repeat absent entity (cache hit -> no backing get)
    assert table.get((2, "gid99")) is None

    assert table.index_trace == [["gid10", 10], ["gid99", 0]]
    assert table.backing_trace == [
        [1, "gid10", "hit", "gid20"],
        [1, "gid10", "hit", "gid20"],
        [3, "gid10", "withheld", None],
    ]
    assert table.logical_trace == [
        [1, "gid10", "hit", "gid20"],
        [1, "gid10", "hit", "gid20"],
        [2, "gid10", "miss", None],
        [3, "gid10", "withheld", None],
        [1, "gid99", "miss", None],
        [2, "gid99", "miss", None],
    ]
    assert table.cache_misses == 2
    assert table.cache_hits == 4

    # Reset clears per-request cache so next lookup reads index again.
    table.reset()
    assert table.cache_misses == 0
    assert table.cache_hits == 0
    assert table.get((1, "gid10")) == ("gid20", False)
    assert table.index_trace == [["gid10", 10]]
    assert table.cache_misses == 1
    assert table.cache_hits == 0


def _audit(data: dict) -> None:
    root = ai.DEFAULT_JSON_OUT.parent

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

    # Build independent per-entity action bitmask oracle from graph keys (incl withheld).
    oracle_masks: dict[str, int] = {}
    for act, src in graph.keys():
        oracle_masks[src] = oracle_masks.get(src, 0) | (1 << act)

    mask_meta = read("foreign-pools")
    oracle_facts: dict[tuple[int, str], tuple[str, str | None]] = {}
    for link, f, r in zip(
        mask_meta["orig_fwd_links"],
        mask_meta["clean"]["fwd_mask"],
        mask_meta["clean"]["rev_mask"],
        strict=True,
    ):
        act, rest = link.split(":")
        src, dst = rest.split("->")
        for key, bit in (((int(act), src), f), ((inverse[int(act)], dst), r)):
            oracle_facts[key] = ("hit", graph[key]) if bit == "1" else ("withheld", None)
    assert oracle_facts.keys() == graph.keys()

    for act, src, status, dst in data["fact_vocab"]:
        assert (status, dst) == oracle_facts.get((act, src), ("miss", None))
    for src, m in data["index_vocab"]:
        assert m == oracle_masks.get(src, 0)

    j162 = read("factual-cost")
    assert data["all_pass"] is True
    expected_gates = {
        "exact_coverage_330",
        "j162_row_parity",
        "j162_goal_trace_parity",
        "j162_logical_factual_trace_parity",
        "correct_130_and_29_two_step",
        "zero_wrong_answers_and_facts",
        "visuals_complete",
        "one_membership_check_per_goal_read",
        "no_physical_backing_misses",
        "every_hit_and_withheld_fetched",
        "both_opaque_arms_strictly_fewer_reads_than_baseline",
    }
    assert set(data["gates"]) == expected_gates
    for gate_name, passed in data["gates"].items():
        assert passed is True, f"gate failed: {gate_name}"

    def decode(vocab: list, trs: list) -> list:
        return [[vocab[i] for i in tr] for tr in trs]

    def expand(group: dict, key: str, field: str) -> list:
        result = list(group["full"])
        for ov in group[key]:
            result[ov["index"]] = ov[field]
        return result

    meta = read("compact-store")["snapshot_meta"]
    assert data["config"] == dict(
        j91_seeds=[23, 25, 31],
        shuffle_seed=96,
        perm_seeds=[158, 159],
        query_mode="cold_no_reply",
        snapshot_bytes=meta["bytes"],
        snapshot_sha256=meta["sha256"],
    )

    parity: dict[str, int] = {}
    metrics: dict[str, dict] = {}
    coverage, checks, two_step = [], [], []
    logical_by_arm: dict[str, list] = {}
    for arm in ("full", "id_158", "id_159"):
        if arm == "full":
            rows = data["records"]["full"]
            goals = decode(data["goal_vocab"], data["goal_traces"]["full"])
            logical = decode(data["fact_vocab"], data["logical_traces"]["full"])
            j162_rows = j162["records"]["full"]
            j162_goals = decode(j162["goal_vocab"], j162["goal_traces"]["full"])
            j162_facts = decode(j162["fact_vocab"], j162["fact_traces"]["full"])
        else:
            key = arm.replace("_", "") + "_overrides"
            rows = expand(data["records"], key, "row")
            goals = decode(data["goal_vocab"], expand(data["goal_traces"], key, "trace"))
            logical = decode(data["fact_vocab"], expand(data["logical_traces"], key, "trace"))
            j162_rows = expand(j162["records"], key, "row")
            j162_goals = decode(
                j162["goal_vocab"], expand(j162["goal_traces"], key, "trace")
            )
            j162_facts = decode(
                j162["fact_vocab"], expand(j162["fact_traces"], key, "trace")
            )

        assert rows == j162_rows
        assert goals == j162_goals
        assert logical == j162_facts
        assert len(logical) == 330

        for req, row, gtr in zip(requests, rows, goals, strict=True):
            assert (req["qid"], req["expected"]) == (row["qid"], row["exp"])
            assert row["rr"] == row["mc"] == len(gtr)
            assert row["txt"] and row["tk"] == [[0, i] for i in range(len(row["txt"]))]
            assert row["vo"] and row["wf"] == 0

        label = arm.removeprefix("id_")
        parity["row_mismatch_" + label] = sum(
            x != y for x, y in zip(rows, j162_rows, strict=True)
        )
        parity["goal_mismatch_" + label] = sum(
            x != y for x, y in zip(goals, j162_goals, strict=True)
        )
        parity["logical_mismatch_" + label] = sum(
            x != y for x, y in zip(logical, j162_facts, strict=True)
        )
        coverage.append(len(rows) == 330)
        checks.extend(r["mc"] == len(t) == r["rr"] for r, t in zip(rows, goals, strict=True))
        two_step.append(sum(r["out"] == "correct" and r["nf"] == 2 for r in rows))
        hits = sum(e[2] for tr in goals for e in tr)
        summary = cs._summarize(rows)
        summary.update(probe_hits=hits, probe_misses=sum(map(len, goals)) - hits, dest_reads=0)
        if arm != "full":
            summary["opaque_returns"] = hits
        metrics[arm] = summary
        logical_by_arm[arm] = logical

    assert data["goal_summaries"] == metrics
    assert data["parity_vs_j162"] == parity

    # Independently verify first-use index traces and backing traces for opaque arms.
    base_logical = logical_by_arm["full"]
    base_total = sum(len(tr) for tr in base_logical)
    assert data["baseline_summary"]["total_gets"] == base_total

    for arm in ("id_158", "id_159"):
        itrs = decode(data["index_vocab"], data["index_traces"][arm])
        btrs = decode(data["fact_vocab"], data["backing_traces"][arm])
        ltrs = logical_by_arm[arm]
        assert len(itrs) == len(btrs) == len(ltrs) == 330

        index_reads = 0
        index_nonzero = 0
        backing_gets = 0
        backing_hits = 0
        backing_misses = 0
        backing_withheld = 0
        logical_hits = 0
        logical_misses = 0
        logical_withheld = 0
        cache_hits = 0
        cache_misses = 0
        up: list[int] = []
        down: list[int] = []
        equal = 0
        max_inc = 0
        max_dec = 0

        for idx, (ltr, itr, btr, bltr) in enumerate(
            zip(ltrs, itrs, btrs, base_logical, strict=True)
        ):
            seen: dict[str, int] = {}
            exp_itr: list[list] = []
            exp_btr: list[list] = []
            for act, src, status, dst in ltr:
                if src not in seen:
                    m = oracle_masks.get(src, 0)
                    seen[src] = m
                    exp_itr.append([src, m])
                    cache_misses += 1
                else:
                    m = seen[src]
                    cache_hits += 1
                if (m >> act) & 1:
                    exp_btr.append([act, src, status, dst])
                if status == "hit":
                    logical_hits += 1
                elif status == "miss":
                    logical_misses += 1
                else:
                    logical_withheld += 1
            assert itr == exp_itr
            assert btr == exp_btr

            index_reads += len(itr)
            index_nonzero += sum(1 for _s, m in itr if m != 0)
            backing_gets += len(btr)
            for _a, _s, st, _d in btr:
                if st == "hit":
                    backing_hits += 1
                elif st == "miss":
                    backing_misses += 1
                else:
                    backing_withheld += 1

            delta = (len(itr) + len(btr)) - len(bltr)
            if delta > 0:
                up.append(idx)
                if delta > max_inc:
                    max_inc = delta
            elif delta < 0:
                down.append(idx)
                if -delta > max_dec:
                    max_dec = -delta
            else:
                equal += 1

        exp_summary = {
            "total_physical_reads": index_reads + backing_gets,
            "index_reads": index_reads,
            "index_nonzero": index_nonzero,
            "index_zero": index_reads - index_nonzero,
            "backing_gets": backing_gets,
            "backing_hits": backing_hits,
            "backing_misses": backing_misses,
            "backing_withheld": backing_withheld,
            "logical_gets": len([e for tr in ltrs for e in tr]),
            "logical_hits": logical_hits,
            "logical_misses": logical_misses,
            "logical_withheld": logical_withheld,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_checks": cache_hits + cache_misses,
        }
        assert data["index_summaries"][arm] == exp_summary
        assert backing_misses == 0
        assert backing_hits == logical_hits
        assert backing_withheld == logical_withheld
        assert exp_summary["total_physical_reads"] < base_total

        exp_cmp = {
            "baseline_total_gets": base_total,
            "intervention_total_reads": index_reads + backing_gets,
            "delta_total_reads": (index_reads + backing_gets) - base_total,
            "requests_increased": len(up),
            "requests_decreased": len(down),
            "requests_equal": equal,
            "max_increase": max_inc,
            "max_decrease": max_dec,
            "increase_indices": up,
            "decrease_indices": down,
        }
        assert data["comparisons"][f"{arm}_vs_full"] == exp_cmp


def test_saved_replay_and_tamper_rejection() -> None:
    raw_text = ai.DEFAULT_JSON_OUT.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) <= ai.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    data = json.loads(raw_text)
    _audit(data)

    # Tamper index summary.
    data["index_summaries"]["id_158"]["total_physical_reads"] += 1
    with pytest.raises(AssertionError):
        _audit(data)
    data["index_summaries"]["id_158"]["total_physical_reads"] -= 1

    # Tamper comparison.
    data["comparisons"]["id_158_vs_full"]["requests_decreased"] += 1
    with pytest.raises(AssertionError):
        _audit(data)
    data["comparisons"]["id_158_vs_full"]["requests_decreased"] -= 1

    # Tamper index vocab mask.
    old_mask = data["index_vocab"][0][1]
    data["index_vocab"][0][1] = old_mask ^ 1
    with pytest.raises(AssertionError):
        _audit(data)
    data["index_vocab"][0][1] = old_mask


@pytest.mark.parametrize("damage", ["backing", "parity", "seed", "gates"])
def test_audit_rejects_bad_data(damage: str) -> None:
    data = json.loads(ai.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    if damage == "backing":
        idx = next(i for i, tr in enumerate(data["backing_traces"]["id_158"]) if tr)
        data["backing_traces"]["id_158"][idx] = []
    elif damage == "parity":
        data["parity_vs_j162"]["logical_mismatch_full"] = 1
    elif damage == "seed":
        data["config"]["shuffle_seed"] += 1
    else:
        data["gates"] = {}
    with pytest.raises(AssertionError):
        _audit(data)
