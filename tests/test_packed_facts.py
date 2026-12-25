"""Tests for J164-packed-facts (no .data required)."""
from __future__ import annotations

import copy
import json
import struct
from types import MappingProxyType

import pytest

from experiments import goal_ids as gi
from experiments import packed_facts as pf


def test_packed_synthetic_repeat_reset_absent_withheld_byte_order() -> None:
    inner = MappingProxyType(
        {
            (0, "gid10"): ("gid20", False),
            (2, "gid10"): ("gid5", False),
            (3, "gid10"): (None, True),
        }
    )
    payload, stats = pf.build_packed_factual_payload(inner)
    assert isinstance(payload, bytes)
    assert len(payload) == 524
    assert stats == {
        "keys_scanned": 3,
        "hits_packed": 2,
        "withheld_packed": 1,
        "absent_slots": 521,
        "payload_bytes": 524,
        "total_slots": 524,
        "num_rows": 131,
    }

    # Verify exact little-endian byte order: slot a at byte offset a.
    row10 = payload[10 * 4 : 10 * 4 + 4]
    assert row10 == bytes([20, 255, 5, 254])
    expected_word10 = struct.unpack("<I", row10)[0]
    assert expected_word10 == (20 | (255 << 8) | (5 << 16) | (254 << 24))

    # Verify absent rows 129 and 130 are all 0xFF.
    assert payload[129 * 4 : 130 * 4] == b"\xff\xff\xff\xff"
    assert payload[130 * 4 : 131 * 4] == b"\xff\xff\xff\xff"

    table = pf.PackedFactualTable(payload)
    assert len(table) == 3
    assert (0, "gid10") in table
    assert (1, "gid10") not in table
    assert (3, "gid10") in table
    assert list(table) == [(0, "gid10"), (2, "gid10"), (3, "gid10")]
    assert table[(0, "gid10")] == ("gid20", False)
    table.reset()

    # First hit (word read miss -> cache miss)
    assert table.get((0, "gid10")) == ("gid20", False)
    # Repeat hit on same entity (cache hit)
    assert table.get((0, "gid10")) == ("gid20", False)
    # Absent action on present entity (cache hit)
    assert table.get((1, "gid10")) is None
    # Withheld action on present entity (cache hit)
    assert table.get((3, "gid10")) == (None, True)
    # Absent row 129 (cache miss -> all-absent word)
    assert table.get((0, "gid129")) is None
    # Repeat absent row 129 (cache hit)
    assert table.get((2, "gid129")) is None
    # Absent row 130 (cache miss -> all-absent word)
    assert table.get((1, "gid130")) is None

    assert table.word_read_trace == [
        ["gid10", expected_word10],
        ["gid129", 0xFFFFFFFF],
        ["gid130", 0xFFFFFFFF],
    ]
    assert table.logical_trace == [
        [0, "gid10", "hit", "gid20"],
        [0, "gid10", "hit", "gid20"],
        [1, "gid10", "miss", None],
        [3, "gid10", "withheld", None],
        [0, "gid129", "miss", None],
        [2, "gid129", "miss", None],
        [1, "gid130", "miss", None],
    ]
    assert table.cache_misses == 3
    assert table.cache_hits == 4

    # Reset clears per-request cache so next lookup reads word again.
    table.reset()
    assert table.cache_misses == 0
    assert table.cache_hits == 0
    assert table.get((0, "gid10")) == ("gid20", False)
    assert table.word_read_trace == [["gid10", expected_word10]]
    assert table.cache_misses == 1
    assert table.cache_hits == 0


def test_packed_rejects_malformed_inputs() -> None:
    with pytest.raises(ValueError, match="out of range"):
        pf.build_packed_factual_payload({(4, "gid0"): ("gid1", False)})
    with pytest.raises(ValueError, match="out of range"):
        pf.build_packed_factual_payload({(-1, "gid0"): ("gid1", False)})
    with pytest.raises(ValueError, match="source"):
        pf.build_packed_factual_payload({(0, "gid129"): ("gid1", False)})
    with pytest.raises(ValueError, match="destination"):
        pf.build_packed_factual_payload({(0, "gid0"): ("gid129", False)})
    with pytest.raises(ValueError, match="Withheld flag"):
        pf.build_packed_factual_payload({(0, "gid0"): ("gid1", "no")})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="missing dst"):
        pf.build_packed_factual_payload({(0, "gid0"): (None, False)})
    with pytest.raises(ValueError, match="Expected 524 bytes"):
        pf.PackedFactualTable(b"\x00" * 520)
    with pytest.raises(TypeError, match="immutable bytes"):
        pf.PackedFactualTable(bytearray(524))  # type: ignore[arg-type]


def _audit(data: dict) -> None:
    root = pf.DEFAULT_JSON_OUT.parent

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

    mask_meta = read("foreign-pools")
    oracle_facts: dict[tuple[int, str], tuple[str, str | None]] = {}
    oracle_masks: dict[str, int] = {}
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
            oracle_masks[key[1]] = oracle_masks.get(key[1], 0) | (1 << key[0])
    assert oracle_facts.keys() == graph.keys()

    for act, src, status, dst in data["fact_vocab"]:
        assert (status, dst) == oracle_facts.get((act, src), ("miss", None))

    # Independently check every word_vocab entry's 4-slot action mask matches oracle graph.
    for src, word in data["word_vocab"]:
        assert 0 <= word <= 0xFFFFFFFF
        got_mask = 0
        for act in range(4):
            slot = (word >> (8 * act)) & 0xFF
            if slot != 255:
                assert slot <= 128 or slot == 254
                got_mask |= 1 << act
        assert got_mask == oracle_masks.get(src, 0)

    j163 = read("action-index")
    assert data["all_pass"] is True
    expected_gates = {
        "exact_coverage_330",
        "j163_row_parity",
        "j163_goal_trace_parity",
        "j163_logical_factual_trace_parity",
        "correct_130_and_29_two_step",
        "zero_wrong_answers_and_facts",
        "visuals_complete",
        "one_membership_check_per_goal_read",
        "payload_524_bytes_per_seed",
        "exact_524_slots_per_seed",
        "both_opaque_arms_strictly_fewer_word_reads_than_j163",
        "no_request_exceeds_j163",
        "no_request_exceeds_full",
    }
    assert set(data["gates"]) == expected_gates
    assert all(v is True for v in data["gates"].values())

    def decode(vocab: list, trs: list) -> list:
        return [[vocab[i] for i in tr] for tr in trs]

    def expand_pair(group: dict, base_key: str, ov_key: str, field: str) -> list:
        result = list(group[base_key])
        for ov in group[ov_key]:
            result[ov["index"]] = ov[field]
        return result

    full_counts = [len(tr) for tr in j163["logical_traces"]["full"]]
    for seed in (158, 159):
        ov_key = f"id{seed}_overrides"
        if seed == 158:
            rows = data["records"]["id_158"]
            goals = decode(data["goal_vocab"], data["goal_traces"]["id_158"])
            logical = decode(data["fact_vocab"], data["logical_traces"]["id_158"])
            words = decode(data["word_vocab"], data["word_traces"]["id_158"])
        else:
            rows = expand_pair(data["records"], "id_158", ov_key, "row")
            goals = decode(
                data["goal_vocab"],
                expand_pair(data["goal_traces"], "id_158", ov_key, "trace"),
            )
            logical = decode(
                data["fact_vocab"],
                expand_pair(data["logical_traces"], "id_158", ov_key, "trace"),
            )
            words = decode(
                data["word_vocab"],
                expand_pair(data["word_traces"], "id_158", ov_key, "trace"),
            )

        j163_rows = expand_pair(j163["records"], "full", ov_key, "row")
        j163_goals = decode(
            j163["goal_vocab"], expand_pair(j163["goal_traces"], "full", ov_key, "trace")
        )
        j163_logical = decode(
            j163["fact_vocab"],
            expand_pair(j163["logical_traces"], "full", ov_key, "trace"),
        )
        j163_counts = [
            len(itr) + len(btr)
            for itr, btr in zip(
                j163["index_traces"][f"id_{seed}"],
                j163["backing_traces"][f"id_{seed}"],
                strict=True,
            )
        ]

        assert len(rows) == 330
        assert rows == j163_rows
        assert goals == j163_goals
        assert logical == j163_logical

        # Exact first-use word read check per request.
        for req, row, gtr, ltr, wtr in zip(requests, rows, goals, logical, words, strict=True):
            assert (req["qid"], req["expected"]) == (row["qid"], row["exp"])
            assert row["rr"] == row["mc"] == len(gtr)
            assert row["txt"] and row["tk"] == [[0, i] for i in range(len(row["txt"]))]
            assert row["vo"] and row["wf"] == 0
            seen_sources: list[str] = []
            for _act, src, _status, _dst in ltr:
                if src not in seen_sources:
                    seen_sources.append(src)
            assert [src for src, _w in wtr] == seen_sources

        # Totals and comparisons vs full and J163.
        word_counts = [len(wtr) for wtr in words]
        total_words = sum(word_counts)
        assert data["packed_summaries"][f"id_{seed}"]["total_word_reads"] == total_words
        assert data["packed_summaries"][f"id_{seed}"]["logical_gets"] == sum(
            len(tr) for tr in logical
        )
        assert total_words < sum(j163_counts)
        assert all(w <= c for w, c in zip(word_counts, j163_counts, strict=True))
        assert all(w <= f for w, f in zip(word_counts, full_counts, strict=True))
        assert data["setup_stats"][f"id_{seed}"]["payload_bytes"] == 524
        assert data["setup_stats"][f"id_{seed}"]["total_slots"] == 524

        cmp_j163 = data["comparisons"][f"id_{seed}_vs_j163"]
        assert cmp_j163["regressions"] == 0
        assert cmp_j163["delta_total"] == total_words - sum(j163_counts)
        cmp_full = data["comparisons"][f"id_{seed}_vs_full"]
        assert cmp_full["regressions"] == 0
        assert cmp_full["delta_total"] == total_words - sum(full_counts)
        import random
        from collections import Counter

        arm = f"id_{seed}"
        ids = list(range(129))
        random.Random(seed).shuffle(ids)
        names = dict(zip(sorted(oracle_masks), ids, strict=True))
        slots = bytearray([255] * 524)
        for (act, src), (status, dst) in oracle_facts.items():
            slots[4 * names[src] + act] = 254 if status == "withheld" else names[dst]
        assert slots[516:] == bytes([255] * 8)
        rebuilt = {(a, f"gid{names[src]}"): (None if dst is None else f"gid{names[dst]}", status == "withheld")
                   for (a, src), (status, dst) in oracle_facts.items()}
        assert pf.build_packed_factual_payload(rebuilt)[0] == bytes(slots)
        assert data["setup_stats"][arm] == dict(
            keys_scanned=len(graph), hits_packed=sum(b < 129 for b in slots),
            withheld_packed=slots.count(254), absent_slots=slots.count(255),
            payload_bytes=len(slots), total_slots=len(slots), num_rows=len(slots)//4)
        counts = Counter()
        for wtr, ltr in zip(words, logical, strict=True):
            fetched = dict(wtr)
            for src, word in wtr:
                offset = 4 * names.get(src, 129)
                assert word == int.from_bytes(slots[offset:offset+4], "little")
                counts["absent"] += word == 0xffffffff
            for act, src, status, dst in ltr:
                byte = fetched[src].to_bytes(4, "little")[act]
                assert byte == (names[dst] if status == "hit" else 254 if status == "withheld" else 255)
                counts[status] += 1
        total = sum(map(len, logical))
        assert data["packed_summaries"][arm] == dict(
            total_word_reads=total_words, word_reads_nonzero=total_words-counts["absent"],
            word_reads_all_absent=counts["absent"], logical_gets=total,
            logical_hits=counts["hit"], logical_misses=counts["miss"], logical_withheld=counts["withheld"],
            cache_hits=total-total_words, cache_misses=total_words, cache_checks=total)
        hits = sum(probe[2] for tr in goals for probe in tr)
        assert sum(r["out"] == "correct" and r["nf"] == 2 for r in rows) == 29
        assert sum(r["out"] == "correct" for r in rows) == 130
        assert all(r["out"] != "wrong" for r in rows)
        summary = {}
        for field, key in zip(("callbacks","vetoed","role_checks","conflicts_flagged","wrong_facts","membership_checks","raw_reads"),
                              ("cb","v","rc","cf","wf","mc","rr"), strict=True):
            summary[field] = sum(r[key] for r in rows)
        for outcome in ("correct","abstain","wrong"):
            summary[outcome] = sum(r["out"] == outcome for r in rows)
        summary.update(total=len(rows), visuals_ok=all(r["vo"] for r in rows), probe_hits=hits,
                       probe_misses=sum(map(len,goals))-hits, opaque_returns=hits, dest_reads=0)
        assert data["goal_summaries"][arm] == summary
        for label, base in (("j163", j163_counts), ("full", full_counts)):
            deltas = [w-b for w,b in zip(word_counts, base, strict=True)]
            up = [i for i,n in enumerate(deltas) if n>0]
            down = [i for i,n in enumerate(deltas) if n<0]
            assert data["comparisons"][arm+"_vs_"+label] == dict(
                baseline_total=sum(base), packed_total=total_words, delta_total=sum(deltas),
                improvements=len(down), ties=deltas.count(0), regressions=len(up),
                max_increase=max([0]+deltas), max_decrease=-min([0]+deltas),
                increase_indices=up, decrease_indices=down)

    assert data["config"] == dict(j163["config"], payload_encoding="little_endian_uint32_4x8bit_slots",
                                  slot_withheld=254, slot_absent=255, absent_row_ids=[129,130])
    # Exact equality to J163 was checked on each complete expanded arm above.
    assert data["parity_vs_j163"] == {f"{kind}_mismatch_{s}": 0
        for kind in ("row","logical","goal") for s in (158,159)}
    assert set(i for group in data["word_traces"]["id_158"] for i in group) | {
        i for change in data["word_traces"]["id159_overrides"] for i in change["trace"]
    } == set(range(len(data["word_vocab"])))


    # Size and privacy checks.
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    assert len(raw.encode("utf-8")) < pf.JSON_SIZE_LIMIT
    assert "/home/" not in raw
    assert "/run/media/" not in raw


def test_saved_packed_facts_replay_audit() -> None:
    data = json.loads(pf.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    _audit(data)

    # Tamper rejection: corrupt a word read entry and ensure audit fails.
    tampered = copy.deepcopy(data)
    tampered["word_vocab"][0][1] ^= 0xFF
    with pytest.raises(AssertionError):
        _audit(tampered)


def test_reject_withheld_destination():
    with pytest.raises(ValueError, match="Withheld entries"):
        pf.build_packed_factual_payload({(0, "gid0"): ("gid1", True)})


@pytest.mark.parametrize("damage", ["destination","withheld","config","setup_stats","goal_summaries",
                                    "packed_summaries","comparisons","parity_vs_j163","gates"])
def test_replay_rejects_altered_fields(damage):
    data = json.loads(pf.DEFAULT_JSON_OUT.read_text())
    if damage in ("destination","withheld"):
        row, shift = next((r, s) for r in data["word_vocab"] for s in range(0,32,8)
                          if ((r[1] >> s) & 255) < 129)
        old = (row[1] >> shift) & 255
        new = 254 if damage == "withheld" else (old+1)%129
        row[1] ^= (old ^ new) << shift
    elif damage == "config":
        data[damage]["perm_seeds"].reverse()
    elif damage == "comparisons":
        data[damage]["id_158_vs_j163"]["improvements"] += 1
    elif damage == "parity_vs_j163":
        data[damage]["row_mismatch_158"] += 1
    elif damage == "gates":
        data[damage].clear()
    else:
        field = {"setup_stats":"hits_packed","goal_summaries":"correct","packed_summaries":"cache_hits"}[damage]
        data[damage]["id_158"][field] += 1
    with pytest.raises(AssertionError):
        _audit(data)
