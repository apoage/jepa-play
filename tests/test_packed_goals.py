"""Tests for J165-packed-goals (no .data required)."""
from __future__ import annotations

import copy
import json
import random
import struct
from collections import Counter
from types import MappingProxyType

import pytest

from experiments import goal_ids as gi
from experiments import packed_goals as pg


def test_packed_goals_synthetic_repeat_reset_absent_byte_order() -> None:
    inner = MappingProxyType(
        {
            (0, 10): 20,
            (2, 10): 5,
            (3, 10): 0,
        }
    )
    payload, stats = pg.build_packed_goal_payload(inner)
    assert isinstance(payload, bytes)
    assert len(payload) == 524
    assert stats == {
        "keys_scanned": 3,
        "hits_packed": 3,
        "absent_slots": 521,
        "payload_bytes": 524,
        "total_slots": 524,
        "num_rows": 131,
    }

    # Exact little-endian byte order: slot a at byte offset a.
    row10 = payload[10 * 4 : 10 * 4 + 4]
    assert row10 == bytes([20, 255, 5, 0])
    expected_word10 = struct.unpack("<I", row10)[0]
    assert expected_word10 == (20 | (255 << 8) | (5 << 16) | (0 << 24))

    # Absent rows 129 and 130 are all 0xFF.
    assert payload[129 * 4 : 130 * 4] == b"\xff\xff\xff\xff"
    assert payload[130 * 4 : 131 * 4] == b"\xff\xff\xff\xff"

    adapter = pg.PackedGoalAdapter(payload)
    # First hit (word read miss -> cache miss)
    assert adapter(0, "gid10") == "gid20"
    # Repeat hit on same entity (cache hit)
    assert adapter(0, "gid10") == "gid20"
    # Absent action on present entity (cache hit)
    assert adapter(1, "gid10") is None
    # Hit to gid0 on present entity (cache hit)
    assert adapter(3, "gid10") == "gid0"
    # Absent row 129 (cache miss -> all-absent word)
    assert adapter(0, "gid129") is None
    # Repeat absent row 129 (cache hit)
    assert adapter(2, "gid129") is None
    # Absent row 130 (cache miss -> all-absent word)
    assert adapter(1, "gid130") is None

    assert adapter.word_read_trace == [
        ["gid10", expected_word10],
        ["gid129", 0xFFFFFFFF],
        ["gid130", 0xFFFFFFFF],
    ]
    assert adapter.trace == [
        [0, "gid10", True],
        [0, "gid10", True],
        [1, "gid10", False],
        [3, "gid10", True],
        [0, "gid129", False],
        [2, "gid129", False],
        [1, "gid130", False],
    ]
    assert adapter.hits == 3
    assert adapter.misses == 4
    assert adapter.opaque_returns == 3
    assert adapter.dest_reads == 0
    assert adapter.cache_misses == 3
    assert adapter.cache_hits == 4
    assert adapter.raw_first_probe == (0, 10, True)

    # Reset clears per-request cache.
    adapter.reset()
    assert adapter.cache_misses == 0
    assert adapter.cache_hits == 0
    assert adapter.raw_first_probe is None
    assert adapter(0, "gid10") == "gid20"
    assert adapter.word_read_trace == [["gid10", expected_word10]]
    assert adapter.cache_misses == 1
    assert adapter.cache_hits == 0


def test_packed_goals_flip_slot_and_reject_malformed_or_corrupt() -> None:
    payload, _ = pg.build_packed_goal_payload({(0, 10): 20})
    # Hit -> absent
    flipped_miss, old_s, new_s = pg.flip_packed_goal_slot(payload, 10, 0)
    assert (old_s, new_s) == (20, 255)
    assert pg.PackedGoalAdapter(flipped_miss)(0, "gid10") is None
    # Absent -> valid ID (0)
    flipped_hit, old_s2, new_s2 = pg.flip_packed_goal_slot(payload, 129, 1)
    assert (old_s2, new_s2) == (255, 0)
    assert pg.PackedGoalAdapter(flipped_hit)(1, "gid129") == "gid0"

    # Reject forbidden 254 and malformed build inputs
    with pytest.raises(ValueError, match="254 forbidden"):
        pg.build_packed_goal_payload({(0, 0): 254})
    with pytest.raises(ValueError, match="out of range"):
        pg.build_packed_goal_payload({(4, 0): 1})
    with pytest.raises(ValueError, match="out of range"):
        pg.build_packed_goal_payload({(0, 129): 1})
    with pytest.raises(ValueError, match="out of range"):
        pg.build_packed_goal_payload({(0, 0): 129})
    with pytest.raises(ValueError, match="Expected 524 bytes"):
        pg.PackedGoalAdapter(b"\x00" * 520)
    with pytest.raises(TypeError, match="immutable bytes"):
        pg.PackedGoalAdapter(bytearray(524))  # type: ignore[arg-type]

    # Reject corrupted 254 byte at lookup time
    corrupt = bytearray(payload)
    corrupt[10 * 4 + 1] = 254
    with pytest.raises(ValueError, match="Forbidden goal slot 254"):
        pg.PackedGoalAdapter(bytes(corrupt))(1, "gid10")


def _audit(data: dict) -> None:
    root = pg.DEFAULT_JSON_OUT.parent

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
    all_entities = set()
    for link in mask_meta["orig_fwd_links"]:
        act, rest = link.split(":")
        src, dst = rest.split("->")
        all_entities.add(src)
        all_entities.add(dst)
    assert len(all_entities) == 129

    j164 = read("packed-facts")
    assert data["experiment"] == "J165-packed-goals"
    config = j164["config"].copy()
    config.pop("slot_absent")
    config.pop("slot_withheld")
    assert data["config"] == dict(config, goal_slot_absent=255, goal_withheld_forbidden=254,
                                   fact_slot_absent=255, fact_slot_withheld=254)
    assert data["fact_setup_stats"] == j164["setup_stats"]
    assert data["fact_summaries"] == j164["packed_summaries"]
    assert data["goal_summaries"] == j164["goal_summaries"]
    assert data["all_pass"] is True
    expected_gates = {
        "exact_coverage_330",
        "j164_row_parity",
        "j164_goal_trace_parity",
        "j164_logical_factual_trace_parity",
        "factual_word_reads_unchanged",
        "correct_130_and_29_two_step",
        "zero_wrong_answers_and_facts",
        "visuals_complete",
        "one_membership_check_per_goal_read",
        "goal_payload_524_bytes_exact_slots",
        "both_arms_strictly_fewer_goal_word_reads_than_j164",
        "no_per_request_goal_regression",
        "all_292_inverted_controls_conflict_abstain_one_seg_zero_facts",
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

    for seed in (158, 159):
        arm = f"id_{seed}"
        ov_key = f"id{seed}_overrides"
        if seed == 158:
            rows = data["records"]["id_158"]
            goals = decode(data["goal_vocab"], data["goal_traces"]["id_158"])
            gwords = decode(data["goal_word_vocab"], data["goal_word_traces"]["id_158"])
            logical = decode(data["fact_vocab"], data["logical_traces"]["id_158"])
            fwords = decode(data["fact_word_vocab"], data["fact_word_traces"]["id_158"])
            j164_rows = j164["records"]["id_158"]
            j164_goals = decode(j164["goal_vocab"], j164["goal_traces"]["id_158"])
            j164_logical = decode(j164["fact_vocab"], j164["logical_traces"]["id_158"])
            j164_fwords = decode(j164["word_vocab"], j164["word_traces"]["id_158"])
        else:
            rows = expand_pair(data["records"], "id_158", ov_key, "row")
            goals = decode(
                data["goal_vocab"],
                expand_pair(data["goal_traces"], "id_158", ov_key, "trace"),
            )
            gwords = decode(
                data["goal_word_vocab"],
                expand_pair(data["goal_word_traces"], "id_158", ov_key, "trace"),
            )
            logical = decode(
                data["fact_vocab"],
                expand_pair(data["logical_traces"], "id_158", ov_key, "trace"),
            )
            fwords = decode(
                data["fact_word_vocab"],
                expand_pair(data["fact_word_traces"], "id_158", ov_key, "trace"),
            )
            j164_rows = expand_pair(j164["records"], "id_158", ov_key, "row")
            j164_goals = decode(
                j164["goal_vocab"],
                expand_pair(j164["goal_traces"], "id_158", ov_key, "trace"),
            )
            j164_logical = decode(
                j164["fact_vocab"],
                expand_pair(j164["logical_traces"], "id_158", ov_key, "trace"),
            )
            j164_fwords = decode(
                j164["word_vocab"],
                expand_pair(j164["word_traces"], "id_158", ov_key, "trace"),
            )

        assert len(rows) == 330
        assert rows == j164_rows
        assert goals == j164_goals
        assert logical == j164_logical
        assert fwords == j164_fwords

        # Reconstruct seeded raw goal bytes independently.
        ids = list(range(129))
        random.Random(seed).shuffle(ids)
        names = dict(zip(sorted(all_entities), ids, strict=True))
        slots = bytearray([255] * 524)
        for (act, src), dst in graph.items():
            slots[4 * names[src] + act] = names[dst]
        assert slots[516:] == bytes([255] * 8)
        assert 254 not in slots

        rebuilt_map = {(act, names[src]): names[dst] for (act, src), dst in graph.items()}
        assert pg.build_packed_goal_payload(rebuilt_map)[0] == bytes(slots)
        assert data["goal_setup_stats"][arm] == dict(
            keys_scanned=len(graph),
            hits_packed=len(graph),
            absent_slots=524 - len(graph),
            payload_bytes=524,
            total_slots=524,
            num_rows=131,
        )

        # Verify exact first-use goal word contents and probe outcomes per request.
        counts = Counter()
        for req, row, gtr, gwtr in zip(requests, rows, goals, gwords, strict=True):
            assert (req["qid"], req["expected"]) == (row["qid"], row["exp"])
            assert row["rr"] == row["mc"] == len(gtr)
            assert row["txt"] and row["tk"] == [[0, i] for i in range(len(row["txt"]))]
            assert row["vo"] and row["wf"] == 0
            seen_sources: list[str] = []
            for _act, src, _hit in gtr:
                if src not in seen_sources:
                    seen_sources.append(src)
            assert [src for src, _w in gwtr] == seen_sources
            fetched = dict(gwtr)
            for src, word in gwtr:
                if src in names:
                    offset = 4 * names[src]
                elif src == gi.nav.key(req["source"]):
                    offset = 4 * 129
                else:
                    offset = 4 * 130
                expected_word = int.from_bytes(slots[offset : offset + 4], "little")
                assert word == expected_word
                counts["absent"] += word == 0xFFFFFFFF
            for act, src, hit in gtr:
                byte = fetched[src].to_bytes(4, "little")[act]
                assert byte != 254
                assert (byte != 255) is hit

        if seed == 158:
            flips = []
            for row, tr in zip(rows, goals, strict=True):
                if tr:
                    act, src, hit = tr[0]
                    sid = names.get(src, 130)
                    old = slots[4 * sid + act]
                    flips.append([row["qid"], act, sid, hit, old, 255 if hit else 0])
            assert data["inverted_flipped"] == flips
            for flip, r in zip(flips, data["inverted_records"], strict=True):
                _, act, sid, hit, old, new = flip
                src = goals[next(i for i, row in enumerate(rows) if row["qid"] == flip[0])][0][1]
                word = bytearray(slots[4 * sid:4 * sid + 4])
                word[act] = new
                assert r["traces"] == [[[act, src, not hit]], [[src, int.from_bytes(word, "little")]], [], []]
                assert r["qid"] == flip[0] and r["rsn"] == "goal_index_conflict"
                assert r["cf"] == r["rr"] == r["mc"] == r["vo"] == 1
                assert r["out"] == "abstain" and r["ans"] is None
                assert r["nf"] == r["wf"] == 0 and r["tk"] == [[0, 0]]
                assert len(r["txt"]) == 1 and "goal-index conflict" in r["txt"][0]

        gword_counts = [len(wtr) for wtr in gwords]
        j164_gcounts = [len(tr) for tr in j164_goals]
        total_gwords = sum(gword_counts)
        total_gprobes = sum(j164_gcounts)
        assert data["goal_read_summaries"][arm] == dict(
            total_word_reads=total_gwords,
            word_reads_nonzero=total_gwords - counts["absent"],
            word_reads_all_absent=counts["absent"],
            logical_probes=total_gprobes,
            cache_hits=total_gprobes - total_gwords,
            cache_misses=total_gwords,
            cache_checks=total_gprobes,
        )
        assert total_gwords < total_gprobes
        deltas = [w - b for w, b in zip(gword_counts, j164_gcounts, strict=True)]
        up = [i for i, n in enumerate(deltas) if n > 0]
        down = [i for i, n in enumerate(deltas) if n < 0]
        assert len(up) == 0
        assert data["comparisons"][f"{arm}_goal_words_vs_j164_probes"] == dict(
            baseline_total=total_gprobes,
            packed_total=total_gwords,
            delta_total=sum(deltas),
            improvements=len(down),
            ties=deltas.count(0),
            regressions=len(up),
            max_increase=0,
            max_decrease=-min([0] + deltas),
            increase_indices=up,
            decrease_indices=down,
        )

    assert data["inverted_summary"] == dict(
        total=292,
        conflict_flagged=292,
        reason_goal_index_conflict=292,
        abstain=292,
        one_conflict_segment=292,
        zero_facts=292,
    )
    assert len(data["inverted_flipped"]) == 292
    assert data["parity_vs_j164"] == {
        f"{kind}_mismatch_{s}": 0
        for kind in ("row", "goal", "logical", "fact_word")
        for s in (158, 159)
    }

    # Size and privacy checks.
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    assert len(raw.encode("utf-8")) < pg.JSON_SIZE_LIMIT
    assert "/home/" not in raw
    assert "/run/media/" not in raw


def test_saved_packed_goals_replay_audit() -> None:
    data = json.loads(pg.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    _audit(data)

    # Tamper rejection: corrupt a goal word entry.
    tampered = copy.deepcopy(data)
    tampered["goal_word_vocab"][0][1] ^= 0xFF
    with pytest.raises(AssertionError):
        _audit(tampered)


@pytest.mark.parametrize(
    "damage",
    ["goal_setup_stats", "goal_read_summaries", "comparisons", "parity_vs_j164", "inverted_summary", "inverted_records", "inverted_flipped", "config", "gates"],
)
def test_replay_rejects_altered_fields(damage: str) -> None:
    data = json.loads(pg.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    if damage == "goal_setup_stats":
        data[damage]["id_158"]["hits_packed"] += 1
    elif damage == "goal_read_summaries":
        data[damage]["id_158"]["cache_hits"] += 1
    elif damage == "comparisons":
        data[damage]["id_158_goal_words_vs_j164_probes"]["improvements"] += 1
    elif damage == "parity_vs_j164":
        data[damage]["row_mismatch_158"] += 1
    elif damage == "inverted_summary":
        data[damage]["abstain"] -= 1
    elif damage == "inverted_records":
        data[damage][0]["nf"] += 1
    elif damage == "inverted_flipped":
        data[damage][0][2] += 1
    elif damage == "config":
        data[damage]["shuffle_seed"] += 1
    elif damage == "gates":
        data[damage].clear()
    with pytest.raises(AssertionError):
        _audit(data)
