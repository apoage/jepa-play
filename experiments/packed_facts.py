"""J164-packed-facts: Read one four-byte factual row per opaque source.

Reuses unchanged J161 live opaque (`158`, `159`) policies on all 330 cold
no-reply J107 requests against a single J156 snapshot compiled in a temporary
directory.

Intervention: replace the opaque factual table with an immutable `bytes`
payload indexed by opaque entity ID (`0..130`, including two all-absent rows
`129` and `130`). Each row is one little-endian `uint32` containing four
one-byte action slots, action `a` at bit shift `8 * a`:
  - `0..128`: destination opaque entity ID
  - `254`: withheld
  - `255`: absent

On each factual `.get((act, src), default)`, fetch the 4-byte word via a
single `struct.unpack_from("<I", payload, src_id * 4)` on the first access to
`src_id` within a request, and cache that word only for the duration of the
request. No fallback backing map or mask index is used in factual lookup.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.packed_facts \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Iterator, Mapping

from experiments import action_index as ai
from experiments import compact_store as cs
from experiments import fact_quarantine as fq
from experiments import factual_cost as fc
from experiments import goal_bits as gb
from experiments import goal_ids as gi
from experiments import live_role_guard as lrg
from experiments import opaque_goals as og
from experiments import redirect_impact as ri
from experiments import static_ids as si
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J164-packed-facts"
EXPECTED_TOTAL = gi.EXPECTED_TOTAL
JSON_SIZE_LIMIT = gi.JSON_SIZE_LIMIT
PERM_SEEDS = gi.PERM_SEEDS

MAX_ENTITY_ID = 128
ABSENT_ROW_IDS = (129, 130)
NUM_ROWS = 131
NUM_ACTIONS = 4
PAYLOAD_BYTES = NUM_ROWS * 4  # 524 bytes
TOTAL_SLOTS = NUM_ROWS * NUM_ACTIONS  # 524 slots
SLOT_WITHHELD = 254
SLOT_ABSENT = 255
ALL_ABSENT_WORD = 0xFFFFFFFF
_WORD_STRUCT = struct.Struct("<I")

DEFAULT_J107_PATH = og.DEFAULT_J107_PATH
DEFAULT_J163_PATH = ai.DEFAULT_JSON_OUT
DEFAULT_COHERENT_PATH = og.DEFAULT_COHERENT_PATH
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "packed-facts.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "packed-facts.md"


def _parse_valid_opaque_id(token: str, *, max_id: int, label: str) -> int:
    parsed = gi.parse_opaque_token(str(token))
    if parsed is None or parsed < 0 or parsed > max_id:
        raise ValueError(f"Invalid {label} opaque token: {token!r}")
    return int(parsed)


def build_packed_factual_payload(
    table: Mapping[tuple[int, str], tuple[str | None, bool]],
    *,
    num_rows: int = NUM_ROWS,
    max_entity_id: int = MAX_ENTITY_ID,
) -> tuple[bytes, dict[str, int]]:
    """Build immutable little-endian uint32-per-source factual payload bytes.

    Each row has 4 action slots (`a` at shift `8 * a`):
      - `0..max_entity_id`: destination entity ID
      - `254`: withheld
      - `255`: absent
    """
    if num_rows != max_entity_id + 1 + len(ABSENT_ROW_IDS):
        raise ValueError(
            f"Unexpected row count {num_rows} for max_entity_id={max_entity_id}"
        )
    buf = bytearray(b"\xff" * (num_rows * 4))
    seen: set[tuple[int, int]] = set()
    keys_scanned = 0
    hits_packed = 0
    withheld_packed = 0

    for (act_raw, src_raw), entry in table.items():
        keys_scanned += 1
        if isinstance(act_raw, bool) or not isinstance(act_raw, int):
            raise ValueError(f"Invalid action id type: {act_raw!r}")
        if act_raw < 0 or act_raw >= NUM_ACTIONS:
            raise ValueError(f"Action id out of range 0..3: {act_raw!r}")
        src_id = _parse_valid_opaque_id(src_raw, max_id=max_entity_id, label="source")
        if (act_raw, src_id) in seen:
            raise ValueError(f"Duplicate packed entry for ({act_raw}, {src_id})")
        seen.add((act_raw, src_id))

        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Malformed table entry for ({act_raw}, {src_raw}): {entry!r}")
        dst_raw, withheld = entry
        if not isinstance(withheld, bool):
            raise ValueError(
                f"Withheld flag must be bool for ({act_raw}, {src_raw}): {withheld!r}"
            )
        if withheld:
            if dst_raw is not None:
                raise ValueError("Withheld entries must have no destination")
            slot_val = SLOT_WITHHELD
            withheld_packed += 1
        else:
            if dst_raw is None:
                raise ValueError(f"Non-withheld entry missing dst for ({act_raw}, {src_raw})")
            slot_val = _parse_valid_opaque_id(
                dst_raw, max_id=max_entity_id, label="destination"
            )
            hits_packed += 1

        buf[src_id * 4 + act_raw] = slot_val

    payload = bytes(buf)

    # Full slot roundtrip verification across all rows (incl. absent rows 129/130).
    for row_id in range(num_rows):
        word = _WORD_STRUCT.unpack_from(payload, row_id * 4)[0]
        for act in range(NUM_ACTIONS):
            got_slot = (word >> (8 * act)) & 0xFF
            if row_id > max_entity_id:
                expected_slot = SLOT_ABSENT
            else:
                src_tok = gi.opaque_token(row_id)
                raw_entry = table.get((act, src_tok))
                if raw_entry is None:
                    expected_slot = SLOT_ABSENT
                elif raw_entry[1]:
                    expected_slot = SLOT_WITHHELD
                else:
                    expected_slot = _parse_valid_opaque_id(
                        str(raw_entry[0]), max_id=max_entity_id, label="destination"
                    )
            if got_slot != expected_slot:
                raise ValueError(
                    f"Roundtrip mismatch at row={row_id} act={act}: "
                    f"got {got_slot}, expected {expected_slot}"
                )

    stats = {
        "keys_scanned": keys_scanned,
        "hits_packed": hits_packed,
        "withheld_packed": withheld_packed,
        "absent_slots": num_rows * NUM_ACTIONS - hits_packed - withheld_packed,
        "payload_bytes": len(payload),
        "total_slots": num_rows * NUM_ACTIONS,
        "num_rows": num_rows,
    }
    return payload, stats


class PackedFactualTable(Mapping[tuple[int, str], tuple[str | None, bool]]):
    """Read-only factual table backed solely by packed 4-byte-per-source bytes."""

    __slots__ = (
        "_payload",
        "_num_rows",
        "_cache",
        "word_read_trace",
        "logical_trace",
        "cache_hits",
        "cache_misses",
    )

    def __init__(self, payload: bytes, *, num_rows: int = NUM_ROWS) -> None:
        if not isinstance(payload, bytes):
            raise TypeError("Packed payload must be immutable bytes")
        if len(payload) != num_rows * 4:
            raise ValueError(
                f"Expected {num_rows * 4} bytes for {num_rows} rows, got {len(payload)}"
            )
        self._payload = payload
        self._num_rows = num_rows
        self._cache: dict[int, int] = {}
        self.word_read_trace: list[list[Any]] = []
        self.logical_trace: list[list[Any]] = []
        self.cache_hits = 0
        self.cache_misses = 0

    def reset(self) -> None:
        self._cache = {}
        self.word_read_trace = []
        self.logical_trace = []
        self.cache_hits = 0
        self.cache_misses = 0

    def _fetch_word(self, src_id: int, src_tok: str) -> int:
        word = self._cache.get(src_id)
        if word is None:
            self.cache_misses += 1
            word = _WORD_STRUCT.unpack_from(self._payload, src_id * 4)[0]
            self._cache[src_id] = word
            self.word_read_trace.append([src_tok, word])
        else:
            self.cache_hits += 1
        return word

    def get(
        self,
        key: tuple[int, str],
        default: Any = None,
    ) -> Any:
        act, src_tok = int(key[0]), str(key[1])
        src_id = gi.parse_opaque_token(src_tok)
        if src_id is None or src_id < 0 or src_id >= self._num_rows:
            raise ValueError(f"Source token out of packed bounds: {src_tok!r}")
        word = self._fetch_word(src_id, src_tok)
        if act < 0 or act >= NUM_ACTIONS:
            self.logical_trace.append([act, src_tok, "miss", None])
            return default
        slot = (word >> (8 * act)) & 0xFF
        if slot == SLOT_ABSENT:
            self.logical_trace.append([act, src_tok, "miss", None])
            return default
        if slot == SLOT_WITHHELD:
            self.logical_trace.append([act, src_tok, "withheld", None])
            return (None, True)
        if slot <= MAX_ENTITY_ID:
            dst_tok = gi.opaque_token(slot)
            self.logical_trace.append([act, src_tok, "hit", dst_tok])
            return (dst_tok, False)
        raise ValueError(f"Invalid packed slot value {slot} at ({act}, {src_tok})")

    def __getitem__(self, key: tuple[int, str]) -> tuple[str | None, bool]:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __iter__(self) -> Iterator[tuple[int, str]]:
        for row_id in range(self._num_rows):
            word = _WORD_STRUCT.unpack_from(self._payload, row_id * 4)[0]
            src_tok = gi.opaque_token(row_id)
            for act in range(NUM_ACTIONS):
                slot = (word >> (8 * act)) & 0xFF
                if slot != SLOT_ABSENT:
                    yield (act, src_tok)

    def __len__(self) -> int:
        count = 0
        for row_id in range(self._num_rows):
            word = _WORD_STRUCT.unpack_from(self._payload, row_id * 4)[0]
            for act in range(NUM_ACTIONS):
                if ((word >> (8 * act)) & 0xFF) != SLOT_ABSENT:
                    count += 1
        return count

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        act_raw, src_raw = key
        if isinstance(act_raw, bool) or not isinstance(act_raw, int):
            return False
        if act_raw < 0 or act_raw >= NUM_ACTIONS:
            return False
        src_id = gi.parse_opaque_token(str(src_raw))
        if src_id is None or src_id < 0 or src_id >= self._num_rows:
            return False
        word = _WORD_STRUCT.unpack_from(self._payload, src_id * 4)[0]
        return ((word >> (8 * act_raw)) & 0xFF) != SLOT_ABSENT


def normalize_word_trace(
    trace: list[list[Any]],
    *,
    id_to_name: Mapping[int, str] | None = None,
    absent_tokens: Mapping[str, str] | None = None,
) -> list[list[Any]]:
    """Scorer-only normalization of `(source_key, word_uint32)` to readable source."""

    def _norm(tok: str) -> str:
        k = nav.key(tok)
        if absent_tokens and k in absent_tokens:
            return nav.key(absent_tokens[k])
        if id_to_name is not None:
            parsed = gi.parse_opaque_token(k)
            if parsed is not None and parsed in id_to_name:
                return nav.key(id_to_name[parsed])
        return k

    return [[_norm(str(src)), int(word)] for src, word in trace]


def _word_mask(word: int) -> int:
    mask = 0
    for act in range(NUM_ACTIONS):
        if ((word >> (8 * act)) & 0xFF) != SLOT_ABSENT:
            mask |= 1 << act
    return mask


def _summarize_packed_arm(
    logical_traces: list[list[list[Any]]],
    word_traces: list[list[list[Any]]],
    cache_stats: list[dict[str, int]],
) -> dict[str, Any]:
    logical = fc._summarize_factual(logical_traces)
    word_reads = sum(len(t) for t in word_traces)
    word_nonzero = sum(1 for t in word_traces for _src, w in t if w != ALL_ABSENT_WORD)
    word_all_absent = word_reads - word_nonzero
    cache_hits = sum(s["cache_hits"] for s in cache_stats)
    cache_misses = sum(s["cache_misses"] for s in cache_stats)
    return {
        "total_word_reads": word_reads,
        "word_reads_nonzero": word_nonzero,
        "word_reads_all_absent": word_all_absent,
        "logical_gets": logical["total_gets"],
        "logical_hits": logical["hits"],
        "logical_misses": logical["misses"],
        "logical_withheld": logical["withheld"],
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_checks": cache_hits + cache_misses,
    }


def _compare_per_request(
    base_counts: list[int],
    packed_counts: list[int],
) -> dict[str, Any]:
    increases = 0
    decreases = 0
    equal = 0
    max_inc = 0
    max_dec = 0
    inc_indices: list[int] = []
    dec_indices: list[int] = []
    total_base = 0
    total_packed = 0
    for i, (b, p) in enumerate(zip(base_counts, packed_counts, strict=True)):
        total_base += b
        total_packed += p
        d = p - b
        if d > 0:
            increases += 1
            inc_indices.append(i)
            if d > max_inc:
                max_inc = d
        elif d < 0:
            decreases += 1
            dec_indices.append(i)
            if -d > max_dec:
                max_dec = -d
        else:
            equal += 1
    return {
        "baseline_total": total_base,
        "packed_total": total_packed,
        "delta_total": total_packed - total_base,
        "improvements": decreases,
        "ties": equal,
        "regressions": increases,
        "max_increase": max_inc,
        "max_decrease": max_dec,
        "increase_indices": inc_indices,
        "decrease_indices": dec_indices,
    }


def _run_one_opaque_packed(
    system: Any,
    bundle: dict[str, Any],
    factual_table: PackedFactualTable,
    presence_keys: frozenset[tuple[int, str]],
    vetoed_dest_keys: frozenset[str],
    opaque_goal_map: Mapping[tuple[int, int], int],
    name_to_id: Mapping[str, int],
    spelling_map: Mapping[str, str],
    req: dict[str, Any],
    edges: dict[tuple[int, str], str],
    id_to_name: Mapping[int, str],
) -> tuple[
    dict[str, Any],
    list[list[Any]],
    list[list[Any]],
    list[list[Any]],
    dict[str, int],
    dict[str, int],
]:
    source_token = og.encode_source_token(req["source"], name_to_id)
    exemplar_token = og.encode_exemplar_token(req["exemplar"], name_to_id)
    adapter = og.AllOpaqueGoalAdapter(opaque_goal_map)
    factual_table.reset()
    ctx = dict(bundle["ctx"])
    ctx["goal_lookup_raw"] = adapter
    ctx["tombstone_table"] = factual_table

    res_raw = lrg.run_live_role_guarded_demo(
        system,
        source_token,
        exemplar_token,
        ctx,
        presence_keys=presence_keys,
        vetoed_dest_keys=vetoed_dest_keys,
        input_fn=cs._no_reply,
        plain=True,
    )
    decoded, _raw_ev = og.decode_live_result(
        res_raw,
        spelling_map,
        source_name=req["source"],
        source_token=source_token,
        exemplar_name=req["exemplar"],
        exemplar_token=exemplar_token,
    )
    sc = ri.score_case(decoded, req["expected"], edges)
    rec: dict[str, Any] = {
        "qid": req["qid"],
        "answer": decoded["answer"],
        "expected": req["expected"],
        "final_reason": decoded["final_reason"],
        "callback_asked": decoded["callback_asked"],
        "conflict_flagged": decoded["conflict_flagged"],
        "vetoed": decoded["vetoed"],
        "role_checks": decoded["role_checks"],
        "raw_reads": decoded["raw_reads"],
        "membership_checks": decoded["membership_checks"],
        "seg_texts": decoded["seg_texts"],
        "tile_keys": decoded["tile_keys"],
        **sc,
    }
    compact = fq._compact_case(rec, id_key="qid")
    goal_stats = {
        "hits": int(adapter.hits),
        "misses": int(adapter.misses),
        "opaque_returns": int(adapter.opaque_returns),
        "dest_reads": int(adapter.dest_reads),
    }
    cache_stats = {
        "cache_hits": int(factual_table.cache_hits),
        "cache_misses": int(factual_table.cache_misses),
    }
    absent_src_tok = gi.opaque_token(og.absent_source_id(name_to_id))
    absent_ex_tok = gi.opaque_token(og.absent_exemplar_id(name_to_id))
    absent_tokens = {
        absent_src_tok: nav.key(req["source"]),
        absent_ex_tok: nav.key(req["exemplar"]),
    }
    trace_names = dict(id_to_name)
    trace_names[og.absent_source_id(name_to_id)] = nav.key(req["source"])
    trace_names[og.absent_exemplar_id(name_to_id)] = nav.key(req["exemplar"])
    norm_goal = gi.normalize_trace(adapter.trace, trace_names)
    norm_logical = fc.normalize_factual_trace(
        factual_table.logical_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    norm_words = normalize_word_trace(
        factual_table.word_read_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    return compact, norm_goal, norm_logical, norm_words, goal_stats, cache_stats


def _expand_group(group: Mapping[str, Any], key: str, field: str) -> list[Any]:
    result = list(group["full"])
    for override in group[key]:
        result[override["index"]] = override[field]
    return result


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j163_path: Path = DEFAULT_J163_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j164-iso-") as tmp_str:
        tmp_dir = Path(tmp_str)
        snap_path = tmp_dir / "snapshot.json"
        snap_meta = cs.compile_snapshot(root, snap_path)

        iso_root = tmp_dir / "iso_root"
        (iso_root / "j91").mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "j91" / "navigator.npz", iso_root / "j91" / "navigator.npz")
        iso_snap = iso_root / "snapshot.json"
        shutil.copy2(snap_path, iso_snap)

        system, iso_bundle = cs.load_isolated_bundle(iso_root, iso_snap)
        ctx = iso_bundle["ctx"]
        inverse_map = ctx["inverse_map"]
        h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
            ctx["action_candidates"], inverse_map
        )
        forward_actions = sorted((int(h2l_a), int(h2l_b)))

        snap_payload = json.loads(iso_snap.read_text(encoding="utf-8"))
        raw_store, tombstone_table, _vetoed = cs.validate_snapshot_payload(
            snap_payload, inverse_map, forward_actions
        )

        reqs = cs._load_external_requests(j107_path)
        edges = gb._load_j102_edges(coherent_path, inverse_map)
        assert len(edges) == 166

        # Intervention: immutable packed 4-byte-per-source factual payload per seed.
        id_arms: dict[int, dict[str, Any]] = {}
        setup_stats: dict[str, dict[str, int]] = {}
        for seed in PERM_SEEDS:
            name_to_id, id_goal_map, id_to_name = gi.build_opaque_id_map(
                snap_payload, inverse_map, forward_actions, seed
            )
            static_table = si.build_static_opaque_table(tombstone_table, name_to_id)
            payload, p_stats = build_packed_factual_payload(static_table)
            setup_stats[f"id_{seed}"] = p_stats
            fact_table = PackedFactualTable(payload, num_rows=NUM_ROWS)
            opaque_goal_map = og.build_opaque_goal_map(id_goal_map)
            opaque_presence = og.build_opaque_presence_keys(tombstone_table, name_to_id)
            opaque_veto = og.build_opaque_vetoed_dest_keys(
                iso_bundle["vetoed_dest_keys"], name_to_id
            )
            spelling_map = og.fi.build_snapshot_spelling_map(
                raw_store, tombstone_table, name_to_id
            )
            recs: list[dict[str, Any]] = []
            gtrs: list[list[list[Any]]] = []
            ltrs: list[list[list[Any]]] = []
            wtrs: list[list[list[Any]]] = []
            gsts: list[dict[str, int]] = []
            csts: list[dict[str, int]] = []
            for req in reqs:
                rec, gtr, ltr, wtr, gst, cst = _run_one_opaque_packed(
                    system,
                    iso_bundle,
                    fact_table,
                    opaque_presence,
                    opaque_veto,
                    opaque_goal_map,
                    name_to_id,
                    spelling_map,
                    req,
                    edges,
                    id_to_name,
                )
                recs.append(rec)
                gtrs.append(gtr)
                ltrs.append(ltr)
                wtrs.append(wtr)
                gsts.append(gst)
                csts.append(cst)
            id_arms[seed] = {
                "records": recs,
                "goal_traces": gtrs,
                "logical_traces": ltrs,
                "word_traces": wtrs,
                "goal_stats": gsts,
                "cache_stats": csts,
            }

    # Verify parity and comparisons vs saved J163.
    j163_data = json.loads(j163_path.read_text(encoding="utf-8"))
    j163_goal_vocab = j163_data["goal_vocab"]
    j163_fact_vocab = j163_data["fact_vocab"]

    def _decode(vocab: list[Any], raw_trs: list[list[int]]) -> list[list[list[Any]]]:
        return [[vocab[i] for i in tr] for tr in raw_trs]

    j163_rows_158 = _expand_group(j163_data["records"], "id158_overrides", "row")
    j163_rows_159 = _expand_group(j163_data["records"], "id159_overrides", "row")
    j163_goals_158 = _decode(
        j163_goal_vocab, _expand_group(j163_data["goal_traces"], "id158_overrides", "trace")
    )
    j163_goals_159 = _decode(
        j163_goal_vocab, _expand_group(j163_data["goal_traces"], "id159_overrides", "trace")
    )
    j163_logical_full = _decode(j163_fact_vocab, j163_data["logical_traces"]["full"])
    j163_logical_158 = _decode(
        j163_fact_vocab,
        _expand_group(j163_data["logical_traces"], "id158_overrides", "trace"),
    )
    j163_logical_159 = _decode(
        j163_fact_vocab,
        _expand_group(j163_data["logical_traces"], "id159_overrides", "trace"),
    )

    parity = {
        "row_mismatch_158": sum(
            a != b for a, b in zip(id_arms[158]["records"], j163_rows_158, strict=True)
        ),
        "row_mismatch_159": sum(
            a != b for a, b in zip(id_arms[159]["records"], j163_rows_159, strict=True)
        ),
        "goal_mismatch_158": sum(
            a != b for a, b in zip(id_arms[158]["goal_traces"], j163_goals_158, strict=True)
        ),
        "goal_mismatch_159": sum(
            a != b for a, b in zip(id_arms[159]["goal_traces"], j163_goals_159, strict=True)
        ),
        "logical_mismatch_158": sum(
            a != b
            for a, b in zip(id_arms[158]["logical_traces"], j163_logical_158, strict=True)
        ),
        "logical_mismatch_159": sum(
            a != b
            for a, b in zip(id_arms[159]["logical_traces"], j163_logical_159, strict=True)
        ),
    }

    full_counts = [len(tr) for tr in j163_logical_full]
    j163_counts = {
        158: [
            len(itr) + len(btr)
            for itr, btr in zip(
                j163_data["index_traces"]["id_158"],
                j163_data["backing_traces"]["id_158"],
                strict=True,
            )
        ],
        159: [
            len(itr) + len(btr)
            for itr, btr in zip(
                j163_data["index_traces"]["id_159"],
                j163_data["backing_traces"]["id_159"],
                strict=True,
            )
        ],
    }

    goal_summaries = {
        "id_158": og._summarize_opaque(id_arms[158]["records"], id_arms[158]["goal_stats"]),
        "id_159": og._summarize_opaque(id_arms[159]["records"], id_arms[159]["goal_stats"]),
    }
    packed_summaries = {
        f"id_{seed}": _summarize_packed_arm(
            id_arms[seed]["logical_traces"],
            id_arms[seed]["word_traces"],
            id_arms[seed]["cache_stats"],
        )
        for seed in PERM_SEEDS
    }
    comparisons = {
        f"id_{seed}_vs_full": _compare_per_request(
            full_counts, [len(tr) for tr in id_arms[seed]["word_traces"]]
        )
        for seed in PERM_SEEDS
    }
    comparisons.update(
        {
            f"id_{seed}_vs_j163": _compare_per_request(
                j163_counts[seed], [len(tr) for tr in id_arms[seed]["word_traces"]]
            )
            for seed in PERM_SEEDS
        }
    )

    two_step_158 = sum(
        1 for r in id_arms[158]["records"] if r["nf"] == 2 and r["out"] == "correct"
    )
    two_step_159 = sum(
        1 for r in id_arms[159]["records"] if r["nf"] == 2 and r["out"] == "correct"
    )
    one_check_ok = all(
        r["rr"] == r["mc"] == len(tr)
        for r, tr in zip(id_arms[158]["records"], id_arms[158]["goal_traces"])
    ) and all(
        r["rr"] == r["mc"] == len(tr)
        for r, tr in zip(id_arms[159]["records"], id_arms[159]["goal_traces"])
    )

    gates = {
        "exact_coverage_330": (
            len(id_arms[158]["records"]) == len(id_arms[159]["records"]) == EXPECTED_TOTAL
        ),
        "j163_row_parity": (
            parity["row_mismatch_158"] == 0 and parity["row_mismatch_159"] == 0
        ),
        "j163_goal_trace_parity": (
            parity["goal_mismatch_158"] == 0 and parity["goal_mismatch_159"] == 0
        ),
        "j163_logical_factual_trace_parity": (
            parity["logical_mismatch_158"] == 0 and parity["logical_mismatch_159"] == 0
        ),
        "correct_130_and_29_two_step": (
            goal_summaries["id_158"]["correct"] == 130
            and goal_summaries["id_159"]["correct"] == 130
            and two_step_158 == 29
            and two_step_159 == 29
        ),
        "zero_wrong_answers_and_facts": all(
            s["wrong"] == 0 and s["wrong_facts"] == 0 for s in goal_summaries.values()
        ),
        "visuals_complete": all(s["visuals_ok"] for s in goal_summaries.values()),
        "one_membership_check_per_goal_read": one_check_ok,
        "payload_524_bytes_per_seed": all(
            s["payload_bytes"] == PAYLOAD_BYTES for s in setup_stats.values()
        ),
        "exact_524_slots_per_seed": all(
            s["total_slots"] == TOTAL_SLOTS for s in setup_stats.values()
        ),
        "both_opaque_arms_strictly_fewer_word_reads_than_j163": all(
            comparisons[f"id_{seed}_vs_j163"]["delta_total"] < 0 for seed in PERM_SEEDS
        ),
        "no_request_exceeds_j163": all(
            comparisons[f"id_{seed}_vs_j163"]["regressions"] == 0 for seed in PERM_SEEDS
        ),
        "no_request_exceeds_full": all(
            comparisons[f"id_{seed}_vs_full"]["regressions"] == 0 for seed in PERM_SEEDS
        ),
    }
    all_pass = all(gates.values())

    # Intern traces for compact replayable JSON under 800 KB.
    goal_vocab: list[list[Any]] = []
    goal_idx: dict[tuple[int, str, bool], int] = {}

    def _intern_goal(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for act, key, hit in tr:
            tup = (int(act), str(key), bool(hit))
            idx = goal_idx.get(tup)
            if idx is None:
                idx = len(goal_vocab)
                goal_idx[tup] = idx
                goal_vocab.append([tup[0], tup[1], tup[2]])
            out.append(idx)
        return out

    fact_vocab: list[list[Any]] = []
    fact_idx: dict[tuple[int, str, str, str | None], int] = {}

    def _intern_fact(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for act, src, status, dst in tr:
            tup = (int(act), str(src), str(status), None if dst is None else str(dst))
            idx = fact_idx.get(tup)
            if idx is None:
                idx = len(fact_vocab)
                fact_idx[tup] = idx
                fact_vocab.append([tup[0], tup[1], tup[2], tup[3]])
            out.append(idx)
        return out

    word_vocab: list[list[Any]] = []
    word_idx: dict[tuple[str, int], int] = {}

    def _intern_word(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for src, word in tr:
            tup = (str(src), int(word))
            idx = word_idx.get(tup)
            if idx is None:
                idx = len(word_vocab)
                word_idx[tup] = idx
                word_vocab.append([tup[0], tup[1]])
            out.append(idx)
        return out

    g_158_i = [_intern_goal(t) for t in id_arms[158]["goal_traces"]]
    g_159_i = [_intern_goal(t) for t in id_arms[159]["goal_traces"]]
    l_158_i = [_intern_fact(t) for t in id_arms[158]["logical_traces"]]
    l_159_i = [_intern_fact(t) for t in id_arms[159]["logical_traces"]]
    w_158_i = [_intern_word(t) for t in id_arms[158]["word_traces"]]
    w_159_i = [_intern_word(t) for t in id_arms[159]["word_traces"]]

    report = {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "perm_seeds": list(PERM_SEEDS),
            "query_mode": "cold_no_reply",
            "snapshot_bytes": snap_meta["bytes"],
            "snapshot_sha256": snap_meta["sha256"],
            "payload_encoding": "little_endian_uint32_4x8bit_slots",
            "slot_withheld": SLOT_WITHHELD,
            "slot_absent": SLOT_ABSENT,
            "absent_row_ids": list(ABSENT_ROW_IDS),
        },
        "setup_stats": setup_stats,
        "goal_summaries": goal_summaries,
        "packed_summaries": packed_summaries,
        "comparisons": comparisons,
        "parity_vs_j163": parity,
        "gates": gates,
        "all_pass": all_pass,
        "goal_vocab": goal_vocab,
        "fact_vocab": fact_vocab,
        "word_vocab": word_vocab,
        "records": {
            "id_158": id_arms[158]["records"],
            "id159_overrides": [
                {"index": i, "row": id_arms[159]["records"][i]}
                for i in range(EXPECTED_TOTAL)
                if id_arms[159]["records"][i] != id_arms[158]["records"][i]
            ],
        },
        "goal_traces": {
            "id_158": g_158_i,
            "id159_overrides": [
                {"index": i, "trace": g_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if g_159_i[i] != g_158_i[i]
            ],
        },
        "logical_traces": {
            "id_158": l_158_i,
            "id159_overrides": [
                {"index": i, "trace": l_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if l_159_i[i] != l_158_i[i]
            ],
        },
        "word_traces": {
            "id_158": w_158_i,
            "id159_overrides": [
                {"index": i, "trace": w_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if w_159_i[i] != w_158_i[i]
            ],
        },
    }

    raw_report = json.dumps(report, separators=(",", ":"), ensure_ascii=True)
    if len(raw_report.encode("utf-8")) > JSON_SIZE_LIMIT:
        raise RuntimeError(
            f"Results JSON exceeds {JSON_SIZE_LIMIT} bytes: {len(raw_report)}"
        )
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(raw_report + "\n", encoding="utf-8")

    md_lines = [
        f"# {EXPERIMENT}",
        "",
        "Replaces the opaque factual table with an immutable 524-byte payload",
        "(`131` rows x `4` bytes, little-endian `uint32` per opaque entity ID,",
        "including two all-absent rows `129` and `130`). Action `a` is stored at",
        "bit shift `8 * a` (`0..128` destination ID, `254` withheld, `255` absent).",
        "Fetches one word via `struct.unpack_from` on first source access per",
        "request and caches that word only within the request.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Factual payload size (factual table only, not total system size): **{PAYLOAD_BYTES}** bytes / **{TOTAL_SLOTS}** slots per seed",
        f"- ID-158 word reads: **{packed_summaries['id_158']['total_word_reads']}** (nonzero {packed_summaries['id_158']['word_reads_nonzero']}, all-absent {packed_summaries['id_158']['word_reads_all_absent']})",
        f"- ID-159 word reads: **{packed_summaries['id_159']['total_word_reads']}** (nonzero {packed_summaries['id_159']['word_reads_nonzero']}, all-absent {packed_summaries['id_159']['word_reads_all_absent']})",
        f"- vs J163 (index+backing): ID-158 delta **{comparisons['id_158_vs_j163']['delta_total']}** (imp {comparisons['id_158_vs_j163']['improvements']} / tie {comparisons['id_158_vs_j163']['ties']} / reg {comparisons['id_158_vs_j163']['regressions']}); ID-159 delta **{comparisons['id_159_vs_j163']['delta_total']}** (imp {comparisons['id_159_vs_j163']['improvements']} / tie {comparisons['id_159_vs_j163']['ties']} / reg {comparisons['id_159_vs_j163']['regressions']})",
        f"- vs ordinary `full` baseline: ID-158 delta **{comparisons['id_158_vs_full']['delta_total']}** (imp {comparisons['id_158_vs_full']['improvements']} / tie {comparisons['id_158_vs_full']['ties']} / reg {comparisons['id_158_vs_full']['regressions']}); ID-159 delta **{comparisons['id_159_vs_full']['delta_total']}** (imp {comparisons['id_159_vs_full']['improvements']} / tie {comparisons['id_159_vs_full']['ties']} / reg {comparisons['id_159_vs_full']['regressions']})",
        f"- Cache checks (separate): ID-158 {packed_summaries['id_158']['cache_checks']} (hits {packed_summaries['id_158']['cache_hits']}, misses {packed_summaries['id_158']['cache_misses']}), ID-159 {packed_summaries['id_159']['cache_checks']} (hits {packed_summaries['id_159']['cache_hits']}, misses {packed_summaries['id_159']['cache_misses']})",
        f"- Setup (separate): ID-158 scanned {setup_stats['id_158']['keys_scanned']} keys ({setup_stats['id_158']['hits_packed']} hits, {setup_stats['id_158']['withheld_packed']} withheld, {setup_stats['id_158']['absent_slots']} absent slots); ID-159 scanned {setup_stats['id_159']['keys_scanned']} keys ({setup_stats['id_159']['hits_packed']} hits, {setup_stats['id_159']['withheld_packed']} withheld, {setup_stats['id_159']['absent_slots']} absent slots)",
        f"- Goal reads (separate): ID-158 **{goal_summaries['id_158']['raw_reads']}**, ID-159 **{goal_summaries['id_159']['raw_reads']}**",
        f"- J163 parity mismatches (row/goal/logical): ID-158 {parity['row_mismatch_158']}/{parity['goal_mismatch_158']}/{parity['logical_mismatch_158']}, ID-159 {parity['row_mismatch_159']}/{parity['goal_mismatch_159']}/{parity['logical_mismatch_159']}",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "## Disclosures",
        "",
        "- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.",
        "- Four-byte factual payload size only, not total system size.",
        "- Counts API word reads only; no hardware cache, latency, or bandwidth claims.",
        "- Temporary snapshot only; `.data` opened read-only.",
    ]
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_root)
    print(
        json.dumps(
            {
                "experiment": report["experiment"],
                "all_pass": report["all_pass"],
                "setup_stats": report["setup_stats"],
                "packed_summaries": report["packed_summaries"],
                "comparisons": {
                    k: {
                        fk: fv
                        for fk, fv in v.items()
                        if fk not in ("increase_indices", "decrease_indices")
                    }
                    for k, v in report["comparisons"].items()
                },
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
