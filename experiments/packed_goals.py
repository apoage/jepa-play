"""J165-packed-goals: Pack raw goal lookups independently of factual access.

Reuses J164 packed factual table (`131 x 4` bytes per opaque source), opaque
role veto, and independent factual presence keys unchanged on all 330 cold
no-reply J107 requests against a single J156 snapshot compiled in a temporary
directory.

Intervention: replace only the external raw goal adapter with a separate
immutable 524-byte `bytes` payload built from the real opaque raw goal map
(including withheld links). Each row is one little-endian `uint32` containing
four one-byte action slots, action `a` at bit shift `8 * a`:
  - `0..128`: destination opaque entity ID
  - `255`: absent (no `254` allowed in goal payload)
Two absent rows: `129` (missing source) and `130` (missing exemplar).

On each goal call `(action, entity)`, fetch the 4-byte word via a single
`struct.unpack_from("<I", payload, src_id * 4)` on the first access to
`src_id` within a request, and cache that word only for the duration of the
request. No fallback goal map is used.

Retains the seed-158 post-packing inverted-slot negative control across all
292 eligible requests (leaving factual presence unchanged).

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.packed_goals \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping

from experiments import compact_store as cs
from experiments import fact_quarantine as fq
from experiments import factual_cost as fc
from experiments import goal_bits as gb
from experiments import goal_ids as gi
from experiments import live_role_guard as lrg
from experiments import opaque_goals as og
from experiments import packed_facts as pf
from experiments import redirect_impact as ri
from experiments import static_ids as si
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J165-packed-goals"
EXPECTED_TOTAL = gi.EXPECTED_TOTAL
EXPECTED_INVERTED = 292
JSON_SIZE_LIMIT = gi.JSON_SIZE_LIMIT
PERM_SEEDS = gi.PERM_SEEDS

MAX_ENTITY_ID = pf.MAX_ENTITY_ID
ABSENT_ROW_IDS = pf.ABSENT_ROW_IDS
NUM_ROWS = pf.NUM_ROWS
NUM_ACTIONS = pf.NUM_ACTIONS
PAYLOAD_BYTES = pf.PAYLOAD_BYTES  # 524 bytes
TOTAL_SLOTS = pf.TOTAL_SLOTS  # 524 slots
SLOT_WITHHELD = pf.SLOT_WITHHELD  # 254 (forbidden in goal payload)
SLOT_ABSENT = pf.SLOT_ABSENT  # 255
ALL_ABSENT_WORD = pf.ALL_ABSENT_WORD
_WORD_STRUCT = struct.Struct("<I")

DEFAULT_J107_PATH = og.DEFAULT_J107_PATH
DEFAULT_J164_PATH = pf.DEFAULT_JSON_OUT
DEFAULT_COHERENT_PATH = og.DEFAULT_COHERENT_PATH
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "packed-goals.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "packed-goals.md"


def build_packed_goal_payload(
    id_goal_map: Mapping[tuple[int, int], int],
    *,
    num_rows: int = NUM_ROWS,
    max_entity_id: int = MAX_ENTITY_ID,
) -> tuple[bytes, dict[str, int]]:
    """Build immutable little-endian uint32-per-source raw goal payload bytes.

    Each row has 4 action slots (`a` at shift `8 * a`):
      - `0..max_entity_id`: destination opaque entity ID
      - `255`: absent (`254` is forbidden in raw goal payload)
    """
    if num_rows != max_entity_id + 1 + len(ABSENT_ROW_IDS):
        raise ValueError(
            f"Unexpected row count {num_rows} for max_entity_id={max_entity_id}"
        )
    buf = bytearray(b"\xff" * (num_rows * 4))
    seen: set[tuple[int, int]] = set()
    keys_scanned = 0
    hits_packed = 0

    for (act_raw, src_raw), dst_raw in id_goal_map.items():
        keys_scanned += 1
        if isinstance(act_raw, bool) or not isinstance(act_raw, int):
            raise ValueError(f"Invalid action id type: {act_raw!r}")
        if act_raw < 0 or act_raw >= NUM_ACTIONS:
            raise ValueError(f"Action id out of range 0..3: {act_raw!r}")
        if isinstance(src_raw, bool) or not isinstance(src_raw, int):
            raise ValueError(f"Invalid source id type: {src_raw!r}")
        if src_raw < 0 or src_raw > max_entity_id:
            raise ValueError(f"Source id out of range 0..{max_entity_id}: {src_raw!r}")
        if isinstance(dst_raw, bool) or not isinstance(dst_raw, int):
            raise ValueError(f"Invalid destination id type: {dst_raw!r}")
        if dst_raw == SLOT_WITHHELD:
            raise ValueError(f"Withheld sentinel 254 forbidden in goal payload at ({act_raw}, {src_raw})")
        if dst_raw < 0 or dst_raw > max_entity_id:
            raise ValueError(f"Destination id out of range 0..{max_entity_id}: {dst_raw!r}")
        if (act_raw, src_raw) in seen:
            raise ValueError(f"Duplicate packed goal entry for ({act_raw}, {src_raw})")
        seen.add((act_raw, src_raw))

        buf[src_raw * 4 + act_raw] = dst_raw
        hits_packed += 1

    payload = bytes(buf)

    # Full slot validation and roundtrip verification across all rows (incl. 129/130).
    for row_id in range(num_rows):
        word = _WORD_STRUCT.unpack_from(payload, row_id * 4)[0]
        for act in range(NUM_ACTIONS):
            got_slot = (word >> (8 * act)) & 0xFF
            if got_slot == SLOT_WITHHELD:
                raise ValueError(f"Forbidden slot 254 at row={row_id} act={act}")
            if row_id > max_entity_id:
                expected_slot = SLOT_ABSENT
            else:
                expected = id_goal_map.get((act, row_id))
                expected_slot = SLOT_ABSENT if expected is None else int(expected)
            if got_slot != expected_slot:
                raise ValueError(
                    f"Roundtrip mismatch at row={row_id} act={act}: "
                    f"got {got_slot}, expected {expected_slot}"
                )

    stats = {
        "keys_scanned": keys_scanned,
        "hits_packed": hits_packed,
        "absent_slots": num_rows * NUM_ACTIONS - hits_packed,
        "payload_bytes": len(payload),
        "total_slots": num_rows * NUM_ACTIONS,
        "num_rows": num_rows,
    }
    return payload, stats


def flip_packed_goal_slot(
    payload: bytes,
    src_id: int,
    action: int,
    *,
    num_rows: int = NUM_ROWS,
    max_entity_id: int = MAX_ENTITY_ID,
) -> tuple[bytes, int, int]:
    """Flip one slot in an already-packed goal payload (negative control only).

    Hit (`0..max_entity_id`) -> `255` (absent); absent (`255`) -> `0` (valid ID).
    Returns `(flipped_payload, old_slot, new_slot)`.
    """
    if not isinstance(payload, bytes) or len(payload) != num_rows * 4:
        raise ValueError(f"Expected immutable {num_rows * 4}-byte goal payload")
    if isinstance(src_id, bool) or not isinstance(src_id, int) or not (0 <= src_id < num_rows):
        raise ValueError(f"Source id out of range 0..{num_rows - 1}: {src_id!r}")
    if isinstance(action, bool) or not isinstance(action, int) or not (0 <= action < NUM_ACTIONS):
        raise ValueError(f"Action id out of range 0..{NUM_ACTIONS - 1}: {action!r}")
    buf = bytearray(payload)
    idx = src_id * 4 + action
    old_slot = buf[idx]
    if old_slot == SLOT_ABSENT:
        new_slot = 0
    elif 0 <= old_slot <= max_entity_id:
        new_slot = SLOT_ABSENT
    else:
        raise ValueError(f"Invalid goal slot {old_slot} at row={src_id} act={action}")
    buf[idx] = new_slot
    return bytes(buf), old_slot, new_slot


class PackedGoalAdapter:
    """External raw goal adapter backed solely by packed 4-byte-per-source bytes.

    Holds NO goal map, NO name dictionary, NO exemplar spelling, NO gold,
    NO query IDs, NO fixture, and NO fallback lookup callable.
    """

    __slots__ = (
        "_payload",
        "_num_rows",
        "_cache",
        "trace",
        "raw_first_probe",
        "word_read_trace",
        "hits",
        "misses",
        "opaque_returns",
        "dest_reads",
        "cache_hits",
        "cache_misses",
    )

    def __init__(self, payload: bytes, *, num_rows: int = NUM_ROWS) -> None:
        if not isinstance(payload, bytes):
            raise TypeError("Packed goal payload must be immutable bytes")
        if len(payload) != num_rows * 4:
            raise ValueError(
                f"Expected {num_rows * 4} bytes for {num_rows} rows, got {len(payload)}"
            )
        self._payload = payload
        self._num_rows = num_rows
        self._cache: dict[int, int] = {}
        self.trace: list[list[Any]] = []
        self.raw_first_probe: tuple[int, int, bool] | None = None
        self.word_read_trace: list[list[Any]] = []
        self.hits = 0
        self.misses = 0
        self.opaque_returns = 0
        self.dest_reads = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def reset(self) -> None:
        self._cache = {}
        self.trace = []
        self.raw_first_probe = None
        self.word_read_trace = []
        self.hits = 0
        self.misses = 0
        self.opaque_returns = 0
        self.dest_reads = 0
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

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        ent_k = nav.key(entity)
        src_id = gi.parse_opaque_token(ent_k)
        if src_id is None or src_id < 0 or src_id >= self._num_rows:
            raise ValueError(f"Goal source token out of packed bounds: {ent_k!r}")
        word = self._fetch_word(src_id, ent_k)
        if act < 0 or act >= NUM_ACTIONS:
            slot = SLOT_ABSENT
        else:
            slot = (word >> (8 * act)) & 0xFF
        if slot == SLOT_WITHHELD:
            raise ValueError(f"Forbidden goal slot 254 at ({act}, {ent_k})")
        if slot != SLOT_ABSENT and slot > MAX_ENTITY_ID:
            raise ValueError(f"Invalid goal slot {slot} at ({act}, {ent_k})")
        hit = slot != SLOT_ABSENT
        self.trace.append([act, ent_k, hit])
        if self.raw_first_probe is None:
            self.raw_first_probe = (act, src_id, hit)
        if not hit:
            self.misses += 1
            return None
        self.hits += 1
        self.opaque_returns += 1
        return gi.opaque_token(slot)


def _summarize_goal_reads(
    goal_traces: list[list[list[Any]]],
    goal_word_traces: list[list[list[Any]]],
    goal_cache_stats: list[dict[str, int]],
) -> dict[str, Any]:
    word_reads = sum(len(t) for t in goal_word_traces)
    word_nonzero = sum(
        1 for t in goal_word_traces for _src, w in t if w != ALL_ABSENT_WORD
    )
    word_all_absent = word_reads - word_nonzero
    logical_probes = sum(len(t) for t in goal_traces)
    cache_hits = sum(s["cache_hits"] for s in goal_cache_stats)
    cache_misses = sum(s["cache_misses"] for s in goal_cache_stats)
    return {
        "total_word_reads": word_reads,
        "word_reads_nonzero": word_nonzero,
        "word_reads_all_absent": word_all_absent,
        "logical_probes": logical_probes,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_checks": cache_hits + cache_misses,
    }


def _run_one_packed(
    system: Any,
    bundle: dict[str, Any],
    factual_table: pf.PackedFactualTable,
    goal_adapter: PackedGoalAdapter,
    presence_keys: frozenset[tuple[int, str]],
    vetoed_dest_keys: frozenset[str],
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
    list[list[Any]],
    dict[str, int],
    dict[str, int],
    dict[str, int],
    tuple[int, int, bool] | None,
]:
    source_token = og.encode_source_token(req["source"], name_to_id)
    exemplar_token = og.encode_exemplar_token(req["exemplar"], name_to_id)
    factual_table.reset()
    goal_adapter.reset()
    ctx = dict(bundle["ctx"])
    ctx["goal_lookup_raw"] = goal_adapter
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
        "hits": int(goal_adapter.hits),
        "misses": int(goal_adapter.misses),
        "opaque_returns": int(goal_adapter.opaque_returns),
        "dest_reads": int(goal_adapter.dest_reads),
    }
    goal_cache_stats = {
        "cache_hits": int(goal_adapter.cache_hits),
        "cache_misses": int(goal_adapter.cache_misses),
    }
    fact_cache_stats = {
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
    norm_goal = gi.normalize_trace(goal_adapter.trace, trace_names)
    norm_goal_words = pf.normalize_word_trace(
        goal_adapter.word_read_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    norm_logical = fc.normalize_factual_trace(
        factual_table.logical_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    norm_fact_words = pf.normalize_word_trace(
        factual_table.word_read_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    return (
        compact,
        norm_goal,
        norm_goal_words,
        norm_logical,
        norm_fact_words,
        goal_stats,
        goal_cache_stats,
        fact_cache_stats,
        goal_adapter.raw_first_probe,
    )


def _expand_pair(group: Mapping[str, Any], base_key: str, ov_key: str, field: str) -> list[Any]:
    result = list(group[base_key])
    for override in group[ov_key]:
        result[override["index"]] = override[field]
    return result


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j164_path: Path = DEFAULT_J164_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j165-iso-") as tmp_str:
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

        id_arms: dict[int, dict[str, Any]] = {}
        goal_setup_stats: dict[str, dict[str, int]] = {}
        fact_setup_stats: dict[str, dict[str, int]] = {}
        arm158_ctx: dict[str, Any] = {}

        for seed in PERM_SEEDS:
            name_to_id, id_goal_map, id_to_name = gi.build_opaque_id_map(
                snap_payload, inverse_map, forward_actions, seed
            )
            static_table = si.build_static_opaque_table(tombstone_table, name_to_id)
            fact_payload, f_stats = pf.build_packed_factual_payload(static_table)
            fact_setup_stats[f"id_{seed}"] = f_stats
            fact_table = pf.PackedFactualTable(fact_payload, num_rows=NUM_ROWS)

            opaque_goal_map = og.build_opaque_goal_map(id_goal_map)
            goal_payload, g_stats = build_packed_goal_payload(opaque_goal_map)
            goal_setup_stats[f"id_{seed}"] = g_stats
            goal_adapter = PackedGoalAdapter(goal_payload, num_rows=NUM_ROWS)

            opaque_presence = og.build_opaque_presence_keys(tombstone_table, name_to_id)
            opaque_veto = og.build_opaque_vetoed_dest_keys(
                iso_bundle["vetoed_dest_keys"], name_to_id
            )
            spelling_map = og.fi.build_snapshot_spelling_map(
                raw_store, tombstone_table, name_to_id
            )

            recs: list[dict[str, Any]] = []
            gtrs: list[list[list[Any]]] = []
            gwtrs: list[list[list[Any]]] = []
            ltrs: list[list[list[Any]]] = []
            fwtrs: list[list[list[Any]]] = []
            gsts: list[dict[str, int]] = []
            gcsts: list[dict[str, int]] = []
            fcsts: list[dict[str, int]] = []
            first_probes: list[tuple[int, int, bool] | None] = []

            for req in reqs:
                rec, gtr, gwtr, ltr, fwtr, gst, gcst, fcst, fp = _run_one_packed(
                    system,
                    iso_bundle,
                    fact_table,
                    goal_adapter,
                    opaque_presence,
                    opaque_veto,
                    name_to_id,
                    spelling_map,
                    req,
                    edges,
                    id_to_name,
                )
                recs.append(rec)
                gtrs.append(gtr)
                gwtrs.append(gwtr)
                ltrs.append(ltr)
                fwtrs.append(fwtr)
                gsts.append(gst)
                gcsts.append(gcst)
                fcsts.append(fcst)
                first_probes.append(fp)

            id_arms[seed] = {
                "records": recs,
                "goal_traces": gtrs,
                "goal_word_traces": gwtrs,
                "logical_traces": ltrs,
                "fact_word_traces": fwtrs,
                "goal_stats": gsts,
                "goal_cache_stats": gcsts,
                "fact_cache_stats": fcsts,
                "first_probes": first_probes,
            }
            if seed == 158:
                arm158_ctx = {
                    "fact_table": fact_table,
                    "goal_payload": goal_payload,
                    "opaque_presence": opaque_presence,
                    "opaque_veto": opaque_veto,
                    "name_to_id": name_to_id,
                    "spelling_map": spelling_map,
                    "id_to_name": id_to_name,
                }

        # Negative control: seed 158, flip first actually probed opaque goal slot
        # after packing, leaving factual presence unchanged.
        inv_records: list[dict[str, Any]] = []
        inv_flipped: list[list[Any]] = []
        for req, fp in zip(reqs, id_arms[158]["first_probes"], strict=True):
            if fp is None:
                continue
            first_act, first_src_id, first_hit = fp
            flipped_payload, old_slot, new_slot = flip_packed_goal_slot(
                arm158_ctx["goal_payload"], first_src_id, first_act
            )
            flipped_adapter = PackedGoalAdapter(flipped_payload, num_rows=NUM_ROWS)
            rec, _gtr, _gwtr, _ltr, _fwtr, _gst, _gcst, _fcst, _fp = _run_one_packed(
                system,
                iso_bundle,
                arm158_ctx["fact_table"],
                flipped_adapter,
                arm158_ctx["opaque_presence"],
                arm158_ctx["opaque_veto"],
                arm158_ctx["name_to_id"],
                arm158_ctx["spelling_map"],
                req,
                edges,
                arm158_ctx["id_to_name"],
            )
            if _fp != (first_act, first_src_id, not first_hit) or len(_gtr) != 1 or _ltr or _fwtr:
                raise RuntimeError("Unexpected inverted control trace")
            rec["traces"] = [_gtr, _gwtr, _ltr, _fwtr]
            inv_records.append(rec)
            inv_flipped.append(
                [req["qid"], int(first_act), int(first_src_id), bool(first_hit), int(old_slot), int(new_slot)]
            )

    # Verify parity and comparisons vs saved J164.
    j164_data = json.loads(j164_path.read_text(encoding="utf-8"))
    j164_goal_vocab = j164_data["goal_vocab"]
    j164_fact_vocab = j164_data["fact_vocab"]
    j164_word_vocab = j164_data["word_vocab"]

    def _decode(vocab: list[Any], raw_trs: list[list[int]]) -> list[list[list[Any]]]:
        return [[vocab[i] for i in tr] for tr in raw_trs]

    j164_rows_158 = j164_data["records"]["id_158"]
    j164_rows_159 = _expand_pair(j164_data["records"], "id_158", "id159_overrides", "row")
    j164_goals_158 = _decode(j164_goal_vocab, j164_data["goal_traces"]["id_158"])
    j164_goals_159 = _decode(
        j164_goal_vocab,
        _expand_pair(j164_data["goal_traces"], "id_158", "id159_overrides", "trace"),
    )
    j164_logical_158 = _decode(j164_fact_vocab, j164_data["logical_traces"]["id_158"])
    j164_logical_159 = _decode(
        j164_fact_vocab,
        _expand_pair(j164_data["logical_traces"], "id_158", "id159_overrides", "trace"),
    )
    j164_fwords_158 = _decode(j164_word_vocab, j164_data["word_traces"]["id_158"])
    j164_fwords_159 = _decode(
        j164_word_vocab,
        _expand_pair(j164_data["word_traces"], "id_158", "id159_overrides", "trace"),
    )

    parity = {
        "row_mismatch_158": sum(
            a != b for a, b in zip(id_arms[158]["records"], j164_rows_158, strict=True)
        ),
        "row_mismatch_159": sum(
            a != b for a, b in zip(id_arms[159]["records"], j164_rows_159, strict=True)
        ),
        "goal_mismatch_158": sum(
            a != b for a, b in zip(id_arms[158]["goal_traces"], j164_goals_158, strict=True)
        ),
        "goal_mismatch_159": sum(
            a != b for a, b in zip(id_arms[159]["goal_traces"], j164_goals_159, strict=True)
        ),
        "logical_mismatch_158": sum(
            a != b
            for a, b in zip(id_arms[158]["logical_traces"], j164_logical_158, strict=True)
        ),
        "logical_mismatch_159": sum(
            a != b
            for a, b in zip(id_arms[159]["logical_traces"], j164_logical_159, strict=True)
        ),
        "fact_word_mismatch_158": sum(
            a != b
            for a, b in zip(id_arms[158]["fact_word_traces"], j164_fwords_158, strict=True)
        ),
        "fact_word_mismatch_159": sum(
            a != b
            for a, b in zip(id_arms[159]["fact_word_traces"], j164_fwords_159, strict=True)
        ),
    }

    j164_goal_counts = {
        158: [len(tr) for tr in j164_goals_158],
        159: [len(tr) for tr in j164_goals_159],
    }

    goal_summaries = {
        "id_158": og._summarize_opaque(id_arms[158]["records"], id_arms[158]["goal_stats"]),
        "id_159": og._summarize_opaque(id_arms[159]["records"], id_arms[159]["goal_stats"]),
    }
    goal_read_summaries = {
        f"id_{seed}": _summarize_goal_reads(
            id_arms[seed]["goal_traces"],
            id_arms[seed]["goal_word_traces"],
            id_arms[seed]["goal_cache_stats"],
        )
        for seed in PERM_SEEDS
    }
    fact_summaries = {
        f"id_{seed}": pf._summarize_packed_arm(
            id_arms[seed]["logical_traces"],
            id_arms[seed]["fact_word_traces"],
            id_arms[seed]["fact_cache_stats"],
        )
        for seed in PERM_SEEDS
    }
    comparisons = {
        f"id_{seed}_goal_words_vs_j164_probes": pf._compare_per_request(
            j164_goal_counts[seed], [len(tr) for tr in id_arms[seed]["goal_word_traces"]]
        )
        for seed in PERM_SEEDS
    }

    inverted_summary = {
        "total": len(inv_records),
        "conflict_flagged": sum(1 for r in inv_records if r["cf"] == 1),
        "reason_goal_index_conflict": sum(
            1 for r in inv_records if r["rsn"] == "goal_index_conflict"
        ),
        "abstain": sum(1 for r in inv_records if r["out"] == "abstain"),
        "one_conflict_segment": sum(1 for r in inv_records if len(r["txt"]) == 1),
        "zero_facts": sum(1 for r in inv_records if r["nf"] == 0),
    }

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
        "j164_row_parity": (
            parity["row_mismatch_158"] == 0 and parity["row_mismatch_159"] == 0
        ),
        "j164_goal_trace_parity": (
            parity["goal_mismatch_158"] == 0 and parity["goal_mismatch_159"] == 0
        ),
        "j164_logical_factual_trace_parity": (
            parity["logical_mismatch_158"] == 0 and parity["logical_mismatch_159"] == 0
        ),
        "factual_word_reads_unchanged": (
            parity["fact_word_mismatch_158"] == 0 and parity["fact_word_mismatch_159"] == 0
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
        "goal_payload_524_bytes_exact_slots": all(
            s["payload_bytes"] == PAYLOAD_BYTES and s["total_slots"] == TOTAL_SLOTS
            for s in goal_setup_stats.values()
        ),
        "both_arms_strictly_fewer_goal_word_reads_than_j164": all(
            comparisons[f"id_{seed}_goal_words_vs_j164_probes"]["delta_total"] < 0
            for seed in PERM_SEEDS
        ),
        "no_per_request_goal_regression": all(
            comparisons[f"id_{seed}_goal_words_vs_j164_probes"]["regressions"] == 0
            for seed in PERM_SEEDS
        ),
        "all_292_inverted_controls_conflict_abstain_one_seg_zero_facts": (
            inverted_summary["total"] == EXPECTED_INVERTED
            and inverted_summary["conflict_flagged"] == EXPECTED_INVERTED
            and inverted_summary["reason_goal_index_conflict"] == EXPECTED_INVERTED
            and inverted_summary["abstain"] == EXPECTED_INVERTED
            and inverted_summary["one_conflict_segment"] == EXPECTED_INVERTED
            and inverted_summary["zero_facts"] == EXPECTED_INVERTED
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

    goal_word_vocab: list[list[Any]] = []
    goal_word_idx: dict[tuple[str, int], int] = {}

    def _intern_goal_word(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for src, word in tr:
            tup = (str(src), int(word))
            idx = goal_word_idx.get(tup)
            if idx is None:
                idx = len(goal_word_vocab)
                goal_word_idx[tup] = idx
                goal_word_vocab.append([tup[0], tup[1]])
            out.append(idx)
        return out

    fact_word_vocab: list[list[Any]] = []
    fact_word_idx: dict[tuple[str, int], int] = {}

    def _intern_fact_word(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for src, word in tr:
            tup = (str(src), int(word))
            idx = fact_word_idx.get(tup)
            if idx is None:
                idx = len(fact_word_vocab)
                fact_word_idx[tup] = idx
                fact_word_vocab.append([tup[0], tup[1]])
            out.append(idx)
        return out

    g_158_i = [_intern_goal(t) for t in id_arms[158]["goal_traces"]]
    g_159_i = [_intern_goal(t) for t in id_arms[159]["goal_traces"]]
    gw_158_i = [_intern_goal_word(t) for t in id_arms[158]["goal_word_traces"]]
    gw_159_i = [_intern_goal_word(t) for t in id_arms[159]["goal_word_traces"]]
    l_158_i = [_intern_fact(t) for t in id_arms[158]["logical_traces"]]
    l_159_i = [_intern_fact(t) for t in id_arms[159]["logical_traces"]]
    fw_158_i = [_intern_fact_word(t) for t in id_arms[158]["fact_word_traces"]]
    fw_159_i = [_intern_fact_word(t) for t in id_arms[159]["fact_word_traces"]]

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
            "goal_slot_absent": SLOT_ABSENT,
            "goal_withheld_forbidden": SLOT_WITHHELD,
            "fact_slot_withheld": SLOT_WITHHELD,
            "fact_slot_absent": SLOT_ABSENT,
            "absent_row_ids": list(ABSENT_ROW_IDS),
        },
        "goal_setup_stats": goal_setup_stats,
        "fact_setup_stats": fact_setup_stats,
        "goal_summaries": goal_summaries,
        "goal_read_summaries": goal_read_summaries,
        "fact_summaries": fact_summaries,
        "comparisons": comparisons,
        "parity_vs_j164": parity,
        "inverted_summary": inverted_summary,
        "inverted_flipped": inv_flipped,
        "inverted_records": inv_records,
        "gates": gates,
        "all_pass": all_pass,
        "goal_vocab": goal_vocab,
        "goal_word_vocab": goal_word_vocab,
        "fact_vocab": fact_vocab,
        "fact_word_vocab": fact_word_vocab,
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
        "goal_word_traces": {
            "id_158": gw_158_i,
            "id159_overrides": [
                {"index": i, "trace": gw_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if gw_159_i[i] != gw_158_i[i]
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
        "fact_word_traces": {
            "id_158": fw_158_i,
            "id159_overrides": [
                {"index": i, "trace": fw_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if fw_159_i[i] != fw_158_i[i]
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
        "Replaces only the external raw goal adapter with a separate immutable",
        "524-byte payload (`131` rows x `4` bytes, little-endian `uint32` per opaque",
        "entity ID, including two all-absent rows `129` and `130`). Action `a` is",
        "stored at bit shift `8 * a` (`0..128` destination ID, `255` absent, no `254`).",
        "J164 packed factual table, opaque role veto, and independent factual",
        "presence keys remain unchanged.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Raw goal payload size (goal payload only, not total system size): **{PAYLOAD_BYTES}** bytes / **{TOTAL_SLOTS}** slots per seed",
        f"- Factual payload size (separate, unchanged from J164): **{PAYLOAD_BYTES}** bytes / **{TOTAL_SLOTS}** slots per seed",
        f"- ID-158 goal word reads: **{goal_read_summaries['id_158']['total_word_reads']}** (nonzero {goal_read_summaries['id_158']['word_reads_nonzero']}, all-absent {goal_read_summaries['id_158']['word_reads_all_absent']}) vs J164 goal probes **1300** (delta **{comparisons['id_158_goal_words_vs_j164_probes']['delta_total']}**, imp {comparisons['id_158_goal_words_vs_j164_probes']['improvements']} / tie {comparisons['id_158_goal_words_vs_j164_probes']['ties']} / reg {comparisons['id_158_goal_words_vs_j164_probes']['regressions']})",
        f"- ID-159 goal word reads: **{goal_read_summaries['id_159']['total_word_reads']}** (nonzero {goal_read_summaries['id_159']['word_reads_nonzero']}, all-absent {goal_read_summaries['id_159']['word_reads_all_absent']}) vs J164 goal probes **1300** (delta **{comparisons['id_159_goal_words_vs_j164_probes']['delta_total']}**, imp {comparisons['id_159_goal_words_vs_j164_probes']['improvements']} / tie {comparisons['id_159_goal_words_vs_j164_probes']['ties']} / reg {comparisons['id_159_goal_words_vs_j164_probes']['regressions']})",
        f"- Goal cache checks (separate): ID-158 {goal_read_summaries['id_158']['cache_checks']} (hits {goal_read_summaries['id_158']['cache_hits']}, misses {goal_read_summaries['id_158']['cache_misses']}), ID-159 {goal_read_summaries['id_159']['cache_checks']} (hits {goal_read_summaries['id_159']['cache_hits']}, misses {goal_read_summaries['id_159']['cache_misses']})",
        f"- Goal membership checks (separate): ID-158 {goal_summaries['id_158']['membership_checks']}, ID-159 {goal_summaries['id_159']['membership_checks']}",
        f"- Factual word reads (separate, unchanged): ID-158 **{fact_summaries['id_158']['total_word_reads']}**, ID-159 **{fact_summaries['id_159']['total_word_reads']}**",
        f"- Goal setup (separate): ID-158 scanned {goal_setup_stats['id_158']['keys_scanned']} keys ({goal_setup_stats['id_158']['hits_packed']} hits, {goal_setup_stats['id_158']['absent_slots']} absent slots); ID-159 scanned {goal_setup_stats['id_159']['keys_scanned']} keys ({goal_setup_stats['id_159']['hits_packed']} hits, {goal_setup_stats['id_159']['absent_slots']} absent slots)",
        f"- Inverted negative control (seed 158): **{inverted_summary['total']}** eligible, **{inverted_summary['reason_goal_index_conflict']}** `goal_index_conflict`, **{inverted_summary['abstain']}** abstain, **{inverted_summary['one_conflict_segment']}** one-segment, **{inverted_summary['zero_facts']}** zero-fact",
        f"- J164 parity mismatches (row/goal/logical/fact_words): ID-158 {parity['row_mismatch_158']}/{parity['goal_mismatch_158']}/{parity['logical_mismatch_158']}/{parity['fact_word_mismatch_158']}, ID-159 {parity['row_mismatch_159']}/{parity['goal_mismatch_159']}/{parity['logical_mismatch_159']}/{parity['fact_word_mismatch_159']}",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "## Disclosures",
        "",
        "- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.",
        "- Two 524-byte payloads only (goal and factual), not total system size.",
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
                "goal_setup_stats": report["goal_setup_stats"],
                "goal_read_summaries": report["goal_read_summaries"],
                "fact_summaries": report["fact_summaries"],
                "inverted_summary": report["inverted_summary"],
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
