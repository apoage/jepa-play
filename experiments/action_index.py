"""J163-action-index: Avoid absent factual reads with a source action bitmask.

Reuses unchanged J162 live `full` and opaque (`158`, `159`) policies on all 330
cold no-reply J107 requests against a single J156 snapshot compiled in a
temporary directory.

Intervention: build one immutable per-entity action bitmask from actual opaque
factual table keys (including withheld keys) before requests. On each factual
`.get((act, src), default)`, lazily read the mask once per distinct opaque
source per request (including absent sources; no cross-request cache). If the
action bit is absent, return `default` (miss) without calling the backing
factual table; otherwise fetch the actual value from the backing table
(including withheld entries).

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.action_index \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping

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
EXPERIMENT = "J163-action-index"
EXPECTED_TOTAL = gi.EXPECTED_TOTAL
JSON_SIZE_LIMIT = gi.JSON_SIZE_LIMIT
PERM_SEEDS = gi.PERM_SEEDS

DEFAULT_J107_PATH = og.DEFAULT_J107_PATH
DEFAULT_J162_PATH = fc.DEFAULT_JSON_OUT
DEFAULT_COHERENT_PATH = og.DEFAULT_COHERENT_PATH
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "action-index.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "action-index.md"


def build_action_mask_index(
    table: Mapping[tuple[int, str], tuple[str | None, bool]],
) -> tuple[Mapping[str, int], dict[str, int]]:
    """Build immutable per-source action bitmask from actual table keys (incl withheld)."""
    masks: dict[str, int] = {}
    keys_scanned = 0
    for act, src in table.keys():
        keys_scanned += 1
        a = int(act)
        if a < 0:
            raise ValueError(f"Negative action id in factual table: {a}")
        s = str(src)
        masks[s] = masks.get(s, 0) | (1 << a)
    stats = {
        "keys_scanned": keys_scanned,
        "entities_indexed": len(masks),
    }
    return MappingProxyType(masks), stats


class ActionMaskFactualTable(Mapping[tuple[int, str], tuple[str | None, bool]]):
    """Read-only factual table wrapper with a lazy per-request action bitmask."""

    __slots__ = (
        "_inner",
        "_mask_index",
        "_cache",
        "logical_trace",
        "index_trace",
        "backing_trace",
        "cache_hits",
        "cache_misses",
    )

    def __init__(
        self,
        inner: Mapping[tuple[int, str], tuple[str | None, bool]],
        mask_index: Mapping[str, int],
    ) -> None:
        self._inner = inner
        self._mask_index = mask_index
        self._cache: dict[str, int] = {}
        self.logical_trace: list[list[Any]] = []
        self.index_trace: list[list[Any]] = []
        self.backing_trace: list[list[Any]] = []
        self.cache_hits = 0
        self.cache_misses = 0

    def reset(self) -> None:
        self._cache = {}
        self.logical_trace = []
        self.index_trace = []
        self.backing_trace = []
        self.cache_hits = 0
        self.cache_misses = 0

    def get(
        self,
        key: tuple[int, str],
        default: Any = None,
    ) -> Any:
        act, src = int(key[0]), str(key[1])
        mask = self._cache.get(src)
        if mask is None:
            self.cache_misses += 1
            raw_mask = self._mask_index.get(src)
            mask = 0 if raw_mask is None else int(raw_mask)
            self._cache[src] = mask
            self.index_trace.append([src, mask])
        else:
            self.cache_hits += 1

        if act < 0 or not ((mask >> act) & 1):
            self.logical_trace.append([act, src, "miss", None])
            return default

        entry = self._inner.get(key)
        if entry is None:
            row = [act, src, "miss", None]
            self.backing_trace.append(row)
            self.logical_trace.append(list(row))
            return default
        val, withheld = entry
        if bool(withheld):
            row = [act, src, "withheld", None]
        else:
            dst = None if val is None else str(val)
            row = [act, src, "hit", dst]
        self.backing_trace.append(row)
        self.logical_trace.append(list(row))
        return entry

    def __getitem__(self, key: tuple[int, str]) -> tuple[str | None, bool]:
        return self._inner[key]

    def __iter__(self) -> Iterator[tuple[int, str]]:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def __contains__(self, key: object) -> bool:
        return key in self._inner


def normalize_index_trace(
    trace: list[list[Any]],
    *,
    id_to_name: Mapping[int, str] | None = None,
    absent_tokens: Mapping[str, str] | None = None,
) -> list[list[Any]]:
    """Scorer-only normalization of `(source_key, mask_int)`."""

    def _norm(tok: str) -> str:
        k = nav.key(tok)
        if absent_tokens and k in absent_tokens:
            return nav.key(absent_tokens[k])
        if id_to_name is not None:
            parsed = gi.parse_opaque_token(k)
            if parsed is not None and parsed in id_to_name:
                return nav.key(id_to_name[parsed])
        return k

    return [[_norm(str(src)), int(mask)] for src, mask in trace]


def _summarize_index_arm(
    logical_traces: list[list[list[Any]]],
    index_traces: list[list[list[Any]]],
    backing_traces: list[list[list[Any]]],
    cache_stats: list[dict[str, int]],
) -> dict[str, Any]:
    logical = fc._summarize_factual(logical_traces)
    backing = fc._summarize_factual(backing_traces)
    index_reads = sum(len(t) for t in index_traces)
    index_nonzero = sum(1 for t in index_traces for _src, m in t if m != 0)
    index_zero = index_reads - index_nonzero
    cache_hits = sum(s["cache_hits"] for s in cache_stats)
    cache_misses = sum(s["cache_misses"] for s in cache_stats)
    return {
        "total_physical_reads": index_reads + backing["total_gets"],
        "index_reads": index_reads,
        "index_nonzero": index_nonzero,
        "index_zero": index_zero,
        "backing_gets": backing["total_gets"],
        "backing_hits": backing["hits"],
        "backing_misses": backing["misses"],
        "backing_withheld": backing["withheld"],
        "logical_gets": logical["total_gets"],
        "logical_hits": logical["hits"],
        "logical_misses": logical["misses"],
        "logical_withheld": logical["withheld"],
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_checks": cache_hits + cache_misses,
    }


def _compare_total_reads(
    base_traces: list[list[list[Any]]],
    index_traces: list[list[list[Any]]],
    backing_traces: list[list[list[Any]]],
) -> dict[str, Any]:
    count_increases = 0
    count_decreases = 0
    count_equal = 0
    max_increase = 0
    max_decrease = 0
    increase_indices: list[int] = []
    decrease_indices: list[int] = []
    total_base = 0
    total_other = 0
    for i, (base, itr, btr) in enumerate(
        zip(base_traces, index_traces, backing_traces, strict=True)
    ):
        a = len(base)
        b = len(itr) + len(btr)
        total_base += a
        total_other += b
        delta = b - a
        if delta > 0:
            count_increases += 1
            increase_indices.append(i)
            if delta > max_increase:
                max_increase = delta
        elif delta < 0:
            count_decreases += 1
            decrease_indices.append(i)
            if -delta > max_decrease:
                max_decrease = -delta
        else:
            count_equal += 1
    return {
        "baseline_total_gets": total_base,
        "intervention_total_reads": total_other,
        "delta_total_reads": total_other - total_base,
        "requests_increased": count_increases,
        "requests_decreased": count_decreases,
        "requests_equal": count_equal,
        "max_increase": max_increase,
        "max_decrease": max_decrease,
        "increase_indices": increase_indices,
        "decrease_indices": decrease_indices,
    }


def _run_one_opaque_indexed(
    system: Any,
    bundle: dict[str, Any],
    factual_table: ActionMaskFactualTable,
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
    norm_index = normalize_index_trace(
        factual_table.index_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    norm_backing = fc.normalize_factual_trace(
        factual_table.backing_trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    return compact, norm_goal, norm_logical, norm_index, norm_backing, goal_stats, cache_stats


def _expand_group(group: Mapping[str, Any], key: str, field: str) -> list[Any]:
    result = list(group["full"])
    for override in group[key]:
        result[override["index"]] = override[field]
    return result


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j162_path: Path = DEFAULT_J162_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j163-iso-") as tmp_str:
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

        # Baseline: ordinary factual table (full arm).
        full_table = fc.TracingFactualTable(MappingProxyType(dict(tombstone_table)))
        full_goal_adapter = gb.TracingRawAdapter(ctx["goal_lookup_raw"])
        full_records: list[dict[str, Any]] = []
        full_goal_traces: list[list[list[Any]]] = []
        full_fact_traces: list[list[list[Any]]] = []
        full_goal_stats: list[dict[str, int]] = []
        for req in reqs:
            rec, gtr, ftr, gst = fc._run_one_full(
                system, iso_bundle, full_goal_adapter, full_table, req, edges
            )
            full_records.append(rec)
            full_goal_traces.append(gtr)
            full_fact_traces.append(ftr)
            full_goal_stats.append(gst)

        # Intervention: immutable per-entity action bitmask per opaque seed (158, 159).
        id_arms: dict[int, dict[str, Any]] = {}
        construction_stats: dict[str, dict[str, int]] = {}
        for seed in PERM_SEEDS:
            name_to_id, id_goal_map, id_to_name = gi.build_opaque_id_map(
                snap_payload, inverse_map, forward_actions, seed
            )
            static_table = si.build_static_opaque_table(tombstone_table, name_to_id)
            mask_index, c_stats = build_action_mask_index(static_table)
            construction_stats[f"id_{seed}"] = c_stats
            fact_table = ActionMaskFactualTable(static_table, mask_index)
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
            itrs: list[list[list[Any]]] = []
            btrs: list[list[list[Any]]] = []
            gsts: list[dict[str, int]] = []
            csts: list[dict[str, int]] = []
            for req in reqs:
                rec, gtr, ltr, itr, btr, gst, cst = _run_one_opaque_indexed(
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
                itrs.append(itr)
                btrs.append(btr)
                gsts.append(gst)
                csts.append(cst)
            id_arms[seed] = {
                "records": recs,
                "goal_traces": gtrs,
                "logical_traces": ltrs,
                "index_traces": itrs,
                "backing_traces": btrs,
                "goal_stats": gsts,
                "cache_stats": csts,
            }

    # Verify parity vs saved J162.
    j162_data = json.loads(j162_path.read_text(encoding="utf-8"))
    j162_goal_vocab = j162_data["goal_vocab"]
    j162_fact_vocab = j162_data["fact_vocab"]

    def _decode(vocab: list[Any], raw_trs: list[list[int]]) -> list[list[list[Any]]]:
        return [[vocab[i] for i in tr] for tr in raw_trs]

    j162_rows_full = j162_data["records"]["full"]
    j162_rows_158 = _expand_group(j162_data["records"], "id158_overrides", "row")
    j162_rows_159 = _expand_group(j162_data["records"], "id159_overrides", "row")
    j162_goals_full = _decode(j162_goal_vocab, j162_data["goal_traces"]["full"])
    j162_goals_158 = _decode(
        j162_goal_vocab, _expand_group(j162_data["goal_traces"], "id158_overrides", "trace")
    )
    j162_goals_159 = _decode(
        j162_goal_vocab, _expand_group(j162_data["goal_traces"], "id159_overrides", "trace")
    )
    j162_facts_full = _decode(j162_fact_vocab, j162_data["fact_traces"]["full"])
    j162_facts_158 = _decode(
        j162_fact_vocab, _expand_group(j162_data["fact_traces"], "id158_overrides", "trace")
    )
    j162_facts_159 = _decode(
        j162_fact_vocab, _expand_group(j162_data["fact_traces"], "id159_overrides", "trace")
    )

    parity = {
        "row_mismatch_full": sum(a != b for a, b in zip(full_records, j162_rows_full, strict=True)),
        "row_mismatch_158": sum(a != b for a, b in zip(id_arms[158]["records"], j162_rows_158, strict=True)),
        "row_mismatch_159": sum(a != b for a, b in zip(id_arms[159]["records"], j162_rows_159, strict=True)),
        "goal_mismatch_full": sum(a != b for a, b in zip(full_goal_traces, j162_goals_full, strict=True)),
        "goal_mismatch_158": sum(a != b for a, b in zip(id_arms[158]["goal_traces"], j162_goals_158, strict=True)),
        "goal_mismatch_159": sum(a != b for a, b in zip(id_arms[159]["goal_traces"], j162_goals_159, strict=True)),
        "logical_mismatch_full": sum(a != b for a, b in zip(full_fact_traces, j162_facts_full, strict=True)),
        "logical_mismatch_158": sum(a != b for a, b in zip(id_arms[158]["logical_traces"], j162_facts_158, strict=True)),
        "logical_mismatch_159": sum(a != b for a, b in zip(id_arms[159]["logical_traces"], j162_facts_159, strict=True)),
    }

    goal_summaries = {
        "full": gb._summarize(full_records, full_goal_stats),
        "id_158": og._summarize_opaque(id_arms[158]["records"], id_arms[158]["goal_stats"]),
        "id_159": og._summarize_opaque(id_arms[159]["records"], id_arms[159]["goal_stats"]),
    }
    baseline_summary = fc._summarize_factual(full_fact_traces)
    index_summaries = {
        f"id_{seed}": _summarize_index_arm(
            id_arms[seed]["logical_traces"],
            id_arms[seed]["index_traces"],
            id_arms[seed]["backing_traces"],
            id_arms[seed]["cache_stats"],
        )
        for seed in PERM_SEEDS
    }
    comparisons = {
        f"id_{seed}_vs_full": _compare_total_reads(
            full_fact_traces,
            id_arms[seed]["index_traces"],
            id_arms[seed]["backing_traces"],
        )
        for seed in PERM_SEEDS
    }

    two_step_count = sum(1 for r in full_records if r["nf"] == 2 and r["out"] == "correct")
    one_check_ok = (
        all(r["rr"] == r["mc"] == len(tr) for r, tr in zip(full_records, full_goal_traces))
        and all(
            r["rr"] == r["mc"] == len(tr)
            for r, tr in zip(id_arms[158]["records"], id_arms[158]["goal_traces"])
        )
        and all(
            r["rr"] == r["mc"] == len(tr)
            for r, tr in zip(id_arms[159]["records"], id_arms[159]["goal_traces"])
        )
    )

    gates = {
        "exact_coverage_330": (
            len(full_records)
            == len(id_arms[158]["records"])
            == len(id_arms[159]["records"])
            == EXPECTED_TOTAL
        ),
        "j162_row_parity": (
            parity["row_mismatch_full"] == 0
            and parity["row_mismatch_158"] == 0
            and parity["row_mismatch_159"] == 0
        ),
        "j162_goal_trace_parity": (
            parity["goal_mismatch_full"] == 0
            and parity["goal_mismatch_158"] == 0
            and parity["goal_mismatch_159"] == 0
        ),
        "j162_logical_factual_trace_parity": (
            parity["logical_mismatch_full"] == 0
            and parity["logical_mismatch_158"] == 0
            and parity["logical_mismatch_159"] == 0
        ),
        "correct_130_and_29_two_step": (
            goal_summaries["full"]["correct"] == 130
            and goal_summaries["id_158"]["correct"] == 130
            and goal_summaries["id_159"]["correct"] == 130
            and two_step_count == 29
        ),
        "zero_wrong_answers_and_facts": all(
            s["wrong"] == 0 and s["wrong_facts"] == 0 for s in goal_summaries.values()
        ),
        "visuals_complete": all(s["visuals_ok"] for s in goal_summaries.values()),
        "one_membership_check_per_goal_read": one_check_ok,
        "no_physical_backing_misses": all(
            s["backing_misses"] == 0 for s in index_summaries.values()
        ),
        "every_hit_and_withheld_fetched": all(
            s["backing_hits"] == s["logical_hits"]
            and s["backing_withheld"] == s["logical_withheld"]
            for s in index_summaries.values()
        ),
        "both_opaque_arms_strictly_fewer_reads_than_baseline": all(
            s["total_physical_reads"] < baseline_summary["total_gets"]
            for s in index_summaries.values()
        ),
    }
    all_pass = all(gates.values())

    # Intern traces for compact JSON under 800 KB.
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

    index_vocab: list[list[Any]] = []
    index_idx: dict[tuple[str, int], int] = {}

    def _intern_index(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for src, mask in tr:
            tup = (str(src), int(mask))
            idx = index_idx.get(tup)
            if idx is None:
                idx = len(index_vocab)
                index_idx[tup] = idx
                index_vocab.append([tup[0], tup[1]])
            out.append(idx)
        return out

    g_full_i = [_intern_goal(t) for t in full_goal_traces]
    g_158_i = [_intern_goal(t) for t in id_arms[158]["goal_traces"]]
    g_159_i = [_intern_goal(t) for t in id_arms[159]["goal_traces"]]

    l_full_i = [_intern_fact(t) for t in full_fact_traces]
    l_158_i = [_intern_fact(t) for t in id_arms[158]["logical_traces"]]
    l_159_i = [_intern_fact(t) for t in id_arms[159]["logical_traces"]]

    i_158_i = [_intern_index(t) for t in id_arms[158]["index_traces"]]
    i_159_i = [_intern_index(t) for t in id_arms[159]["index_traces"]]

    b_158_i = [_intern_fact(t) for t in id_arms[158]["backing_traces"]]
    b_159_i = [_intern_fact(t) for t in id_arms[159]["backing_traces"]]

    report = {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "perm_seeds": list(PERM_SEEDS),
            "query_mode": "cold_no_reply",
            "snapshot_bytes": snap_meta["bytes"],
            "snapshot_sha256": snap_meta["sha256"],
        },
        "construction_stats": construction_stats,
        "goal_summaries": goal_summaries,
        "baseline_summary": baseline_summary,
        "index_summaries": index_summaries,
        "comparisons": comparisons,
        "parity_vs_j162": parity,
        "gates": gates,
        "all_pass": all_pass,
        "goal_vocab": goal_vocab,
        "fact_vocab": fact_vocab,
        "index_vocab": index_vocab,
        "records": {
            "full": full_records,
            "id158_overrides": [
                {"index": i, "row": id_arms[158]["records"][i]}
                for i in range(EXPECTED_TOTAL)
                if id_arms[158]["records"][i] != full_records[i]
            ],
            "id159_overrides": [
                {"index": i, "row": id_arms[159]["records"][i]}
                for i in range(EXPECTED_TOTAL)
                if id_arms[159]["records"][i] != full_records[i]
            ],
        },
        "goal_traces": {
            "full": g_full_i,
            "id158_overrides": [
                {"index": i, "trace": g_158_i[i]}
                for i in range(EXPECTED_TOTAL)
                if g_158_i[i] != g_full_i[i]
            ],
            "id159_overrides": [
                {"index": i, "trace": g_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if g_159_i[i] != g_full_i[i]
            ],
        },
        "logical_traces": {
            "full": l_full_i,
            "id158_overrides": [
                {"index": i, "trace": l_158_i[i]}
                for i in range(EXPECTED_TOTAL)
                if l_158_i[i] != l_full_i[i]
            ],
            "id159_overrides": [
                {"index": i, "trace": l_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if l_159_i[i] != l_full_i[i]
            ],
        },
        "index_traces": {
            "id_158": i_158_i,
            "id_159": i_159_i,
        },
        "backing_traces": {
            "id_158": b_158_i,
            "id_159": b_159_i,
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
        "Avoids absent factual backing reads by reading one immutable per-entity",
        "action bitmask per distinct opaque source per request (no cross-request",
        "cache). Built from actual opaque table keys including withheld entries.",
        "Reuses unchanged J162 live `full` and opaque (`158`, `159`) policies on all",
        "330 cold no-reply J107 requests.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Baseline `full` factual gets: **{baseline_summary['total_gets']}** (hits {baseline_summary['hits']}, misses {baseline_summary['misses']}, withheld {baseline_summary['withheld']})",
        f"- ID-158 physical reads: **{index_summaries['id_158']['total_physical_reads']}** (delta **{comparisons['id_158_vs_full']['delta_total_reads']}**, index {index_summaries['id_158']['index_reads']} [nonzero {index_summaries['id_158']['index_nonzero']}, zero {index_summaries['id_158']['index_zero']}], backing {index_summaries['id_158']['backing_gets']} [hits {index_summaries['id_158']['backing_hits']}, misses {index_summaries['id_158']['backing_misses']}, withheld {index_summaries['id_158']['backing_withheld']}])",
        f"- ID-159 physical reads: **{index_summaries['id_159']['total_physical_reads']}** (delta **{comparisons['id_159_vs_full']['delta_total_reads']}**, index {index_summaries['id_159']['index_reads']} [nonzero {index_summaries['id_159']['index_nonzero']}, zero {index_summaries['id_159']['index_zero']}], backing {index_summaries['id_159']['backing_gets']} [hits {index_summaries['id_159']['backing_hits']}, misses {index_summaries['id_159']['backing_misses']}, withheld {index_summaries['id_159']['backing_withheld']}])",
        f"- Requests increased / decreased / equal vs full: ID-158 **{comparisons['id_158_vs_full']['requests_increased']}** / **{comparisons['id_158_vs_full']['requests_decreased']}** / **{comparisons['id_158_vs_full']['requests_equal']}**, ID-159 **{comparisons['id_159_vs_full']['requests_increased']}** / **{comparisons['id_159_vs_full']['requests_decreased']}** / **{comparisons['id_159_vs_full']['requests_equal']}**",
        f"- Cache checks (separate): ID-158 {index_summaries['id_158']['cache_checks']} (hits {index_summaries['id_158']['cache_hits']}, misses {index_summaries['id_158']['cache_misses']}), ID-159 {index_summaries['id_159']['cache_checks']} (hits {index_summaries['id_159']['cache_hits']}, misses {index_summaries['id_159']['cache_misses']})",
        f"- Construction (separate): ID-158 scanned {construction_stats['id_158']['keys_scanned']} keys -> {construction_stats['id_158']['entities_indexed']} entities; ID-159 scanned {construction_stats['id_159']['keys_scanned']} keys -> {construction_stats['id_159']['entities_indexed']} entities",
        f"- Goal reads (separate): full **{goal_summaries['full']['raw_reads']}**, ID-158 **{goal_summaries['id_158']['raw_reads']}**, ID-159 **{goal_summaries['id_159']['raw_reads']}**",
        f"- J162 parity mismatches (row/goal/logical): full {parity['row_mismatch_full']}/{parity['goal_mismatch_full']}/{parity['logical_mismatch_full']}, ID-158 {parity['row_mismatch_158']}/{parity['goal_mismatch_158']}/{parity['logical_mismatch_158']}, ID-159 {parity['row_mismatch_159']}/{parity['goal_mismatch_159']}/{parity['logical_mismatch_159']}",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "## Disclosures",
        "",
        "- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.",
        "- No timing or latency claims.",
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
                "baseline_summary": report["baseline_summary"],
                "index_summaries": report["index_summaries"],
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
