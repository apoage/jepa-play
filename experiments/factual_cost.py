"""J162-factual-cost: Count factual table reads when both inputs are opaque.

Reuses unchanged J161 live full and both opaque policies (permutations 158 and
159) on all 330 cold no-reply J107 requests against a single J156 snapshot
compiled in a temporary directory.

Instruments actual factual `table.get` calls via a transparent read-only
wrapper around each shared immutable factual table (no global monkeypatch).
Preserves all reads including repeated hits, misses, withheld, guard, and
inverse reads; excludes goal presence checks, setup, and local reads.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.factual_cost \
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
from experiments import goal_bits as gb
from experiments import goal_ids as gi
from experiments import live_role_guard as lrg
from experiments import opaque_goals as og
from experiments import redirect_impact as ri
from experiments import static_ids as si
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J162-factual-cost"
EXPECTED_TOTAL = gi.EXPECTED_TOTAL
JSON_SIZE_LIMIT = gi.JSON_SIZE_LIMIT
PERM_SEEDS = gi.PERM_SEEDS

DEFAULT_J107_PATH = og.DEFAULT_J107_PATH
DEFAULT_J161_PATH = og.DEFAULT_JSON_OUT
DEFAULT_COHERENT_PATH = og.DEFAULT_COHERENT_PATH
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "factual-cost.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "factual-cost.md"


class TracingFactualTable(Mapping[tuple[int, str], tuple[str | None, bool]]):
    """Transparent read-only wrapper around a factual table that logs `.get()`."""

    __slots__ = ("_inner", "trace")

    def __init__(
        self, inner: Mapping[tuple[int, str], tuple[str | None, bool]]
    ) -> None:
        self._inner = inner
        self.trace: list[list[Any]] = []

    def reset(self) -> None:
        self.trace = []

    def get(
        self,
        key: tuple[int, str],
        default: Any = None,
    ) -> Any:
        entry = self._inner.get(key)
        act, src = int(key[0]), str(key[1])
        if entry is None:
            self.trace.append([act, src, "miss", None])
            return default
        val, withheld = entry
        if bool(withheld):
            self.trace.append([act, src, "withheld", None])
        else:
            dst = None if val is None else str(val)
            self.trace.append([act, src, "hit", dst])
        return entry

    def __getitem__(self, key: tuple[int, str]) -> tuple[str | None, bool]:
        return self._inner[key]

    def __iter__(self) -> Iterator[tuple[int, str]]:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def __contains__(self, key: object) -> bool:
        return key in self._inner


def normalize_factual_trace(
    trace: list[list[Any]],
    *,
    id_to_name: Mapping[int, str] | None = None,
    absent_tokens: Mapping[str, str] | None = None,
) -> list[list[Any]]:
    """Scorer-only normalization of `(action, source_key, status, dest_key_or_null)`."""

    def _norm(tok: str) -> str:
        k = nav.key(tok)
        if absent_tokens and k in absent_tokens:
            return nav.key(absent_tokens[k])
        if id_to_name is not None:
            parsed = gi.parse_opaque_token(k)
            if parsed is not None and parsed in id_to_name:
                return nav.key(id_to_name[parsed])
        return k

    out: list[list[Any]] = []
    for act, src, status, dst in trace:
        st = str(status)
        if st not in ("hit", "miss", "withheld"):
            raise ValueError(f"Invalid factual status: {st!r}")
        norm_dst = None if dst is None else _norm(str(dst))
        out.append([int(act), _norm(str(src)), st, norm_dst])
    return out


def _trace_multiset(trace: list[list[Any]]) -> Counter[tuple[Any, ...]]:
    return Counter(tuple(item) for item in trace)


def _summarize_factual(traces: list[list[list[Any]]]) -> dict[str, Any]:
    total = 0
    hits = 0
    misses = 0
    withheld = 0
    repeats = 0
    unique_keys_all: set[tuple[int, str]] = set()
    unique_by_status: dict[str, set[tuple[int, str]]] = {
        "hit": set(),
        "miss": set(),
        "withheld": set(),
    }
    for tr in traces:
        seen_req: set[tuple[int, str]] = set()
        for act, src, status, _dst in tr:
            total += 1
            key = (int(act), str(src))
            unique_keys_all.add(key)
            unique_by_status[status].add(key)
            if key in seen_req:
                repeats += 1
            else:
                seen_req.add(key)
            if status == "hit":
                hits += 1
            elif status == "miss":
                misses += 1
            elif status == "withheld":
                withheld += 1
    return {
        "total_gets": total,
        "hits": hits,
        "misses": misses,
        "withheld": withheld,
        "repeats": repeats,
        "unique_keys": len(unique_keys_all),
        "unique_hits": len(unique_by_status["hit"]),
        "unique_misses": len(unique_by_status["miss"]),
        "unique_withheld": len(unique_by_status["withheld"]),
    }


def _compare_factual_arms(
    base: list[list[list[Any]]], other: list[list[list[Any]]]
) -> dict[str, Any]:
    ordered_diffs = 0
    multiset_diffs = 0
    count_increases = 0
    count_decreases = 0
    max_increase = 0
    max_decrease = 0
    increase_indices: list[int] = []
    decrease_indices: list[int] = []
    for i, (a, b) in enumerate(zip(base, other, strict=True)):
        if a != b:
            ordered_diffs += 1
        if _trace_multiset(a) != _trace_multiset(b):
            multiset_diffs += 1
        delta = len(b) - len(a)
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
    total_base = sum(len(t) for t in base)
    total_other = sum(len(t) for t in other)
    return {
        "delta_total_gets": total_other - total_base,
        "ordered_diffs": ordered_diffs,
        "multiset_diffs": multiset_diffs,
        "requests_increased": count_increases,
        "requests_decreased": count_decreases,
        "max_increase": max_increase,
        "max_decrease": max_decrease,
        "increase_indices": increase_indices,
        "decrease_indices": decrease_indices,
    }


def _run_one_full(
    system: Any,
    bundle: dict[str, Any],
    goal_adapter: gb.TracingRawAdapter,
    factual_table: TracingFactualTable,
    req: dict[str, Any],
    edges: dict[tuple[int, str], str],
) -> tuple[dict[str, Any], list[list[Any]], list[list[Any]], dict[str, int]]:
    goal_adapter.reset()
    factual_table.reset()
    ctx = dict(bundle["ctx"])
    ctx["goal_lookup_raw"] = goal_adapter
    ctx["tombstone_table"] = factual_table
    res = lrg.run_live_role_guarded_demo(
        system,
        req["source"],
        req["exemplar"],
        ctx,
        presence_keys=bundle["presence_keys"],
        vetoed_dest_keys=bundle["vetoed_dest_keys"],
        input_fn=cs._no_reply,
        plain=True,
    )
    sc = ri.score_case(res, req["expected"], edges)
    rec: dict[str, Any] = {
        "qid": req["qid"],
        "answer": res["answer"],
        "expected": req["expected"],
        "final_reason": res["final_reason"],
        "callback_asked": res["callback_asked"],
        "conflict_flagged": res["conflict_flagged"],
        "vetoed": res["vetoed"],
        "role_checks": res["role_checks"],
        "raw_reads": res["raw_reads"],
        "membership_checks": res["membership_checks"],
        "seg_texts": res["seg_texts"],
        "tile_keys": res["tile_keys"],
        **sc,
    }
    compact = fq._compact_case(rec, id_key="qid")
    goal_stats = {
        "hits": int(goal_adapter.hits),
        "misses": int(goal_adapter.misses),
        "dest_reads": 0,
    }
    norm_fact = normalize_factual_trace(factual_table.trace)
    return compact, [list(t) for t in goal_adapter.trace], norm_fact, goal_stats


def _run_one_opaque(
    system: Any,
    bundle: dict[str, Any],
    factual_table: TracingFactualTable,
    presence_keys: frozenset[tuple[int, str]],
    vetoed_dest_keys: frozenset[str],
    opaque_goal_map: Mapping[tuple[int, int], int],
    name_to_id: Mapping[str, int],
    spelling_map: Mapping[str, str],
    req: dict[str, Any],
    edges: dict[tuple[int, str], str],
    id_to_name: Mapping[int, str],
) -> tuple[dict[str, Any], list[list[Any]], list[list[Any]], dict[str, int]]:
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
    norm_fact = normalize_factual_trace(
        factual_table.trace,
        id_to_name=id_to_name,
        absent_tokens=absent_tokens,
    )
    return compact, norm_goal, norm_fact, goal_stats


def _expand_j161(group: Mapping[str, Any], key: str, field: str) -> list[Any]:
    result = list(group["full"])
    for override in group[key]:
        result[override["index"]] = override[field]
    return result


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j161_path: Path = DEFAULT_J161_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j162-iso-") as tmp_str:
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

        # Arm 1: full J156 isolated reload with immutable factual wrapper.
        full_table = TracingFactualTable(MappingProxyType(dict(tombstone_table)))
        full_goal_adapter = gb.TracingRawAdapter(ctx["goal_lookup_raw"])
        full_records: list[dict[str, Any]] = []
        full_goal_traces: list[list[list[Any]]] = []
        full_fact_traces: list[list[list[Any]]] = []
        full_goal_stats: list[dict[str, int]] = []
        for req in reqs:
            rec, gtr, ftr, gst = _run_one_full(
                system, iso_bundle, full_goal_adapter, full_table, req, edges
            )
            full_records.append(rec)
            full_goal_traces.append(gtr)
            full_fact_traces.append(ftr)
            full_goal_stats.append(gst)

        # Arms 2 & 3: single read-only all-opaque factual table per seed (158, 159).
        id_arms: dict[int, dict[str, Any]] = {}
        for seed in PERM_SEEDS:
            name_to_id, id_goal_map, id_to_name = gi.build_opaque_id_map(
                snap_payload, inverse_map, forward_actions, seed
            )
            static_table = si.build_static_opaque_table(tombstone_table, name_to_id)
            fact_table = TracingFactualTable(static_table)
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
            ftrs: list[list[list[Any]]] = []
            gsts: list[dict[str, int]] = []
            for req in reqs:
                rec, gtr, ftr, gst = _run_one_opaque(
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
                ftrs.append(ftr)
                gsts.append(gst)
            id_arms[seed] = {
                "records": recs,
                "goal_traces": gtrs,
                "fact_traces": ftrs,
                "goal_stats": gsts,
            }

    # Verify parity vs saved J161.
    j161_data = json.loads(j161_path.read_text(encoding="utf-8"))
    j161_probe_vocab = j161_data["probe_vocab"]

    def _decode_j161_traces(raw_trs: list[list[int]]) -> list[list[list[Any]]]:
        return [[j161_probe_vocab[i] for i in tr] for tr in raw_trs]

    j161_rows_full = j161_data["records"]["full"]
    j161_rows_158 = _expand_j161(j161_data["records"], "id158_overrides", "row")
    j161_rows_159 = _expand_j161(j161_data["records"], "id159_overrides", "row")
    j161_goals_full = _decode_j161_traces(j161_data["traces"]["full"])
    j161_goals_158 = _decode_j161_traces(
        _expand_j161(j161_data["traces"], "id158_overrides", "trace")
    )
    j161_goals_159 = _decode_j161_traces(
        _expand_j161(j161_data["traces"], "id159_overrides", "trace")
    )

    row_mismatch_full = sum(a != b for a, b in zip(full_records, j161_rows_full, strict=True))
    row_mismatch_158 = sum(
        a != b for a, b in zip(id_arms[158]["records"], j161_rows_158, strict=True)
    )
    row_mismatch_159 = sum(
        a != b for a, b in zip(id_arms[159]["records"], j161_rows_159, strict=True)
    )
    goal_mismatch_full = sum(
        a != b for a, b in zip(full_goal_traces, j161_goals_full, strict=True)
    )
    goal_mismatch_158 = sum(
        a != b for a, b in zip(id_arms[158]["goal_traces"], j161_goals_158, strict=True)
    )
    goal_mismatch_159 = sum(
        a != b for a, b in zip(id_arms[159]["goal_traces"], j161_goals_159, strict=True)
    )

    # Summaries (goal kept separate from factual).
    goal_summaries = {
        "full": gb._summarize(full_records, full_goal_stats),
        "id_158": og._summarize_opaque(id_arms[158]["records"], id_arms[158]["goal_stats"]),
        "id_159": og._summarize_opaque(id_arms[159]["records"], id_arms[159]["goal_stats"]),
    }
    factual_summaries = {
        "full": _summarize_factual(full_fact_traces),
        "id_158": _summarize_factual(id_arms[158]["fact_traces"]),
        "id_159": _summarize_factual(id_arms[159]["fact_traces"]),
    }
    factual_comparisons = {
        "id_158_vs_full": _compare_factual_arms(
            full_fact_traces, id_arms[158]["fact_traces"]
        ),
        "id_159_vs_full": _compare_factual_arms(
            full_fact_traces, id_arms[159]["fact_traces"]
        ),
        "id_159_vs_id_158": _compare_factual_arms(
            id_arms[158]["fact_traces"], id_arms[159]["fact_traces"]
        ),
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
    positive_factual_outcomes = all(
        s["hits"] > 0 and s["misses"] > 0 and s["withheld"] > 0
        for s in factual_summaries.values()
    )

    gates = {
        "exact_coverage_330": (
            len(full_records)
            == len(id_arms[158]["records"])
            == len(id_arms[159]["records"])
            == EXPECTED_TOTAL
        ),
        "j161_row_parity": (
            row_mismatch_full == 0 and row_mismatch_158 == 0 and row_mismatch_159 == 0
        ),
        "j161_goal_trace_parity": (
            goal_mismatch_full == 0 and goal_mismatch_158 == 0 and goal_mismatch_159 == 0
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
        "positive_factual_hits_misses_withheld": positive_factual_outcomes,
        "both_id_arms_le_full_factual_gets": (
            factual_summaries["id_158"]["total_gets"]
            <= factual_summaries["full"]["total_gets"]
            and factual_summaries["id_159"]["total_gets"]
            <= factual_summaries["full"]["total_gets"]
        ),
    }
    all_pass = all(gates.values())

    # Intern goal and factual traces for compact JSON under 800 KB.
    goal_vocab: list[list[Any]] = []
    goal_index: dict[tuple[int, str, bool], int] = {}

    def _intern_goal(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for act, key, hit in tr:
            tup = (int(act), str(key), bool(hit))
            idx = goal_index.get(tup)
            if idx is None:
                idx = len(goal_vocab)
                goal_index[tup] = idx
                goal_vocab.append([tup[0], tup[1], tup[2]])
            out.append(idx)
        return out

    fact_vocab: list[list[Any]] = []
    fact_index: dict[tuple[int, str, str, str | None], int] = {}

    def _intern_fact(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for act, src, status, dst in tr:
            tup = (int(act), str(src), str(status), None if dst is None else str(dst))
            idx = fact_index.get(tup)
            if idx is None:
                idx = len(fact_vocab)
                fact_index[tup] = idx
                fact_vocab.append([tup[0], tup[1], tup[2], tup[3]])
            out.append(idx)
        return out

    g_full_i = [_intern_goal(t) for t in full_goal_traces]
    g_158_i = [_intern_goal(t) for t in id_arms[158]["goal_traces"]]
    g_159_i = [_intern_goal(t) for t in id_arms[159]["goal_traces"]]

    f_full_i = [_intern_fact(t) for t in full_fact_traces]
    f_158_i = [_intern_fact(t) for t in id_arms[158]["fact_traces"]]
    f_159_i = [_intern_fact(t) for t in id_arms[159]["fact_traces"]]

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
        "goal_summaries": goal_summaries,
        "by_outcome": {
            arm: {outcome: _summarize_factual([tr for tr, row in zip(traces, rows, strict=True)
                                               if row["out"] == outcome])
                  for outcome in ("correct", "abstain")}
            for arm, traces, rows in [("full", full_fact_traces, full_records)] + [
                (f"id_{seed}", values["fact_traces"], values["records"]) for seed, values in id_arms.items()]
        },
        "factual_summaries": factual_summaries,
        "factual_comparisons": factual_comparisons,
        "parity_vs_j161": {
            "row_mismatch_full": row_mismatch_full,
            "row_mismatch_158": row_mismatch_158,
            "row_mismatch_159": row_mismatch_159,
            "goal_mismatch_full": goal_mismatch_full,
            "goal_mismatch_158": goal_mismatch_158,
            "goal_mismatch_159": goal_mismatch_159,
        },
        "gates": gates,
        "all_pass": all_pass,
        "goal_vocab": goal_vocab,
        "fact_vocab": fact_vocab,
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
        "fact_traces": {
            "full": f_full_i,
            "id158_overrides": [
                {"index": i, "trace": f_158_i[i]}
                for i in range(EXPECTED_TOTAL)
                if f_158_i[i] != f_full_i[i]
            ],
            "id159_overrides": [
                {"index": i, "trace": f_159_i[i]}
                for i in range(EXPECTED_TOTAL)
                if f_159_i[i] != f_full_i[i]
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
        "Counts actual factual `table.get` calls via a transparent read-only wrapper",
        "(`TracingFactualTable`) around each shared immutable factual table while",
        "reusing unchanged J161 live `full` and opaque (`158`, `159`) policies on all",
        "330 cold no-reply J107 requests.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Full factual gets: **{factual_summaries['full']['total_gets']}** (hits {factual_summaries['full']['hits']}, misses {factual_summaries['full']['misses']}, withheld {factual_summaries['full']['withheld']}, repeats {factual_summaries['full']['repeats']}, unique {factual_summaries['full']['unique_keys']})",
        f"- ID-158 factual gets: **{factual_summaries['id_158']['total_gets']}** (delta {factual_comparisons['id_158_vs_full']['delta_total_gets']}, hits {factual_summaries['id_158']['hits']}, misses {factual_summaries['id_158']['misses']}, withheld {factual_summaries['id_158']['withheld']}, repeats {factual_summaries['id_158']['repeats']}, unique {factual_summaries['id_158']['unique_keys']})",
        f"- ID-159 factual gets: **{factual_summaries['id_159']['total_gets']}** (delta {factual_comparisons['id_159_vs_full']['delta_total_gets']}, hits {factual_summaries['id_159']['hits']}, misses {factual_summaries['id_159']['misses']}, withheld {factual_summaries['id_159']['withheld']}, repeats {factual_summaries['id_159']['repeats']}, unique {factual_summaries['id_159']['unique_keys']})",
        f"- Ordered factual diffs vs full: ID-158 **{factual_comparisons['id_158_vs_full']['ordered_diffs']}**, ID-159 **{factual_comparisons['id_159_vs_full']['ordered_diffs']}**, 159 vs 158 **{factual_comparisons['id_159_vs_id_158']['ordered_diffs']}**",
        f"- Multiset factual diffs vs full: ID-158 **{factual_comparisons['id_158_vs_full']['multiset_diffs']}**, ID-159 **{factual_comparisons['id_159_vs_full']['multiset_diffs']}**, 159 vs 158 **{factual_comparisons['id_159_vs_id_158']['multiset_diffs']}**",
        f"- Requests increased / decreased vs full: ID-158 **{factual_comparisons['id_158_vs_full']['requests_increased']}** / **{factual_comparisons['id_158_vs_full']['requests_decreased']}**, ID-159 **{factual_comparisons['id_159_vs_full']['requests_increased']}** / **{factual_comparisons['id_159_vs_full']['requests_decreased']}**",
        f"- Goal reads (separate): full **{goal_summaries['full']['raw_reads']}**, ID-158 **{goal_summaries['id_158']['raw_reads']}**, ID-159 **{goal_summaries['id_159']['raw_reads']}**",
        f"- J161 row parity mismatches: full **{row_mismatch_full}**, ID-158 **{row_mismatch_158}**, ID-159 **{row_mismatch_159}**",
        f"- J161 goal trace parity mismatches: full **{goal_mismatch_full}**, ID-158 **{goal_mismatch_158}**, ID-159 **{goal_mismatch_159}**",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "Repeats count duplicate action and source keys within a single request. Unique keys span the whole group.",
        "",
        "| Arm | Outcome | Gets | Hits | Misses | Withheld | Repeats | Unique |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {arm} | {label} | {s['total_gets']} | {s['hits']} | {s['misses']} | {s['withheld']} | {s['repeats']} | {s['unique_keys']} |"
          for arm, groups in report["by_outcome"].items() for label, s in groups.items()],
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
                "factual_summaries": report["factual_summaries"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
