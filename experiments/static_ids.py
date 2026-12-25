"""J160-static-ids: Share one read-only all-opaque factual table across requests.

Compares cold no-reply full J156 isolated reload against two independent seeded
bijective opaque-ID arms (permutations 158 and 159) where:
  1. ONE read-only all-opaque factual table (`MappingProxyType`) is built per
     seed BEFORE requests and reused unchanged across all 330 requests (no
     per-request rekey or copy).
  2. Each request's source name is pre-encoded to its `gid` token (or one
     reserved absent ID outside the map for unknown sources) BEFORE the live
     call, including suffix ordering. No original source spelling is passed as
     `source` to the live policy.
  3. The original exemplar, J158 goal adapter, independent presence keys, role
     veto, and local lookups remain unchanged.
  4. Opaque source/destination/answer tokens are decoded ONLY after the live
     call via a snapshot spelling map (input spelling allowed for echoed source
     only).

Retains the seed-158 inverted-membership negative control.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.static_ids \
    --data-root .data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from experiments import compact_store as cs
from experiments import fact_ids as fi
from experiments import fact_quarantine as fq
from experiments import goal_bits as gb
from experiments import goal_ids as gi
from experiments import live_role_guard as lrg
from experiments import redirect_impact as ri
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J160-static-ids"
EXPECTED_TOTAL = gi.EXPECTED_TOTAL
JSON_SIZE_LIMIT = gi.JSON_SIZE_LIMIT
PERM_SEEDS = gi.PERM_SEEDS
OPAQUE_PREFIX = gi.OPAQUE_PREFIX

DEFAULT_J107_PATH = gi.DEFAULT_J107_PATH
DEFAULT_J159_PATH = REPO_ROOT / "notes" / "results" / "fact-ids.json"
DEFAULT_COHERENT_PATH = gi.DEFAULT_COHERENT_PATH
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "static-ids.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "static-ids.md"

_STEP_RE = re.compile(r"^step (\d+): op (\d+) on (.+) -> (.+)$")


def _table_digest(table: Mapping[tuple[int, str], tuple[str | None, bool]]) -> str:
    items = sorted(
        (int(act), str(src), None if dst is None else str(dst), bool(w))
        for (act, src), (dst, w) in table.items()
    )
    return hashlib.sha256(
        json.dumps(items, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def absent_source_id(name_to_id: Mapping[str, int]) -> int:
    """Return one reserved integer ID strictly outside `name_to_id.values()`."""
    return max(name_to_id.values(), default=-1) + 1


def encode_source_token(source_name: str, name_to_id: Mapping[str, int]) -> str:
    """Pre-encode a request's source spelling to an opaque gid token.

    Unknown sources map to the single reserved absent ID outside `name_to_id`.
    Reserved alias names (`gid<digits>`) are rejected.
    """
    gi._check_name(source_name)
    for name in name_to_id:
        gi._check_name(name)
    nk = nav.key(source_name)
    eid = name_to_id.get(nk)
    if eid is None:
        return gi.opaque_token(absent_source_id(name_to_id))
    return gi.opaque_token(eid)


def build_static_opaque_table(
    tombstone_table: Mapping[tuple[int, str], tuple[str | None, bool]],
    name_to_id: Mapping[str, int],
) -> MappingProxyType[tuple[int, str], tuple[str | None, bool]]:
    """Build ONE read-only all-opaque factual table shared across all requests.

    Preserves all keys and tombstones `(None, True)`. Rejects reserved aliases
    and unmapped table names.
    """
    for name in name_to_id:
        gi._check_name(name)

    out: dict[tuple[int, str], tuple[str | None, bool]] = {}
    for (act, ent_k), (dst, withheld) in tombstone_table.items():
        a = int(act)
        gi._check_name(ent_k)
        nk = nav.key(ent_k)
        if nk not in name_to_id:
            raise ValueError(f"Unmapped source name in factual table: {ent_k!r}")
        out_key = gi.opaque_token(name_to_id[nk])

        if withheld or dst is None:
            out[(a, out_key)] = (None, bool(withheld))
            continue

        gi._check_name(dst)
        dst_nk = nav.key(dst)
        if dst_nk not in name_to_id:
            raise ValueError(f"Unmapped destination name in factual table: {dst!r}")
        out[(a, out_key)] = (gi.opaque_token(name_to_id[dst_nk]), False)
    return MappingProxyType(out)


def _decode_token(
    token: str,
    spelling_map: Mapping[str, str],
    *,
    source_name: str | None = None,
    source_token: str | None = None,
) -> str:
    parsed = gi.parse_opaque_token(nav.key(token))
    if parsed is not None:
        tok = gi.opaque_token(parsed)
        if tok in spelling_map:
            return spelling_map[tok]
        if source_token is not None and source_name is not None and tok == source_token:
            return source_name
    return token


def decode_live_result(
    res: Mapping[str, Any],
    spelling_map: Mapping[str, str],
    *,
    source_name: str,
    source_token: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode opaque answer and step entities AFTER the live call.

    Input spelling is allowed for an echoed unknown source token only.
    Returns `(decoded_result, raw_evidence)`.
    """
    raw_answer = res["answer"]
    raw_texts = list(res["seg_texts"])
    raw_steps = [t for t in raw_texts if t.startswith("step ")]

    decoded_answer = (
        _decode_token(
            raw_answer,
            spelling_map,
            source_name=source_name,
            source_token=source_token,
        )
        if raw_answer is not None
        else None
    )
    decoded_texts: list[str] = []
    for txt in raw_texts:
        m = _STEP_RE.match(txt)
        if m:
            idx, act, src_tok, dst_tok = m.groups()
            src_dec = _decode_token(
                src_tok,
                spelling_map,
                source_name=source_name,
                source_token=source_token,
            )
            dst_dec = _decode_token(
                dst_tok,
                spelling_map,
                source_name=source_name,
                source_token=source_token,
            )
            decoded_texts.append(f"step {idx}: op {act} on {src_dec} -> {dst_dec}")
        elif (
            txt.startswith("answer: ")
            and raw_answer is not None
            and decoded_answer is not None
        ):
            decoded_texts.append(f"answer: {decoded_answer}")
        else:
            decoded_texts.append(txt)

    decoded = dict(res)
    decoded["answer"] = decoded_answer
    decoded["seg_texts"] = decoded_texts
    raw_evidence = {
        "raw_answer": raw_answer,
        "raw_steps": raw_steps,
    }
    return decoded, raw_evidence


def _run_one_static_id(
    system: Any,
    bundle: dict[str, Any],
    static_table: Mapping[tuple[int, str], tuple[str | None, bool]],
    presence_keys: frozenset[tuple[int, str]],
    id_goal_map: Mapping[tuple[int, int], int],
    name_to_id: Mapping[str, int],
    spelling_map: Mapping[str, str],
    req: dict[str, Any],
    edges: dict[tuple[int, str], str],
    id_to_name: Mapping[int, str],
) -> tuple[dict[str, Any], list[list[Any]], dict[str, int], dict[str, Any]]:
    # Pre-encode source spelling to opaque gid token BEFORE live call.
    source_token = encode_source_token(req["source"], name_to_id)
    adapter = gi.OpaqueGoalIdAdapter(id_goal_map, name_to_id, req["exemplar"])
    ctx = dict(bundle["ctx"])
    ctx["goal_lookup_raw"] = adapter
    ctx["tombstone_table"] = static_table

    res_raw = lrg.run_live_role_guarded_demo(
        system,
        source_token,
        req["exemplar"],
        ctx,
        presence_keys=presence_keys,
        vetoed_dest_keys=bundle["vetoed_dest_keys"],
        input_fn=cs._no_reply,
        plain=True,
    )
    decoded, raw_ev = decode_live_result(
        res_raw,
        spelling_map,
        source_name=req["source"],
        source_token=source_token,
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
    stats = {
        "hits": int(adapter.hits),
        "misses": int(adapter.misses),
        "opaque_returns": int(adapter.opaque_returns),
        "matched_inverse_returns": int(adapter.matched_inverse_returns),
        "dest_reads": int(adapter.dest_reads),
    }
    return compact, gi.normalize_trace(adapter.trace, id_to_name), stats, raw_ev


def _check_raw_all_opaque_evidence(
    raw_ev_list: list[dict[str, Any]],
) -> tuple[bool, int, int]:
    """Verify every answered path has opaque raw sources, destinations, and answers."""
    n_answered = 0
    n_two_step = 0
    ok = True
    for ev in raw_ev_list:
        ans = ev["raw_answer"]
        steps = ev["raw_steps"]
        if ans is None:
            continue
        n_answered += 1
        if not fi._is_opaque_token(ans):
            ok = False
        if not steps:
            ok = False
        if len(steps) == 2:
            n_two_step += 1
        for step in steps:
            m = _STEP_RE.match(step)
            if not m:
                ok = False
                continue
            _idx, _act, src_tok, dst_tok = m.groups()
            if not fi._is_opaque_token(src_tok) or not fi._is_opaque_token(dst_tok):
                ok = False
    return ok, n_answered, n_two_step


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j159_path: Path = DEFAULT_J159_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j160-iso-") as tmp_str:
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

        # Arm 1: full J156 isolated reload with ordered trace wrapper.
        full_adapter = gb.TracingRawAdapter(ctx["goal_lookup_raw"])
        full_records: list[dict[str, Any]] = []
        full_traces: list[list[list[Any]]] = []
        full_stats: list[dict[str, int]] = []
        for req in reqs:
            rec, tr, st = gb._run_one(system, iso_bundle, full_adapter, req, edges)
            full_records.append(rec)
            full_traces.append(tr)
            full_stats.append(st)

        # Arms 2 & 3: single read-only all-opaque factual table per seed (158, 159).
        id_arms: dict[int, dict[str, Any]] = {}
        for seed in PERM_SEEDS:
            name_to_id, id_goal_map, id_to_name = gi.build_opaque_id_map(
                snap_payload, inverse_map, forward_actions, seed
            )
            static_table = build_static_opaque_table(tombstone_table, name_to_id)
            table_id_before = id(static_table)
            digest_before = _table_digest(static_table)
            presence_keys = gi.build_dual_presence_keys(tombstone_table, name_to_id)
            spelling_map = fi.build_snapshot_spelling_map(
                raw_store, tombstone_table, name_to_id
            )
            recs: list[dict[str, Any]] = []
            trs: list[list[list[Any]]] = []
            sts: list[dict[str, int]] = []
            raw_evs: list[dict[str, Any]] = []
            for req in reqs:
                rec, tr, st, raw_ev = _run_one_static_id(
                    system,
                    iso_bundle,
                    static_table,
                    presence_keys,
                    id_goal_map,
                    name_to_id,
                    spelling_map,
                    req,
                    edges,
                    id_to_name,
                )
                recs.append(rec)
                trs.append(tr)
                sts.append(st)
                raw_evs.append(raw_ev)
            digest_after = _table_digest(static_table)
            single_unchanged = (
                id(static_table) == table_id_before and digest_before == digest_after
            )
            id_arms[seed] = {
                "name_to_id": name_to_id,
                "id_goal_map": id_goal_map,
                "id_to_name": id_to_name,
                "static_table": static_table,
                "table_keys": len(static_table),
                "table_digest": digest_before,
                "single_unchanged": single_unchanged,
                "presence_keys": presence_keys,
                "spelling_map": spelling_map,
                "records": recs,
                "traces": trs,
                "stats": sts,
                "raw_evidence": raw_evs,
            }

        # Negative control: invert membership at first actually probed key for seed 158.
        arm158 = id_arms[158]
        inv_records: list[dict[str, Any]] = []
        inv_traces: list[list[list[Any]]] = []
        inv_stats: list[dict[str, int]] = []
        inv_flipped: list[list[Any]] = []
        for req, base_tr in zip(reqs, full_traces):
            if not base_tr:
                continue
            first_act, first_key, first_hit = base_tr[0]
            local_name_to_id = arm158["name_to_id"]
            if first_key in local_name_to_id:
                first_id = local_name_to_id[first_key]
            else:
                first_id = absent_source_id(local_name_to_id)
                local_name_to_id = dict(local_name_to_id)
                local_name_to_id[first_key] = first_id
            flipped_map = gi.make_inverted_id_goal_map(
                arm158["id_goal_map"], (first_act, first_id)
            )
            rec, tr, st, _raw_ev = _run_one_static_id(
                system,
                iso_bundle,
                arm158["static_table"],
                arm158["presence_keys"],
                flipped_map,
                local_name_to_id,
                arm158["spelling_map"],
                req,
                edges,
                arm158["id_to_name"],
            )
            inv_records.append(rec)
            inv_traces.append(tr)
            inv_stats.append(st)
            inv_flipped.append([int(first_act), str(first_key), bool(first_hit)])

    full_summary = gb._summarize(full_records, full_stats)
    id158_summary = gi._summarize_id(id_arms[158]["records"], id_arms[158]["stats"])
    id159_summary = gi._summarize_id(id_arms[159]["records"], id_arms[159]["stats"])
    inv_summary = gi._summarize_id(inv_records, inv_stats)

    # Compare full vs J159 saved replay.
    j159_data = json.loads(j159_path.read_text(encoding="utf-8"))
    j159_rows = j159_data["records"]["full"]
    j159_mismatches = sum(1 for a, b in zip(full_records, j159_rows) if a != b)

    # Compare both decoded ID arms vs full compact rows and ordered normalized traces.
    row_mismatches_158 = [
        i for i, (a, b) in enumerate(zip(full_records, id_arms[158]["records"])) if a != b
    ]
    trace_mismatches_158 = [
        i for i, (a, b) in enumerate(zip(full_traces, id_arms[158]["traces"])) if a != b
    ]
    row_mismatches_159 = [
        i for i, (a, b) in enumerate(zip(full_records, id_arms[159]["records"])) if a != b
    ]
    trace_mismatches_159 = [
        i for i, (a, b) in enumerate(zip(full_traces, id_arms[159]["traces"])) if a != b
    ]

    opaque_ok_158, n_ans_158, n_2step_158 = _check_raw_all_opaque_evidence(
        id_arms[158]["raw_evidence"]
    )
    opaque_ok_159, n_ans_159, n_2step_159 = _check_raw_all_opaque_evidence(
        id_arms[159]["raw_evidence"]
    )

    one_check_full = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(full_records, full_traces)
    )
    one_check_158 = all(
        r["rr"] == r["mc"] == len(tr)
        for r, tr in zip(id_arms[158]["records"], id_arms[158]["traces"])
    )
    one_check_159 = all(
        r["rr"] == r["mc"] == len(tr)
        for r, tr in zip(id_arms[159]["records"], id_arms[159]["traces"])
    )
    one_check_inv = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(inv_records, inv_traces)
    )

    no_aliases_158 = fi._no_aliases_in_decoded(id_arms[158]["records"])
    no_aliases_159 = fi._no_aliases_in_decoded(id_arms[159]["records"])

    inv_all_conflict_abstain = (
        len(inv_records) == 292
        and all(
            r["cf"] == 1
            and r["out"] == "abstain"
            and r["ans"] is None
            and r["vo"] == 1
            and r["nf"] == 0
            and r["rsn"] == "goal_index_conflict"
            and len(r["txt"]) == 1
            and r["txt"][0].startswith("abstained: goal-index conflict")
            for r in inv_records
        )
    )

    gates = {
        "complete_coverage_330": (
            len(full_records)
            == len(id_arms[158]["records"])
            == len(id_arms[159]["records"])
            == EXPECTED_TOTAL
        ),
        "full_matches_j159": (
            len(full_records) == len(j159_rows) == EXPECTED_TOTAL and j159_mismatches == 0
        ),
        "id158_row_parity": len(row_mismatches_158) == 0,
        "id158_trace_parity": len(trace_mismatches_158) == 0,
        "id159_row_parity": len(row_mismatches_159) == 0,
        "id159_trace_parity": len(trace_mismatches_159) == 0,
        "correct_130_and_29_two_step": (
            id158_summary["correct"] == 130
            and id159_summary["correct"] == 130
            and n_ans_158 == 130
            and n_ans_159 == 130
            and n_2step_158 == 29
            and n_2step_159 == 29
        ),
        "opaque_raw_sources_destinations_answers": opaque_ok_158 and opaque_ok_159,
        "no_aliases_in_decoded_outputs": no_aliases_158 and no_aliases_159,
        "single_unchanged_table_per_seed": (
            id_arms[158]["single_unchanged"]
            and id_arms[159]["single_unchanged"]
            and id_arms[158]["table_keys"] == 166
            and id_arms[159]["table_keys"] == 166
        ),
        "zero_wrong_answers_and_facts": (
            full_summary["wrong"] == 0
            and full_summary["wrong_facts"] == 0
            and id158_summary["wrong"] == 0
            and id158_summary["wrong_facts"] == 0
            and id159_summary["wrong"] == 0
            and id159_summary["wrong_facts"] == 0
            and inv_summary["wrong"] == 0
            and inv_summary["wrong_facts"] == 0
        ),
        "visuals_complete": (
            full_summary["visuals_ok"]
            and id158_summary["visuals_ok"]
            and id159_summary["visuals_ok"]
            and inv_summary["visuals_ok"]
        ),
        "one_membership_check_per_probe": (
            one_check_full and one_check_158 and one_check_159 and one_check_inv
        ),
        "inverted_controls_conflict_and_abstain": inv_all_conflict_abstain,
    }
    all_pass = all(gates.values())

    # Intern probe tuples to keep JSON compact and well under 800 KB.
    probe_vocab: list[list[Any]] = []
    probe_index: dict[tuple[int, str, bool], int] = {}

    def _intern(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for act, key, hit in tr:
            tup = (int(act), str(key), bool(hit))
            idx = probe_index.get(tup)
            if idx is None:
                idx = len(probe_vocab)
                probe_index[tup] = idx
                probe_vocab.append([tup[0], tup[1], tup[2]])
            out.append(idx)
        return out

    full_traces_interned = [_intern(t) for t in full_traces]
    id158_traces_interned = [_intern(t) for t in id_arms[158]["traces"]]
    id159_traces_interned = [_intern(t) for t in id_arms[159]["traces"]]
    inv_traces_interned = [_intern(t) for t in inv_traces]
    inv_flipped_interned = _intern(inv_flipped)

    report = {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "perm_seeds": list(PERM_SEEDS),
            "opaque_prefix": OPAQUE_PREFIX,
            "query_mode": "cold_no_reply",
            "n_vocab": len(id_arms[158]["name_to_id"]),
            "n_goal_map_keys": len(id_arms[158]["id_goal_map"]),
            "n_dual_presence_keys": len(id_arms[158]["presence_keys"]),
            "n_static_table_keys": {
                "id_158": id_arms[158]["table_keys"],
                "id_159": id_arms[159]["table_keys"],
            },
            "static_table_sha256": {
                "id_158": id_arms[158]["table_digest"],
                "id_159": id_arms[159]["table_digest"],
            },
            "single_unchanged_table": {
                "id_158": id_arms[158]["single_unchanged"],
                "id_159": id_arms[159]["single_unchanged"],
            },
            "absent_source_id": absent_source_id(id_arms[158]["name_to_id"]),
            "snapshot_bytes": snap_meta["bytes"],
            "snapshot_sha256": snap_meta["sha256"],
        },
        "return_counts": {
            key: [[st["opaque_returns"], st["matched_inverse_returns"]] for st in stats]
            for key, stats in (
                ("id_158", id_arms[158]["stats"]),
                ("id_159", id_arms[159]["stats"]),
                ("inverted_control", inv_stats),
            )
        },
        "summaries": {
            "full": full_summary,
            "id_158": id158_summary,
            "id_159": id159_summary,
            "inverted_control": inv_summary,
        },
        "parity": {
            "j159_mismatches": j159_mismatches,
            "full_vs_id158_row_mismatches": len(row_mismatches_158),
            "full_vs_id158_trace_mismatches": len(trace_mismatches_158),
            "full_vs_id159_row_mismatches": len(row_mismatches_159),
            "full_vs_id159_trace_mismatches": len(trace_mismatches_159),
            "n_answered_158": n_ans_158,
            "n_two_step_158": n_2step_158,
            "n_answered_159": n_ans_159,
            "n_two_step_159": n_2step_159,
            "n_inverted_eligible": len(inv_records),
        },
        "gates": gates,
        "all_pass": all_pass,
        "scorer_only": {
            "spelling_maps": {
                "id_158": id_arms[158]["spelling_map"],
                "id_159": id_arms[159]["spelling_map"],
            }
        },
        "raw_evidence": {
            "id_158": [
                {"index": i, "ans": ev["raw_answer"], "steps": ev["raw_steps"]}
                for i, ev in enumerate(id_arms[158]["raw_evidence"])
                if ev["raw_answer"] is not None or ev["raw_steps"]
            ],
            "id_159": [
                {"index": i, "ans": ev["raw_answer"], "steps": ev["raw_steps"]}
                for i, ev in enumerate(id_arms[159]["raw_evidence"])
                if ev["raw_answer"] is not None or ev["raw_steps"]
            ],
        },
        "probe_vocab": probe_vocab,
        "records": {
            "full": full_records,
            "id158_overrides": [
                {"index": i, "row": id_arms[158]["records"][i]} for i in row_mismatches_158
            ],
            "id159_overrides": [
                {"index": i, "row": id_arms[159]["records"][i]} for i in row_mismatches_159
            ],
            "inverted_control": inv_records,
        },
        "traces": {
            "full": full_traces_interned,
            "id158_overrides": [
                {"index": i, "trace": id_arms[158]["traces"][i]} for i in trace_mismatches_158
            ],
            "id159_overrides": [
                {"index": i, "trace": id_arms[159]["traces"][i]} for i in trace_mismatches_159
            ],
            "inverted_control": inv_traces_interned,
            "inverted_flipped": inv_flipped_interned,
        },
    }

    raw_report = json.dumps(report, separators=(",", ":"), ensure_ascii=True)
    if len(raw_report.encode("utf-8")) > JSON_SIZE_LIMIT:
        raise RuntimeError(f"Results JSON exceeds {JSON_SIZE_LIMIT} bytes: {len(raw_report)}")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(raw_report + "\n", encoding="utf-8")

    md_lines = [
        f"# {EXPERIMENT}",
        "",
        "Tests whether source spelling can also disappear from factual traversal by",
        "building ONE read-only all-opaque factual table (`MappingProxyType`) per seed",
        "(permutations 158 and 159), reusing it unchanged across all 330 requests, and",
        "pre-encoding each request's source spelling to a `gid` token (or reserved",
        "absent ID for unknown sources) before the live call.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Vocabulary size: **{len(id_arms[158]['name_to_id'])}**",
        f"- Static table keys (per seed): **{id_arms[158]['table_keys']}** / **{id_arms[159]['table_keys']}**",
        f"- Single unchanged table per seed: **{gates['single_unchanged_table_per_seed']}**",
        f"- Full vs J159 mismatches: **{j159_mismatches}** / {EXPECTED_TOTAL}",
        f"- Full vs ID-158 row/trace mismatches: **{len(row_mismatches_158)}** / **{len(trace_mismatches_158)}**",
        f"- Full vs ID-159 row/trace mismatches: **{len(row_mismatches_159)}** / **{len(trace_mismatches_159)}**",
        f"- ID-158 score: **{id158_summary['correct']}** correct (**{n_2step_158}** two-step), **{id158_summary['abstain']}** abstain, **{id158_summary['wrong']}** wrong, **{id158_summary['wrong_facts']}** wrong facts",
        f"- ID-159 score: **{id159_summary['correct']}** correct (**{n_2step_159}** two-step), **{id159_summary['abstain']}** abstain, **{id159_summary['wrong']}** wrong, **{id159_summary['wrong_facts']}** wrong facts",
        f"- Opaque raw sources, destinations, and answers verified: **{gates['opaque_raw_sources_destinations_answers']}**",
        f"- No aliases in decoded outputs: **{gates['no_aliases_in_decoded_outputs']}**",
        f"- Inverted controls (seed 158): **{len(inv_records)}** eligible, **{inv_summary['conflicts_flagged']}** conflicts flagged, **{inv_summary['abstain']}** abstain, **{inv_summary['wrong']}** wrong, **{inv_summary['wrong_facts']}** wrong facts",
        f"- Visuals complete: **{gates['visuals_complete']}**",
        f"- One membership check per probe: **{gates['one_membership_check_per_probe']}**",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "## Disclosures",
        "",
        "- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.",
        "- Retained original exemplar, J158 goal adapter, independent dual presence keys, role veto, and local lookups unchanged.",
        "- Pre-call name encoder maps each source spelling to a `gid` token (or reserved absent ID outside the map for unknown sources).",
        "- Post-call decoder maps opaque tokens back to snapshot spellings (input spelling allowed for echoed unknown source only). No latency or total-read equivalence claim is made.",
        "- External names matching `gid` followed by digits are reserved and rejected.",
        "",
    ]
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args(argv)
    report = evaluate(args.data_root)
    print(
        json.dumps(
            {
                "all_pass": report["all_pass"],
                "gates": report["gates"],
                "parity": report["parity"],
                "id_158_summary": report["summaries"]["id_158"],
                "id_159_summary": report["summaries"]["id_159"],
                "inverted_summary": report["summaries"]["inverted_control"],
            },
            indent=2,
        )
    )
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
