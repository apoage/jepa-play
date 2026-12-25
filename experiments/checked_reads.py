"""Verify external reads on demand using learned inverses (J111).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links (166 directed keys)
unchanged as an opaque callable lookup only.

Wraps the opaque lookup in ``InverseCheckedLookup``: for every hit
``(action, entity) -> res``, it fetches the learned inverse
``(inverse_map[action], res) -> back`` (no recursion) and checks
``nav.key(back) == nav.key(entity)``. Missing back-link, missing inverse, or
disagreement returns ``None`` before the J106 blind reader sees the fact.

Clean benchmark:
- Runs J106 primary familiar-goal blind reads with ``InverseCheckedLookup`` on
  all 330 external requests, comparing answers, text digests, and visual
  digests against saved J106 ``primary_clean`` external rows.

Stress benchmark (single-key post-compile corruption, no global recompile):
- For each of the 166 directed stored keys ``(act, src_key)``, replaces its
  value with the next distinct destination cyclically among that action's
  sorted normalized source keys.
- Runs just the one direct 1-hop request for that edge and its familiar target
  exemplar from the J106 external suite, with (``checked``) and without
  (``raw``) ``InverseCheckedLookup``, using unchanged J106 request execution
  and ordered async visual stream.

Trusted J31 ``perm`` and atlas are used ONLY for benchmark query construction
and independent segment audit.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.checked_reads \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import action_support as a93
from experiments import anonymous_store as a100
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/checked-reads.json"
OUT_MD_PATH = ROOT / "notes/results/checked-reads.md"
J106_JSON_PATH = br.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_MAX_CLEAN_CALLS = 1000
REQUIRED_MIN_RAW_BAD_CASES = 150


class InverseCheckedLookup:
    """Opaque lookup wrapper that verifies each hit via its learned inverse.

    Never recurses: the inverse lookup goes straight to ``base_lookup``.
    Returns ``None`` on missing inverse, missing back-link, or mismatch.
    """

    def __init__(
        self,
        base_lookup: Callable[[int, str], str | None],
        inverse_map: dict[int, int],
    ) -> None:
        self._base = base_lookup
        self._inv = {int(k): int(v) for k, v in inverse_map.items()}
        self.base_calls: int = 0
        self.verify_calls: int = 0
        self.verify_pass: int = 0
        self.verify_mismatch: int = 0
        self.verify_missing: int = 0
        self.verify_no_inverse: int = 0
        self.trace: list[list[Any]] = []

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        res = self._base(act, entity)
        self.base_calls += 1
        if res is None:
            self.trace.append([act, entity, None, "miss", None, None])
            return None
        inv_act = self._inv.get(act)
        if inv_act is None:
            self.verify_no_inverse += 1
            self.trace.append([act, entity, res, "no_inv", None, None])
            return None
        back = self._base(inv_act, res)
        self.verify_calls += 1
        if back is None:
            self.verify_missing += 1
            self.trace.append([act, entity, res, "missing_back", inv_act, None])
            return None
        if nav.key(back) != nav.key(entity):
            self.verify_mismatch += 1
            self.trace.append([act, entity, res, "mismatch", inv_act, back])
            return None
        self.verify_pass += 1
        self.trace.append([act, entity, res, "ok", inv_act, back])
        return res

    @property
    def total_calls(self) -> int:
        return self.base_calls + self.verify_calls


def _digest_list(items: list[str]) -> str:
    payload = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def build_single_key_faults(
    store: dict[tuple[int, str], str],
    ext_queries: list[dict[str, Any]],
    trusted_perm: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Generate one single-key cyclic fault for each of the 166 directed keys.

    For each ``(act, src_key)`` sorted by ``(act, src_key)``, replaces its value
    with the value of the next key cyclically in that action's sorted source
    keys whose normalized destination differs from the original destination.
    Matches the unique direct 1-hop external query from ``ext_queries``.
    """
    cap, city_back, adj, adj_back = (int(x) for x in trusted_perm)
    action_pair = {
        cap: (0, 1),
        city_back: (1, 0),
        adj: (0, 2),
        adj_back: (2, 0),
    }

    query_by_pair_src: dict[tuple[tuple[int, int], str], dict[str, Any]] = {}
    for q in ext_queries:
        k = (tuple(int(x) for x in q["pair"]), nav.key(q["source"]))
        query_by_pair_src[k] = q

    keys_by_action: dict[int, list[str]] = {}
    for act, src_k in store:
        keys_by_action.setdefault(int(act), []).append(src_k)
    for act in keys_by_action:
        keys_by_action[act].sort()

    faults: list[dict[str, Any]] = []
    fid = 0
    for act in sorted(keys_by_action):
        src_list = keys_by_action[act]
        n = len(src_list)
        pair = action_pair[act]
        for idx, src_k in enumerate(src_list):
            orig_val = store[(act, src_k)]
            orig_dst_k = nav.key(orig_val)
            rep_val = None
            rep_from_src = None
            for step in range(1, n):
                cand_src = src_list[(idx + step) % n]
                cand_val = store[(act, cand_src)]
                if nav.key(cand_val) != orig_dst_k:
                    rep_val = cand_val
                    rep_from_src = cand_src
                    break
            if rep_val is None or rep_from_src is None:
                raise ValueError(f"No distinct replacement found for ({act}, {src_k})")
            q = query_by_pair_src[(pair, src_k)]
            faults.append({
                "fid": fid,
                "action": act,
                "src_key": src_k,
                "orig_val": orig_val,
                "rep_val": rep_val,
                "rep_from_src": rep_from_src,
                "qid": q["qid"],
                "pair": list(pair),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
            })
            fid += 1
    return faults


def _run_checked_clean(
    system: le.LiveSystem,
    ext_queries: list[dict[str, Any]],
    *,
    clean_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for q in ext_queries:
            checker = InverseCheckedLookup(clean_lookup, inverse_map)
            ans, segs, cache, inferred_state = br.run_blind_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=q["qid"],
                base_lookup=checker,
                plans_by_goal=plans_by_goal,
                action_candidates=action_candidates,
                basis=basis,
                mode="primary",
                n_actions=n_actions,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            records.append({
                "qid": q["qid"],
                "suite": q["suite"],
                "pair": list(q["pair"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "answer": ans,
                "inferred_state": inferred_state,
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls,
                "total_calls": checker.total_calls,
                "verify_pass": checker.verify_pass,
                "verify_mismatch": checker.verify_mismatch,
                "verify_missing": checker.verify_missing,
                "verify_no_inverse": checker.verify_no_inverse,
                "returned_facts": len(facts),
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": _digest_list(seg_texts),
                "trace": checker.trace,
            })
    finally:
        tiles = stream.close()

    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        q_tiles = tiles_by_q.get(rec["qid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = _digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records


def _run_fault_arm(
    system: le.LiveSystem,
    faults: list[dict[str, Any]],
    *,
    clean_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    use_checker: bool,
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for f in faults:
            fault_store = dict(clean_store)
            fault_store[(f["action"], f["src_key"])] = f["rep_val"]
            raw_lookup = a100.make_dict_lookup(fault_store)
            checker: InverseCheckedLookup | None = None
            base_lookup: Callable[[int, str], str | None] = raw_lookup
            if use_checker:
                checker = InverseCheckedLookup(raw_lookup, inverse_map)
                base_lookup = checker
            ans, segs, cache, inferred_state = br.run_blind_request(
                system,
                f["source"],
                f["exemplar"],
                query_id=f["fid"],
                base_lookup=base_lookup,
                plans_by_goal=plans_by_goal,
                action_candidates=action_candidates,
                basis=basis,
                mode="primary",
                n_actions=n_actions,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            records.append({
                "fid": f["fid"],
                "qid": f["qid"],
                "action": f["action"],
                "src_key": f["src_key"],
                "orig_val": f["orig_val"],
                "rep_val": f["rep_val"],
                "pair": list(f["pair"]),
                "source": f["source"],
                "exemplar": f["exemplar"],
                "expected": f["expected"],
                "answer": ans,
                "inferred_state": inferred_state,
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls if checker else 0,
                "total_calls": checker.total_calls if checker else cache.total_calls,
                "verify_pass": checker.verify_pass if checker else 0,
                "verify_mismatch": checker.verify_mismatch if checker else 0,
                "verify_missing": checker.verify_missing if checker else 0,
                "verify_no_inverse": checker.verify_no_inverse if checker else 0,
                "returned_facts": len(facts),
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": _digest_list(seg_texts),
                "trace": checker.trace if checker else cache.trace,
            })
    finally:
        tiles = stream.close()

    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        q_tiles = tiles_by_q.get(rec["fid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = _digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records


def _outcome(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def _summarize_clean(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [_outcome(r["answer"], r["expected"]) for r in records]
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": sum(o == "wrong" for o in outcomes),
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "returned_facts": sum(r["returned_facts"] for r in records),
        "bad_intermediate": sum(r["bad_intermediate"] for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _summarize_fault(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [_outcome(r["answer"], r["expected"]) for r in records]
    bad_final_cases = sum(o == "wrong" for o in outcomes)
    bad_inter_cases = sum(r["bad_intermediate"] > 0 for r in records)
    bad_any_cases = sum(
        o == "wrong" or r["bad_intermediate"] > 0 for o, r in zip(outcomes, records, strict=True)
    )
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": bad_final_cases,
        "bad_final_cases": bad_final_cases,
        "bad_intermediate_cases": bad_inter_cases,
        "bad_intermediate": sum(r["bad_intermediate"] for r in records),
        "bad_fact_cases": bad_any_cases,
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "returned_facts": sum(r["returned_facts"] for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _compact_clean_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["qid"],
            r["pair"],
            _outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["total_calls"],
            r["returned_facts"],
            r["bad_intermediate"],
            r["n_segments"],
            r["n_tiles"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["trace"],
        ]
        for r in records
    ]


def _compact_fault_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["fid"],
            r["qid"],
            r["action"],
            r["pair"],
            _outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["total_calls"],
            r["returned_facts"],
            r["bad_intermediate"],
            r["n_segments"],
            r["n_tiles"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["orig_val"],
            r["rep_val"],
            r["trace"],
        ]
        for r in records
    ]


def compare_to_j106_clean(
    clean_rows: list[list[Any]],
    j106_path: Path = J106_JSON_PATH,
) -> dict[str, Any]:
    """Compare clean checked 330 rows against saved J106 primary_clean external rows."""
    if not j106_path.exists():
        return {"compared": False, "reason": "j106_json_missing"}
    j106 = json.loads(j106_path.read_text(encoding="utf-8"))
    ref_ext = [r for r in j106["cases"]["primary_clean"] if r[1] == "external"]
    if len(clean_rows) != len(ref_ext):
        return {
            "compared": False,
            "reason": "row_count_mismatch",
            "checked_rows": len(clean_rows),
            "j106_rows": len(ref_ext),
        }
    answer_mismatches = 0
    text_digest_diffs = 0
    tile_digest_diffs = 0
    for cr, rr in zip(clean_rows, ref_ext, strict=True):
        # J106 schema: qid(0), suite(1), pair(2), outcome(3), ..., text_digest(17), tile_digest(18), source(19), exemplar(20), expected(21), answer(22)
        if (cr[0], cr[1], cr[13], cr[14], cr[15]) != (rr[0], rr[2], rr[19], rr[20], rr[21]):
            raise ValueError(f"Case identity mismatch vs J106 at qid={cr[0]}")
        if cr[16] != rr[22]:
            answer_mismatches += 1
        if cr[11] != rr[17]:
            text_digest_diffs += 1
        if cr[12] != rr[18]:
            tile_digest_diffs += 1
    return {
        "compared": True,
        "total_cases": len(clean_rows),
        "exact_answer_match": answer_mismatches == 0,
        "exact_text_digest_match": text_digest_diffs == 0,
        "exact_tile_digest_match": tile_digest_diffs == 0,
        "answer_mismatches": answer_mismatches,
        "text_digest_diffs": text_digest_diffs,
        "tile_digest_diffs": tile_digest_diffs,
        "j106_clean_store_calls": j106["summary"]["primary_clean"]["store_calls"],
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j106_path: Path = J106_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    system = bundle.system
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state
    n_states = int(codes.shape[0])
    n_actions = int(maps.shape[0])

    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    local_bags, startup_lookups = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(data_root)
    centroids_static, _local_cov = s97.build_local_centroids(
        local_bags_by_action, by_key, collisions
    )

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    perm_idx = np.random.default_rng(SHUFFLE_SEED).permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    primary_store, _primary_spellings, primary_compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )

    plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(primary_store)

    # --- Freeze complete. Atlas and trusted perm used for benchmark & audit only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, training = a93._build_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    clean_rec = _run_checked_clean(
        system,
        ext_queries,
        clean_lookup=clean_lookup,
        inverse_map=inverse_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    faults = build_single_key_faults(primary_store, ext_queries, trusted_perm)
    stress_checked_rec = _run_fault_arm(
        system,
        faults,
        clean_store=primary_store,
        inverse_map=inverse_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        use_checker=True,
        depth=DEPTH,
    )
    stress_raw_rec = _run_fault_arm(
        system,
        faults,
        clean_store=primary_store,
        inverse_map=inverse_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        use_checker=False,
        depth=DEPTH,
    )

    clean_rows = _compact_clean_rows(clean_rec)
    stress_checked_rows = _compact_fault_rows(stress_checked_rec)
    stress_raw_rows = _compact_fault_rows(stress_raw_rec)

    clean_sum = _summarize_clean(clean_rec)
    stress_checked_sum = _summarize_fault(stress_checked_rec)
    stress_raw_sum = _summarize_fault(stress_raw_rec)
    j106_cmp = compare_to_j106_clean(clean_rows, j106_path=j106_path)

    gates = {
        "exact_match_j106_clean": (
            bool(j106_cmp.get("exact_answer_match"))
            and bool(j106_cmp.get("exact_text_digest_match"))
            and bool(j106_cmp.get("exact_tile_digest_match"))
        ),
        "clean_le_1000_calls": clean_sum["total_calls"] <= REQUIRED_MAX_CLEAN_CALLS,
        "checked_zero_wrong_or_bad_intermediate": (
            clean_sum["wrong"] == 0
            and clean_sum["bad_intermediate"] == 0
            and stress_checked_sum["wrong"] == 0
            and stress_checked_sum["bad_intermediate"] == 0
        ),
        "checked_all_166_faults_abstain": (
            stress_checked_sum["total"] == 166
            and stress_checked_sum["abstain"] == 166
        ),
        "raw_ge_150_bad_fact_cases": stress_raw_sum["bad_fact_cases"] >= REQUIRED_MIN_RAW_BAD_CASES,
        "visuals_complete_ordered_all": (
            clean_sum["visuals_all_ok"]
            and stress_checked_sum["visuals_all_ok"]
            and stress_raw_sum["visuals_all_ok"]
        ),
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_external": len(ext_queries),
            "n_faults": len(faults),
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "j106_comparison": j106_cmp,
        "summary": {
            "clean_checked": clean_sum,
            "stress_checked": stress_checked_sum,
            "stress_raw": stress_raw_sum,
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with prefiltered J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys). "
            "Stress tests direct 1-hop queries under single-key one-sided "
            "corruption only; no guarantee about coherent two-sided "
            "substitutions or ground-truth correctness."
        ),
        "clean_schema": [
            "qid", "pair", "outcome", "reader_calls", "verify_calls",
            "total_calls", "returned_facts", "bad_intermediate",
            "segments", "tiles", "visuals_ok", "text_digest", "tile_digest",
            "source", "exemplar", "expected", "answer", "trace",
        ],
        "fault_schema": [
            "fid", "qid", "action", "pair", "outcome", "reader_calls",
            "verify_calls", "total_calls", "returned_facts", "bad_intermediate",
            "segments", "tiles", "visuals_ok", "text_digest", "tile_digest",
            "source", "exemplar", "expected", "answer", "orig_val", "rep_val",
            "trace",
        ],
        "cases": {
            "clean_checked": clean_rows,
            "stress_checked": stress_checked_rows,
            "stress_raw": stress_raw_rows,
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    cc = s["clean_checked"]
    sc = s["stress_checked"]
    sr = s["stress_raw"]
    jc = report["j106_comparison"]
    g = report["gates"]

    lines = [
        "# J111 Checked Reads (Verify External Reads on Demand)",
        "",
        "Wraps J100's 83 clean anonymous bidirectional links (166 directed keys) with `InverseCheckedLookup`: every hit is checked by fetching its learned inverse and comparing normalized results before the J106 blind reader sees the fact.",
        "",
        "## Clean Benchmark (330 external requests)",
        "| Arm | Total | Correct | Abstain | Wrong | Reader calls | Verify calls | Total calls | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| clean_checked | {cc['total']} | {cc['correct']} | {cc['abstain']} | {cc['wrong']} | {cc['reader_calls']} | {cc['verify_calls']} | {cc['total_calls']} | {cc['returned_facts']} | {cc['bad_intermediate']} | {cc['visuals_all_ok']} |",
        "",
        f"- Exact answer match vs J106 clean: `{jc.get('exact_answer_match')}` (mismatches: `{jc.get('answer_mismatches')}`)",
        f"- Text digest match vs J106 clean: `{jc.get('exact_text_digest_match')}` (diffs: `{jc.get('text_digest_diffs')}`)",
        f"- Tile digest match vs J106 clean: `{jc.get('exact_tile_digest_match')}` (diffs: `{jc.get('tile_digest_diffs')}`)",
        f"- J106 clean store calls: `{jc.get('j106_clean_store_calls')}` (checked total: `{cc['total_calls']}`)",
        "",
        "## Stress Benchmark (166 single-key cyclic faults, direct 1-hop requests)",
        "| Arm | Total | Correct | Abstain | Bad final | Bad inter cases | Bad fact cases | Reader calls | Verify calls | Total calls | Facts | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| stress_checked | {sc['total']} | {sc['correct']} | {sc['abstain']} | {sc['bad_final_cases']} | {sc['bad_intermediate_cases']} | {sc['bad_fact_cases']} | {sc['reader_calls']} | {sc['verify_calls']} | {sc['total_calls']} | {sc['returned_facts']} | {sc['visuals_all_ok']} |",
        f"| stress_raw | {sr['total']} | {sr['correct']} | {sr['abstain']} | {sr['bad_final_cases']} | {sr['bad_intermediate_cases']} | {sr['bad_fact_cases']} | {sr['reader_calls']} | {sr['verify_calls']} | {sr['total_calls']} | {sr['returned_facts']} | {sr['visuals_all_ok']} |",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j106-json", type=Path, default=J106_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j106_path=args.j106_json)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "j106_comparison": report["j106_comparison"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
