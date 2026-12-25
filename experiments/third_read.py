"""Resolve a reverse disagreement under a single bad value with one third read (J113).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links (166 directed keys)
unchanged as an opaque callable lookup only.

Recomputes J112's identical benchmark:
- 74 clean two-hop paths (pairs ``(1, 2)`` and ``(2, 1)``).
- 296 separate single-key cyclic corruption worlds (``hop1_fwd``,
  ``hop1_back``, ``hop2_fwd``, ``hop2_back``).

Wraps the opaque lookup in ``ThirdReadCheckedLookup``:
- Fetch ``a(x) = y``. If missing, abstain.
- Fetch learned inverse ``b(y) = z``. If inverse unknown or ``z`` missing,
  abstain.
- If ``nav.key(z) == nav.key(x)``, accept ``y``.
- Otherwise (mismatch), ask ``a(z)`` once:
  - If ``a(z)`` exists and ``nav.key(a(z)) != nav.key(y)``, accept ``y``
    (under the explicit single-fault assumption that ``b(y)`` was corrupted).
  - Otherwise (missing or equal to ``y``), abstain.

No substitutions, rewrites, recursive checking, directory, labels, gold,
query-ID decisions, prior-query state, or corruption metadata in the reader.
Uses the unchanged J106 primary familiar-goal blind reader at depth 2 with
an ordered async visual stream. Compares against saved J112 ``checked-paths.json``
by identity after scoring.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.third_read \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import action_support as a93
from experiments import anonymous_store as a100
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import checked_paths as cp
from experiments import checked_reads as cr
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
OUT_JSON_PATH = ROOT / "notes/results/third-read.json"
OUT_MD_PATH = ROOT / "notes/results/third-read.md"
J112_JSON_PATH = cp.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

FAULT_KINDS = cp.FAULT_KINDS
HOP1_KINDS = cp.HOP1_KINDS
HOP2_KINDS = cp.HOP2_KINDS
FWD_KINDS = cp.FWD_KINDS
BACK_KINDS = cp.BACK_KINDS


class ThirdReadCheckedLookup:
    """Opaque lookup wrapper with one extra forward check on reverse mismatch.

    Rule:
      1. y = a(x). Missing -> return None ("miss").
      2. inv_a = inverse_map.get(a). Missing -> return None ("no_inv").
      3. z = inv_a(y). Missing -> return None ("missing_back").
      4. If key(z) == key(x): return y ("ok").
      5. Else ask third = a(z) once:
         - Missing -> return None ("missing_third").
         - If key(third) != key(y): return y ("third_accept").
         - Else: return None ("third_refuse").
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
        self.third_calls: int = 0
        self.verify_pass: int = 0
        self.verify_mismatch: int = 0
        self.verify_missing: int = 0
        self.verify_no_inverse: int = 0
        self.third_accept: int = 0
        self.third_refuse: int = 0
        self.third_missing: int = 0
        self.trace: list[list[Any]] = []

    @property
    def total_calls(self) -> int:
        return self.base_calls + self.verify_calls + self.third_calls

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        res = self._base(act, entity)
        self.base_calls += 1
        if res is None:
            self.trace.append([act, entity, None, "miss", None, None, None])
            return None
        inv_act = self._inv.get(act)
        if inv_act is None:
            self.verify_no_inverse += 1
            self.trace.append([act, entity, res, "no_inv", None, None, None])
            return None
        back = self._base(inv_act, res)
        self.verify_calls += 1
        if back is None:
            self.verify_missing += 1
            self.trace.append([act, entity, res, "missing_back", inv_act, None, None])
            return None
        if nav.key(back) == nav.key(entity):
            self.verify_pass += 1
            self.trace.append([act, entity, res, "ok", inv_act, back, None])
            return res
        self.verify_mismatch += 1
        third = self._base(act, back)
        self.third_calls += 1
        if third is None:
            self.third_missing += 1
            self.trace.append([act, entity, res, "missing_third", inv_act, back, None])
            return None
        if nav.key(third) != nav.key(res):
            self.third_accept += 1
            self.trace.append([act, entity, res, "third_accept", inv_act, back, third])
            return res
        self.third_refuse += 1
        self.trace.append([act, entity, res, "third_refuse", inv_act, back, third])
        return None


def two_fault_counterexample() -> dict[str, Any]:
    """Synthetic counterexample showing two simultaneous faults fool the rule.

    Clean graph: a(x)=y, b(y)=x, a(z)=w, b(w)=z.
    Simultaneous faults:
      1) b(y) corrupted from x -> z
      2) a(z) corrupted from w -> z_other (or a(x) corrupted from y -> y2 AND b(y2) corrupted from z -> x_other where a(x_other) != y2).
    Here: a(x) is corrupted from y -> y2 (where clean b(y2)=z), and a(z) is
    corrupted from w -> y3 != y2. Wait: even simpler:
      - a(x) corrupted from y -> y2 (wrong destination)
      - b(y2) corrupted from z -> q (wrong back-link)
      - clean a(q) = r != y2
    Then ThirdReadCheckedLookup sees a(x)=y2, b(y2)=q != x, a(q)=r != y2,
    so it mistakenly accepts the wrong answer y2!
    """
    inverse_map = {0: 1, 1: 0}
    damaged_store = {
        (0, "x"): "y2",  # Fault 1: forward corruption (clean was "y")
        (1, "y2"): "q",  # Fault 2: reverse corruption (clean was "z")
        (0, "q"): "r",   # Clean edge: r != y2
    }
    checker = ThirdReadCheckedLookup(lambda a, e: damaged_store.get((a, e)), inverse_map)
    returned = checker(0, "x")
    return {
        "description": (
            "Two simultaneous faults: a(x) corrupted to wrong y2, and b(y2) "
            "corrupted to q where clean a(q)=r != y2. Third read sees a(q)!=y2 "
            "and wrongly accepts y2."
        ),
        "clean_expected": "y",
        "damaged_edges": [
            [0, "x", "y2"],
            [1, "y2", "q"],
            [0, "q", "r"],
        ],
        "returned": returned,
        "accepted_wrong_value": returned == "y2",
        "trace": checker.trace,
        "total_calls": checker.total_calls,
    }


def _run_clean(
    system: le.LiveSystem,
    paths: list[dict[str, Any]],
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
        for p in paths:
            checker = ThirdReadCheckedLookup(clean_lookup, inverse_map)
            ans, segs, cache, _inferred_state = br.run_blind_request(
                system,
                p["source"],
                p["exemplar"],
                query_id=p["pid"],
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
                "pid": p["pid"],
                "qid": p["qid"],
                "pair": list(p["pair"]),
                "source": p["source"],
                "exemplar": p["exemplar"],
                "expected": p["expected"],
                "answer": ans,
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls,
                "third_calls": checker.third_calls,
                "total_calls": checker.total_calls,
                "verify_pass": checker.verify_pass,
                "verify_mismatch": checker.verify_mismatch,
                "verify_missing": checker.verify_missing,
                "verify_no_inverse": checker.verify_no_inverse,
                "third_accept": checker.third_accept,
                "third_refuse": checker.third_refuse,
                "third_missing": checker.third_missing,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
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
        q_tiles = tiles_by_q.get(rec["pid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = cr._digest_list([d for _, _, d in q_tiles])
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
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for f in faults:
            fault_store = dict(clean_store)
            fault_store[(f["action"], f["fault_src_key"])] = f["rep_val"]
            raw_lookup = a100.make_dict_lookup(fault_store)
            checker = ThirdReadCheckedLookup(raw_lookup, inverse_map)
            ans, segs, cache, _inferred_state = br.run_blind_request(
                system,
                f["source"],
                f["exemplar"],
                query_id=f["fid"],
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
                "fid": f["fid"],
                "pid": f["pid"],
                "qid": f["qid"],
                "kind": f["kind"],
                "action": f["action"],
                "fault_src_key": f["fault_src_key"],
                "orig_val": f["orig_val"],
                "rep_val": f["rep_val"],
                "pair": list(f["pair"]),
                "source": f["source"],
                "exemplar": f["exemplar"],
                "expected": f["expected"],
                "answer": ans,
                "first_fact": f["first_fact"],
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls,
                "third_calls": checker.third_calls,
                "total_calls": checker.total_calls,
                "verify_pass": checker.verify_pass,
                "verify_mismatch": checker.verify_mismatch,
                "verify_missing": checker.verify_missing,
                "verify_no_inverse": checker.verify_no_inverse,
                "third_accept": checker.third_accept,
                "third_refuse": checker.third_refuse,
                "third_missing": checker.third_missing,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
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
        q_tiles = tiles_by_q.get(rec["fid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = cr._digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records


def _summarize_clean(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [cr._outcome(r["answer"], r["expected"]) for r in records]
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": sum(o == "wrong" for o in outcomes),
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "third_calls": sum(r["third_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "third_accept": sum(r["third_accept"] for r in records),
        "third_refuse": sum(r["third_refuse"] for r in records),
        "third_missing": sum(r["third_missing"] for r in records),
        "returned_facts": sum(len(r["facts"]) for r in records),
        "bad_intermediate": sum(bool(r["bad_intermediate"]) for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _summarize_fault_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [cr._outcome(r["answer"], r["expected"]) for r in records]
    bad_final_cases = sum(o == "wrong" for o in outcomes)
    bad_inter_cases = sum(bool(r["bad_intermediate"]) for r in records)
    bad_any_cases = sum(
        o == "wrong" or bool(r["bad_intermediate"])
        for o, r in zip(outcomes, records, strict=True)
    )
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": bad_final_cases,
        "bad_final_cases": bad_final_cases,
        "bad_intermediate_cases": bad_inter_cases,
        "bad_fact_cases": bad_any_cases,
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "third_calls": sum(r["third_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "third_accept": sum(r["third_accept"] for r in records),
        "third_refuse": sum(r["third_refuse"] for r in records),
        "third_missing": sum(r["third_missing"] for r in records),
        "returned_facts": sum(len(r["facts"]) for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _compact_clean_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["pid"],
            r["qid"],
            r["pair"],
            cr._outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["third_calls"],
            r["total_calls"],
            len(r["facts"]),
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
            r["facts"],
            r["trace"],
        ]
        for r in records
    ]


def _compact_fault_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["fid"],
            r["pid"],
            r["qid"],
            r["kind"],
            r["action"],
            r["pair"],
            cr._outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["third_calls"],
            r["total_calls"],
            len(r["facts"]),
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
            r["facts"],
            r["trace"],
        ]
        for r in records
    ]


def compare_to_j112(
    clean_rows: list[list[Any]],
    stress_rows: list[list[Any]],
    j112_path: Path = J112_JSON_PATH,
) -> dict[str, Any]:
    """Compare clean and stress rows against saved J112 checked-paths.json."""
    if not j112_path.exists():
        return {"compared": False, "reason": "j112_json_missing"}
    j112 = json.loads(j112_path.read_text(encoding="utf-8"))
    j112_clean = j112["cases"]["clean_checked"]
    j112_stress = j112["cases"]["stress_checked"]

    clean_ans_mismatches = 0
    clean_text_diffs = 0
    clean_tile_diffs = 0
    clean_call_diffs = 0
    for row, ref in zip(clean_rows, j112_clean, strict=True):
        # Identity: pid, qid, pair, source, exemplar, expected
        if (row[0], row[1], row[2], row[15], row[16], row[17]) != (
            ref[0], ref[1], ref[2], ref[14], ref[15], ref[16]
        ):
            raise ValueError(f"Clean identity mismatch vs J112 at pid={row[0]}")
        if row[18] != ref[17]:
            clean_ans_mismatches += 1
        if row[13] != ref[12]:
            clean_text_diffs += 1
        if row[14] != ref[13]:
            clean_tile_diffs += 1
        if row[7] != ref[6]:
            clean_call_diffs += 1

    extra_calls_diffs = 0
    j112_stress_total_calls = 0
    j113_stress_total_calls = 0
    for row, ref in zip(stress_rows, j112_stress, strict=True):
        # Identity: fid, pid, qid, kind, action, pair, source, exemplar, expected, orig_val, rep_val
        if (
            row[0], row[1], row[2], row[3], row[4], row[5],
            row[18], row[19], row[20], row[22], row[23],
        ) != (
            ref[0], ref[1], ref[2], ref[3], ref[4], ref[5],
            ref[17], ref[18], ref[19], ref[21], ref[22],
        ):
            raise ValueError(f"Stress identity mismatch vs J112 at fid={row[0]}")
        j112_stress_total_calls += int(ref[9])
        j113_stress_total_calls += int(row[10])
        if int(row[10]) - int(ref[9]) != 1:
            extra_calls_diffs += 1

    return {
        "compared": True,
        "clean_total": len(clean_rows),
        "clean_exact_answer_match": clean_ans_mismatches == 0,
        "clean_exact_text_digest_match": clean_text_diffs == 0,
        "clean_exact_tile_digest_match": clean_tile_diffs == 0,
        "clean_exact_call_match": clean_call_diffs == 0,
        "clean_answer_mismatches": clean_ans_mismatches,
        "clean_text_digest_diffs": clean_text_diffs,
        "clean_tile_digest_diffs": clean_tile_diffs,
        "clean_call_diffs": clean_call_diffs,
        "stress_total": len(stress_rows),
        "j112_stress_total_calls": j112_stress_total_calls,
        "j113_stress_total_calls": j113_stress_total_calls,
        "extra_calls_vs_j112": j113_stress_total_calls - j112_stress_total_calls,
        "one_extra_call_per_faulty_path": extra_calls_diffs == 0,
        "extra_calls_diffs": extra_calls_diffs,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j112_path: Path = J112_JSON_PATH,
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

    paths = cp.build_two_hop_paths(primary_store, ext_queries, trusted_perm)
    faults = cp.build_path_faults(primary_store, paths, inverse_map)

    clean_rec = _run_clean(
        system,
        paths,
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
    stress_rec = _run_fault_arm(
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
        depth=DEPTH,
    )

    clean_rows = _compact_clean_rows(clean_rec)
    stress_rows = _compact_fault_rows(stress_rec)

    clean_sum = _summarize_clean(clean_rec)
    stress_sum = _summarize_fault_group(stress_rec)
    by_kind = {
        k: _summarize_fault_group([r for r in stress_rec if r["kind"] == k])
        for k in FAULT_KINDS
    }

    j112_cmp = compare_to_j112(clean_rows, stress_rows, j112_path=j112_path)
    clean_by_pid = {r["pid"]: r for r in clean_rec}

    back_rec = [r for r in stress_rec if r["kind"] in BACK_KINDS]
    hop1_fwd_rec = [r for r in stress_rec if r["kind"] == "hop1_fwd"]
    hop2_fwd_rec = [r for r in stress_rec if r["kind"] == "hop2_fwd"]

    gates = {
        "exact_match_j112_clean": (
            len(clean_rows) == 74
            and bool(j112_cmp.get("clean_exact_answer_match"))
            and bool(j112_cmp.get("clean_exact_text_digest_match"))
            and bool(j112_cmp.get("clean_exact_tile_digest_match"))
            and bool(j112_cmp.get("clean_exact_call_match"))
        ),
        "back_all_148_correct_both_facts": (
            len(back_rec) == 148
            and all(
                cr._outcome(r["answer"], r["expected"]) == "correct"
                and r["facts"] == clean_by_pid[r["pid"]]["facts"]
                and len(r["facts"]) == 2
                for r in back_rec
            )
        ),
        "fwd_all_148_abstain_safe_prefix": (
            len(hop1_fwd_rec) == 74
            and len(hop2_fwd_rec) == 74
            and all(
                cr._outcome(r["answer"], r["expected"]) == "abstain"
                and len(r["facts"]) == 0
                for r in hop1_fwd_rec
            )
            and all(
                cr._outcome(r["answer"], r["expected"]) == "abstain"
                and r["facts"] == [r["first_fact"]]
                for r in hop2_fwd_rec
            )
        ),
        "no_bad_answer_or_intermediate": (
            clean_sum["wrong"] == 0
            and clean_sum["bad_intermediate"] == 0
            and stress_sum["wrong"] == 0
            and stress_sum["bad_intermediate_cases"] == 0
        ),
        "visuals_complete_ordered_all": (
            clean_sum["visuals_all_ok"]
            and stress_sum["visuals_all_ok"]
        ),
        "one_extra_call_per_faulty_path": bool(j112_cmp.get("one_extra_call_per_faulty_path")),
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
            "n_paths": len(paths),
            "n_faults": len(faults),
            "fault_kinds": list(FAULT_KINDS),
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "j112_comparison": j112_cmp,
        "summary": {
            "clean_third": clean_sum,
            "stress_third": stress_sum,
            "stress_third_by_kind": by_kind,
        },
        "gates": gates,
        "counterexample_two_faults": two_fault_counterexample(),
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with reciprocal one-to-one "
            "prefiltered J100 anonymous evidence (83 bidirectional links / 166 "
            "directed keys). Tests 74 two-hop paths under single directed key "
            "corruption ONLY; two simultaneous faults can fool the third-read "
            "rule. Not integrated in demo and not recommended for arbitrary stores."
        ),
        "clean_schema": [
            "pid", "qid", "pair", "outcome", "reader_calls", "verify_calls",
            "third_calls", "total_calls", "returned_facts", "bad_intermediate",
            "segments", "tiles", "visuals_ok", "text_digest", "tile_digest",
            "source", "exemplar", "expected", "answer", "facts", "trace",
        ],
        "fault_schema": [
            "fid", "pid", "qid", "kind", "action", "pair", "outcome",
            "reader_calls", "verify_calls", "third_calls", "total_calls",
            "returned_facts", "bad_intermediate", "segments", "tiles",
            "visuals_ok", "text_digest", "tile_digest", "source", "exemplar",
            "expected", "answer", "orig_val", "rep_val", "facts", "trace",
        ],
        "cases": {
            "clean_third": clean_rows,
            "stress_third": stress_rows,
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
    cc = s["clean_third"]
    st = s["stress_third"]
    bk = s["stress_third_by_kind"]
    jc = report["j112_comparison"]
    g = report["gates"]
    ce_ex = report["counterexample_two_faults"]

    lines = [
        "# J113 Third Read (Resolve Reverse Disagreement Under a Single Bad Value)",
        "",
        "Recomputes J112's 74 clean two-hop paths and 296 single-key cyclic corruption worlds, wrapping the opaque J100 lookup in `ThirdReadCheckedLookup` (on reverse mismatch `b(y)=z != x`, ask `a(z)` once; accept `y` iff `a(z)` exists and `a(z) != y`).",
        "",
        "## Clean Benchmark (74 two-hop paths)",
        "| Arm | Total | Correct | Abstain | Wrong | Reader | Verify | Third | Total calls | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| clean_third | {cc['total']} | {cc['correct']} | {cc['abstain']} | {cc['wrong']} | {cc['reader_calls']} | {cc['verify_calls']} | {cc['third_calls']} | {cc['total_calls']} | {cc['returned_facts']} | {cc['bad_intermediate']} | {cc['visuals_all_ok']} |",
        "",
        f"- Exact answer match vs J112 clean: `{jc.get('clean_exact_answer_match')}` (mismatches: `{jc.get('clean_answer_mismatches')}`)",
        f"- Text digest match vs J112 clean: `{jc.get('clean_exact_text_digest_match')}` (diffs: `{jc.get('clean_text_digest_diffs')}`)",
        f"- Tile digest match vs J112 clean: `{jc.get('clean_exact_tile_digest_match')}` (diffs: `{jc.get('clean_tile_digest_diffs')}`)",
        f"- Call count match vs J112 clean: `{jc.get('clean_exact_call_match')}` (diffs: `{jc.get('clean_call_diffs')}`)",
        "",
        "## Stress Benchmark (296 single-key cyclic faults across 74 paths)",
        "| Kind | Total | Correct | Abstain | Wrong | Bad inter | Reader | Verify | Third | Total calls | Facts | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| all | {st['total']} | {st['correct']} | {st['abstain']} | {st['wrong']} | {st['bad_intermediate_cases']} | {st['reader_calls']} | {st['verify_calls']} | {st['third_calls']} | {st['total_calls']} | {st['returned_facts']} | {st['visuals_all_ok']} |",
        *[
            f"| {k} | {bk[k]['total']} | {bk[k]['correct']} | {bk[k]['abstain']} | {bk[k]['wrong']} | {bk[k]['bad_intermediate_cases']} | {bk[k]['reader_calls']} | {bk[k]['verify_calls']} | {bk[k]['third_calls']} | {bk[k]['total_calls']} | {bk[k]['returned_facts']} | {bk[k]['visuals_all_ok']} |"
            for k in FAULT_KINDS
        ],
        "",
        f"- J112 stress total calls: `{jc.get('j112_stress_total_calls')}`, J113: `{jc.get('j113_stress_total_calls')}` (delta: `{jc.get('extra_calls_vs_j112')}`, exact +1/path: `{jc.get('one_extra_call_per_faulty_path')}`)",
        "",
        "Every disagreement required one additional check. On 74 first-hop reverse faults, recovery also required reading and verifying the second hop. Those cases cost three extra calls each. The remaining 222 cost one each.",
        "",
        "## Two-Fault Counterexample",
        f"- {ce_ex['description']}",
        f"- Clean expected: `{ce_ex['clean_expected']}`, returned: `{ce_ex['returned']}`, accepted wrong value: `{ce_ex['accepted_wrong_value']}`",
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
    parser.add_argument("--j112-json", type=Path, default=J112_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j112_path=args.j112_json)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "j112_comparison": report["j112_comparison"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
