"""Bound recovery cost by ordering longer plans first and skipping checks after a proven reverse-only fault (J114).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links (166 directed keys)
unchanged as an opaque callable lookup only.

Same lookup-only J106 primary familiar-goal blind reader at depth 2 with an
ordered async visual stream, EXCEPT precomputed latent plans are sorted by
``(-len(actions), actions, state_id)`` for EVERY query.

Wraps the opaque lookup in ``LongFirstCheckedLookup`` (per-request only):
- Applies J113 ``ThirdReadCheckedLookup`` until a ``third_accept`` identifies
  a reverse-only fault.
- Once ``third_accept`` fires, reads subsequent keys in this request directly
  without inverse/third checking (explicit at-most-one bad directed value
  assumption).
- Never skips checks after ``third_refuse`` (or ``missing_third``,
  ``missing_back``, ``no_inv``, ``miss``).

Runs:
- All J111 330 external clean queries (primary: long-first + skip).
- All J112 296 single-key cyclic two-hop fault worlds:
  - primary: long-first + skip (``LongFirstCheckedLookup``)
  - control: long-first + always verify (``ThirdReadCheckedLookup``, no skip)

Compares saved J111 ``checked-reads.json``, J112 ``checked-paths.json``, and
J113 ``third-read.json`` after scoring only.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.long_first \\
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
from experiments import third_read as tr
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/long-first.json"
OUT_MD_PATH = ROOT / "notes/results/long-first.md"
J111_JSON_PATH = cr.OUT_JSON_PATH
J112_JSON_PATH = cp.OUT_JSON_PATH
J113_JSON_PATH = tr.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_MAX_CLEAN_CALLS = 939
FAULT_KINDS = cp.FAULT_KINDS
BACK_KINDS = cp.BACK_KINDS


def sort_plans_long_first(
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
) -> dict[int, list[tuple[int, tuple[int, ...], int]]]:
    """Return a copy of ``plans_by_goal`` sorted by ``(-length, action_tuple, state_id)``."""
    return {
        int(goal): sorted(plans, key=lambda p: (-int(p[0]), tuple(p[1]), int(p[2])))
        for goal, plans in plans_by_goal.items()
    }


class LongFirstCheckedLookup:
    """Per-request lookup wrapper applying J113 until ``third_accept``, then direct reads.

    Explicitly assumes at most one bad directed value per request:
      - Before ``third_accept``: identical to ``ThirdReadCheckedLookup``.
      - On ``third_accept``: marks the single-fault budget spent for this
        request only; subsequent calls bypass inverse/third verification and
        are recorded with status ``"skip"``.
      - Never skips after ``third_refuse``, ``missing_third``, ``missing_back``,
        ``no_inv``, or ``miss``.
    """

    def __init__(
        self,
        base_lookup: Callable[[int, str], str | None],
        inverse_map: dict[int, int],
    ) -> None:
        self._base = base_lookup
        self._inv = {int(k): int(v) for k, v in inverse_map.items()}
        self._skip_remaining: bool = False
        self.base_calls: int = 0
        self.verify_calls: int = 0
        self.third_calls: int = 0
        self.skip_calls: int = 0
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
        if self._skip_remaining:
            self.skip_calls += 1
            self.trace.append([act, entity, res, "skip", None, None, None])
            return res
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
            self._skip_remaining = True
            self.trace.append([act, entity, res, "third_accept", inv_act, back, third])
            return res
        self.third_refuse += 1
        self.trace.append([act, entity, res, "third_refuse", inv_act, back, third])
        return None


def two_fault_after_skip_counterexample() -> dict[str, Any]:
    """Synthetic counterexample: second fault on a subsequent key after ``third_accept``.

    Fault 1 (reverse-only on hop 1): ``b(y)`` corrupted from ``x`` to ``z``
    (clean ``a(z) = w != y``). ``LongFirstCheckedLookup`` emits ``third_accept``
    and skips verification for the rest of this request.
    Fault 2 (forward corruption on hop 2): ``a(y)`` corrupted from ``t_clean``
    to ``t_bad``. Because verification is skipped, ``t_bad`` is returned
    unchecked.
    """
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    damaged_store = {
        (0, "x"): "y",       # clean hop 1 forward
        (1, "y"): "z",       # Fault 1: reverse-only corruption (clean was "x")
        (0, "z"): "w",       # clean third read: w != y
        (2, "y"): "t_bad",   # Fault 2: forward corruption (clean was "t_clean")
        (3, "t_bad"): "other",
    }
    checker = LongFirstCheckedLookup(lambda a, e: damaged_store.get((a, e)), inverse_map)
    hop1 = checker(0, "x")
    hop2 = checker(2, hop1) if hop1 is not None else None
    return {
        "description": (
            "Two simultaneous faults across hops: Fault 1 is reverse-only on hop 1 "
            "(b(y)=z != x with clean a(z)=w != y), triggering third_accept and "
            "skipping subsequent checks. Fault 2 corrupts hop 2 forward (a(y)=t_bad); "
            "because checks are skipped, t_bad is returned unchecked."
        ),
        "clean_expected_hop1": "y",
        "clean_expected_hop2": "t_clean",
        "damaged_edges": [
            [1, "y", "z"],
            [2, "y", "t_bad"],
        ],
        "returned_hop1": hop1,
        "returned_hop2": hop2,
        "accepted_wrong_after_skip": hop2 == "t_bad",
        "skip_calls": checker.skip_calls,
        "trace": checker.trace,
        "total_calls": checker.total_calls,
    }


def _run_clean(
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
            checker = LongFirstCheckedLookup(clean_lookup, inverse_map)
            ans, segs, cache, _inferred_state = br.run_blind_request(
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
                "pair": list(q["pair"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "answer": ans,
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls,
                "third_calls": checker.third_calls,
                "skip_calls": checker.skip_calls,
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
        q_tiles = tiles_by_q.get(rec["qid"], [])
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
    use_skip: bool,
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for f in faults:
            fault_store = dict(clean_store)
            fault_store[(f["action"], f["fault_src_key"])] = f["rep_val"]
            raw_lookup = a100.make_dict_lookup(fault_store)
            checker: LongFirstCheckedLookup | tr.ThirdReadCheckedLookup
            if use_skip:
                checker = LongFirstCheckedLookup(raw_lookup, inverse_map)
            else:
                checker = tr.ThirdReadCheckedLookup(raw_lookup, inverse_map)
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
            skip_calls = checker.skip_calls if isinstance(checker, LongFirstCheckedLookup) else 0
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
                "skip_calls": skip_calls,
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
        "skip_calls": sum(r["skip_calls"] for r in records),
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
        "skip_calls": sum(r["skip_calls"] for r in records),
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
            r["qid"],
            r["pair"],
            cr._outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["third_calls"],
            r["skip_calls"],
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
            r["skip_calls"],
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


def _is_two_hop_pair(pair: list[int] | tuple[int, int]) -> bool:
    return tuple(pair) in ((1, 2), (2, 1))


def compare_to_j111(
    clean_rows: list[list[Any]],
    j111_path: Path = J111_JSON_PATH,
) -> dict[str, Any]:
    """Compare clean 330 rows against saved J111 checked-reads.json."""
    if not j111_path.exists():
        return {"compared": False, "reason": "j111_json_missing"}
    j111 = json.loads(j111_path.read_text(encoding="utf-8"))
    j111_clean = j111["cases"]["clean_checked"]

    ans_mismatches = 0
    text_diffs = 0
    tile_diffs = 0
    direct_j111_calls = 0
    direct_j114_calls = 0
    direct_count = 0
    direct_regressions = 0
    two_hop_j111_calls = 0
    two_hop_j114_calls = 0
    two_hop_count = 0
    two_hop_regressions = 0

    for row, ref in zip(clean_rows, j111_clean, strict=True):
        # J114 clean: [0:qid, 1:pair, ..., 7:total_calls, ..., 13:text_d, 14:tile_d, 15:src, 16:ex, 17:exp, 18:ans]
        # J111 clean: [0:qid, 1:pair, ..., 5:total_calls, ..., 11:text_d, 12:tile_d, 13:src, 14:ex, 15:exp, 16:ans]
        if (row[0], row[1], row[15], row[16], row[17]) != (
            ref[0], ref[1], ref[13], ref[14], ref[15]
        ):
            raise ValueError(f"Clean identity mismatch vs J111 at qid={row[0]}")
        if row[18] != ref[16]:
            ans_mismatches += 1
        if row[13] != ref[11]:
            text_diffs += 1
        if row[14] != ref[12]:
            tile_diffs += 1
        c_j111 = int(ref[5])
        c_j114 = int(row[7])
        if _is_two_hop_pair(row[1]):
            two_hop_count += 1
            two_hop_j111_calls += c_j111
            two_hop_j114_calls += c_j114
            if c_j114 > c_j111:
                two_hop_regressions += 1
        else:
            direct_count += 1
            direct_j111_calls += c_j111
            direct_j114_calls += c_j114
            if c_j114 > c_j111:
                direct_regressions += 1

    total_j111 = direct_j111_calls + two_hop_j111_calls
    total_j114 = direct_j114_calls + two_hop_j114_calls
    return {
        "compared": True,
        "clean_total": len(clean_rows),
        "exact_answer_match": ans_mismatches == 0,
        "exact_text_digest_match": text_diffs == 0,
        "exact_tile_digest_match": tile_diffs == 0,
        "answer_mismatches": ans_mismatches,
        "text_digest_diffs": text_diffs,
        "tile_digest_diffs": tile_diffs,
        "j111_total_calls": total_j111,
        "j114_total_calls": total_j114,
        "delta_total_calls": total_j114 - total_j111,
        "direct": {
            "count": direct_count,
            "j111_calls": direct_j111_calls,
            "j114_calls": direct_j114_calls,
            "delta_calls": direct_j114_calls - direct_j111_calls,
            "cost_regressions": direct_regressions,
        },
        "two_hop": {
            "count": two_hop_count,
            "j111_calls": two_hop_j111_calls,
            "j114_calls": two_hop_j114_calls,
            "delta_calls": two_hop_j114_calls - two_hop_j111_calls,
            "cost_regressions": two_hop_regressions,
        },
    }


def compare_stress_to_j112_and_j113(
    stress_rows: list[list[Any]],
    ctrl_rows: list[list[Any]],
    j112_path: Path = J112_JSON_PATH,
    j113_path: Path = J113_JSON_PATH,
) -> dict[str, Any]:
    """Compare stress rows against saved J112 checked-paths.json and J113 third-read.json."""
    if not j112_path.exists() or not j113_path.exists():
        return {"compared": False, "reason": "j112_or_j113_json_missing"}
    j112 = json.loads(j112_path.read_text(encoding="utf-8"))
    j113 = json.loads(j113_path.read_text(encoding="utf-8"))
    j112_stress = j112["cases"]["stress_checked"]
    j113_stress = j113["cases"]["stress_third"]

    j112_total_calls = 0
    j113_total_calls = 0
    j114_total_calls = 0
    ctrl_total_calls = 0
    max_extra_vs_j112 = 0
    over_one_extra_vs_j112 = 0
    j113_ans_mismatches = 0
    j113_fact_mismatches = 0
    ctrl_ans_mismatches = 0
    ctrl_fact_mismatches = 0

    for row, crow, r112, r113 in zip(stress_rows, ctrl_rows, j112_stress, j113_stress, strict=True):
        # J114 fault: [0:fid, 1:pid, 2:qid, 3:kind, 4:act, 5:pair, ..., 11:total_calls, ...,
        #              19:src, 20:ex, 21:exp, 22:ans, 23:orig, 24:rep, 25:facts, 26:trace]
        # J112 fault: [0:fid, 1:pid, 2:qid, 3:kind, 4:act, 5:pair, ..., 9:total_calls, ...,
        #              17:src, 18:ex, 19:exp, 20:ans, 21:orig, 22:rep, 23:facts, 24:trace]
        # J113 fault: [0:fid, 1:pid, 2:qid, 3:kind, 4:act, 5:pair, ..., 10:total_calls, ...,
        #              18:src, 19:ex, 20:exp, 21:ans, 22:orig, 23:rep, 24:facts, 25:trace]
        ident = (row[0], row[1], row[2], row[3], row[4], row[5], row[19], row[20], row[21], row[23], row[24])
        ident_c = (crow[0], crow[1], crow[2], crow[3], crow[4], crow[5], crow[19], crow[20], crow[21], crow[23], crow[24])
        ident_112 = (r112[0], r112[1], r112[2], r112[3], r112[4], r112[5], r112[17], r112[18], r112[19], r112[21], r112[22])
        ident_113 = (r113[0], r113[1], r113[2], r113[3], r113[4], r113[5], r113[18], r113[19], r113[20], r113[22], r113[23])
        if ident != ident_112 or ident != ident_113 or ident != ident_c:
            raise ValueError(f"Stress identity mismatch at fid={row[0]}")
        c112 = int(r112[9])
        c113 = int(r113[10])
        c114 = int(row[11])
        cctrl = int(crow[11])
        j112_total_calls += c112
        j113_total_calls += c113
        j114_total_calls += c114
        ctrl_total_calls += cctrl
        extra = c114 - c112
        if extra > max_extra_vs_j112:
            max_extra_vs_j112 = extra
        if extra > 1:
            over_one_extra_vs_j112 += 1
        if row[22] != r113[21]:
            j113_ans_mismatches += 1
        if row[25] != r113[24]:
            j113_fact_mismatches += 1
        if row[22] != crow[22]:
            ctrl_ans_mismatches += 1
        if row[25] != crow[25]:
            ctrl_fact_mismatches += 1

    return {
        "compared": True,
        "stress_total": len(stress_rows),
        "j112_stress_total_calls": j112_total_calls,
        "j113_stress_total_calls": j113_total_calls,
        "j114_stress_total_calls": j114_total_calls,
        "control_stress_total_calls": ctrl_total_calls,
        "delta_vs_j112": j114_total_calls - j112_total_calls,
        "delta_vs_j113": j114_total_calls - j113_total_calls,
        "delta_vs_control": j114_total_calls - ctrl_total_calls,
        "max_extra_vs_j112": max_extra_vs_j112,
        "over_one_extra_vs_j112": over_one_extra_vs_j112,
        "j113_answer_mismatches": j113_ans_mismatches,
        "j113_fact_mismatches": j113_fact_mismatches,
        "control_answer_mismatches": ctrl_ans_mismatches,
        "control_fact_mismatches": ctrl_fact_mismatches,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j111_path: Path = J111_JSON_PATH,
    j112_path: Path = J112_JSON_PATH,
    j113_path: Path = J113_JSON_PATH,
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

    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    plans_by_goal = sort_plans_long_first(base_plans_by_goal)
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
        use_skip=True,
        depth=DEPTH,
    )
    ctrl_rec = _run_fault_arm(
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
        use_skip=False,
        depth=DEPTH,
    )

    clean_rows = _compact_clean_rows(clean_rec)
    stress_rows = _compact_fault_rows(stress_rec)
    ctrl_rows = _compact_fault_rows(ctrl_rec)

    clean_sum = _summarize_clean(clean_rec)
    stress_sum = _summarize_fault_group(stress_rec)
    ctrl_sum = _summarize_fault_group(ctrl_rec)
    by_kind = {
        k: _summarize_fault_group([r for r in stress_rec if r["kind"] == k])
        for k in FAULT_KINDS
    }
    ctrl_by_kind = {
        k: _summarize_fault_group([r for r in ctrl_rec if r["kind"] == k])
        for k in FAULT_KINDS
    }

    j111_cmp = compare_to_j111(clean_rows, j111_path=j111_path)
    stress_cmp = compare_stress_to_j112_and_j113(
        stress_rows, ctrl_rows, j112_path=j112_path, j113_path=j113_path
    )

    gates = {
        "exact_match_j111_clean": (
            len(clean_rows) == 330
            and bool(j111_cmp.get("exact_answer_match"))
            and bool(j111_cmp.get("exact_text_digest_match"))
            and bool(j111_cmp.get("exact_tile_digest_match"))
            and clean_sum["total_calls"] <= REQUIRED_MAX_CLEAN_CALLS
        ),
        "match_j113_stress_answers_and_facts": (
            len(stress_rows) == 296
            and stress_cmp.get("compared") is True
            and stress_cmp.get("j113_answer_mismatches") == 0
            and stress_cmp.get("j113_fact_mismatches") == 0
        ),
        "no_bad_fact": (
            clean_sum["wrong"] == 0
            and clean_sum["bad_intermediate"] == 0
            and stress_sum["wrong"] == 0
            and stress_sum["bad_intermediate_cases"] == 0
            and ctrl_sum["wrong"] == 0
            and ctrl_sum["bad_intermediate_cases"] == 0
        ),
        "at_most_one_extra_call_per_faulty_path": (
            stress_cmp.get("compared") is True
            and stress_cmp.get("over_one_extra_vs_j112") == 0
        ),
        "strictly_fewer_stress_calls_than_control": (
            stress_sum["total_calls"] < ctrl_sum["total_calls"]
        ),
        "control_matches_stress_answers_and_facts": (
            stress_cmp.get("compared") is True
            and stress_cmp.get("control_answer_mismatches") == 0
            and stress_cmp.get("control_fact_mismatches") == 0
        ),
        "visuals_complete_ordered_all": (
            clean_sum["visuals_all_ok"]
            and stress_sum["visuals_all_ok"]
            and ctrl_sum["visuals_all_ok"]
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
            "plan_order": "(-length, action_tuple, state_id)",
            "n_clean": len(ext_queries),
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
        "j111_comparison": j111_cmp,
        "stress_comparison": stress_cmp,
        "summary": {
            "clean_long_first": clean_sum,
            "stress_long_first": stress_sum,
            "stress_long_first_by_kind": by_kind,
            "stress_control_always_verify": ctrl_sum,
            "stress_control_by_kind": ctrl_by_kind,
        },
        "gates": gates,
        "counterexample_two_faults_after_skip": two_fault_after_skip_counterexample(),
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with reciprocal one-to-one "
            "prefiltered J100 anonymous evidence (83 bidirectional links / 166 "
            "directed keys). Tests 330 clean external queries and 74 two-hop paths "
            "under single directed key corruption ONLY; two simultaneous faults "
            "after a skip can return an unchecked wrong value. Not integrated in "
            "demo and not recommended for arbitrary stores."
        ),
        "clean_schema": [
            "qid", "pair", "outcome", "reader_calls", "verify_calls",
            "third_calls", "skip_calls", "total_calls", "returned_facts",
            "bad_intermediate", "segments", "tiles", "visuals_ok",
            "text_digest", "tile_digest", "source", "exemplar", "expected",
            "answer", "facts", "trace",
        ],
        "fault_schema": [
            "fid", "pid", "qid", "kind", "action", "pair", "outcome",
            "reader_calls", "verify_calls", "third_calls", "skip_calls",
            "total_calls", "returned_facts", "bad_intermediate", "segments",
            "tiles", "visuals_ok", "text_digest", "tile_digest", "source",
            "exemplar", "expected", "answer", "orig_val", "rep_val", "facts",
            "trace",
        ],
        "cases": {
            "clean_long_first": clean_rows,
            "stress_long_first": stress_rows,
            "stress_control_always_verify": ctrl_rows,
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
    cc = s["clean_long_first"]
    st = s["stress_long_first"]
    bk = s["stress_long_first_by_kind"]
    ct = s["stress_control_always_verify"]
    cbk = s["stress_control_by_kind"]
    jc = report["j111_comparison"]
    sc = report["stress_comparison"]
    g = report["gates"]
    ce_ex = report["counterexample_two_faults_after_skip"]

    lines = [
        "# J114 Long First (Bound Recovery Cost with Long-First Plans and Post-Accept Skip)",
        "",
        "Sorts precomputed depth-2 latent plans by `(-length, action_tuple, state_id)` for EVERY query. Wraps the opaque J100 lookup in `LongFirstCheckedLookup`: runs J113 until `third_accept` proves a reverse-only fault, then reads subsequent keys directly without checking them for that request only (never skips after `third_refuse`). Control runs the same long-first order with always-verify (`ThirdReadCheckedLookup`, no skip).",
        "",
        "## Clean Benchmark (330 J111 external queries)",
        "| Arm | Total | Correct | Abstain | Wrong | Reader | Verify | Third | Skip | Total calls | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| clean_long_first | {cc['total']} | {cc['correct']} | {cc['abstain']} | {cc['wrong']} | {cc['reader_calls']} | {cc['verify_calls']} | {cc['third_calls']} | {cc['skip_calls']} | {cc['total_calls']} | {cc['returned_facts']} | {cc['bad_intermediate']} | {cc['visuals_all_ok']} |",
        "",
        f"- Exact answer match vs J111 clean: `{jc.get('exact_answer_match')}` (mismatches: `{jc.get('answer_mismatches')}`)",
        f"- Text digest match vs J111 clean: `{jc.get('exact_text_digest_match')}` (diffs: `{jc.get('text_digest_diffs')}`)",
        f"- Tile digest match vs J111 clean: `{jc.get('exact_tile_digest_match')}` (diffs: `{jc.get('tile_digest_diffs')}`)",
        f"- Clean total calls: `{jc.get('j114_total_calls')}` vs J111 `{jc.get('j111_total_calls')}` (delta: `{jc.get('delta_total_calls')}`, budget `<= {REQUIRED_MAX_CLEAN_CALLS}`)",
        f"- Direct clean ({jc['direct']['count']}): J114 `{jc['direct']['j114_calls']}` vs J111 `{jc['direct']['j111_calls']}` (delta: `{jc['direct']['delta_calls']}`, regressions: `{jc['direct']['cost_regressions']}`)",
        f"- Two-hop clean ({jc['two_hop']['count']}): J114 `{jc['two_hop']['j114_calls']}` vs J111 `{jc['two_hop']['j111_calls']}` (delta: `{jc['two_hop']['delta_calls']}`, regressions: `{jc['two_hop']['cost_regressions']}`)",
        "",
        "## Stress Benchmark (296 single-key cyclic faults across 74 two-hop paths)",
        "| Arm / Kind | Total | Correct | Abstain | Wrong | Bad inter | Reader | Verify | Third | Skip | Total calls | Facts | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| primary (skip) all | {st['total']} | {st['correct']} | {st['abstain']} | {st['wrong']} | {st['bad_intermediate_cases']} | {st['reader_calls']} | {st['verify_calls']} | {st['third_calls']} | {st['skip_calls']} | {st['total_calls']} | {st['returned_facts']} | {st['visuals_all_ok']} |",
    ]
    for kind in FAULT_KINDS:
        r = bk[kind]
        lines.append(
            f"| primary {kind} | {r['total']} | {r['correct']} | {r['abstain']} | {r['wrong']} | {r['bad_intermediate_cases']} | {r['reader_calls']} | {r['verify_calls']} | {r['third_calls']} | {r['skip_calls']} | {r['total_calls']} | {r['returned_facts']} | {r['visuals_all_ok']} |"
        )
    lines.append(
        f"| control (always verify) all | {ct['total']} | {ct['correct']} | {ct['abstain']} | {ct['wrong']} | {ct['bad_intermediate_cases']} | {ct['reader_calls']} | {ct['verify_calls']} | {ct['third_calls']} | {ct['skip_calls']} | {ct['total_calls']} | {ct['returned_facts']} | {ct['visuals_all_ok']} |"
    )
    for kind in FAULT_KINDS:
        r = cbk[kind]
        lines.append(
            f"| control {kind} | {r['total']} | {r['correct']} | {r['abstain']} | {r['wrong']} | {r['bad_intermediate_cases']} | {r['reader_calls']} | {r['verify_calls']} | {r['third_calls']} | {r['skip_calls']} | {r['total_calls']} | {r['returned_facts']} | {r['visuals_all_ok']} |"
        )
    lines.extend([
        "",
        f"- Stress total calls: primary `{sc.get('j114_stress_total_calls')}`, control `{sc.get('control_stress_total_calls')}`, J112 `{sc.get('j112_stress_total_calls')}`, J113 `{sc.get('j113_stress_total_calls')}`",
        f"- Max extra calls per faulty path vs J112: `{sc.get('max_extra_vs_j112')}` (over +1: `{sc.get('over_one_extra_vs_j112')}`)",
        f"- Matches J113 stress answers/facts mismatches: `{sc.get('j113_answer_mismatches')}` / `{sc.get('j113_fact_mismatches')}`",
        f"- Control vs primary answers/facts mismatches: `{sc.get('control_answer_mismatches')}` / `{sc.get('control_fact_mismatches')}`",
        "",
        "## Two-Fault Counterexample (After Skip)",
        f"- {ce_ex['description']}",
        f"- Clean expected hop1/hop2: `{ce_ex['clean_expected_hop1']}` / `{ce_ex['clean_expected_hop2']}`, returned: `{ce_ex['returned_hop1']}` / `{ce_ex['returned_hop2']}`, accepted wrong after skip: `{ce_ex['accepted_wrong_after_skip']}`",
        "",
        "## Gates",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ])
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J114 long-first recovery benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "clean_total_calls": report["summary"]["clean_long_first"]["total_calls"],
        "stress_total_calls": report["summary"]["stress_long_first"]["total_calls"],
        "control_total_calls": report["summary"]["stress_control_always_verify"]["total_calls"],
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()
