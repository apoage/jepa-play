"""Align the two relation groups using spelling similarity without a supplied action mapping (J95).

Derives two opaque hub actions and their inverses from the frozen J91 navigator
topology via J85/J84/J88. Probes each hub action on every sorted local
vocabulary word to build two local bags of successful spelling pairs. Scores
each bag by mean normalized longest-common-prefix length after ``nav.key``,
matches high-to-high and low-to-low (rejecting ties and empty bags), and
verifies invariance under reversed bag order and endpoints.

Compares the lexical-alignment primary arm against a forced-opposite control
arm (same inverse structure, swapped branch assignment). Both arms strip J31
``state_ids`` and ``perm`` before inference, use J94 support-derived states,
J93 value-free action-support mask, and unchanged ``query_live`` + async visual
stream. Trusted J31 ``perm`` is used ONLY in the scorer after alignment is
frozen, to avoid self-consistent relabeling.

CLI:
  orch-res run gpu -- .venv/bin/python -m experiments.lexical_alignment --data-root .data
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_support as a93
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import offline_bundle as ob
from experiments import own_reads
from experiments import state_probes as sp
from experiments import support_states as s94
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/lexical-alignment.json"
OUT_MD_PATH = ROOT / "notes/results/lexical-alignment.md"
J94_JSON_PATH = ROOT / "notes/results/support-states.json"
DEPTH = bm.DEPTH
MAX_JSON_BYTES = 1_000_000
REQUIRED_EXT_CORRECT = 254
REQUIRED_TWO_HOP_CORRECT = 76
REQUIRED_CLEAN_STORE_CALLS = 343
REQUIRED_MIN_MARGIN = 100


def normalized_lcp_score(pairs: list[tuple[str, str]] | list[list[str]]) -> float:
    """Mean longest-common-prefix length after ``nav.key``, divided by max length."""
    if not pairs:
        raise ValueError("Cannot score an empty bag of spelling pairs")
    scores: list[float] = []
    for a, b in pairs:
        ka = nav.key(str(a))
        kb = nav.key(str(b))
        max_len = max(len(ka), len(kb))
        if max_len == 0:
            scores.append(0.0)
            continue
        lcp = 0
        for ca, cb in zip(ka, kb):
            if ca != cb:
                break
            lcp += 1
        scores.append(lcp / max_len)
    return float(sum(scores) / len(scores))


def align_bags_lexically(
    ext_bags: tuple[list[tuple[str, str]], list[tuple[str, str]]],
    local_bags: tuple[list[tuple[str, str]], list[tuple[str, str]]],
) -> dict[str, Any]:
    """Match two anonymous external bags to two local hub-action bags by LCP score.

    Matches high-to-high and low-to-low. Rejects empty bags or exact ties.
    Does not accept state_ids, perm, role names, atlas, queries, or gold.
    """
    ext_scores = [normalized_lcp_score(ext_bags[0]), normalized_lcp_score(ext_bags[1])]
    loc_scores = [normalized_lcp_score(local_bags[0]), normalized_lcp_score(local_bags[1])]
    if ext_scores[0] == ext_scores[1]:
        raise ValueError(f"Ambiguous external bags: tied LCP score {ext_scores[0]}")
    if loc_scores[0] == loc_scores[1]:
        raise ValueError(f"Ambiguous local bags: tied LCP score {loc_scores[0]}")

    ext_order = sorted((0, 1), key=lambda i: ext_scores[i])
    loc_order = sorted((0, 1), key=lambda i: loc_scores[i])
    # assignment[ext_idx] = loc_idx (low->low, high->high)
    assignment = {ext_order[0]: loc_order[0], ext_order[1]: loc_order[1]}
    return {
        "assignment": assignment,
        "ext_scores": ext_scores,
        "loc_scores": loc_scores,
    }


def verify_alignment_invariance(
    ext_bags: tuple[list[tuple[str, str]], list[tuple[str, str]]],
    local_bags: tuple[list[tuple[str, str]], list[tuple[str, str]]],
    base_assignment: dict[int, int],
) -> bool:
    """Check equivariance under reversed bag order and reversed pair endpoints."""
    rev_ext = (
        [(b, a) for a, b in reversed(ext_bags[1])],
        [(b, a) for a, b in reversed(ext_bags[0])],
    )
    rev_loc = (
        [(b, a) for a, b in reversed(local_bags[1])],
        [(b, a) for a, b in reversed(local_bags[0])],
    )
    rev_res = align_bags_lexically(rev_ext, rev_loc)["assignment"]
    # Map reversed indices (0<->1) back to original indices and compare.
    mapped_back = {1 - e: 1 - l for e, l in rev_res.items()}
    return mapped_back == base_assignment


def probe_local_hub_bags(
    familiar: Any,
    h2l_a: int,
    h2l_b: int,
) -> tuple[tuple[list[tuple[str, str]], list[tuple[str, str]]], int]:
    """Probe each opaque hub action on every sorted local vocabulary word."""
    words = sorted(str(w) for w in familiar.words)
    lookups = 0
    bag_a: list[tuple[str, str]] = []
    bag_b: list[tuple[str, str]] = []
    for act, bag in ((int(h2l_a), bag_a), (int(h2l_b), bag_b)):
        for w in words:
            lookups += 1
            dst = familiar.lookup(act, w)
            if dst is not None:
                bag.append((w, str(dst)))
    return (bag_a, bag_b), lookups


def assignment_to_perm(
    assignment: dict[int, int],
    local_fwd: tuple[int, int],
    local_inv: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Translate ext bag assignment into J31 orig action order (cap, cap_inv, adj, adj_inv).

    Ext bag 0 is the first supplied pair group (cap) and ext bag 1 is the second
    supplied pair group (adj).
    """
    loc_cap = assignment[0]
    loc_adj = assignment[1]
    return (
        int(local_fwd[loc_cap]),
        int(local_inv[loc_cap]),
        int(local_fwd[loc_adj]),
        int(local_inv[loc_adj]),
    )


def strip_for_primary(evidence: dict[str, Any]) -> dict[str, Any]:
    """Return pair-fields-only copy of evidence (no state_ids, no perm)."""
    return {
        "accepted_cap_pairs": [list(p) for p in evidence["accepted_cap_pairs"]],
        "accepted_adj_pairs": [list(p) for p in evidence["accepted_adj_pairs"]],
    }


def _reproduce_j94_primary(
    primary_clean_rows: list[list[Any]],
    primary_clean_sum: dict[str, Any],
    j94_path: Path = J94_JSON_PATH,
) -> dict[str, Any]:
    j94 = json.loads(j94_path.read_text(encoding="utf-8"))
    ref_rows = j94["cases"]["primary_clean"]
    ref_sum = j94["summary"]["primary_clean"]
    outcome_mismatches = 0
    if len(primary_clean_rows) != len(ref_rows):
        outcome_mismatches = abs(len(primary_clean_rows) - len(ref_rows))
    else:
        for r, ref in zip(primary_clean_rows, ref_rows, strict=True):
            if r[:4] != ref[:4] or r[16:] != ref[16:]:
                outcome_mismatches += 1
    calls_match = primary_clean_sum["store_calls"] == REQUIRED_CLEAN_STORE_CALLS
    return {
        "reproduced": outcome_mismatches == 0 and calls_match,
        "outcome_mismatches": outcome_mismatches,
        "store_calls": primary_clean_sum["store_calls"],
        "ref_store_calls": ref_sum["store_calls"],
    }


def _run_alignment_arm(
    bundle: ob.LoadedBundle,
    pair_evidence: dict[str, Any],
    perm: tuple[int, int, int, int],
    *,
    action_candidates: dict[int, frozenset[int]],
    atlas_facts: list[list[str]],
    all_queries: list[Any],
    ext_queries: list[Any],
    true_edges: set[tuple[int, str, str]],
    audit_inverse: dict[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    arm_system = replace(bundle.system, perm=np.asarray(perm, dtype=np.int32))
    support_mask = a93.compile_support_mask(pair_evidence, perm)

    n_states = int(arm_system.navigator.codes.shape[0])
    n_actions = int(arm_system.navigator.maps.shape[0])
    vecs, centroids, _inferred, _stats = s94.make_support_state_adapters(
        pair_evidence,
        support_mask,
        action_candidates,
        n_states=n_states,
        n_actions=n_actions,
    )

    clean_mem = ce.CompiledEvidenceMemory(atlas_facts, pair_evidence)
    clean_lookup = own_reads.make_opaque_env(clean_mem, arm_system.perm)
    empty_mem = ce.CompiledEvidenceMemory([], pair_evidence)
    empty_lookup = own_reads.make_opaque_env(empty_mem, arm_system.perm)

    clean_rec, _clean_tiles = a93._run_arm(
        arm_system,
        all_queries,
        external_base=clean_lookup,
        support_mask=support_mask,
        centered_vectors=vecs,
        centroids=centroids,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    empty_rec, _empty_tiles = a93._run_arm(
        arm_system,
        ext_queries,
        external_base=empty_lookup,
        support_mask=support_mask,
        centered_vectors=vecs,
        centroids=centroids,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    return clean_rec, empty_rec


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j94_path: Path = J94_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))

    # Pair-fields-only evidence (NO state_ids, NO perm) for alignment and memory.
    pair_evidence = strip_for_primary(full_evidence)
    ext_bags: tuple[list[tuple[str, str]], list[tuple[str, str]]] = (
        [(str(a), str(b)) for a, b in pair_evidence["accepted_cap_pairs"]],
        [(str(a), str(b)) for a, b in pair_evidence["accepted_adj_pairs"]],
    )

    # Derive two opaque hub actions and their inverses from J91 topology via J85/J84/J88.
    codes = bundle.system.navigator.codes
    maps = bundle.system.navigator.maps
    missing_state = bundle.system.missing_state
    action_candidates, candidate_records = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_records = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)

    # Probe each hub action on every sorted local vocabulary word.
    local_bags, startup_lookups = probe_local_hub_bags(bundle.system.local_familiar, h2l_a, h2l_b)

    # Lexical alignment (frozen before scoring against J31 perm).
    align = align_bags_lexically(ext_bags, local_bags)
    primary_assignment = align["assignment"]
    invariance_ok = verify_alignment_invariance(ext_bags, local_bags, primary_assignment)
    opposite_assignment = {0: 1 - primary_assignment[0], 1: 1 - primary_assignment[1]}

    primary_perm = assignment_to_perm(primary_assignment, (h2l_a, h2l_b), (l2h_a, l2h_b))
    opposite_perm = assignment_to_perm(opposite_assignment, (h2l_a, h2l_b), (l2h_a, l2h_b))

    all_queries, ext_queries, training = a93._build_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    # Both assignments are frozen. Only the segment scorer gets this reference.
    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}
    prim_clean_rec, prim_empty_rec = _run_alignment_arm(
        bundle,
        pair_evidence,
        primary_perm,
        action_candidates=action_candidates,
        atlas_facts=atlas_facts,
        all_queries=all_queries,
        ext_queries=ext_queries,
        audit_inverse=audit_inverse,
        true_edges=true_edges,
    )
    opp_clean_rec, opp_empty_rec = _run_alignment_arm(
        bundle,
        pair_evidence,
        opposite_perm,
        action_candidates=action_candidates,
        atlas_facts=atlas_facts,
        all_queries=all_queries,
        ext_queries=ext_queries,
        audit_inverse=audit_inverse,
        true_edges=true_edges,
    )

    prim_clean_rows = a93._compact_rows(prim_clean_rec)
    prim_empty_rows = a93._compact_rows(prim_empty_rec)
    opp_clean_rows = a93._compact_rows(opp_clean_rec)
    opp_empty_rows = a93._compact_rows(opp_empty_rec)

    sums = {
        "primary_clean": a93._summarize_arm(prim_clean_rec),
        "opposite_clean": a93._summarize_arm(opp_clean_rec),
        "primary_empty": a93._summarize_arm(prim_empty_rec),
        "opposite_empty": a93._summarize_arm(opp_empty_rec),
    }
    j94_check = _reproduce_j94_primary(
        prim_clean_rows, sums["primary_clean"], j94_path=j94_path
    )
    ext_margin = sums["primary_clean"]["external_correct"] - sums["opposite_clean"]["external_correct"]

    gates = {
        "primary_recovers_j31_perm": primary_perm == trusted_perm,
        "alignment_invariance_ok": invariance_ok,
        "primary_reproduces_j94": j94_check["reproduced"],
        "primary_local_240_zero_ext": (
            sums["primary_clean"]["local_correct"] == a93.REQUIRED_LOCAL_CORRECT
            and sums["primary_clean"]["local_external_calls"] == 0
        ),
        "primary_ext_254": sums["primary_clean"]["external_correct"] == REQUIRED_EXT_CORRECT,
        "primary_two_hop_76": sums["primary_clean"]["external_two_hop_correct"] == REQUIRED_TWO_HOP_CORRECT,
        "primary_zero_wrong_or_bad_intermediate": (
            sums["primary_clean"]["external_wrong"] == 0
            and sums["primary_clean"]["bad_intermediate"] == 0
            and sums["primary_empty"]["external_wrong"] == 0
            and sums["primary_empty"]["bad_intermediate"] == 0
        ),
        "empty_both_330_abstain_zero_facts": (
            sums["primary_empty"]["external_abstain"] == a93.REQUIRED_EMPTY_ABSTAIN
            and sums["primary_empty"]["returned_facts"] == 0
            and sums["opposite_empty"]["external_abstain"] == a93.REQUIRED_EMPTY_ABSTAIN
            and sums["opposite_empty"]["returned_facts"] == 0
        ),
        "visuals_all_ok_both_arms": all(s["visuals_all_ok"] for s in sums.values()),
        "primary_beats_opposite_by_100": ext_margin >= REQUIRED_MIN_MARGIN,
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_local": 240,
            "n_external": 330,
        },
        "alignment": {
            "hub_actions": [h2l_a, h2l_b],
            "leaf_inverses": [l2h_a, l2h_b],
            "startup_lookups": startup_lookups,
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
            "ext_bag_sizes": [len(ext_bags[0]), len(ext_bags[1])],
            "ext_lcp_scores": align["ext_scores"],
            "loc_lcp_scores": align["loc_scores"],
            "primary_assignment": {str(k): int(v) for k, v in primary_assignment.items()},
            "opposite_assignment": {str(k): int(v) for k, v in opposite_assignment.items()},
            "invariance_ok": invariance_ok,
            "primary_perm": list(primary_perm),
            "opposite_perm": list(opposite_perm),
            "trusted_perm_scorer_only": list(trusted_perm),
        },
        "j94_reproduction": j94_check,
        "opposite_silent_errors": {
            "clean_external_wrong": sums["opposite_clean"]["external_wrong"],
            "clean_bad_intermediate": sums["opposite_clean"]["bad_intermediate"],
            "clean_external_correct": sums["opposite_clean"]["external_correct"],
            "clean_external_abstain": sums["opposite_clean"]["external_abstain"],
            "margin_vs_primary": ext_margin,
        },
        "summary": sums,
        "gates": gates,
        "disclosure": (
            "Primary arm aligns two supplied anonymous pair bags to two topology-derived "
            "opaque hub actions using mean normalized longest-common-prefix length (morphology "
            "prior) on a closed local vocabulary. Pair grouping and directions are supplied; "
            "no state_ids, perm, role names, atlas, queries, or gold enter alignment. No "
            "general relation discovery or unseen-vocabulary claim is made."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "mask_checks", "bypasses",
            "calls", "store_hits", "store_misses", "returned_facts",
            "bad_intermediate", "segments", "tiles", "visuals_ok",
            "text_digest", "tile_digest", "source", "exemplar", "expected", "answer",
        ],
        "cases": {
            "primary_clean": prim_clean_rows,
            "opposite_clean": opp_clean_rows,
            "primary_empty": prim_empty_rows,
            "opposite_empty": opp_empty_rows,
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    if len(raw.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {len(raw.encode('utf-8'))}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    al = report["alignment"]
    op = report["opposite_silent_errors"]
    g = report["gates"]
    lines = [
        "# J95 Lexical Alignment of the Two Relation Groups",
        "",
        "Aligns two anonymous bags of accepted spelling pairs to two topology-derived opaque hub actions using mean normalized longest-common-prefix (LCP) length after `nav.key`, without supplying `perm` or `state_ids`.",
        "",
        "## Alignment",
        f"- Hub actions: `{al['hub_actions']}`, leaf inverses: `{al['leaf_inverses']}`",
        f"- Startup local lookups: `{al['startup_lookups']}` (bag sizes `{al['local_bag_sizes']}`)",
        f"- External LCP scores: `{[round(x, 6) for x in al['ext_lcp_scores']]}`",
        f"- Local LCP scores: `{[round(x, 6) for x in al['loc_lcp_scores']]}`",
        f"- Reversed bag/endpoint invariance: `{al['invariance_ok']}`",
        f"- Primary perm: `{al['primary_perm']}`, opposite perm: `{al['opposite_perm']}` (trusted scorer-only: `{al['trusted_perm_scorer_only']}`)",
        "",
        "## Results (single J91 load, seeds 23/25/31, depth=2)",
        "| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[
            (
                f"| {name} | {v['local_correct']}/{v['local_total']} | {v['external_correct']}/{v['external_total']} "
                f"| {v['external_abstain']} | {v['external_wrong']} | {v['external_two_hop_correct']}/{v['external_two_hop_total']} "
                f"| {v['store_calls']} | {v['store_hits']} | {v['store_misses']} "
                f"| {v['returned_facts']} | {v['bad_intermediate']} | {v['visuals_all_ok']} |"
            )
            for name, v in s.items()
        ],
        "",
        "## Opposite-arm silent errors",
        f"- Clean external wrong: `{op['clean_external_wrong']}`",
        f"- Clean bad intermediate: `{op['clean_bad_intermediate']}`",
        f"- Clean external correct: `{op['clean_external_correct']}` (margin vs primary: `{op['margin_vs_primary']}`)",
        f"- Clean external abstain: `{op['clean_external_abstain']}`",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Limits & disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j94-json", type=Path, default=J94_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j94_path=args.j94_json)
    write_outputs(report)
    print(json.dumps({
        "gates": report["gates"],
        "alignment": report["alignment"],
        "j94_reproduction": report["j94_reproduction"],
        "opposite_silent_errors": report["opposite_silent_errors"],
        "summary": report["summary"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
