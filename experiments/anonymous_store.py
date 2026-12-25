"""Live planning from ungrouped directed evidence using J98 inferred action IDs (J100).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J98 ``outer_veto`` decisions on the 89 shuffled anonymous directed
spelling pairs (shuffle seed 96). Compiles a direct dict
``(opaque_action, nav.key(source)) -> destination_spelling`` and its inverse
using learned latent inverses (``inverse_map``) from accepted decisions only,
rejecting conflicts and omitting refusals.

Derives the value-free support bitmask and J94 ``infer_states_from_support``
one-hot adapters from compiled keys and spellings only. Keeps the J91 identity
placeholder unchanged. No ``perm``, ``state_ids``, roles, atlas triples, query,
saved decisions, gold, label-based lookups, or external fit enter compilation
or inference. All compiled artifacts are frozen before building J93 queries.

Trusted J31 ``perm`` is used ONLY in the independent segment audit (including
controls). Runs J93 ``_run_arm`` unchanged (``query_live``, depth 2, async
visuals) on:
- ``primary_clean``: all 570 queries with the compiled direct dict.
- ``primary_empty``: 330 external queries with an empty dict retaining the
  compiled support mask and adapters.
- ``swapped_clean``: negative control swapping both branch actions and their
  inverses before compilation, rerun on all 570 queries with the identical
  trusted audit.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.anonymous_store \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_support as a93
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import support_states as s94
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/anonymous-store.json"
OUT_MD_PATH = ROOT / "notes/results/anonymous-store.md"
J95_JSON_PATH = l95.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_LOCAL_CORRECT = 240
REQUIRED_EXT_CORRECT = 225
REQUIRED_TWO_HOP_CORRECT = 60
REQUIRED_EMPTY_ABSTAIN = 330
REQUIRED_MIN_MARGIN = 100
REQUIRED_BIDIR_LINKS = 83


def compile_anonymous_store(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
) -> tuple[dict[tuple[int, str], str], list[str], dict[str, Any]]:
    """Compile bidirectional ``(opaque_action, nav.key(src)) -> dst_spelling``.

    Accepts only decisions with non-None ``action``. Refusals are omitted.
    Conflicts (two different normalized destinations for the same
    ``(action, nav.key(src))``) are rejected by removing that key so neither
    conflicting link is served.
    """
    candidates: dict[tuple[int, str], list[tuple[str, str]]] = {}
    accepted_decisions = 0
    refused_decisions = 0
    missing_inverse = 0
    spellings: set[str] = set()

    for d in decisions:
        act = d.get("action")
        if act is None:
            refused_decisions += 1
            continue
        act_i = int(act)
        if act_i not in inverse_map:
            missing_inverse += 1
            continue
        inv_i = int(inverse_map[act_i])
        src_raw, dst_raw = str(d["pair"][0]), str(d["pair"][1])
        src_k = nav.key(src_raw)
        dst_k = nav.key(dst_raw)
        accepted_decisions += 1

        candidates.setdefault((act_i, src_k), []).append((dst_k, dst_raw))
        candidates.setdefault((inv_i, dst_k), []).append((src_k, src_raw))
        spellings.add(src_raw)
        spellings.add(dst_raw)

    store: dict[tuple[int, str], str] = {}
    conflicts: list[dict[str, Any]] = []
    for key, vals in candidates.items():
        distinct_norm = sorted({norm for norm, _raw in vals})
        if len(distinct_norm) > 1:
            conflicts.append({
                "action": key[0],
                "source_key": key[1],
                "destinations": distinct_norm,
            })
            continue
        store[key] = vals[0][1]

    # Count bidirectional accepted links that survived conflict rejection.
    surviving_fwd = 0
    surviving_inv = 0
    for d in decisions:
        act = d.get("action")
        if act is None or int(act) not in inverse_map:
            continue
        act_i = int(act)
        inv_i = int(inverse_map[act_i])
        src_raw, dst_raw = str(d["pair"][0]), str(d["pair"][1])
        src_k = nav.key(src_raw)
        dst_k = nav.key(dst_raw)
        if (act_i, src_k) in store and nav.key(store[(act_i, src_k)]) == dst_k:
            surviving_fwd += 1
        if (inv_i, dst_k) in store and nav.key(store[(inv_i, dst_k)]) == src_k:
            surviving_inv += 1

    # Restrict spellings to keys that actually remain in the compiled store.
    active_keys = {k for (_a, k) in store} | {nav.key(v) for v in store.values()}
    active_spellings = sorted(s for s in spellings if nav.key(s) in active_keys)

    stats = {
        "total_decisions": len(decisions),
        "accepted_decisions": accepted_decisions,
        "refused_decisions": refused_decisions,
        "missing_inverse": missing_inverse,
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
        "compiled_entries": len(store),
        "compiled_forward_links": surviving_fwd,
        "compiled_inverse_links": surviving_inv,
        "active_spellings": len(active_spellings),
    }
    return store, active_spellings, stats


def build_support_and_adapters(
    store: dict[tuple[int, str], str],
    active_spellings: list[str],
    action_candidates: dict[int, frozenset[int]],
    *,
    n_states: int,
    n_actions: int,
) -> tuple[dict[str, int], dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    """Derive value-free support mask and J94 one-hot adapters from compiled keys only."""
    support_mask: dict[str, int] = {}
    for act, src_k in store:
        support_mask[src_k] = support_mask.get(src_k, 0) | (1 << int(act))

    inferred_by_norm, infer_stats = s94.infer_states_from_support(
        support_mask, action_candidates, n_actions=n_actions
    )
    basis = np.eye(int(n_states), dtype=np.float32)
    centered_vectors: dict[str, np.ndarray] = {}
    for spelling in active_spellings:
        sid = inferred_by_norm.get(nav.key(spelling))
        if sid is not None and 0 <= sid < n_states:
            centered_vectors[spelling] = basis[sid]
    return support_mask, centered_vectors, basis, infer_stats


def make_dict_lookup(store: dict[tuple[int, str], str]) -> Any:
    """Return a plain callable ``(action, entity) -> destination | None``."""
    def _lookup(action: int, entity: str) -> str | None:
        return store.get((int(action), nav.key(entity)))

    return _lookup


def swap_branch_actions_in_decisions(
    decisions: list[dict[str, Any]],
    action_a: int,
    action_b: int,
) -> list[dict[str, Any]]:
    """Swap the two opaque branch action IDs on accepted decisions (negative control)."""
    swapped: list[dict[str, Any]] = []
    for d in decisions:
        act = d.get("action")
        if act is None:
            new_act = None
        elif int(act) == int(action_a):
            new_act = int(action_b)
        elif int(act) == int(action_b):
            new_act = int(action_a)
        else:
            new_act = int(act)
        swapped.append({**d, "action": new_act})
    return swapped


def compile_swapped_store(decisions, inverse_map, action_a, action_b):
    """The learned inverse of the new forward action swaps the reverse key too."""
    swapped = swap_branch_actions_in_decisions(decisions, action_a, action_b)
    return compile_anonymous_store(swapped, inverse_map)


def compare_to_j95_clean(
    primary_clean_rows: list[list[Any]],
    j95_path: Path = J95_JSON_PATH,
) -> dict[str, Any]:
    """Compare primary clean case outcomes to saved J95 clean by case identity."""
    if not j95_path.exists():
        return {"compared": False, "reason": "j95_json_missing"}
    j95 = json.loads(j95_path.read_text(encoding="utf-8"))
    ref_rows = j95["cases"]["primary_clean"]
    if len(primary_clean_rows) != len(ref_rows):
        return {
            "compared": False,
            "reason": "row_count_mismatch",
            "primary_rows": len(primary_clean_rows),
            "j95_rows": len(ref_rows),
        }
    transitions: dict[str, int] = {}
    gains = 0
    regressions = 0
    for pr, rr in zip(primary_clean_rows, ref_rows, strict=True):
        # Schema: qid(0), suite(1), pair(2), outcome(3), ..., source(16), exemplar(17), expected(18), answer(19)
        if (pr[0], pr[1], pr[2], pr[16], pr[17], pr[18]) != (
            rr[0], rr[1], rr[2], rr[16], rr[17], rr[18]
        ):
            raise ValueError(f"Case identity mismatch vs J95 at qid={pr[0]}")
        po = pr[3]
        ro = rr[3]
        key = f"{ro}_to_{po}"
        transitions[key] = transitions.get(key, 0) + 1
        if ro != "correct" and po == "correct":
            gains += 1
        elif ro == "correct" and po != "correct":
            regressions += 1
    return {
        "compared": True,
        "total_cases": len(primary_clean_rows),
        "gains": gains,
        "regressions": regressions,
        "transitions": transitions,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j95_path: Path = J95_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    # Load J91 once (seeds 23/25/31); keep identity placeholder unchanged.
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
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    local_bags, startup_lookups = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action: dict[int, list[tuple[str, str]]] = {
        int(h2l_a): local_bags[0],
        int(h2l_b): local_bags[1],
    }
    local_means: dict[int, float] = {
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
    rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = rng.permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    # Recompute J98 outer_veto decisions on the 89 anonymous directed pairs.
    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )

    # Compile primary anonymous store, support mask, and J94 adapters (frozen before queries).
    primary_store, primary_spellings, primary_compile_stats = compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    primary_mask, primary_vecs, primary_basis, primary_infer_stats = build_support_and_adapters(
        primary_store,
        primary_spellings,
        action_candidates,
        n_states=n_states,
        n_actions=n_actions,
    )

    # Negative control: swap both branch actions and their inverses before compilation.
    swapped_store, swapped_spellings, swapped_compile_stats = compile_swapped_store(
        outer_veto_dec, inverse_map, h2l_a, h2l_b
    )
    swapped_mask, swapped_vecs, swapped_basis, swapped_infer_stats = build_support_and_adapters(
        swapped_store,
        swapped_spellings,
        action_candidates,
        n_states=n_states,
        n_actions=n_actions,
    )

    # --- Freeze complete. Atlas used for benchmark query construction and scoring only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    all_queries, ext_queries, training = a93._build_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    # Trusted J31 perm ONLY in the independent segment audit (including controls).
    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    prim_clean_rec, _prim_clean_tiles = a93._run_arm(
        system,
        all_queries,
        external_base=make_dict_lookup(primary_store),
        support_mask=primary_mask,
        centered_vectors=primary_vecs,
        centroids=primary_basis,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    prim_empty_rec, _prim_empty_tiles = a93._run_arm(
        system,
        ext_queries,
        external_base=make_dict_lookup({}),
        support_mask=primary_mask,
        centered_vectors=primary_vecs,
        centroids=primary_basis,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    swap_clean_rec, _swap_clean_tiles = a93._run_arm(
        system,
        all_queries,
        external_base=make_dict_lookup(swapped_store),
        support_mask=swapped_mask,
        centered_vectors=swapped_vecs,
        centroids=swapped_basis,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    prim_clean_rows = a93._compact_rows(prim_clean_rec)
    prim_empty_rows = a93._compact_rows(prim_empty_rec)
    swap_clean_rows = a93._compact_rows(swap_clean_rec)

    sums = {
        "primary_clean": a93._summarize_arm(prim_clean_rec),
        "primary_empty": a93._summarize_arm(prim_empty_rec),
        "swapped_clean": a93._summarize_arm(swap_clean_rec),
    }

    j95_cmp = compare_to_j95_clean(prim_clean_rows, j95_path=j95_path)
    ext_margin = (
        sums["primary_clean"]["external_correct"]
        - sums["swapped_clean"]["external_correct"]
    )

    gates = {
        "primary_local_240": (
            sums["primary_clean"]["local_correct"] == REQUIRED_LOCAL_CORRECT
            and sums["primary_clean"]["local_external_calls"] == 0
        ),
        "primary_ext_ge_225": sums["primary_clean"]["external_correct"] >= REQUIRED_EXT_CORRECT,
        "primary_two_hop_ge_60": (
            sums["primary_clean"]["external_two_hop_correct"] >= REQUIRED_TWO_HOP_CORRECT
        ),
        "no_wrong_or_bad_intermediate": (
            sums["primary_clean"]["external_wrong"] == 0
            and sums["primary_clean"]["bad_intermediate"] == 0
            and sums["primary_empty"]["external_wrong"] == 0
            and sums["primary_empty"]["bad_intermediate"] == 0
        ),
        "empty_all_330_abstain_no_facts": (
            sums["primary_empty"]["external_abstain"] == REQUIRED_EMPTY_ABSTAIN
            and sums["primary_empty"]["returned_facts"] == 0
        ),
        "visuals_complete_ordered_all_arms": all(s["visuals_all_ok"] for s in sums.values()),
        "primary_beats_swapped_by_100": ext_margin >= REQUIRED_MIN_MARGIN,
        "links_compiled_83_bidirectional": (
            primary_compile_stats["compiled_forward_links"] == REQUIRED_BIDIR_LINKS
            and primary_compile_stats["compiled_inverse_links"] == REQUIRED_BIDIR_LINKS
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
            "n_local": 240,
            "n_external": 330,
            "identity_placeholder_unchanged": True,
        },
        "topology": {
            "hub_actions": [int(h2l_a), int(h2l_b)],
            "leaf_inverses": [int(l2h_a), int(l2h_b)],
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
        },
        "compilation": {
            "primary": primary_compile_stats,
            "swapped": swapped_compile_stats,
            "primary_mask_stats": a93.measure_mask_bytes(primary_mask),
            "primary_state_inference": primary_infer_stats,
            "swapped_state_inference": swapped_infer_stats,
        },
        "scorer_only": {
            "trusted_perm": list(trusted_perm),
        },
        "j95_comparison": j95_cmp,
        "swapped_control_errors": {
            "external_correct": sums["swapped_clean"]["external_correct"],
            "external_abstain": sums["swapped_clean"]["external_abstain"],
            "external_wrong": sums["swapped_clean"]["external_wrong"],
            "bad_intermediate": sums["swapped_clean"]["bad_intermediate"],
            "margin_vs_primary": ext_margin,
        },
        "summary": sums,
        "gates": gates,
        "disclosure": (
            "Directions of all 89 accepted pairs are supplied and prefiltered; "
            "evaluated on the known J96/J97/J98 development set using static token "
            "preprocessing and a closed 240-probe local vocabulary. No generalization "
            "or safety guarantee is claimed."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "mask_checks", "bypasses",
            "calls", "store_hits", "store_misses", "returned_facts",
            "bad_intermediate", "segments", "tiles", "visuals_ok",
            "text_digest", "tile_digest", "source", "exemplar", "expected", "answer",
        ],
        "cases": {
            "primary_clean": prim_clean_rows,
            "primary_empty": prim_empty_rows,
            "swapped_clean": swap_clean_rows,
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    if len(raw.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {len(raw.encode('utf-8'))}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    cp = report["compilation"]["primary"]
    sc = report["swapped_control_errors"]
    j95 = report["j95_comparison"]
    g = report["gates"]

    lines = [
        "# J100 Anonymous Store (Live Planning from Ungrouped Directed Evidence)",
        "",
        "Compiles a direct `(opaque_action, nav.key(source)) -> destination_spelling` dict and its inverse from J98 `outer_veto` accepted decisions only, derives the value-free support mask and J94 one-hot adapters from compiled keys only, and runs J93 `_run_arm` unchanged (`query_live`, depth 2, async visuals).",
        "",
        "## Compilation",
        f"- Accepted J98 decisions: `{cp['accepted_decisions']}/{cp['total_decisions']}` (refused: `{cp['refused_decisions']}`, conflicts rejected: `{cp['conflict_count']}`)",
        f"- Compiled bidirectional links: forward=`{cp['compiled_forward_links']}`, inverse=`{cp['compiled_inverse_links']}`, total entries=`{cp['compiled_entries']}`",
        f"- Active spellings: `{cp['active_spellings']}`",
        "",
        "## Results (single J91 load, seeds 23/25/31, depth=2)",
        "| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Mask checks | Bypasses | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[
            (
                f"| {name} | {v['local_correct']}/{v['local_total']} | {v['external_correct']}/{v['external_total']} "
                f"| {v['external_abstain']} | {v['external_wrong']} | {v['external_two_hop_correct']}/{v['external_two_hop_total']} "
                f"| {v['mask_checks']} | {v['bypasses']} | {v['store_calls']} | {v['store_hits']} | {v['store_misses']} "
                f"| {v['returned_facts']} | {v['bad_intermediate']} | {v['visuals_all_ok']} |"
            )
            for name, v in s.items()
        ],
        "",
        "## Comparison vs J95 Clean",
        f"- Compared: `{j95.get('compared')}`, gains: `{j95.get('gains')}`, regressions: `{j95.get('regressions')}`, transitions: `{j95.get('transitions')}`",
        "",
        "## Swapped Negative Control Errors",
        f"- External correct: `{sc['external_correct']}` (margin vs primary: `{sc['margin_vs_primary']}`)",
        f"- External wrong: `{sc['external_wrong']}`, bad intermediate: `{sc['bad_intermediate']}`, abstain: `{sc['external_abstain']}`",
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
    parser.add_argument("--j95-json", type=Path, default=J95_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j95_path=args.j95_json)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "compilation": {
            "primary": report["compilation"]["primary"],
            "swapped_entries": report["compilation"]["swapped"]["compiled_entries"],
        },
        "j95_comparison": report["j95_comparison"],
        "swapped_control_errors": report["swapped_control_errors"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
