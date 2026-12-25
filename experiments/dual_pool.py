"""Can alternate tokenizations veto false matches in shrinking pools? (J104).

Tests whether intersecting mutual strict top-1 static-name coherence across two
tokenization views of the same frozen token table eliminates the false matches
observed in J103 after deleting one whole accepted link, without any
pre-deletion inventory.

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J98
``outer_veto`` decisions unchanged, and builds two float64 unit-vector name
tables with J97's exact normalized-key collision exclusion:
- ``first_only``: ``multitoken.pool(..., multi=False)`` (same as J97/J102/J103).
- ``alternate_only``: ``multitoken.pool(..., multi=True)`` (mean across all
  supplied tokenizations).
- ``primary``: intersection of ``first_only`` and ``alternate_only`` mutual
  strict top-1 eligibility on the surviving names within the deleted action.

No clean alignment, deleted names/IDs, role labels, ``perm``, ``gold``,
``query``, or ``atlas`` enter either selector. Full-pool alternate cosine
matrices are stored in the report for independent test reconstruction only and
are never input to masked selectors.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.dual_pool \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import bundle_modes as bm
from experiments import coherent_store as c102
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import multitoken as mt
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import reciprocal_store as r101
from experiments import shrinking_pool as s103
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/dual-pool.json"
OUT_MD_PATH = ROOT / "notes/results/dual-pool.md"
J103_JSON_PATH = ROOT / "notes/results/shrinking-pool.json"
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_CLEAN_LINKS = s103.REQUIRED_CLEAN_LINKS
REQUIRED_FALSE_OPPORTUNITIES = s103.REQUIRED_FALSE_OPPORTUNITIES
REQUIRED_CLEAN_OPPORTUNITIES = s103.REQUIRED_CLEAN_OPPORTUNITIES
MIN_PRIMARY_CLEAN_RETAINED = 2400


def load_static_name_vectors_multi(
    data_root: Path,
    multi: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Load float64 unit name vectors via multitoken.pool(multi=...) with J97 collision exclusion."""
    tokens_dir = data_root / "glimmer-tokens"
    pieces = json.loads((tokens_dir / "pieces.json").read_text(encoding="utf-8"))
    with np.load(tokens_dir / "pieces.npz") as f:
        ids = f["ids"]
        vecs = np.asarray(f["vectors"], dtype=np.float64)
    vectors = dict(zip(ids, vecs, strict=True))
    pooled = mt.pool(pieces, vectors, multi=multi)

    grouped: dict[str, list[str]] = {}
    for word in pooled:
        k = nav.key(str(word))
        grouped.setdefault(k, []).append(str(word))

    by_key: dict[str, np.ndarray] = {}
    collisions: dict[str, list[str]] = {}
    for k, words in grouped.items():
        if len(words) == 1:
            by_key[k] = s97._unit_f64(pooled[words[0]])
        else:
            collisions[k] = sorted(words)
    return by_key, collisions


def evaluate_dual_pool_suite(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    first_by_key: dict[str, np.ndarray],
    first_collisions: dict[str, list[str]],
    alt_by_key: dict[str, np.ndarray],
    alt_collisions: dict[str, list[str]],
    j103_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Delete each accepted link one at a time and evaluate dual-view intersection vs each view alone."""
    fwd_set = {int(a) for a in forward_actions}
    accepted_links = c102._collect_accepted_links(decisions, inverse_map, forward_actions)

    # Full-pool alternate coherence for coverage reporting and independent test reconstruction only.
    full_raw, _, _ = r101.compile_reciprocal_store(decisions, inverse_map)
    full_raw_rev, _, _ = r101.compile_reciprocal_store(list(reversed(decisions)), inverse_map)
    full_first_coh = c102.precompute_action_coherence(
        full_raw, inverse_map, forward_actions, first_by_key, first_collisions
    )
    full_alt_coh = c102.precompute_action_coherence(
        full_raw, inverse_map, forward_actions, alt_by_key, alt_collisions
    )
    full_alt_coh_rev = c102.precompute_action_coherence(
        full_raw_rev, inverse_map, forward_actions, alt_by_key, alt_collisions
    )
    all_order_inv = (
        full_raw == full_raw_rev
        and full_alt_coh["mutual_eligible"] == full_alt_coh_rev["mutual_eligible"]
    )

    coverage_ok = True
    coverage_summary: dict[str, dict[str, int]] = {}
    for a in sorted(fwd_set):
        fc = full_first_coh["by_action"][a]
        ac = full_alt_coh["by_action"][a]
        cov = {
            "first_src_missing": len(fc["src_missing"]),
            "first_src_ambiguous": len(fc["src_ambiguous"]),
            "first_dst_missing": len(fc["dst_missing"]),
            "first_dst_ambiguous": len(fc["dst_ambiguous"]),
            "alt_src_missing": len(ac["src_missing"]),
            "alt_src_ambiguous": len(ac["src_ambiguous"]),
            "alt_dst_missing": len(ac["dst_missing"]),
            "alt_dst_ambiguous": len(ac["dst_ambiguous"]),
        }
        if any(v != 0 for v in cov.values()):
            coverage_ok = False
        coverage_summary[str(a)] = cov

    deletions_out: list[dict[str, Any]] = []
    by_action_totals: dict[int, dict[str, int]] = {
        int(a): {
            "deletions": 0,
            "clean_opportunities": 0,
            "false_opportunities": 0,
            "first_clean_retained": 0,
            "first_false_retained": 0,
            "alt_clean_retained": 0,
            "alt_false_retained": 0,
            "primary_clean_retained": 0,
            "primary_false_retained": 0,
            "order_invariant_deletions": 0,
        }
        for a in sorted(fwd_set)
    }

    j103_by_del: dict[int, dict[str, Any]] = {}
    if j103_reference is not None:
        j103_by_del = {int(r["deleted_id"]): r for r in j103_reference["deletions"]}
    first_matches_j103 = j103_reference is not None

    for del_id, (act_i, _dx, _dy) in enumerate(accepted_links):
        # Delete link del_id completely before J101 compilation.
        surviving_links: list[tuple[int, int, str, str]] = []
        surviving_decisions: list[dict[str, Any]] = []
        for lid, (ak, x_raw, y_raw) in enumerate(accepted_links):
            if lid == del_id:
                continue
            surviving_decisions.append({"pair": [x_raw, y_raw], "action": ak})
            if ak == act_i:
                surviving_links.append((lid, ak, x_raw, y_raw))

        # Recompute surviving mutual strict top-1 independently for both views.
        s_raw, _, _ = r101.compile_reciprocal_store(surviving_decisions, inverse_map)
        s_raw_rev, _, _ = r101.compile_reciprocal_store(
            list(reversed(surviving_decisions)), inverse_map
        )

        first_coh = c102.precompute_action_coherence(
            s_raw, inverse_map, [act_i], first_by_key, first_collisions
        )
        first_coh_rev = c102.precompute_action_coherence(
            s_raw_rev, inverse_map, [act_i], first_by_key, first_collisions
        )
        alt_coh = c102.precompute_action_coherence(
            s_raw, inverse_map, [act_i], alt_by_key, alt_collisions
        )
        alt_coh_rev = c102.precompute_action_coherence(
            s_raw_rev, inverse_map, [act_i], alt_by_key, alt_collisions
        )

        first_elig: set[tuple[int, str, str]] = first_coh["mutual_eligible"]
        alt_elig: set[tuple[int, str, str]] = alt_coh["mutual_eligible"]
        pri_elig: set[tuple[int, str, str]] = first_elig & alt_elig

        order_inv = (
            s_raw == s_raw_rev
            and first_elig == first_coh_rev["mutual_eligible"]
            and alt_elig == alt_coh_rev["mutual_eligible"]
            and pri_elig == (first_coh_rev["mutual_eligible"] & alt_coh_rev["mutual_eligible"])
        )
        if not order_inv:
            all_order_inv = False

        # Freeze eligibility before comparing against surviving J98 link reference.
        first_clean_ids: list[int] = []
        alt_clean_ids: list[int] = []
        pri_clean_ids: list[int] = []
        first_false_ids: list[list[int]] = []
        alt_false_ids: list[list[int]] = []
        pri_false_ids: list[list[int]] = []

        for lid_i, _ai, xi_raw, yi_raw in surviving_links:
            xi_k = nav.key(xi_raw)
            yi_k = nav.key(yi_raw)
            if (act_i, xi_k, yi_k) in first_elig:
                first_clean_ids.append(lid_i)
            if (act_i, xi_k, yi_k) in alt_elig:
                alt_clean_ids.append(lid_i)
            if (act_i, xi_k, yi_k) in pri_elig:
                pri_clean_ids.append(lid_i)

            for lid_j, _aj, _xj_raw, yj_raw in surviving_links:
                if lid_i == lid_j:
                    continue
                yj_k = nav.key(yj_raw)
                if (act_i, xi_k, yj_k) in first_elig:
                    first_false_ids.append([lid_i, lid_j])
                if (act_i, xi_k, yj_k) in alt_elig:
                    alt_false_ids.append([lid_i, lid_j])
                if (act_i, xi_k, yj_k) in pri_elig:
                    pri_false_ids.append([lid_i, lid_j])

        if first_matches_j103:
            ref = j103_by_del.get(del_id)
            if (
                ref is None
                or int(ref["action"]) != act_i
                or ref["primary_clean_ids"] != first_clean_ids
                or ref["primary_false_ids"] != first_false_ids
            ):
                first_matches_j103 = False

        n_surv = len(surviving_links)
        n_false_opp = n_surv * (n_surv - 1)
        t = by_action_totals[act_i]
        t["deletions"] += 1
        t["clean_opportunities"] += n_surv
        t["false_opportunities"] += n_false_opp
        t["first_clean_retained"] += len(first_clean_ids)
        t["first_false_retained"] += len(first_false_ids)
        t["alt_clean_retained"] += len(alt_clean_ids)
        t["alt_false_retained"] += len(alt_false_ids)
        t["primary_clean_retained"] += len(pri_clean_ids)
        t["primary_false_retained"] += len(pri_false_ids)
        t["order_invariant_deletions"] += int(order_inv)

        deletions_out.append({
            "deleted_id": del_id,
            "action": act_i,
            "clean_opportunities": n_surv,
            "false_opportunities": n_false_opp,
            "first_clean_ids": first_clean_ids,
            "first_false_ids": first_false_ids,
            "alt_clean_ids": alt_clean_ids,
            "alt_false_ids": alt_false_ids,
            "primary_clean_ids": pri_clean_ids,
            "primary_false_ids": pri_false_ids,
            "order_invariant": order_inv,
        })

    if j103_reference is not None and len(j103_by_del) != len(deletions_out):
        first_matches_j103 = False

    by_action_summary = {str(a): by_action_totals[a] for a in sorted(by_action_totals)}
    summary = {
        "deletions": len(deletions_out),
        "clean_opportunities": sum(t["clean_opportunities"] for t in by_action_totals.values()),
        "false_opportunities": sum(t["false_opportunities"] for t in by_action_totals.values()),
        "first_clean_retained": sum(t["first_clean_retained"] for t in by_action_totals.values()),
        "first_false_retained": sum(t["first_false_retained"] for t in by_action_totals.values()),
        "alt_clean_retained": sum(t["alt_clean_retained"] for t in by_action_totals.values()),
        "alt_false_retained": sum(t["alt_false_retained"] for t in by_action_totals.values()),
        "primary_clean_retained": sum(t["primary_clean_retained"] for t in by_action_totals.values()),
        "primary_false_retained": sum(t["primary_false_retained"] for t in by_action_totals.values()),
        "all_order_invariant": all_order_inv,
        "full_static_coverage": coverage_ok,
        "first_matches_j103_baseline": first_matches_j103,
    }

    gates = {
        "primary_zero_false_retained": (
            summary["primary_false_retained"] == 0
            and summary["false_opportunities"] == REQUIRED_FALSE_OPPORTUNITIES
        ),
        "primary_clean_retained_ge_2400": (
            summary["primary_clean_retained"] >= MIN_PRIMARY_CLEAN_RETAINED
            and summary["clean_opportunities"] == REQUIRED_CLEAN_OPPORTUNITIES
        ),
        "order_invariant": all_order_inv,
        "full_static_coverage": coverage_ok,
        "first_view_reproduces_j103": first_matches_j103,
    }
    gates["passed"] = all(gates.values())

    return {
        "summary": summary,
        "by_action": by_action_summary,
        "coverage": coverage_summary,
        "gates": gates,
        "alt_coherence": {str(a): full_alt_coh["by_action"][a] for a in sorted(full_alt_coh["by_action"])},
        "deletions": deletions_out,
    }


def run_benchmark(data_root: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    # Load J91 once (seeds 23/25/31).
    bundle = ob.load_bundle(bundle_path)
    system = bundle.system
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state

    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        action_candidates, inverse_map
    )
    local_bags, startup_lookups = l95.probe_local_hub_bags(
        system.local_familiar, h2l_a, h2l_b
    )

    local_bags_by_action: dict[int, list[tuple[str, str]]] = {
        int(h2l_a): local_bags[0],
        int(h2l_b): local_bags[1],
    }
    local_means: dict[int, float] = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    first_by_key, first_collisions = s97.load_static_name_vectors(data_root)
    alt_by_key, alt_collisions = load_static_name_vectors_multi(data_root, multi=True)
    centroids_static, _local_cov = s97.build_local_centroids(
        local_bags_by_action, first_by_key, first_collisions
    )

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = rng.permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    # Recompute J98 outer_veto decisions unchanged.
    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, first_by_key, first_collisions
    )

    j103_ref = json.loads(J103_JSON_PATH.read_text(encoding="utf-8"))
    forward_actions = [int(h2l_a), int(h2l_b)]
    suite = evaluate_dual_pool_suite(
        outer_veto_dec,
        inverse_map,
        forward_actions,
        first_by_key,
        first_collisions,
        alt_by_key,
        alt_collisions,
        j103_reference=j103_ref,
    )

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "transition_tol": bm.TRANSITION_TOL,
            "n_local_probes": 240,
            "first_view": "multitoken.pool(multi=False)",
            "alternate_view": "multitoken.pool(multi=True)",
            "shared_token_table": True,
            "closed_pool": True,
            "simulated_post_selection_deletion_and_swaps": True,
        },
        "topology": {
            "hub_actions": [int(h2l_a), int(h2l_b)],
            "leaf_inverses": [int(l2h_a), int(l2h_b)],
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
        },
        **suite,
        "limitations": (
            "Shared frozen token table between first and alternate views; known "
            "development pool; simulated post-selection single-link deletion and "
            "within-action destination swaps; clean reference is J98 outer_veto "
            "(not ground-truth facts); no generalization or live claim."
        ),
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size_bytes = len(raw.encode("utf-8"))
    if size_bytes > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size_bytes}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    g = report["gates"]
    lines = [
        "# J104 Dual Pool (Alternate Tokenizations Veto)",
        "",
        "Tests whether intersecting mutual strict top-1 coherence across `multitoken.pool(multi=False)` (first view) and `multitoken.pool(multi=True)` (alternate view) eliminates the false matches observed in J103 after deleting one whole accepted link, without any pre-deletion inventory.",
        "",
        "## Summary",
        f"- Deletions: `{s['deletions']}`",
        f"- Clean opportunities: `{s['clean_opportunities']}`",
        f"- False opportunities: `{s['false_opportunities']}`",
        f"- First-only (J103 baseline) clean/false: `{s['first_clean_retained']}` / `{s['first_false_retained']}`",
        f"- Alternate-only (`multi=True`) clean/false: `{s['alt_clean_retained']}` / `{s['alt_false_retained']}`",
        f"- Primary (intersection) clean/false: `{s['primary_clean_retained']}` / `{s['primary_false_retained']}`",
        f"- First view reproduces J103 baseline: `{s['first_matches_j103_baseline']}`",
        f"- Full static coverage: `{s['full_static_coverage']}`",
        f"- Order invariant: `{s['all_order_invariant']}`",
        f"- JSON size: `{size_bytes}` bytes",
        "",
        "## By Action",
        *[
            (
                f"- Action `{a}`: deletions `{d['deletions']}`, "
                f"clean opp `{d['clean_opportunities']}`, "
                f"false opp `{d['false_opportunities']}`, "
                f"first `{d['first_clean_retained']}/{d['first_false_retained']}`, "
                f"alt `{d['alt_clean_retained']}/{d['alt_false_retained']}`, "
                f"primary `{d['primary_clean_retained']}/{d['primary_false_retained']}`"
            )
            for a, d in report["by_action"].items()
        ],
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Limitations",
        report["limitations"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args()

    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
