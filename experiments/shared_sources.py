"""Can surviving source names prevent false mutual matches? (J105).

R4 third shrinking-pool test. After J103 showed 3 false mutual strict top-1
promotions after deleting one accepted link from action 2 (and J104 showed
alternate tokenization removed all capital coverage), this experiment tests
whether competing source names supplied by the OTHER surviving opaque forward
action prevent those false matches without breaking clean links.

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J98
``outer_veto`` decisions unchanged, and for each of the 83 single-link
deletions before J101 compilation:
1. Deletes that link completely before J101 compilation.
2. Evaluates only the deleted link's opaque forward action ``act_i``.
3. ``primary`` (shared-sources mutual strict top-1): using only surviving
   names from the compiled store and J97 first static float64 unit vectors,
   forward competition restricts destination candidates to ``act_i`` (as J103),
   while reverse cosine competition ranges over the union of source names of
   BOTH opaque forward actions in the surviving store. Only filters existing
   links; no writing matches. Missing/ambiguous/tie abstain.
4. ``control`` (J103 original): mutual strict top-1 within ``act_i`` only.
5. Freezes eligibility sets before comparing against the surviving J98 link
   reference. Counts exact clean opportunities (3374) and false ordered
   off-diagonal opportunities (134298).
6. Checks input-order reversal invariance for both arms.

Full rectangular cosine matrices (shared sources x action destinations) are
included strictly for audit/independent test reconstruction and are never passed
to the masked selectors.

No clean alignment, deleted names/IDs, role labels, ``perm``, ``gold``,
``query``, or ``atlas`` enter either selector.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.shared_sources \\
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
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import reciprocal_store as r101
from experiments import shrinking_pool as s103
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/shared-sources.json"
OUT_MD_PATH = ROOT / "notes/results/shared-sources.md"
J103_JSON_PATH = ROOT / "notes/results/shrinking-pool.json"
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_CLEAN_LINKS = s103.REQUIRED_CLEAN_LINKS
REQUIRED_FALSE_OPPORTUNITIES = s103.REQUIRED_FALSE_OPPORTUNITIES
REQUIRED_CLEAN_OPPORTUNITIES = s103.REQUIRED_CLEAN_OPPORTUNITIES
MIN_PRIMARY_CLEAN_RETAINED = 2400


def precompute_shared_source_coherence(
    reciprocal_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    target_action: int,
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute mutual strict top-1 eligibility for ``target_action``.

    Forward competition for each source in ``target_action`` is restricted to
    destination keys observed in ``target_action``. Reverse competition for
    each destination in ``target_action`` ranges over the union of source keys
    observed across ALL ``forward_actions`` in ``reciprocal_store``.

    Missing or ambiguous keys cause the affected row/column to abstain safely.
    Ties abstain safely via ``c102._strict_top1_index``.
    """
    fwd_set = {int(a) for a in forward_actions}
    act_i = int(target_action)

    shared_src_keys = sorted(
        {src_k for (a, src_k) in reciprocal_store if a in fwd_set}
    )
    act_src_keys = sorted(
        {src_k for (a, src_k) in reciprocal_store if a == act_i}
    )
    dst_keys = sorted(
        {
            nav.key(dst_raw)
            for (a, _src_k), dst_raw in reciprocal_store.items()
            if a == act_i
        }
    )

    src_missing = [k for k in shared_src_keys if k not in by_key and k not in collisions]
    src_ambiguous = [k for k in shared_src_keys if k in collisions]
    dst_missing = [k for k in dst_keys if k not in by_key and k not in collisions]
    dst_ambiguous = [k for k in dst_keys if k in collisions]

    src_vecs = [by_key.get(k) for k in shared_src_keys]
    dst_vecs = [by_key.get(k) for k in dst_keys]
    shared_idx = {k: i for i, k in enumerate(shared_src_keys)}

    n_src = len(shared_src_keys)
    n_dst = len(dst_keys)
    sim_matrix: list[list[float | None]] = []
    for s_vec in src_vecs:
        row: list[float | None] = []
        for d_vec in dst_vecs:
            if s_vec is None or d_vec is None:
                row.append(None)
            else:
                row.append(float(np.dot(s_vec, d_vec)))
        sim_matrix.append(row)

    bwd_top1: list[int | None] = [
        c102._strict_top1_index([sim_matrix[i][j] for i in range(n_src)])
        for j in range(n_dst)
    ]

    mutual_eligible: set[tuple[int, str, str]] = set()
    for src_k in act_src_keys:
        i_shared = shared_idx[src_k]
        j_best = c102._strict_top1_index(sim_matrix[i_shared])
        if j_best is not None and bwd_top1[j_best] == i_shared:
            mutual_eligible.add((act_i, src_k, dst_keys[j_best]))

    return {
        "action": act_i,
        "shared_sources": shared_src_keys,
        "action_sources": act_src_keys,
        "dests": dst_keys,
        "src_missing": src_missing,
        "src_ambiguous": src_ambiguous,
        "dst_missing": dst_missing,
        "dst_ambiguous": dst_ambiguous,
        "mutual_eligible": mutual_eligible,
        "sim_matrix": sim_matrix,
    }


def _reproduces_j103(
    deletions_out: list[dict[str, Any]],
    j103_saved: dict[str, Any] | None,
) -> bool:
    if j103_saved is None:
        return False
    saved_dels = j103_saved.get("deletions")
    if not isinstance(saved_dels, list) or len(saved_dels) != len(deletions_out):
        return False
    for rec, s_rec in zip(deletions_out, saved_dels):
        if rec["deleted_id"] != s_rec["deleted_id"]:
            return False
        if rec["action"] != s_rec["action"]:
            return False
        if rec["clean_opportunities"] != s_rec["clean_opportunities"]:
            return False
        if rec["false_opportunities"] != s_rec["false_opportunities"]:
            return False
        if rec["control_clean_ids"] != s_rec["primary_clean_ids"]:
            return False
        if rec["control_false_ids"] != s_rec["primary_false_ids"]:
            return False
    return True


def evaluate_shared_sources_suite(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    j103_saved: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Delete each accepted link one at a time and compare primary vs J103 control."""
    fwd_actions = sorted(int(a) for a in forward_actions)
    accepted_links = c102._collect_accepted_links(decisions, inverse_map, fwd_actions)

    # Full-store audit matrices (strictly for audit/independent test reconstruction,
    # never passed to either masked selector).
    full_raw, _, _ = r101.compile_reciprocal_store(decisions, inverse_map)
    audit_matrices: dict[str, dict[str, Any]] = {}
    for act_i in fwd_actions:
        audit = precompute_shared_source_coherence(
            full_raw, fwd_actions, act_i, by_key, collisions
        )
        audit_matrices[str(act_i)] = {
            "action": act_i,
            "shared_sources": audit["shared_sources"],
            "dests": audit["dests"],
            "sim_matrix": audit["sim_matrix"],
        }

    deletions_out: list[dict[str, Any]] = []
    by_action_totals: dict[int, dict[str, int]] = {
        a: {
            "deletions": 0,
            "clean_opportunities": 0,
            "false_opportunities": 0,
            "primary_clean_retained": 0,
            "primary_false_retained": 0,
            "control_clean_retained": 0,
            "control_false_retained": 0,
            "order_invariant_deletions": 0,
            "missing_keys": 0,
            "ambiguous_keys": 0,
        }
        for a in fwd_actions
    }

    all_order_inv = True
    full_static_coverage = True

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

        # Compile surviving store in forward and reversed order.
        s_raw, _, _ = r101.compile_reciprocal_store(surviving_decisions, inverse_map)
        s_raw_rev, _, _ = r101.compile_reciprocal_store(
            list(reversed(surviving_decisions)), inverse_map
        )

        # Primary: shared-sources mutual strict top-1.
        pri_coh = precompute_shared_source_coherence(
            s_raw, fwd_actions, act_i, by_key, collisions
        )
        pri_coh_rev = precompute_shared_source_coherence(
            s_raw_rev, fwd_actions, act_i, by_key, collisions
        )
        pri_elig: set[tuple[int, str, str]] = pri_coh["mutual_eligible"]

        # Control: J103 original mutual strict top-1 within act_i only.
        ctrl_coh = c102.precompute_action_coherence(
            s_raw, inverse_map, [act_i], by_key, collisions
        )
        ctrl_coh_rev = c102.precompute_action_coherence(
            s_raw_rev, inverse_map, [act_i], by_key, collisions
        )
        ctrl_elig: set[tuple[int, str, str]] = ctrl_coh["mutual_eligible"]

        order_inv = (
            s_raw == s_raw_rev
            and pri_elig == pri_coh_rev["mutual_eligible"]
            and ctrl_elig == ctrl_coh_rev["mutual_eligible"]
        )
        if not order_inv:
            all_order_inv = False

        n_missing = len(pri_coh["src_missing"]) + len(pri_coh["dst_missing"])
        n_ambig = len(pri_coh["src_ambiguous"]) + len(pri_coh["dst_ambiguous"])
        if n_missing > 0 or n_ambig > 0:
            full_static_coverage = False

        # Freeze eligibility before comparing against surviving J98 link reference.
        pri_clean_ids: list[int] = []
        ctrl_clean_ids: list[int] = []
        pri_false_ids: list[list[int]] = []
        ctrl_false_ids: list[list[int]] = []

        for lid_i, _ai, xi_raw, yi_raw in surviving_links:
            xi_k = nav.key(xi_raw)
            yi_k = nav.key(yi_raw)
            if (act_i, xi_k, yi_k) in pri_elig:
                pri_clean_ids.append(lid_i)
            if (act_i, xi_k, yi_k) in ctrl_elig:
                ctrl_clean_ids.append(lid_i)

            for lid_j, _aj, _xj_raw, yj_raw in surviving_links:
                if lid_i == lid_j:
                    continue
                yj_k = nav.key(yj_raw)
                if (act_i, xi_k, yj_k) in pri_elig:
                    pri_false_ids.append([lid_i, lid_j])
                if (act_i, xi_k, yj_k) in ctrl_elig:
                    ctrl_false_ids.append([lid_i, lid_j])

        n_surv = len(surviving_links)
        n_false_opp = n_surv * (n_surv - 1)
        t = by_action_totals[act_i]
        t["deletions"] += 1
        t["clean_opportunities"] += n_surv
        t["false_opportunities"] += n_false_opp
        t["primary_clean_retained"] += len(pri_clean_ids)
        t["primary_false_retained"] += len(pri_false_ids)
        t["control_clean_retained"] += len(ctrl_clean_ids)
        t["control_false_retained"] += len(ctrl_false_ids)
        t["order_invariant_deletions"] += int(order_inv)
        t["missing_keys"] += n_missing
        t["ambiguous_keys"] += n_ambig

        deletions_out.append({
            "deleted_id": del_id,
            "action": act_i,
            "clean_opportunities": n_surv,
            "false_opportunities": n_false_opp,
            "primary_clean_ids": pri_clean_ids,
            "primary_false_ids": pri_false_ids,
            "control_clean_ids": ctrl_clean_ids,
            "control_false_ids": ctrl_false_ids,
            "order_invariant": order_inv,
        })

    by_action_summary = {str(a): by_action_totals[a] for a in fwd_actions}
    summary = {
        "deletions": len(deletions_out),
        "clean_opportunities": sum(t["clean_opportunities"] for t in by_action_totals.values()),
        "false_opportunities": sum(t["false_opportunities"] for t in by_action_totals.values()),
        "primary_clean_retained": sum(t["primary_clean_retained"] for t in by_action_totals.values()),
        "primary_false_retained": sum(t["primary_false_retained"] for t in by_action_totals.values()),
        "control_clean_retained": sum(t["control_clean_retained"] for t in by_action_totals.values()),
        "control_false_retained": sum(t["control_false_retained"] for t in by_action_totals.values()),
        "primary_clean_cost_vs_control": (
            sum(t["control_clean_retained"] for t in by_action_totals.values())
            - sum(t["primary_clean_retained"] for t in by_action_totals.values())
        ),
        "all_order_invariant": all_order_inv,
        "full_static_coverage": full_static_coverage,
    }

    j103_reproduced = _reproduces_j103(deletions_out, j103_saved)
    gates = {
        "primary_zero_false_retained": (
            summary["primary_false_retained"] == 0
            and summary["false_opportunities"] == REQUIRED_FALSE_OPPORTUNITIES
        ),
        "primary_clean_ge_2400": (
            summary["primary_clean_retained"] >= MIN_PRIMARY_CLEAN_RETAINED
            and summary["clean_opportunities"] == REQUIRED_CLEAN_OPPORTUNITIES
        ),
        "order_invariant": all_order_inv,
        "full_static_coverage": full_static_coverage,
        "j103_baseline_reproduced": j103_reproduced,
    }
    gates["passed"] = all(gates.values())

    return {
        "summary": summary,
        "by_action": by_action_summary,
        "gates": gates,
        "deletions": deletions_out,
        "audit_matrices": audit_matrices,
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

    # Recompute J98 outer_veto decisions unchanged.
    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )

    j103_saved = (
        json.loads(J103_JSON_PATH.read_text(encoding="utf-8"))
        if J103_JSON_PATH.exists()
        else None
    )

    forward_actions = [int(h2l_a), int(h2l_b)]
    suite = evaluate_shared_sources_suite(
        outer_veto_dec, inverse_map, forward_actions, by_key, collisions, j103_saved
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
            "Known development pool; simulated post-selection single-link deletion "
            "and within-action destination swaps; clean reference is J98 outer_veto "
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
        "# J105 Shared Sources (Cross-Action Reverse Competition)",
        "",
        "Tests whether expanding reverse strict top-1 competition to the union of surviving source names across both opaque forward actions prevents J103's false mutual matches after single-link deletion.",
        "",
        "## Summary",
        f"- Deletions: `{s['deletions']}`",
        f"- Clean opportunities: `{s['clean_opportunities']}`",
        f"- False opportunities: `{s['false_opportunities']}`",
        f"- Primary clean retained (shared sources): `{s['primary_clean_retained']}` / `{s['clean_opportunities']}`",
        f"- Control clean retained (J103 original): `{s['control_clean_retained']}` / `{s['clean_opportunities']}`",
        f"- Clean cost vs J103 control: `{s['primary_clean_cost_vs_control']}`",
        f"- Primary false retained (shared sources): `{s['primary_false_retained']}` / `{s['false_opportunities']}`",
        f"- Control false retained (J103 original): `{s['control_false_retained']}` / `{s['false_opportunities']}`",
        f"- Order invariant: `{s['all_order_invariant']}`",
        f"- Full static coverage: `{s['full_static_coverage']}`",
        f"- JSON size: `{size_bytes}` bytes",
        "",
        "## By Action",
        *[
            (
                f"- Action `{a}`: deletions `{d['deletions']}`, "
                f"clean opp `{d['clean_opportunities']}`, "
                f"false opp `{d['false_opportunities']}`, "
                f"primary clean/false `{d['primary_clean_retained']}/{d['primary_false_retained']}`, "
                f"control clean/false `{d['control_clean_retained']}/{d['control_false_retained']}`, "
                f"missing/ambiguous `{d['missing_keys']}/{d['ambiguous_keys']}`"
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
