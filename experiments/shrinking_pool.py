"""Does one missing link create false mutual matches? (J103).

Tests J102's mutual strict top-1 static-name coherence filter when one whole
accepted link is deleted before J101 reciprocal compilation and within-action
destination swaps.

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J102's
clean 83 accepted links via J98 ``outer_veto``, and for each accepted link:
1. Deletes that link completely before J101 compilation.
2. Evaluates only the deleted link's opaque forward action.
3. Recomputes J102 mutual strict top-1 eligibility (``primary``) from the
   surviving distinct normalized source and destination names within that
   action using the same static J97 float64 unit vectors.
4. Compares against ``control``: the frozen full-pool J102 mutual strict top-1
   eligibility intersected with the surviving names (privileged pre-deletion
   inventory, for comparison only).
5. Counts retained clean opportunities (surviving link IDs) and false ordered
   off-diagonal pairs ``(src_i, dst_j)`` with ``i != j`` via exact eligibility
   set (swaps preserve pools).
6. Verifies equivalence against actual J101 compile + J102 filter for the
   first two remaining link IDs swapped per deletion, plus input-order
   reversal invariance.

No clean alignment, deleted names/IDs, role labels, ``perm``, ``gold``,
``query``, or ``atlas`` enter the primary selector.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.shrinking_pool \\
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
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/shrinking-pool.json"
OUT_MD_PATH = ROOT / "notes/results/shrinking-pool.md"
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_CLEAN_LINKS = 83
REQUIRED_FALSE_OPPORTUNITIES = 44 * 43 * 42 + 39 * 38 * 37  # 134298
REQUIRED_CLEAN_OPPORTUNITIES = 44 * 43 + 39 * 38  # 3374


def _verify_explicit_swap(
    surviving_decisions: list[dict[str, Any]],
    surviving_links: list[tuple[int, int, str, str]],
    act_i: int,
    inv_i: int,
    inverse_map: dict[int, int],
    forward_actions: list[int],
    elig: set[tuple[int, str, str]],
    elig_clean_ids: list[int],
    elig_false_ids: list[list[int]],
) -> bool:
    """Verify exact eligibility counts match actual J101 compile + J102 filter
    when the first two remaining links in the deleted action are swapped.
    """
    if len(surviving_links) < 2:
        return True
    id_i, _ai, xi_raw, yi_raw = surviving_links[0]
    id_j, _aj, xj_raw, yj_raw = surviving_links[1]
    xi_k, yi_k = nav.key(xi_raw), nav.key(yi_raw)
    xj_k, yj_k = nav.key(xj_raw), nav.key(yj_raw)

    swapped_decisions: list[dict[str, Any]] = []
    for d in surviving_decisions:
        p0, p1 = str(d["pair"][0]), str(d["pair"][1])
        da = int(d["action"])
        if da == act_i and nav.key(p0) == xi_k and nav.key(p1) == yi_k:
            swapped_decisions.append({"pair": [xi_raw, yj_raw], "action": act_i})
        elif da == act_i and nav.key(p0) == xj_k and nav.key(p1) == yj_k:
            swapped_decisions.append({"pair": [xj_raw, yi_raw], "action": act_i})
        else:
            swapped_decisions.append(d)

    w_raw, _, _ = r101.compile_reciprocal_store(swapped_decisions, inverse_map)
    w_filt = c102.filter_reciprocal_store(w_raw, inverse_map, forward_actions, elig)

    # Check the two swapped false links.
    expected_false = {
        (id_i, id_j): [id_i, id_j] in elig_false_ids,
        (id_j, id_i): [id_j, id_i] in elig_false_ids,
    }
    actual_false = {
        (id_i, id_j): (
            w_filt.get((act_i, xi_k)) == yj_raw
            and w_filt.get((inv_i, yj_k)) == xi_raw
        ),
        (id_j, id_i): (
            w_filt.get((act_i, xj_k)) == yi_raw
            and w_filt.get((inv_i, yi_k)) == xj_raw
        ),
    }
    if actual_false != expected_false:
        return False

    # Check all remaining unswapped clean links in act_i.
    clean_set = set(elig_clean_ids)
    for lid, _ak, x_raw, y_raw in surviving_links[2:]:
        xk, yk = nav.key(x_raw), nav.key(y_raw)
        actual_keep = (
            w_filt.get((act_i, xk)) == y_raw
            and w_filt.get((inv_i, yk)) == x_raw
        )
        if actual_keep != (lid in clean_set):
            return False

    return True


def evaluate_shrinking_pool_suite(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Delete each accepted link one at a time and evaluate primary vs control."""
    fwd_set = {int(a) for a in forward_actions}
    accepted_links = c102._collect_accepted_links(decisions, inverse_map, forward_actions)

    # Compile full clean store once for the privileged frozen control pool.
    full_raw, _, _ = r101.compile_reciprocal_store(decisions, inverse_map)
    full_raw_rev, _, _ = r101.compile_reciprocal_store(list(reversed(decisions)), inverse_map)
    full_coh = c102.precompute_action_coherence(
        full_raw, inverse_map, forward_actions, by_key, collisions
    )
    full_coh_rev = c102.precompute_action_coherence(
        full_raw_rev, inverse_map, forward_actions, by_key, collisions
    )
    full_mut_elig: set[tuple[int, str, str]] = full_coh["mutual_eligible"]
    all_order_inv = (
        full_raw == full_raw_rev
        and full_mut_elig == full_coh_rev["mutual_eligible"]
    )

    deletions_out: list[dict[str, Any]] = []
    by_action_totals: dict[int, dict[str, int]] = {
        int(a): {
            "deletions": 0,
            "clean_opportunities": 0,
            "false_opportunities": 0,
            "primary_clean_retained": 0,
            "primary_false_retained": 0,
            "control_clean_retained": 0,
            "control_false_retained": 0,
            "explicit_swap_checks": 0,
            "explicit_swap_matches": 0,
            "order_invariant_deletions": 0,
        }
        for a in sorted(fwd_set)
    }

    for del_id, (act_i, _dx, _dy) in enumerate(accepted_links):
        inv_i = int(inverse_map[act_i])

        # Delete link del_id completely before J101 compilation.
        surviving_links: list[tuple[int, int, str, str]] = []
        surviving_decisions: list[dict[str, Any]] = []
        for lid, (ak, x_raw, y_raw) in enumerate(accepted_links):
            if lid == del_id:
                continue
            surviving_decisions.append({"pair": [x_raw, y_raw], "action": ak})
            if ak == act_i:
                surviving_links.append((lid, ak, x_raw, y_raw))

        # Compile surviving store and recompute mutual strict top-1 eligibility.
        s_raw, _, _ = r101.compile_reciprocal_store(surviving_decisions, inverse_map)
        s_raw_rev, _, _ = r101.compile_reciprocal_store(
            list(reversed(surviving_decisions)), inverse_map
        )
        pri_coh = c102.precompute_action_coherence(
            s_raw, inverse_map, [act_i], by_key, collisions
        )
        pri_coh_rev = c102.precompute_action_coherence(
            s_raw_rev, inverse_map, [act_i], by_key, collisions
        )
        pri_elig: set[tuple[int, str, str]] = pri_coh["mutual_eligible"]
        order_inv = (s_raw == s_raw_rev) and (pri_elig == pri_coh_rev["mutual_eligible"])
        if not order_inv:
            all_order_inv = False

        # Control: privileged frozen full-pool eligibility intersected with surviving names.
        surv_src_keys = {nav.key(x_raw) for _lid, _ak, x_raw, _y_raw in surviving_links}
        surv_dst_keys = {nav.key(y_raw) for _lid, _ak, _x_raw, y_raw in surviving_links}
        ctrl_elig = {
            (a, sk, dk)
            for (a, sk, dk) in full_mut_elig
            if a == act_i and sk in surv_src_keys and dk in surv_dst_keys
        }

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

        # Verify explicit swap of first two remaining links in deleted action.
        swap_pair = (
            [surviving_links[0][0], surviving_links[1][0]]
            if len(surviving_links) >= 2
            else []
        )
        pri_swap_ok = _verify_explicit_swap(
            surviving_decisions,
            surviving_links,
            act_i,
            inv_i,
            inverse_map,
            [act_i],
            pri_elig,
            pri_clean_ids,
            pri_false_ids,
        )
        ctrl_swap_ok = _verify_explicit_swap(
            surviving_decisions,
            surviving_links,
            act_i,
            inv_i,
            inverse_map,
            [act_i],
            ctrl_elig,
            ctrl_clean_ids,
            ctrl_false_ids,
        )
        swap_match = pri_swap_ok and ctrl_swap_ok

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
        t["explicit_swap_checks"] += 1
        t["explicit_swap_matches"] += int(swap_match)
        t["order_invariant_deletions"] += int(order_inv)

        deletions_out.append({
            "deleted_id": del_id,
            "action": act_i,
            "clean_opportunities": n_surv,
            "false_opportunities": n_false_opp,
            "primary_clean_ids": pri_clean_ids,
            "primary_false_ids": pri_false_ids,
            "control_clean_ids": ctrl_clean_ids,
            "control_false_ids": ctrl_false_ids,
            "explicit_swap_pair": swap_pair,
            "explicit_swap_match": swap_match,
            "order_invariant": order_inv,
        })

    by_action_summary = {str(a): by_action_totals[a] for a in sorted(by_action_totals)}
    summary = {
        "deletions": len(deletions_out),
        "clean_opportunities": sum(t["clean_opportunities"] for t in by_action_totals.values()),
        "false_opportunities": sum(t["false_opportunities"] for t in by_action_totals.values()),
        "primary_clean_retained": sum(t["primary_clean_retained"] for t in by_action_totals.values()),
        "primary_false_retained": sum(t["primary_false_retained"] for t in by_action_totals.values()),
        "control_clean_retained": sum(t["control_clean_retained"] for t in by_action_totals.values()),
        "control_false_retained": sum(t["control_false_retained"] for t in by_action_totals.values()),
        "explicit_swap_checks": sum(t["explicit_swap_checks"] for t in by_action_totals.values()),
        "explicit_swap_matches": sum(t["explicit_swap_matches"] for t in by_action_totals.values()),
        "all_order_invariant": all_order_inv,
    }

    gates = {
        "primary_zero_false_retained": (
            summary["primary_false_retained"] == 0
            and summary["false_opportunities"] == REQUIRED_FALSE_OPPORTUNITIES
        ),
        "primary_clean_ge_control": (
            summary["primary_clean_retained"] >= summary["control_clean_retained"]
        ),
        "control_zero_false_retained": summary["control_false_retained"] == 0,
        "all_explicit_swaps_match": (
            summary["explicit_swap_checks"] == REQUIRED_CLEAN_LINKS
            and summary["explicit_swap_matches"] == REQUIRED_CLEAN_LINKS
        ),
        "order_invariant": all_order_inv,
    }
    gates["passed"] = all(gates.values())

    return {
        "summary": summary,
        "by_action": by_action_summary,
        "gates": gates,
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

    # Recompute J98 outer_veto decisions (exact same inputs as J100/J101/J102).
    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )

    forward_actions = [int(h2l_a), int(h2l_b)]
    suite = evaluate_shrinking_pool_suite(
        outer_veto_dec, inverse_map, forward_actions, by_key, collisions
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
            "Known closed pool; simulated post-selection single-link deletion and "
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
        "# J103 Shrinking Pool (One Missing Link Before Swaps)",
        "",
        "Tests whether deleting one whole accepted link before J101 compilation creates false mutual strict top-1 matches under J102's static-name coherence filter.",
        "",
        "## Summary",
        f"- Deletions: `{s['deletions']}`",
        f"- Clean opportunities: `{s['clean_opportunities']}`",
        f"- False opportunities: `{s['false_opportunities']}`",
        f"- Primary clean retained: `{s['primary_clean_retained']}` / `{s['clean_opportunities']}`",
        f"- Control clean retained (frozen full-pool): `{s['control_clean_retained']}` / `{s['clean_opportunities']}`",
        f"- Primary false retained: `{s['primary_false_retained']}` / `{s['false_opportunities']}`",
        f"- Control false retained: `{s['control_false_retained']}` / `{s['false_opportunities']}`",
        f"- Explicit swap checks matched: `{s['explicit_swap_matches']}` / `{s['explicit_swap_checks']}`",
        f"- Order invariant: `{s['all_order_invariant']}`",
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
                f"explicit swaps `{d['explicit_swap_matches']}/{d['explicit_swap_checks']}`"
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
