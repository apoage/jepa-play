"""Can frozen token similarity flag consistent but wrong stores? (J102).

Isolates compilation + independent static-name coherence check post-selection.
Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J100
anonymous accepted decisions via J98 ``outer_veto``, and exhaustively
transposes the destinations of every pair of accepted links sharing the same
opaque forward action (44 choose 2 + 39 choose 2 = 1687 separate worlds).

Each world is compiled with J101 ``compile_reciprocal_store``. Three arms are
evaluated on the exact same reciprocal candidates:
- ``raw_j101``: unmodified J101 reciprocal store.
- ``forward_only``: retain reciprocal link ``(a, x) <-> (inv[a], y)`` iff
  ``y`` is the strict top-1 destination for ``x`` by cosine similarity of
  frozen J97 float64 unit static name vectors within action ``a``'s observed
  distinct destination pool (missing/ambiguous/tie abstains).
- ``primary`` (``mutual_strict_top1``): retain iff ``x`` and ``y`` are mutual
  strict top-1 within action ``a``'s observed distinct source and destination
  pools (missing/ambiguous/tie abstains).

No clean alignment, injected indices, labels, ``state_ids``, ``perm``, ``gold``,
``query``, or ``atlas`` enter the filter. Eligibility is precomputed once by
sorted normalized names since pools are invariant under destination swaps.
No rewrites. Input-order reversal is checked.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.coherent_store \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import bundle_modes as bm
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
OUT_JSON_PATH = ROOT / "notes/results/coherent-store.json"
OUT_MD_PATH = ROOT / "notes/results/coherent-store.md"
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

MIN_CLEAN_RETAINED = 60
REQUIRED_CLEAN_LINKS = 83
REQUIRED_SWAPS = 1687
REQUIRED_FALSE_OPPORTUNITIES = 3374


def _strict_top1_index(scores: list[float | None]) -> int | None:
    """Return index of unique strict maximum if all scores are finite floats."""
    if not scores or any(s is None for s in scores):
        return None
    best_idx = 0
    best_val = float(scores[0])  # type: ignore[arg-type]
    tied = False
    for idx in range(1, len(scores)):
        val = float(scores[idx])  # type: ignore[arg-type]
        if val > best_val:
            best_val = val
            best_idx = idx
            tied = False
        elif val == best_val:
            tied = True
    return None if tied else best_idx


def precompute_action_coherence(
    reciprocal_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Precompute cosine similarity tables and strict top-1 eligibility by name.

    Uses only sorted distinct normalized source and destination keys per opaque
    forward action. Missing or ambiguous keys cause the affected row/column to
    abstain safely.
    """
    action_data: dict[int, dict[str, Any]] = {}
    forward_eligible: set[tuple[int, str, str]] = set()
    mutual_eligible: set[tuple[int, str, str]] = set()

    for act_i in sorted(int(a) for a in forward_actions):
        src_keys = sorted({src_k for (a, src_k) in reciprocal_store if a == act_i})
        dst_keys = sorted(
            {nav.key(dst_raw) for (a, _src_k), dst_raw in reciprocal_store.items() if a == act_i}
        )

        src_missing = [k for k in src_keys if k not in by_key and k not in collisions]
        src_ambiguous = [k for k in src_keys if k in collisions]
        dst_missing = [k for k in dst_keys if k not in by_key and k not in collisions]
        dst_ambiguous = [k for k in dst_keys if k in collisions]

        src_vecs = [by_key.get(k) for k in src_keys]
        dst_vecs = [by_key.get(k) for k in dst_keys]

        n_src = len(src_keys)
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

        fwd_top1: list[int | None] = [
            _strict_top1_index(sim_matrix[i]) for i in range(n_src)
        ]
        bwd_top1: list[int | None] = [
            _strict_top1_index([sim_matrix[i][j] for i in range(n_src)])
            for j in range(n_dst)
        ]

        for i, src_k in enumerate(src_keys):
            j_best = fwd_top1[i]
            if j_best is not None:
                dst_k = dst_keys[j_best]
                forward_eligible.add((act_i, src_k, dst_k))
                if bwd_top1[j_best] == i:
                    mutual_eligible.add((act_i, src_k, dst_k))

        action_data[act_i] = {
            "action": act_i,
            "inverse_action": int(inverse_map[act_i]),
            "sources": src_keys,
            "dests": dst_keys,
            "src_missing": src_missing,
            "src_ambiguous": src_ambiguous,
            "dst_missing": dst_missing,
            "dst_ambiguous": dst_ambiguous,
            "fwd_top1": fwd_top1,
            "bwd_top1": bwd_top1,
            "sim_matrix": sim_matrix,
        }

    return {
        "by_action": action_data,
        "forward_eligible": forward_eligible,
        "mutual_eligible": mutual_eligible,
    }


def filter_reciprocal_store(
    reciprocal_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    eligible: set[tuple[int, str, str]],
) -> dict[tuple[int, str], str]:
    """Keep reciprocal link in both directions iff (act, src_k, dst_k) in eligible."""
    out: dict[tuple[int, str], str] = {}
    fwd_set = {int(a) for a in forward_actions}
    for (act_i, src_k), dst_raw in reciprocal_store.items():
        if act_i not in fwd_set:
            continue
        dst_k = nav.key(dst_raw)
        if (act_i, src_k, dst_k) not in eligible:
            continue
        inv_i = int(inverse_map[act_i])
        back = reciprocal_store.get((inv_i, dst_k))
        if back is not None and nav.key(back) == src_k:
            out[(act_i, src_k)] = dst_raw
            out[(inv_i, dst_k)] = back
    return out


def _collect_accepted_links(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
    forward_actions: list[int],
) -> list[tuple[int, str, str]]:
    fwd_set = {int(a) for a in forward_actions}
    links: list[tuple[int, str, str]] = []
    for d in decisions:
        act = d.get("action")
        if act is None:
            continue
        act_i = int(act)
        if act_i not in fwd_set or act_i not in inverse_map:
            continue
        links.append((act_i, str(d["pair"][0]), str(d["pair"][1])))
    return links


def evaluate_coherent_suite(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Run clean and exhaustive same-action destination swaps."""
    # Compile clean J101 store and verify order invariance.
    clean_raw, _clean_sp, _clean_stats = r101.compile_reciprocal_store(
        decisions, inverse_map
    )
    clean_raw_rev, _clean_sp_rev, _ = r101.compile_reciprocal_store(
        list(reversed(decisions)), inverse_map
    )
    clean_order_inv = clean_raw == clean_raw_rev

    # Precompute coherence once from clean sorted name pools (invariant under swaps).
    coh = precompute_action_coherence(
        clean_raw, inverse_map, forward_actions, by_key, collisions
    )
    coh_rev = precompute_action_coherence(
        clean_raw_rev, inverse_map, forward_actions, by_key, collisions
    )
    clean_order_inv = clean_order_inv and (
        coh["forward_eligible"] == coh_rev["forward_eligible"]
        and coh["mutual_eligible"] == coh_rev["mutual_eligible"]
    )

    fwd_elig = coh["forward_eligible"]
    mut_elig = coh["mutual_eligible"]

    clean_fwd = filter_reciprocal_store(clean_raw, inverse_map, forward_actions, fwd_elig)
    clean_pri = filter_reciprocal_store(clean_raw, inverse_map, forward_actions, mut_elig)
    clean_fwd_rev = filter_reciprocal_store(
        clean_raw_rev, inverse_map, forward_actions, coh_rev["forward_eligible"]
    )
    clean_pri_rev = filter_reciprocal_store(
        clean_raw_rev, inverse_map, forward_actions, coh_rev["mutual_eligible"]
    )
    clean_order_inv = clean_order_inv and (
        clean_fwd == clean_fwd_rev and clean_pri == clean_pri_rev
    )

    # Freeze clean decisions before comparing to clean assignments.
    accepted_links = _collect_accepted_links(decisions, inverse_map, forward_actions)
    clean_links_out: list[dict[str, Any]] = []
    clean_flags_raw: list[bool] = []
    clean_flags_fwd: list[bool] = []
    clean_flags_pri: list[bool] = []

    for link_id, (act_i, x_raw, y_raw) in enumerate(accepted_links):
        x_k = nav.key(x_raw)
        clean_links_out.append({
            "id": link_id,
            "action": act_i,
            "pair": [x_raw, y_raw],
        })
        clean_flags_raw.append((act_i, x_k) in clean_raw)
        clean_flags_fwd.append((act_i, x_k) in clean_fwd)
        clean_flags_pri.append((act_i, x_k) in clean_pri)

    # Group accepted link indices by opaque forward action.
    by_act_indices: dict[int, list[int]] = {}
    for link_id, (act_i, _x_raw, _y_raw) in enumerate(accepted_links):
        by_act_indices.setdefault(act_i, []).append(link_id)

    swaps_out: list[list[int]] = []
    false_identities_pri: list[list[Any]] = []
    all_order_inv = clean_order_inv
    raw_false_total = 0
    fwd_false_total = 0
    pri_false_total = 0
    fwd_unrelated_parity_count = 0
    pri_unrelated_parity_count = 0

    for act_i in sorted(int(a) for a in forward_actions):
        inv_i = int(inverse_map[act_i])
        idxs = by_act_indices.get(act_i, [])
        for i, j in itertools.combinations(idxs, 2):
            _, xi_raw, yi_raw = accepted_links[i]
            _, xj_raw, yj_raw = accepted_links[j]
            xi_k, yi_k = nav.key(xi_raw), nav.key(yi_raw)
            xj_k, yj_k = nav.key(xj_raw), nav.key(yj_raw)

            # Build world with destinations of i and j transposed.
            world_decisions: list[dict[str, Any]] = []
            for k, (ak, xk, yk) in enumerate(accepted_links):
                if k == i:
                    world_decisions.append({"pair": [xi_raw, yj_raw], "action": act_i})
                elif k == j:
                    world_decisions.append({"pair": [xj_raw, yi_raw], "action": act_i})
                else:
                    world_decisions.append({"pair": [xk, yk], "action": ak})

            w_raw, _, _ = r101.compile_reciprocal_store(world_decisions, inverse_map)
            w_fwd = filter_reciprocal_store(w_raw, inverse_map, forward_actions, fwd_elig)
            w_pri = filter_reciprocal_store(w_raw, inverse_map, forward_actions, mut_elig)

            # Check order reversal on this world.
            if all_order_inv:
                w_raw_rev, _, _ = r101.compile_reciprocal_store(
                    list(reversed(world_decisions)), inverse_map
                )
                w_fwd_rev = filter_reciprocal_store(
                    w_raw_rev, inverse_map, forward_actions, fwd_elig
                )
                w_pri_rev = filter_reciprocal_store(
                    w_raw_rev, inverse_map, forward_actions, mut_elig
                )
                if w_raw != w_raw_rev or w_fwd != w_fwd_rev or w_pri != w_pri_rev:
                    all_order_inv = False

            # Count false swapped links retained (both directions checked).
            false_keys = [
                ((act_i, xi_k), yj_raw, (inv_i, yj_k), xi_raw),
                ((act_i, xj_k), yi_raw, (inv_i, yi_k), xj_raw),
            ]
            raw_f = sum(
                1
                for fk, fv, bk, bv in false_keys
                if w_raw.get(fk) == fv and w_raw.get(bk) == bv
            )
            fwd_f = sum(
                1
                for fk, fv, bk, bv in false_keys
                if w_fwd.get(fk) == fv and w_fwd.get(bk) == bv
            )
            pri_f = sum(
                1
                for fk, fv, bk, bv in false_keys
                if w_pri.get(fk) == fv and w_pri.get(bk) == bv
            )
            if pri_f > 0:
                for fk, fv, bk, bv in false_keys:
                    if w_pri.get(fk) == fv and w_pri.get(bk) == bv:
                        false_identities_pri.append([act_i, i, j, fk[1], fv])

            # Check exact unrelated parity vs each arm's own clean decisions.
            disputed = {(act_i, xi_k), (act_i, xj_k), (inv_i, yi_k), (inv_i, yj_k)}
            clean_fwd_unrel = {k: v for k, v in clean_fwd.items() if k not in disputed}
            w_fwd_unrel = {k: v for k, v in w_fwd.items() if k not in disputed}
            fwd_u = int(w_fwd_unrel == clean_fwd_unrel)

            clean_pri_unrel = {k: v for k, v in clean_pri.items() if k not in disputed}
            w_pri_unrel = {k: v for k, v in w_pri.items() if k not in disputed}
            pri_u = int(w_pri_unrel == clean_pri_unrel)

            raw_false_total += raw_f
            fwd_false_total += fwd_f
            pri_false_total += pri_f
            fwd_unrelated_parity_count += fwd_u
            pri_unrelated_parity_count += pri_u

            swaps_out.append([act_i, i, j, raw_f, fwd_f, pri_f, fwd_u, pri_u])

    # Per-action summary and clean refusals.
    by_action_summary: dict[str, Any] = {}
    clean_refusals_pri: list[dict[str, Any]] = []
    clean_refusals_fwd: list[dict[str, Any]] = []

    for link_id, (act_i, x_raw, y_raw) in enumerate(accepted_links):
        if not clean_flags_pri[link_id]:
            clean_refusals_pri.append({"id": link_id, "action": act_i, "pair": [x_raw, y_raw]})
        if not clean_flags_fwd[link_id]:
            clean_refusals_fwd.append({"id": link_id, "action": act_i, "pair": [x_raw, y_raw]})

    for act_i in sorted(int(a) for a in forward_actions):
        act_links = [l for l in clean_links_out if l["action"] == act_i]
        act_swaps = [s for s in swaps_out if s[0] == act_i]
        adata = coh["by_action"][act_i]
        by_action_summary[str(act_i)] = {
            "clean_links": len(act_links),
            "clean_raw_retained": sum(1 for l in act_links if clean_flags_raw[l["id"]]),
            "clean_fwd_retained": sum(1 for l in act_links if clean_flags_fwd[l["id"]]),
            "clean_pri_retained": sum(1 for l in act_links if clean_flags_pri[l["id"]]),
            "swaps": len(act_swaps),
            "false_opportunities": len(act_swaps) * 2,
            "raw_false_retained": sum(s[3] for s in act_swaps),
            "fwd_false_retained": sum(s[4] for s in act_swaps),
            "pri_false_retained": sum(s[5] for s in act_swaps),
            "src_missing": len(adata["src_missing"]),
            "src_ambiguous": len(adata["src_ambiguous"]),
            "dst_missing": len(adata["dst_missing"]),
            "dst_ambiguous": len(adata["dst_ambiguous"]),
        }

    n_swaps = len(swaps_out)
    n_false_opp = n_swaps * 2
    summary = {
        "accepted_links": len(accepted_links),
        "clean_raw_retained": sum(clean_flags_raw),
        "clean_fwd_retained": sum(clean_flags_fwd),
        "clean_pri_retained": sum(clean_flags_pri),
        "swaps": n_swaps,
        "false_opportunities": n_false_opp,
        "raw_false_retained": raw_false_total,
        "fwd_false_retained": fwd_false_total,
        "pri_false_retained": pri_false_total,
        "fwd_unrelated_parity_worlds": fwd_unrelated_parity_count,
        "pri_unrelated_parity_worlds": pri_unrelated_parity_count,
        "all_order_invariant": all_order_inv,
    }

    gates = {
        "primary_clean_retained_ge_60": summary["clean_pri_retained"] >= MIN_CLEAN_RETAINED,
        "primary_zero_swapped_false": summary["pri_false_retained"] == 0,
        "primary_exact_unrelated_parity": (
            summary["pri_unrelated_parity_worlds"] == n_swaps and n_swaps == REQUIRED_SWAPS
        ),
        "order_invariant": all_order_inv,
        "raw_j101_retains_all_3374_false": (
            summary["raw_false_retained"] == REQUIRED_FALSE_OPPORTUNITIES
            and n_false_opp == REQUIRED_FALSE_OPPORTUNITIES
        ),
    }
    gates["passed"] = all(gates.values())

    return {
        "summary": summary,
        "by_action": by_action_summary,
        "gates": gates,
        "clean_links": clean_links_out,
        "clean_decisions": {
            "raw_j101": clean_flags_raw,
            "forward_only": clean_flags_fwd,
            "primary": clean_flags_pri,
        },
        "clean_refusals": {
            "forward_only": clean_refusals_fwd,
            "primary": clean_refusals_pri,
        },
        "false_identities_primary": false_identities_pri,
        "coherence": {str(a): coh["by_action"][a] for a in sorted(coh["by_action"])},
        "swap_columns": ["action", "i", "j", "raw_false", "fwd_false", "pri_false", "fwd_unrel_parity", "pri_unrel_parity"],
        "swaps": swaps_out,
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

    # Recompute J98 outer_veto decisions (exact same inputs as J100/J101).
    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )

    forward_actions = [int(h2l_a), int(h2l_b)]
    suite = evaluate_coherent_suite(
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
            "synthetic_post_selection_swaps": True,
        },
        "topology": {
            "hub_actions": [int(h2l_a), int(h2l_b)],
            "leaf_inverses": [int(l2h_a), int(l2h_b)],
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
        },
        **suite,
        "limitations": (
            "Known closed pool; synthetic post-selection destination swaps; "
            "clean reference is J98 outer_veto (not ground-truth facts); "
            "no factual guarantee; no live queries."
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
        "# J102 Coherent Store (Mutual Strict Top-1 Static Name Check)",
        "",
        "Post-selection evaluation of whether frozen J97 float64 unit static name vectors can flag consistent-but-wrong stores created by transposing destinations of two accepted links sharing an opaque forward action.",
        "",
        "## Summary",
        f"- Accepted links: `{s['accepted_links']}`",
        f"- Clean retained: raw J101 `{s['clean_raw_retained']}`, forward-only `{s['clean_fwd_retained']}`, primary mutual strict top-1 `{s['clean_pri_retained']}`",
        f"- Swap worlds: `{s['swaps']}` (`{s['false_opportunities']}` false swapped-link opportunities)",
        f"- False retained: raw J101 `{s['raw_false_retained']}`, forward-only `{s['fwd_false_retained']}`, primary `{s['pri_false_retained']}`",
        f"- Exact unrelated parity worlds: forward-only `{s['fwd_unrelated_parity_worlds']}/{s['swaps']}`, primary `{s['pri_unrelated_parity_worlds']}/{s['swaps']}`",
        f"- Order invariant: `{s['all_order_invariant']}`",
        f"- JSON size: `{size_bytes}` bytes",
        "",
        "## By Action",
        *[
            f"- Action `{a}`: clean `{d['clean_links']}` (raw `{d['clean_raw_retained']}`, fwd `{d['clean_fwd_retained']}`, pri `{d['clean_pri_retained']}`), swaps `{d['swaps']}` (raw false `{d['raw_false_retained']}`, fwd false `{d['fwd_false_retained']}`, pri false `{d['pri_false_retained']}`), missing src/dst `{d['src_missing']}/{d['dst_missing']}`, ambiguous src/dst `{d['src_ambiguous']}/{d['dst_ambiguous']}`"
            for a, d in report["by_action"].items()
        ],
        "",
        "## Clean Refusals (Primary)",
        *[
            f"- `#{r['id']}` action `{r['action']}`: `{r['pair'][0]}` -> `{r['pair'][1]}`"
            for r in report["clean_refusals"]["primary"]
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
