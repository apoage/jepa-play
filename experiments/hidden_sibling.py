"""Counterfactual hidden-sibling stress test for J98 outer-agreement (J99).

For each normalized source with exactly two edges in the clean 89 directed
anonymous spelling pairs, remove each edge in turn and call the unchanged J98
selector afresh on the remaining 88 rows. Score ONLY the now-singleton sibling
(76 distinct targets). Verify the other 87 decisions are identical to clean J98
for every mask and that every masked run is invariant under reversed row order.

Same known vocabulary, no new holdout, no safety guarantee, no live claims.
Directions of all 89 accepted pairs are supplied; missingness is simulated.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.hidden_sibling \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import ungrouped_pairs as u96
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/hidden-sibling.json"
OUT_MD_PATH = ROOT / "notes/results/hidden-sibling.md"
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED
MIN_PRIMARY_CORRECT = 50


def _tally(rows: list[dict[str, Any]], action_field: str) -> dict[str, int]:
    correct = sum(r[action_field] == r["audit_expected_action"] for r in rows)
    abstain = sum(r[action_field] is None for r in rows)
    return {
        "total": len(rows),
        "correct": correct,
        "wrong": len(rows) - correct - abstain,
        "abstain": abstain,
    }


def _summarize_arm(rows: list[dict[str, Any]], action_field: str) -> dict[str, Any]:
    out: dict[str, Any] = _tally(rows, action_field)
    out["by_role"] = {
        role: _tally([r for r in rows if r["audit_role"] == role], action_field)
        for role in ("cap", "adj")
    }
    mistakes: list[dict[str, Any]] = []
    for r in rows:
        pred = r[action_field]
        exp = r["audit_expected_action"]
        if pred != exp:
            mistakes.append({
                "retained_pair": r["retained_pair"],
                "removed_pair": r["removed_pair"],
                "role": r["audit_role"],
                "score": r["score"],
                "predicted": pred,
                "expected": exp,
                "outcome": "abstain" if pred is None else "wrong",
            })
    out["mistakes"] = mistakes
    return out


def _decisions_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        a["pair"] == b["pair"]
        and a["group_kind"] == b["group_kind"]
        and a["action"] == b["action"]
        and a["reason"] == b["reason"]
        and a["is_outer"] == b["is_outer"]
    )


def run_masked_trials(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
    centroids: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    clean_j97: list[dict[str, Any]],
    clean_ov: list[dict[str, Any]],
    clean_oo: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Run leave-one-out masks for every normalized source with exactly 2 edges.

    Returns ``(frozen_targets, all_unaffected_stable, all_order_invariant)``.
    Selectors never see perm, state_ids, roles, hidden edge, query, atlas, or gold.
    """
    by_src: dict[str, list[int]] = defaultdict(list)
    for idx, (src, _dst) in enumerate(shuffled_pairs):
        by_src[nav.key(src)].append(idx)

    frozen_targets: list[dict[str, Any]] = []
    all_unaffected_stable = True
    all_order_invariant = True

    for src_key in sorted(by_src):
        idxs = by_src[src_key]
        if len(idxs) != 2:
            continue
        i_a, i_b = idxs[0], idxs[1]
        for remove_idx, retain_idx in ((i_a, i_b), (i_b, i_a)):
            masked_pairs = [p for j, p in enumerate(shuffled_pairs) if j != remove_idx]
            rem_pair = list(shuffled_pairs[remove_idx])
            ret_pair = list(shuffled_pairs[retain_idx])

            m_j97, m_ov, m_oo = o98.select_with_outer_rule(
                masked_pairs, local_means, centroids, by_key, collisions
            )
            inv_ok = o98.verify_order_invariance(
                masked_pairs, local_means, centroids, by_key, collisions, m_ov, m_oo
            )
            if not inv_ok:
                all_order_invariant = False

            # Map clean index -> masked index (every index except remove_idx).
            retain_m_idx = retain_idx if retain_idx < remove_idx else retain_idx - 1

            # Verify unaffected 87 decisions match clean J98 verbatim.
            unaffected_ok = True
            for orig_j in range(len(shuffled_pairs)):
                if orig_j == remove_idx or orig_j == retain_idx:
                    continue
                mj = orig_j if orig_j < remove_idx else orig_j - 1
                if not (
                    _decisions_match(clean_ov[orig_j], m_ov[mj])
                    and _decisions_match(clean_oo[orig_j], m_oo[mj])
                    and clean_j97[orig_j]["pair"] == m_j97[mj]["pair"]
                    and clean_j97[orig_j]["group_kind"] == m_j97[mj]["group_kind"]
                    and clean_j97[orig_j]["action"] == m_j97[mj]["action"]
                    and clean_j97[orig_j]["reason"] == m_j97[mj]["reason"]
                ):
                    unaffected_ok = False
                    break
            if not unaffected_ok:
                all_unaffected_stable = False

            vd = m_j97[retain_m_idx]
            ovd = m_ov[retain_m_idx]
            ood = m_oo[retain_m_idx]
            clean_ovd = clean_ov[retain_idx]

            frozen_targets.append({
                "retained_idx": retain_idx,
                "removed_idx": remove_idx,
                "retained_pair": ret_pair,
                "removed_pair": rem_pair,
                "score": float(ovd["score"]),
                "group_kind": ovd["group_kind"],
                "is_outer": ovd["is_outer"],
                "outer_reason": ovd["outer_reason"],
                "static_action": vd["static_action"],
                "static_reason": vd["static_reason"],
                "static_sims": vd["static_sims"],
                "masked_outer_veto_action": ovd["action"],
                "masked_outer_veto_reason": ovd["reason"],
                "masked_j97_veto_action": vd["action"],
                "masked_j97_veto_reason": vd["reason"],
                "masked_outer_only_action": ood["action"],
                "masked_outer_only_reason": ood["reason"],
                "clean_j98_action": clean_ovd["action"],
                "clean_j98_reason": clean_ovd["reason"],
                "unaffected_stable": unaffected_ok,
                "order_invariant": inv_ok,
            })

    return frozen_targets, all_unaffected_stable, all_order_invariant


def run_benchmark(data_root: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    # Load J91 once (seeds 23/25/31) and derive J95 opaque topology & local bags (240 probes).
    bundle = ob.load_bundle(bundle_path)
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = bundle.system.navigator.codes
    maps = bundle.system.navigator.maps
    missing_state = bundle.system.missing_state
    _action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(_action_candidates, inverse_map)
    local_bags, startup_lookups = l95.probe_local_hub_bags(bundle.system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action: dict[int, list[tuple[str, str]]] = {
        int(h2l_a): local_bags[0],
        int(h2l_b): local_bags[1],
    }
    local_means: dict[int, float] = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    (low_act, low_mean), (high_act, high_mean) = u96._validate_local_means(local_means)
    midpoint = 0.5 * (low_mean + high_mean)

    # Static token vectors (float64, first tokenization, all pieces) indexed by unique nav.key.
    by_key, collisions = s97.load_static_name_vectors(data_root)
    centroids, local_cov = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    # Flatten all 89 accepted directed spelling pairs, sort, then shuffle with rng(96).
    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = rng.permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    # Clean J98 baseline (89 directed anonymous edges).
    clean_j97, clean_ov, clean_oo = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids, by_key, collisions
    )
    clean_inv_ok = o98.verify_order_invariance(
        shuffled_pairs, local_means, centroids, by_key, collisions, clean_ov, clean_oo
    )

    # Masked leave-one-out trials on every normalized source with exactly 2 edges.
    frozen_targets, all_unaffected_stable, all_order_invariant = run_masked_trials(
        shuffled_pairs, local_means, centroids, by_key, collisions, clean_j97, clean_ov, clean_oo
    )

    # External target vector coverage report (all 89 destinations).
    ext_missing: list[str] = []
    ext_ambiguous: list[str] = []
    ext_found = 0
    for _src, dst in shuffled_pairs:
        k = nav.key(dst)
        if k in collisions:
            ext_ambiguous.append(dst)
        elif k not in by_key:
            ext_missing.append(dst)
        else:
            ext_found += 1
    ext_cov = {
        "external_total": len(shuffled_pairs),
        "external_found": ext_found,
        "external_missing": ext_missing,
        "external_ambiguous": ext_ambiguous,
        "full_external_coverage": (
            ext_found == len(shuffled_pairs) and not ext_missing and not ext_ambiguous
        ),
    }

    # --- Freeze complete. Scorer only below this line. ---
    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    role_to_action = {"cap": trusted_perm[0], "adj": trusted_perm[2]}
    cap_keys = {(nav.key(a), nav.key(b)) for a, b in cap_pairs}
    adj_keys = {(nav.key(a), nav.key(b)) for a, b in adj_pairs}
    if cap_keys & adj_keys:
        raise ValueError("Overlap between accepted_cap_pairs and accepted_adj_pairs")

    targets: list[dict[str, Any]] = []
    decision_changes: list[dict[str, Any]] = []
    for t in frozen_targets:
        sig = (nav.key(t["retained_pair"][0]), nav.key(t["retained_pair"][1]))
        if sig in cap_keys:
            role = "cap"
        elif sig in adj_keys:
            role = "adj"
        else:
            raise ValueError(f"Pair missing from audit bags: {t['retained_pair']!r}")
        rec = dict(t)
        rec["audit_role"] = role
        rec["audit_expected_action"] = role_to_action[role]
        targets.append(rec)

        if rec["masked_outer_veto_action"] != rec["clean_j98_action"]:
            decision_changes.append({
                "retained_pair": rec["retained_pair"],
                "removed_pair": rec["removed_pair"],
                "audit_role": role,
                "audit_expected_action": role_to_action[role],
                "score": rec["score"],
                "clean_j98_action": rec["clean_j98_action"],
                "clean_j98_reason": rec["clean_j98_reason"],
                "masked_outer_veto_action": rec["masked_outer_veto_action"],
                "masked_outer_veto_reason": rec["masked_outer_veto_reason"],
                "masked_j97_veto_action": rec["masked_j97_veto_action"],
                "masked_outer_only_action": rec["masked_outer_only_action"],
            })

    # Verify J98 clean control reproduction against saved notes/results/outer-agreement.json.
    j98_saved_path = ROOT / "notes/results/outer-agreement.json"
    j98_control_reproduced = False
    if j98_saved_path.exists():
        j98_saved = json.loads(j98_saved_path.read_text(encoding="utf-8"))
        saved_recs = j98_saved.get("records", [])
        if len(saved_recs) == len(clean_ov):
            j98_control_reproduced = all(
                sr["pair"] == ov["pair"]
                and sr["group_kind"] == ov["group_kind"]
                and sr["outer_veto_action"] == ov["action"]
                and sr["outer_veto_reason"] == ov["reason"]
                for sr, ov in zip(saved_recs, clean_ov, strict=True)
            )

    summary = {
        "primary_masked_outer_veto": _summarize_arm(targets, "masked_outer_veto_action"),
        "masked_j97_veto_control": _summarize_arm(targets, "masked_j97_veto_action"),
        "masked_outer_only_control": _summarize_arm(targets, "masked_outer_only_action"),
        "clean_j98_control": _summarize_arm(targets, "clean_j98_action"),
    }

    primary = summary["primary_masked_outer_veto"]
    gates = {
        "target_count_76": len(targets) == 76,
        "primary_ge_50_correct": primary["correct"] >= MIN_PRIMARY_CORRECT,
        "primary_zero_wrong": primary["wrong"] == 0,
        "all_unaffected_stable": all_unaffected_stable,
        "order_invariant": clean_inv_ok and all_order_invariant,
        "full_local_coverage": local_cov["full_local_coverage"],
        "full_external_coverage": ext_cov["full_external_coverage"],
        "j98_control_reproduced": j98_control_reproduced,
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "transition_tol": bm.TRANSITION_TOL,
            "startup_lookups": startup_lookups,
            "total_pairs": len(shuffled_pairs),
            "target_count": len(targets),
            "cap_pairs": len(cap_pairs),
            "adj_pairs": len(adj_pairs),
            "multi_pool": False,
            "dtype": "float64",
            "post_hoc": True,
        },
        "local_means": {
            "hub_actions": [int(h2l_a), int(h2l_b)],
            "leaf_inverses": [int(l2h_a), int(l2h_b)],
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
            "by_action": {str(k): v for k, v in local_means.items()},
            "low_action": low_act,
            "low_mean": low_mean,
            "high_action": high_act,
            "high_mean": high_mean,
            "midpoint": midpoint,
        },
        "coverage": {
            "local": local_cov,
            "external": ext_cov,
            "static_key_collisions": collisions,
        },
        "scorer_only": {
            "trusted_perm": list(trusted_perm),
            "role_to_action": role_to_action,
        },
        "all_unaffected_stable": all_unaffected_stable,
        "invariance_ok": clean_inv_ok and all_order_invariant,
        "summary": summary,
        "gates": gates,
        "decision_changes": decision_changes,
        "targets": targets,
        "limitations": (
            "Counterfactual missingness simulation on the known J96/J97/J98 development "
            "set (same closed vocabulary, no new holdout, no safety guarantee). "
            "Directions of all 89 accepted pairs are supplied; morphology prior "
            "(normalized LCP after nav.key) and static centroids use the 240-probe local "
            "vocabulary. No live integration, retrieval, or transformer inference claims."
        ),
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    if len(raw.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {len(raw.encode('utf-8'))}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    cfg = report["config"]
    lm = report["local_means"]
    s = report["summary"]
    g = report["gates"]
    cov = report["coverage"]

    lines = [
        "# J99 Hidden Sibling Stress Test",
        "",
        "Counterfactual missing-evidence stress test on J98: for each normalized source with two edges in the clean 89 pairs, remove one edge at a time and re-run the unchanged J98 selector afresh on the remaining 88 rows. Score ONLY the now-singleton sibling (76 targets).",
        "",
        "## Setup",
        f"- J91 seeds: `{cfg['nav_seed']}/{cfg['visual_seed']}/{cfg['evidence_seed']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Startup local probes: `{cfg['startup_lookups']}` (bag sizes `{lm['local_bag_sizes']}`)",
        f"- Hub actions: `{lm['hub_actions']}` (leaf inverses `{lm['leaf_inverses']}`)",
        f"- Local mean LCP: low action `{lm['low_action']}` = `{lm['low_mean']:.6f}`, high action `{lm['high_action']}` = `{lm['high_mean']:.6f}`, midpoint = `{lm['midpoint']:.6f}`",
        f"- Vector coverage: local `{cov['local']['local_found']}/{cov['local']['local_total']}` (full={cov['local']['full_local_coverage']}), external `{cov['external']['external_found']}/{cov['external']['external_total']}` (full={cov['external']['full_external_coverage']})",
        f"- Unaffected 87 stable (all 76 masks): `{report['all_unaffected_stable']}`",
        f"- Order invariance (all 76 masks + clean): `{report['invariance_ok']}`",
        "",
        "## Results (76 Masked Sibling Targets)",
        "| Arm | Correct | Wrong | Abstain | cap (C/W/A) | adj (C/W/A) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for name, v in s.items():
        br = v["by_role"]
        lines.append(
            f"| {name} | {v['correct']}/{v['total']} | {v['wrong']} | {v['abstain']} "
            f"| {br['cap']['correct']}/{br['cap']['wrong']}/{br['cap']['abstain']} "
            f"| {br['adj']['correct']}/{br['adj']['wrong']}/{br['adj']['abstain']} |"
        )

    lines.extend([
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Primary Masked Errors / Abstentions",
    ])
    mistakes = s["primary_masked_outer_veto"]["mistakes"]
    if not mistakes:
        lines.append("- None.")
    else:
        for m in mistakes:
            lines.append(
                f"- `{m['retained_pair'][0]} -> {m['retained_pair'][1]}` "
                f"(removed `{m['removed_pair'][0]} -> {m['removed_pair'][1]}`, "
                f"{m['role']}, score `{m['score']:.6f}`): "
                f"predicted `{m['predicted']}`, expected `{m['expected']}` ({m['outcome']})"
            )

    lines.extend([
        "",
        "## Decision Changes vs Clean J98",
        f"- Total changes: `{len(report['decision_changes'])}`",
    ])
    for d in report["decision_changes"]:
        lines.append(
            f"- `{d['retained_pair'][0]} -> {d['retained_pair'][1]}` ({d['audit_role']}, score `{d['score']:.6f}`): "
            f"clean=`{d['clean_j98_action']}` (`{d['clean_j98_reason']}`) -> "
            f"masked=`{d['masked_outer_veto_action']}` (`{d['masked_outer_veto_reason']}`), "
            f"expected=`{d['audit_expected_action']}`"
        )

    lines.extend([
        "",
        "## Limitations",
        report["limitations"],
        "",
    ])
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args()

    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "all_unaffected_stable": report["all_unaffected_stable"],
        "invariance_ok": report["invariance_ok"],
        "summary": {
            k: {sk: sv for sk, sv in v.items() if sk != "mistakes"}
            for k, v in report["summary"].items()
        },
        "decision_changes_count": len(report["decision_changes"]),
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
