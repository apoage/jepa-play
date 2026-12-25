"""Post-hoc outer-region filter on J97 static agreement veto (J98).

Explicitly post hoc hypothesis tested on the same known J96/J97 development
set (no new holdout, no safety guarantee, no transformer inference).

Reuses J97 functions to load J91 once (seeds 23/25/31), derive the two opaque
hub actions from topology via J95, probe the 240 local vocabulary words, and
shuffle the 89 accepted directed spelling pairs with ``np.random.default_rng(96)``.

Paired decisions are preserved verbatim from J96/J97. For SINGLETONS only:
- Primary (outer_veto): keep J97 veto agreement only if the normalized LCP
  score is strictly below ``low_mean`` or strictly above ``high_mean``.
  Abstain on either boundary or in between.
- Control 1 (j97_veto_control): original J97 veto decisions verbatim.
- Control 2 (outer_only_control): same strict outer rule applied to J96
  decisions without the static token veto.

All decisions are frozen before scoring against trusted J31 ``perm`` and bag
labels. No perm, state_ids, bag roles, query, atlas, saved decisions, gold,
name exceptions, or external fit enter the selectors.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.outer_agreement \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import ungrouped_pairs as u96
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/outer-agreement.json"
OUT_MD_PATH = ROOT / "notes/results/outer-agreement.md"
MAX_JSON_BYTES = s97.MAX_JSON_BYTES
SHUFFLE_SEED = s97.SHUFFLE_SEED
MIN_PRIMARY_CORRECT = s97.MIN_PRIMARY_CORRECT


def classify_outer_score(score: float, low_mean: float, high_mean: float) -> tuple[bool, str]:
    """Return ``(is_outer, reason)`` using strict inequality outside ``[low_mean, high_mean]``."""
    if not (math.isfinite(score) and math.isfinite(low_mean) and math.isfinite(high_mean)):
        return False, "outer_nonfinite_score"
    if score < low_mean:
        return True, "outer_below_low"
    if score > high_mean:
        return True, "outer_above_high"
    return False, "outer_boundary_or_between"


def select_with_outer_rule(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
    centroids: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(j97_veto_decisions, outer_veto_decisions, outer_only_decisions)``.

    Paired decisions are preserved verbatim. Singletons are filtered by the
    strict outer region relative to ``local_means``.
    """
    (low_act, low_mean), (high_act, high_mean) = u96._validate_local_means(local_means)
    _ = (low_act, high_act)
    j96_dec, j97_veto_dec, _static_alone_dec = s97.select_with_static_veto(
        shuffled_pairs, local_means, centroids, by_key, collisions
    )

    outer_veto_dec: list[dict[str, Any]] = []
    outer_only_dec: list[dict[str, Any]] = []

    for jd, vd in zip(j96_dec, j97_veto_dec, strict=True):
        pair = list(jd["pair"])
        score = float(jd["score"])
        kind = jd["group_kind"]

        if kind != "singleton":
            outer_veto_dec.append({
                "pair": pair,
                "score": score,
                "group_kind": kind,
                "is_outer": None,
                "outer_reason": "paired_not_checked",
                "action": vd["action"],
                "reason": vd["reason"],
            })
            outer_only_dec.append({
                "pair": pair,
                "score": score,
                "group_kind": kind,
                "is_outer": None,
                "outer_reason": "paired_not_checked",
                "action": jd["action"],
                "reason": jd["reason"],
            })
            continue

        is_outer, outer_reason = classify_outer_score(score, low_mean, high_mean)
        if not is_outer:
            ov_act: int | None = None
            ov_reason = outer_reason
            oo_act: int | None = None
            oo_reason = outer_reason
        else:
            ov_act = vd["action"]
            ov_reason = vd["reason"]
            oo_act = jd["action"]
            oo_reason = outer_reason if jd["action"] is not None else jd["reason"]

        outer_veto_dec.append({
            "pair": pair,
            "score": score,
            "group_kind": kind,
            "is_outer": is_outer,
            "outer_reason": outer_reason,
            "action": ov_act,
            "reason": ov_reason,
        })
        outer_only_dec.append({
            "pair": pair,
            "score": score,
            "group_kind": kind,
            "is_outer": is_outer,
            "outer_reason": outer_reason,
            "action": oo_act,
            "reason": oo_reason,
        })

    return j97_veto_dec, outer_veto_dec, outer_only_dec


def verify_order_invariance(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
    centroids: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    base_outer_veto: list[dict[str, Any]],
    base_outer_only: list[dict[str, Any]],
) -> bool:
    """Verify outer_veto and outer_only decisions are invariant under reversed row order."""
    rev_pairs = list(reversed(shuffled_pairs))
    _rev_j97, rev_ov, rev_oo = select_with_outer_rule(
        rev_pairs, local_means, centroids, by_key, collisions
    )
    rev_ov_al = list(reversed(rev_ov))
    rev_oo_al = list(reversed(rev_oo))
    if len(rev_ov_al) != len(base_outer_veto) or len(rev_oo_al) != len(base_outer_only):
        return False
    for a, b in zip(base_outer_veto, rev_ov_al, strict=True):
        if (
            a["pair"] != b["pair"]
            or a["action"] != b["action"]
            or a["reason"] != b["reason"]
            or a["is_outer"] != b["is_outer"]
        ):
            return False
    for a, b in zip(base_outer_only, rev_oo_al, strict=True):
        if (
            a["pair"] != b["pair"]
            or a["action"] != b["action"]
            or a["reason"] != b["reason"]
            or a["is_outer"] != b["is_outer"]
        ):
            return False
    return True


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

    # Selectors see ONLY shuffled_pairs, opaque local_means, and local static centroids.
    j97_veto_dec, outer_veto_dec, outer_only_dec = select_with_outer_rule(
        shuffled_pairs, local_means, centroids, by_key, collisions
    )
    invariance_ok = verify_order_invariance(
        shuffled_pairs, local_means, centroids, by_key, collisions, outer_veto_dec, outer_only_dec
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

    audit_roles: list[str] = []
    for a, b in shuffled_pairs:
        sig = (nav.key(a), nav.key(b))
        if sig in cap_keys:
            audit_roles.append("cap")
        elif sig in adj_keys:
            audit_roles.append("adj")
        else:
            raise ValueError(f"Pair missing from audit bags: {(a, b)!r}")

    group_kinds = [d["group_kind"] for d in j97_veto_dec]
    scores = [d["score"] for d in j97_veto_dec]
    j97_actions = [d["action"] for d in j97_veto_dec]
    outer_veto_actions = [d["action"] for d in outer_veto_dec]
    outer_only_actions = [d["action"] for d in outer_only_dec]

    j97_sum = u96._score_actions(j97_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)
    outer_veto_sum = u96._score_actions(
        outer_veto_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores
    )
    outer_only_sum = u96._score_actions(
        outer_only_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores
    )

    # Check J97 veto control reproduction against saved notes/results/static-agreement.json.
    j97_saved_path = ROOT / "notes/results/static-agreement.json"
    j97_control_reproduced = False
    if j97_saved_path.exists():
        j97_saved = json.loads(j97_saved_path.read_text(encoding="utf-8"))
        saved_recs = j97_saved.get("records", [])
        if len(saved_recs) == len(j97_veto_dec):
            j97_control_reproduced = all(
                sr["pair"] == vd["pair"]
                and sr["group_kind"] == vd["group_kind"]
                and sr["veto_action"] == vd["action"]
                and sr["veto_reason"] == vd["reason"]
                for sr, vd in zip(saved_recs, j97_veto_dec, strict=True)
            )

    gates = {
        "primary_ge_80_correct": outer_veto_sum["correct"] >= MIN_PRIMARY_CORRECT,
        "primary_zero_wrong": outer_veto_sum["wrong"] == 0,
        "order_invariant": invariance_ok,
        "full_local_coverage": local_cov["full_local_coverage"],
        "full_external_coverage": ext_cov["full_external_coverage"],
        "j97_control_reproduced": j97_control_reproduced,
    }
    gates["passed"] = all(gates.values())

    records: list[dict[str, Any]] = []
    singleton_records: list[dict[str, Any]] = []
    diffs_vs_outer_only: list[dict[str, Any]] = []

    for i, (vd, ovd, ood, role) in enumerate(
        zip(j97_veto_dec, outer_veto_dec, outer_only_dec, audit_roles, strict=True)
    ):
        rec = {
            "idx": i,
            "pair": vd["pair"],
            "score": vd["score"],
            "group_kind": vd["group_kind"],
            "is_outer": ovd["is_outer"],
            "outer_reason": ovd["outer_reason"],
            "j97_veto_action": vd["action"],
            "j97_veto_reason": vd["reason"],
            "outer_veto_action": ovd["action"],
            "outer_veto_reason": ovd["reason"],
            "outer_only_action": ood["action"],
            "outer_only_reason": ood["reason"],
            "static_action": vd["static_action"],
            "static_reason": vd["static_reason"],
            "static_sims": vd["static_sims"],
            "audit_role": role,
            "audit_expected_action": role_to_action[role],
        }
        records.append(rec)
        if vd["group_kind"] == "singleton":
            singleton_records.append(rec)
        if ovd["action"] != ood["action"]:
            diffs_vs_outer_only.append({
                "idx": i,
                "pair": vd["pair"],
                "group_kind": vd["group_kind"],
                "score": vd["score"],
                "audit_role": role,
                "audit_expected_action": role_to_action[role],
                "outer_veto_action": ovd["action"],
                "outer_veto_reason": ovd["reason"],
                "outer_only_action": ood["action"],
                "outer_only_reason": ood["reason"],
            })

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "transition_tol": bm.TRANSITION_TOL,
            "startup_lookups": startup_lookups,
            "total_pairs": len(shuffled_pairs),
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
        "invariance_ok": invariance_ok,
        "summary": {
            "primary_outer_veto": outer_veto_sum,
            "j97_veto_control": j97_sum,
            "outer_only_control": outer_only_sum,
        },
        "gates": gates,
        "diffs_vs_outer_only": diffs_vs_outer_only,
        "singletons": singleton_records,
        "records": records,
        "limitations": (
            "Explicitly post hoc hypothesis derived after observing J97's shared mistake; "
            "no new holdout and no safety guarantee. Directions of all 89 accepted pairs "
            "are supplied; morphology prior (normalized LCP after nav.key) and static "
            "centroids are built on the closed 240-probe local vocabulary; evaluated on "
            "the known J96/J97 set with no live integration or downstream retrieval claim."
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
        "# J98 Outer Agreement (Post Hoc)",
        "",
        "Post hoc hypothesis on the known J96/J97 development set (no new holdout, no safety guarantee): for SINGLETONS only, keep J97 static agreement only if normalized LCP is strictly below `low_mean` or strictly above `high_mean`; abstain on either boundary or in between.",
        "",
        "## Setup",
        f"- J91 seeds: `{cfg['nav_seed']}/{cfg['visual_seed']}/{cfg['evidence_seed']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Startup local probes: `{cfg['startup_lookups']}` (bag sizes `{lm['local_bag_sizes']}`)",
        f"- Hub actions: `{lm['hub_actions']}` (leaf inverses `{lm['leaf_inverses']}`)",
        f"- Local mean LCP: low action `{lm['low_action']}` = `{lm['low_mean']:.6f}`, high action `{lm['high_action']}` = `{lm['high_mean']:.6f}`, midpoint = `{lm['midpoint']:.6f}`",
        f"- Vector coverage: local `{cov['local']['local_found']}/{cov['local']['local_total']}` (full={cov['local']['full_local_coverage']}), external `{cov['external']['external_found']}/{cov['external']['external_total']}` (full={cov['external']['full_external_coverage']})",
        f"- Order invariance (reversed rows): `{report['invariance_ok']}`",
        "",
        "## Results",
        "| Arm | Correct | Wrong | Abstain | Paired (C/W/A) | Singleton (C/W/A) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for name, v in s.items():
        bg = v["by_group"]
        lines.append(
            f"| {name} | {v['correct']}/{v['total']} | {v['wrong']} | {v['abstain']} "
            f"| {bg['paired']['correct']}/{bg['paired']['wrong']}/{bg['paired']['abstain']} "
            f"| {bg['singleton']['correct']}/{bg['singleton']['wrong']}/{bg['singleton']['abstain']} |"
        )

    lines.extend([
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Decision Differences: outer_veto vs outer_only",
    ])
    if not report["diffs_vs_outer_only"]:
        lines.append("- None.")
    else:
        for d in report["diffs_vs_outer_only"]:
            lines.append(
                f"- `{d['pair'][0]} -> {d['pair'][1]}` ({d['audit_role']}, {d['group_kind']}, score `{d['score']:.6f}`): "
                f"outer_veto=`{d['outer_veto_action']}` (`{d['outer_veto_reason']}`), "
                f"outer_only=`{d['outer_only_action']}` (`{d['outer_only_reason']}`), "
                f"expected=`{d['audit_expected_action']}`"
            )

    lines.extend([
        "",
        "## Singleton Decisions",
        "| Pair | Role | Expected | LCP | Outer | J97 Veto | Outer Only | Outer Veto | Reason |",
        "|---|---|---:|---:|---|---:|---:|---:|---|",
    ])
    for r in report["singletons"]:
        lines.append(
            f"| `{r['pair'][0]} -> {r['pair'][1]}` | {r['audit_role']} | {r['audit_expected_action']} "
            f"| {r['score']:.6f} | {r['is_outer']} | {r['j97_veto_action']} | {r['outer_only_action']} "
            f"| {r['outer_veto_action']} | {r['outer_veto_reason']} |"
        )

    lines.extend([
        "",
        "## Primary Outer Veto Mistakes / Abstentions",
    ])
    if not s["primary_outer_veto"]["mistakes"]:
        lines.append("- None.")
    else:
        for m in s["primary_outer_veto"]["mistakes"]:
            lines.append(
                f"- `{m['pair'][0]} -> {m['pair'][1]}` ({m['role']}, {m['group_kind']}, score `{m['score']:.6f}`): "
                f"predicted `{m['predicted']}`, expected `{m['expected']}` ({m['outcome']})"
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
        "coverage": {
            "local": {k: v for k, v in report["coverage"]["local"].items() if k != "by_action"},
            "external": report["coverage"]["external"],
        },
        "invariance_ok": report["invariance_ok"],
        "summary": {
            k: {sk: sv for sk, sv in v.items() if sk != "mistakes"}
            for k, v in report["summary"].items()
        },
        "diffs_vs_outer_only_count": len(report["diffs_vs_outer_only"]),
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
