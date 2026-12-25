"""Can frozen static token rows veto unreliable J96 singleton labels? (J97).

Evaluates a conservative veto on the known J96 anonymous directed spelling
pairs (no new holdout, no transformer inference).

Loads J91 once (seeds 23/25/31), derives the two opaque hub actions from
topology via J95, probes the 240 local vocabulary words to build two local
destination bags (40 each), and shuffles the 89 accepted directed spelling
pairs using the exact J96 canonical sort + ``np.random.default_rng(96)``.

In static token space (``glimmer-tokens/pieces.json`` and ``pieces.npz``),
computes unit-normalized name vectors using
``experiments.multitoken.pool(..., multi=False)`` on float64 inputs (first
tokenization, all pieces). Lookup is by unique ``nav.key`` match. Missing or
ambiguous keys abstain and are reported.

For each opaque hub action, computes the unit-normalized mean of its local
probed destination vectors (no external vectors in centroids). For each
SINGLETON edge:
- Primary (veto): accept J96's midpoint action only if the nearest local
  destination centroid by cosine similarity predicts the same action; exact
  ties, missing vectors, or ambiguous keys abstain.
- Control 1 (J96 unmodified): J96 primary decisions verbatim.
- Control 2 (static alone): preserve J96 paired decisions, replace singleton
  decisions with the nearest local destination centroid alone.

All assignments are frozen before scoring against trusted J31 ``perm`` and
bag labels. No perm, state_ids, bag roles, query, atlas, J96 saved decisions,
gold, name exceptions, or external fit enter the selectors.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.static_agreement --data-root .data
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
from experiments import multitoken as mt
from experiments import offline_bundle as ob
from experiments import state_probes as sp
from experiments import triangle_check as tc
from experiments import ungrouped_pairs as u96
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/static-agreement.json"
OUT_MD_PATH = ROOT / "notes/results/static-agreement.md"
MAX_JSON_BYTES = 1_000_000
SHUFFLE_SEED = u96.SHUFFLE_SEED
MIN_PRIMARY_CORRECT = 80


def _unit_f64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError(f"Cannot unit-normalize zero or non-finite vector (norm={norm})")
    return arr / norm


def load_static_name_vectors(data_root: Path) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Load float64 unit name vectors via multitoken.pool(multi=False) indexed by nav.key.

    Returns ``(by_key, collisions)`` where ``collisions`` maps any ambiguous
    normalized key to its sorted raw token keys. Ambiguous keys are omitted
    from ``by_key`` so lookups safely abstain.
    """
    tokens_dir = data_root / "glimmer-tokens"
    pieces = json.loads((tokens_dir / "pieces.json").read_text(encoding="utf-8"))
    with np.load(tokens_dir / "pieces.npz") as f:
        ids = f["ids"]
        vecs = np.asarray(f["vectors"], dtype=np.float64)
    vectors = dict(zip(ids, vecs, strict=True))
    pooled = mt.pool(pieces, vectors, multi=False)

    grouped: dict[str, list[str]] = {}
    for word in pooled:
        k = nav.key(str(word))
        grouped.setdefault(k, []).append(str(word))

    by_key: dict[str, np.ndarray] = {}
    collisions: dict[str, list[str]] = {}
    for k, words in grouped.items():
        if len(words) == 1:
            by_key[k] = _unit_f64(pooled[words[0]])
        else:
            collisions[k] = sorted(words)
    return by_key, collisions


def build_local_centroids(
    local_bags_by_action: dict[int, list[tuple[str, str]]],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Compute unit-normalized mean destination vector per opaque action from local probes only."""
    centroids: dict[int, np.ndarray] = {}
    coverage: dict[str, Any] = {
        "local_total": 0,
        "local_found": 0,
        "local_missing": [],
        "local_ambiguous": [],
        "by_action": {},
    }
    for act in sorted(local_bags_by_action):
        pairs = local_bags_by_action[act]
        vecs: list[np.ndarray] = []
        missing: list[str] = []
        ambiguous: list[str] = []
        for _src, dst in pairs:
            k = nav.key(dst)
            if k in collisions:
                ambiguous.append(dst)
            elif k not in by_key:
                missing.append(dst)
            else:
                vecs.append(by_key[k])
        coverage["local_total"] += len(pairs)
        coverage["local_found"] += len(vecs)
        coverage["local_missing"].extend(missing)
        coverage["local_ambiguous"].extend(ambiguous)
        coverage["by_action"][str(act)] = {
            "total": len(pairs),
            "found": len(vecs),
            "missing": len(missing),
            "ambiguous": len(ambiguous),
        }
        if vecs:
            mean_vec = np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float64)
            centroids[int(act)] = _unit_f64(mean_vec)
    coverage["full_local_coverage"] = (
        coverage["local_total"] > 0
        and coverage["local_found"] == coverage["local_total"]
        and not coverage["local_missing"]
        and not coverage["local_ambiguous"]
    )
    return centroids, coverage


def static_predict_destination(
    dst: str,
    centroids: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    actions_sorted: tuple[int, int],
) -> tuple[int | None, dict[int, float] | None, str]:
    """Predict opaque action for a destination word by nearest local centroid cosine."""
    a0, a1 = actions_sorted
    k = nav.key(dst)
    if k in collisions:
        return None, None, "static_ambiguous_key"
    if k not in by_key:
        return None, None, "static_missing_vector"
    if a0 not in centroids or a1 not in centroids:
        return None, None, "static_missing_centroid"

    v = by_key[k]
    s0 = float(np.dot(v, centroids[a0]))
    s1 = float(np.dot(v, centroids[a1]))
    sims = {a0: s0, a1: s1}
    if not (math.isfinite(s0) and math.isfinite(s1)):
        return None, sims, "static_nonfinite_cosine"
    if s0 > s1:
        return a0, sims, "static_nearest"
    if s1 > s0:
        return a1, sims, "static_nearest"
    return None, sims, "static_tie"


def select_with_static_veto(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
    centroids: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(j96_decisions, veto_decisions, static_alone_decisions)``.

    Paired hub decisions are preserved verbatim from J96. Singletons are
    checked against nearest local destination centroid in static token space.
    """
    j96_decisions = u96.select_actions(shuffled_pairs, local_means)
    act_pair = tuple(sorted(int(k) for k in local_means.keys()))
    if len(act_pair) != 2:
        raise ValueError("Expected exactly 2 opaque actions")
    actions_sorted = (act_pair[0], act_pair[1])

    veto_decisions: list[dict[str, Any]] = []
    static_alone_decisions: list[dict[str, Any]] = []

    for d in j96_decisions:
        pair = d["pair"]
        kind = d["group_kind"]
        j96_act = d["action"]
        if kind != "singleton":
            veto_decisions.append({
                "pair": list(pair),
                "score": d["score"],
                "group_kind": kind,
                "action": j96_act,
                "reason": d["reason"],
                "static_action": None,
                "static_reason": "paired_not_checked",
                "static_sims": None,
            })
            static_alone_decisions.append({
                "pair": list(pair),
                "score": d["score"],
                "group_kind": kind,
                "action": j96_act,
                "reason": d["reason"],
                "static_action": None,
                "static_reason": "paired_not_checked",
                "static_sims": None,
            })
            continue

        st_act, st_sims, st_reason = static_predict_destination(
            str(pair[1]), centroids, by_key, collisions, actions_sorted
        )
        sims_json = None if st_sims is None else {str(k): v for k, v in st_sims.items()}

        if j96_act is None:
            veto_act: int | None = None
            veto_reason = d["reason"]
        elif st_act is None:
            veto_act = None
            veto_reason = f"veto_{st_reason}"
        elif st_act == j96_act:
            veto_act = j96_act
            veto_reason = "veto_agree"
        else:
            veto_act = None
            veto_reason = "veto_disagree"

        veto_decisions.append({
            "pair": list(pair),
            "score": d["score"],
            "group_kind": kind,
            "action": veto_act,
            "reason": veto_reason,
            "static_action": st_act,
            "static_reason": st_reason,
            "static_sims": sims_json,
        })
        static_alone_decisions.append({
            "pair": list(pair),
            "score": d["score"],
            "group_kind": kind,
            "action": st_act,
            "reason": st_reason,
            "static_action": st_act,
            "static_reason": st_reason,
            "static_sims": sims_json,
        })

    return j96_decisions, veto_decisions, static_alone_decisions


def verify_order_invariance(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
    centroids: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    base_veto: list[dict[str, Any]],
    base_static_alone: list[dict[str, Any]],
) -> bool:
    """Verify veto and static-alone decisions are invariant under reversed row order."""
    rev_pairs = list(reversed(shuffled_pairs))
    _rev_j96, rev_veto, rev_static = select_with_static_veto(
        rev_pairs, local_means, centroids, by_key, collisions
    )
    rev_veto_al = list(reversed(rev_veto))
    rev_static_al = list(reversed(rev_static))
    if len(rev_veto_al) != len(base_veto) or len(rev_static_al) != len(base_static_alone):
        return False
    for a, b in zip(base_veto, rev_veto_al, strict=True):
        if a["pair"] != b["pair"] or a["action"] != b["action"] or a["reason"] != b["reason"]:
            return False
    for a, b in zip(base_static_alone, rev_static_al, strict=True):
        if a["pair"] != b["pair"] or a["action"] != b["action"] or a["reason"] != b["reason"]:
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
    by_key, collisions = load_static_name_vectors(data_root)
    centroids, local_cov = build_local_centroids(local_bags_by_action, by_key, collisions)

    # Flatten all 89 accepted directed spelling pairs, sort, then shuffle with rng(96).
    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = rng.permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    # Selectors see ONLY shuffled_pairs, opaque local_means, and local static centroids.
    j96_dec, veto_dec, static_alone_dec = select_with_static_veto(
        shuffled_pairs, local_means, centroids, by_key, collisions
    )
    invariance_ok = verify_order_invariance(
        shuffled_pairs, local_means, centroids, by_key, collisions, veto_dec, static_alone_dec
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

    group_kinds = [d["group_kind"] for d in j96_dec]
    scores = [d["score"] for d in j96_dec]
    j96_actions = [d["action"] for d in j96_dec]
    veto_actions = [d["action"] for d in veto_dec]
    static_alone_actions = [d["action"] for d in static_alone_dec]

    j96_sum = u96._score_actions(j96_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)
    veto_sum = u96._score_actions(veto_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)
    static_alone_sum = u96._score_actions(
        static_alone_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores
    )

    # Check J96 control reproduction against saved notes/results/ungrouped-pairs.json.
    j96_saved_path = ROOT / "notes/results/ungrouped-pairs.json"
    j96_control_reproduced = False
    if j96_saved_path.exists():
        j96_saved = json.loads(j96_saved_path.read_text(encoding="utf-8"))
        saved_recs = j96_saved.get("records", [])
        if len(saved_recs) == len(j96_dec):
            j96_control_reproduced = all(
                sr["pair"] == jd["pair"]
                and sr["group_kind"] == jd["group_kind"]
                and sr["primary_action"] == jd["action"]
                and sr["primary_reason"] == jd["reason"]
                for sr, jd in zip(saved_recs, j96_dec, strict=True)
            )

    gates = {
        "primary_ge_80_correct": veto_sum["correct"] >= MIN_PRIMARY_CORRECT,
        "primary_zero_wrong": veto_sum["wrong"] == 0,
        "order_invariant": invariance_ok,
        "full_local_coverage": local_cov["full_local_coverage"],
        "full_external_coverage": ext_cov["full_external_coverage"],
        "j96_control_reproduced": j96_control_reproduced,
    }
    gates["passed"] = all(gates.values())

    records: list[dict[str, Any]] = []
    singleton_records: list[dict[str, Any]] = []
    for i, (jd, vd, sd, role) in enumerate(
        zip(j96_dec, veto_dec, static_alone_dec, audit_roles, strict=True)
    ):
        rec = {
            "idx": i,
            "pair": jd["pair"],
            "score": jd["score"],
            "group_kind": jd["group_kind"],
            "j96_action": jd["action"],
            "j96_reason": jd["reason"],
            "veto_action": vd["action"],
            "veto_reason": vd["reason"],
            "static_action": vd["static_action"],
            "static_reason": vd["static_reason"],
            "static_sims": vd["static_sims"],
            "static_alone_action": sd["action"],
            "audit_role": role,
            "audit_expected_action": role_to_action[role],
        }
        records.append(rec)
        if jd["group_kind"] == "singleton":
            singleton_records.append(rec)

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
            "primary_veto": veto_sum,
            "j96_control": j96_sum,
            "static_alone_control": static_alone_sum,
        },
        "gates": gates,
        "singletons": singleton_records,
        "records": records,
        "limitations": (
            "Directions of all 89 accepted pairs are supplied; morphology prior "
            "(normalized LCP after nav.key) and static centroids are built on the "
            "closed 240-probe local vocabulary; evaluated on the known J96 set with "
            "no new holdout and no live integration or downstream retrieval claim."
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
    acts = sorted(int(k) for k in lm["by_action"].keys())

    lines = [
        "# J97 Static Agreement Veto",
        "",
        "Evaluates whether frozen static token rows (`glimmer-tokens`, float64, first tokenization, all pieces) can veto unreliable J96 singleton labels.",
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
        "## Singleton Decisions",
        f"| Pair | Role | Expected | LCP | J96 | cos({acts[0]}) | cos({acts[1]}) | Static | Veto | Reason |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in report["singletons"]:
        sims = r["static_sims"] or {}
        c0 = f"{sims[str(acts[0])]:.6f}" if str(acts[0]) in sims else "NA"
        c1 = f"{sims[str(acts[1])]:.6f}" if str(acts[1]) in sims else "NA"
        lines.append(
            f"| `{r['pair'][0]} -> {r['pair'][1]}` | {r['audit_role']} | {r['audit_expected_action']} "
            f"| {r['score']:.6f} | {r['j96_action']} | {c0} | {c1} | {r['static_action']} "
            f"| {r['veto_action']} | {r['veto_reason']} |"
        )

    lines.extend([
        "",
        "## Primary Veto Mistakes / Abstentions",
    ])
    if not s["primary_veto"]["mistakes"]:
        lines.append("- None.")
    else:
        for m in s["primary_veto"]["mistakes"]:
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
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
