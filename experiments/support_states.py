"""Infer external name states from J85 learned transitions and J93 action support (J94).

Compares the J93 filtered control (using J92 state-based alignment and J31
per-name ``state_ids``) against a primary arm that strips ``state_ids`` before
inference and uses ONLY accepted pairs plus the trusted J31 global ``perm`` as
an adapter (explicitly replacing J92 state-based alignment).

For each normalized name with supported opaque actions in the J93 bitmask,
intersects the J85 map-derived action source candidate sets and abstains on
empty intersection, ambiguity, or absent support. Accepted pair spellings are
used only as exact keys for the ``query_live`` adapter.

CLI:
  orch-res run gpu -- .venv/bin/python -m experiments.support_states --data-root .data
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
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import own_reads
from experiments import state_probes as sp
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/support-states.json"
OUT_MD_PATH = ROOT / "notes/results/support-states.md"
J93_JSON_PATH = ROOT / "notes/results/action-support.json"
DEPTH = bm.DEPTH
MAX_JSON_BYTES = 1_000_000


def strip_state_ids(evidence: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of evidence without per-name ``state_ids``."""
    return {k: v for k, v in evidence.items() if k != "state_ids"}


def accepted_pair_spellings(evidence: dict[str, Any]) -> list[str]:
    """Collect unique exact spellings appearing in accepted pairs."""
    seen: set[str] = set()
    for key_name in ("accepted_cap_pairs", "accepted_adj_pairs"):
        for src, dst in evidence[key_name]:
            seen.add(str(src))
            seen.add(str(dst))
    return sorted(seen)


def infer_states_from_support(
    support_mask: dict[str, int],
    action_candidates: dict[int, frozenset[int]],
    *,
    n_actions: int,
) -> tuple[dict[str, int], dict[str, int]]:
    """Infer normalized_name -> unique state id by intersecting J85 source sets.

    Uses only the value-free support bitmask and J85 map-derived candidate
    source sets. Abstains on absent support, empty intersection, or ambiguity.
    """
    inferred: dict[str, int] = {}
    stats = {
        "total_names": len(support_mask),
        "inferred": 0,
        "absent_abstain": 0,
        "empty_abstain": 0,
        "ambiguous_abstain": 0,
    }
    for norm_name, bits in support_mask.items():
        supported_actions = [a for a in range(n_actions) if int(bits) & (1 << a)]
        if not supported_actions:
            stats["absent_abstain"] += 1
            continue
        candidates: set[int] | None = None
        for a in supported_actions:
            act_cands = action_candidates.get(a, frozenset())
            if candidates is None:
                candidates = set(act_cands)
            else:
                candidates &= act_cands
        if not candidates:
            stats["empty_abstain"] += 1
            continue
        if len(candidates) == 1:
            inferred[norm_name] = next(iter(candidates))
            stats["inferred"] += 1
        else:
            stats["ambiguous_abstain"] += 1
    return inferred, stats


def make_support_state_adapters(
    stripped_evidence: dict[str, Any],
    support_mask: dict[str, int],
    action_candidates: dict[int, frozenset[int]],
    *,
    n_states: int,
    n_actions: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int], dict[str, int]]:
    """Build one-hot adapters for query_live without reading state_ids.

    Accepted pair spellings are used only for exact query_live adapter keys.
    """
    if "state_ids" in stripped_evidence:
        raise ValueError("stripped_evidence must not contain state_ids")
    inferred_by_norm, infer_stats = infer_states_from_support(
        support_mask, action_candidates, n_actions=n_actions
    )
    basis = np.eye(int(n_states), dtype=np.float32)
    centered_vectors: dict[str, np.ndarray] = {}
    for spelling in accepted_pair_spellings(stripped_evidence):
        sid = inferred_by_norm.get(nav.key(spelling))
        if sid is not None and 0 <= sid < n_states:
            centered_vectors[spelling] = basis[sid]
    return centered_vectors, basis, inferred_by_norm, infer_stats


def _evidence_bytes(evidence: dict[str, Any]) -> int:
    return len(ce.serialize_evidence(evidence))


def _outcome(rec: dict[str, Any]) -> str:
    if rec["answer"] is None:
        return "abstain"
    if nav.key(rec["answer"]) == nav.key(rec["expected"]):
        return "correct"
    return "wrong"


def _compare_outcomes(
    control_records: list[dict[str, Any]],
    primary_records: list[dict[str, Any]],
) -> dict[str, Any]:
    paired = len(control_records) == len(primary_records)
    transitions: dict[str, int] = {}
    gains = 0
    losses = 0
    control_correct_regressions = 0
    if paired:
        for c, p in zip(control_records, primary_records, strict=True):
            if (c["qid"], c["suite"], c["pair"], c["source"], c["exemplar"], c["expected"]) != (
                p["qid"], p["suite"], p["pair"], p["source"], p["exemplar"], p["expected"]
            ):
                raise ValueError(f"Case identity mismatch at qid={c['qid']}")
            co = _outcome(c)
            po = _outcome(p)
            key = f"{co}_to_{po}"
            transitions[key] = transitions.get(key, 0) + 1
            if co != "correct" and po == "correct":
                gains += 1
            elif co == "correct" and po != "correct":
                losses += 1
                control_correct_regressions += 1
    return {
        "same_count": paired,
        "gains": gains,
        "losses": losses,
        "control_correct_regressions": control_correct_regressions,
        "transitions": transitions,
    }


def _check_j93_control_reproduction(
    control_clean: dict[str, Any],
    control_empty: dict[str, Any],
    j93_path: Path = J93_JSON_PATH,
) -> dict[str, Any]:
    j93 = json.loads(j93_path.read_text(encoding="utf-8"))
    ref_clean = j93["summary"]["clean_filtered"]
    ref_empty = j93["summary"]["empty_filtered"]
    keys = [
        "total",
        "local_total",
        "local_correct",
        "local_external_calls",
        "external_total",
        "external_correct",
        "external_abstain",
        "external_wrong",
        "external_two_hop_total",
        "external_two_hop_correct",
        "mask_checks",
        "bypasses",
        "store_calls",
        "store_hits",
        "store_misses",
        "returned_facts",
        "bad_intermediate",
        "visuals_all_ok",
    ]
    clean_mismatches = [k for k in keys if control_clean.get(k) != ref_clean.get(k)]
    empty_mismatches = [k for k in keys if control_empty.get(k) != ref_empty.get(k)]
    return {
        "reproduced": not clean_mismatches and not empty_mismatches,
        "clean_mismatches": clean_mismatches,
        "empty_mismatches": empty_mismatches,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j93_path: Path = J93_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))

    bytes_before = _evidence_bytes(full_evidence)
    stripped_evidence = strip_state_ids(full_evidence)
    bytes_after = _evidence_bytes(stripped_evidence)

    all_queries, ext_queries, training = a93._build_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    # --- Control arm: J93 filtered control (J92 connect_evidence + J31 state_ids) ---
    ctrl_system, ctrl_perm, ctrl_role_states = bm.connect_evidence(bundle.system, full_evidence)
    ctrl_perm_inv = {int(p): orig for orig, p in enumerate(ctrl_perm)}
    ctrl_mask = a93.compile_support_mask(full_evidence, ctrl_perm)
    ctrl_clean_mem = ce.CompiledEvidenceMemory(atlas_facts, full_evidence)
    ctrl_clean_lookup = own_reads.make_opaque_env(ctrl_clean_mem, ctrl_system.perm)
    ctrl_empty_mem = ce.CompiledEvidenceMemory([], full_evidence)
    ctrl_empty_lookup = own_reads.make_opaque_env(ctrl_empty_mem, ctrl_system.perm)
    ctrl_vecs, ctrl_centroids = ce.make_state_adapters(full_evidence)

    ctrl_clean_rec, _ctrl_clean_tiles = a93._run_arm(
        ctrl_system,
        all_queries,
        external_base=ctrl_clean_lookup,
        support_mask=ctrl_mask,
        centered_vectors=ctrl_vecs,
        centroids=ctrl_centroids,
        perm_inv=ctrl_perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )
    ctrl_empty_rec, _ctrl_empty_tiles = a93._run_arm(
        ctrl_system,
        ext_queries,
        external_base=ctrl_empty_lookup,
        support_mask=ctrl_mask,
        centered_vectors=ctrl_vecs,
        centroids=ctrl_centroids,
        perm_inv=ctrl_perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )

    # --- Primary arm: stripped evidence (NO state_ids, NO connect_evidence, NO J31 state adapter) ---
    trusted_perm = tuple(int(x) for x in stripped_evidence["perm"])
    prim_system = replace(bundle.system, perm=np.asarray(trusted_perm, dtype=np.int32))
    prim_perm_inv = {int(p): orig for orig, p in enumerate(trusted_perm)}
    prim_mask = a93.compile_support_mask(stripped_evidence, trusted_perm)

    action_candidates, candidate_records = sp.derive_action_source_candidates(
        prim_system.navigator.codes,
        prim_system.navigator.maps,
        prim_system.missing_state,
        tol=bm.TRANSITION_TOL,
    )
    n_states = int(prim_system.navigator.codes.shape[0])
    n_actions = int(prim_system.navigator.maps.shape[0])
    prim_vecs, prim_centroids, _prim_inferred, infer_stats = make_support_state_adapters(
        stripped_evidence,
        prim_mask,
        action_candidates,
        n_states=n_states,
        n_actions=n_actions,
    )

    prim_clean_mem = ce.CompiledEvidenceMemory(atlas_facts, stripped_evidence)
    prim_clean_lookup = own_reads.make_opaque_env(prim_clean_mem, prim_system.perm)
    prim_empty_mem = ce.CompiledEvidenceMemory([], stripped_evidence)
    prim_empty_lookup = own_reads.make_opaque_env(prim_empty_mem, prim_system.perm)

    prim_clean_rec, _prim_clean_tiles = a93._run_arm(
        prim_system,
        all_queries,
        external_base=prim_clean_lookup,
        support_mask=prim_mask,
        centered_vectors=prim_vecs,
        centroids=prim_centroids,
        perm_inv=prim_perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )
    prim_empty_rec, _prim_empty_tiles = a93._run_arm(
        prim_system,
        ext_queries,
        external_base=prim_empty_lookup,
        support_mask=prim_mask,
        centered_vectors=prim_vecs,
        centroids=prim_centroids,
        perm_inv=prim_perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )

    sums = {
        "control_clean": a93._summarize_arm(ctrl_clean_rec),
        "primary_clean": a93._summarize_arm(prim_clean_rec),
        "control_empty": a93._summarize_arm(ctrl_empty_rec),
        "primary_empty": a93._summarize_arm(prim_empty_rec),
    }
    j93_check = _check_j93_control_reproduction(
        sums["control_clean"], sums["control_empty"], j93_path=j93_path
    )
    paired = {
        "clean": _compare_outcomes(ctrl_clean_rec, prim_clean_rec),
        "empty": _compare_outcomes(ctrl_empty_rec, prim_empty_rec),
    }

    gates = {
        "control_reproduces_j93": j93_check["reproduced"],
        "primary_local_240_zero_ext": (
            sums["primary_clean"]["local_correct"] == a93.REQUIRED_LOCAL_CORRECT
            and sums["primary_clean"]["local_external_calls"] == 0
        ),
        "primary_ext_ge_245": sums["primary_clean"]["external_correct"] >= a93.REQUIRED_EXT_CORRECT,
        "primary_two_hop_ge_74": (
            sums["primary_clean"]["external_two_hop_correct"] >= a93.REQUIRED_TWO_HOP_CORRECT
        ),
        "no_regressions_on_control_correct": (
            paired["clean"]["control_correct_regressions"] == 0
            and paired["empty"]["control_correct_regressions"] == 0
        ),
        "empty_both_330_abstain_zero_facts": (
            sums["control_empty"]["external_abstain"] == a93.REQUIRED_EMPTY_ABSTAIN
            and sums["control_empty"]["returned_facts"] == 0
            and sums["primary_empty"]["external_abstain"] == a93.REQUIRED_EMPTY_ABSTAIN
            and sums["primary_empty"]["returned_facts"] == 0
        ),
        "zero_wrong_or_bad_intermediate": all(
            s["external_wrong"] == 0 and s["bad_intermediate"] == 0 for s in sums.values()
        ),
        "unique_ordered_visuals_both": all(s["visuals_all_ok"] for s in sums.values()),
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
            "control_role_states": list(ctrl_role_states),
            "control_inferred_perm": list(ctrl_perm),
            "primary_trusted_perm": list(trusted_perm),
            "primary_state_ids_stripped": True,
        },
        "evidence_bytes": {
            "before_dropping_state_ids": bytes_before,
            "after_dropping_state_ids": bytes_after,
            "saved_bytes": bytes_before - bytes_after,
        },
        "mask_stats": a93.measure_mask_bytes(prim_mask),
        "state_inference": {
            "action_source_candidates": [
                {"action": r["action"], "candidate_sources": r["candidate_sources"]}
                for r in candidate_records
            ],
            "support_state_stats": infer_stats,
            "adapter_keys": len(prim_vecs),
        },
        "j93_reproduction": j93_check,
        "summary": sums,
        "paired": paired,
        "gates": gates,
        "disclosure": (
            "Primary arm drops J31 per-name state_ids and replaces J92 state-based "
            "alignment with the trusted J31 global perm as adapter. Accepted pair "
            "roles are supplied to the J93 mask compiler; accepted pair spellings "
            "are used only as exact query_live adapter keys. Closed vocabulary only; "
            "no general role discovery or unseen generalization claim."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "mask_checks", "bypasses",
            "calls", "store_hits", "store_misses", "returned_facts",
            "bad_intermediate", "segments", "tiles", "visuals_ok",
            "text_digest", "tile_digest", "source", "exemplar", "expected", "answer",
        ],
        "cases": {
            "control_clean": a93._compact_rows(ctrl_clean_rec),
            "primary_clean": a93._compact_rows(prim_clean_rec),
            "control_empty": a93._compact_rows(ctrl_empty_rec),
            "primary_empty": a93._compact_rows(prim_empty_rec),
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    if len(raw.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {len(raw.encode('utf-8'))}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    eb = report["evidence_bytes"]
    si = report["state_inference"]
    p = report["paired"]
    g = report["gates"]
    lines = [
        "# J94 Support-Derived External States (Drop J31 `state_ids`)",
        "",
        "Primary arm drops J31 per-name `state_ids` and infers external name states by intersecting J85 learned action source candidates over J93 supported actions.",
        "",
        "## Evidence size",
        f"- Before dropping `state_ids`: `{eb['before_dropping_state_ids']}` bytes",
        f"- After dropping `state_ids`: `{eb['after_dropping_state_ids']}` bytes (saved `{eb['saved_bytes']}` bytes)",
        f"- Adapter keys built from accepted pair spellings: `{si['adapter_keys']}`",
        f"- Support state inference: `{si['support_state_stats']}`",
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
        "## Paired outcomes (primary vs control)",
        f"- Clean: gains=`{p['clean']['gains']}`, losses=`{p['clean']['losses']}`, control_correct_regressions=`{p['clean']['control_correct_regressions']}`, transitions=`{p['clean']['transitions']}`",
        f"- Empty: gains=`{p['empty']['gains']}`, losses=`{p['empty']['losses']}`, control_correct_regressions=`{p['empty']['control_correct_regressions']}`, transitions=`{p['empty']['transitions']}`",
        f"- Control reproduces J93: `{report['j93_reproduction']['reproduced']}`",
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
    parser.add_argument("--j93-json", type=Path, default=J93_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j93_path=args.j93_json)
    write_outputs(report)
    print(json.dumps({
        "gates": report["gates"],
        "evidence_bytes": report["evidence_bytes"],
        "state_inference": report["state_inference"]["support_state_stats"],
        "paired": report["paired"],
        "summary": report["summary"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
