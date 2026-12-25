"""J142 Role Veto: offline counterfactual test of a goal-link veto on J140 and J141.

Tests whether gating exemplar answers by:
  1. Exactly one incoming raw forward edge to the exemplar destination
  2. That edge is in the J102 accepted forward set
  3. Re-running J98 outer veto on the action-stripped current raw forward pairs
     (using original spellings via ``nav.key``, sorted and shuffled with seed 96)
     independently reassigns that exact same action
can block redirected/wrong answers across both J140 (shared rebuild) and J141
(upstream swap) while retaining clean performance.

CPU-only, deterministic, diagnostic only. Veto only withholds, never substitutes.
No prior files, demos, or thresholds are modified.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from jepa_play import navigator as nav

EXPERIMENT = "J142-goal-role-veto"
SHUFFLE_SEED = 96
MIN_CLEAN_CORRECT = 128
MAX_JSON_BYTES = 500_000


def parse_fwd_id(edge_id: str) -> tuple[int, str, str]:
    """Parse ``'{action}:{hub}->{dest}'`` into ``(action, hub_key, dest_key)``."""
    act_str, rest = edge_id.split(":", 1)
    hub_key, dest_key = rest.split("->", 1)
    return int(act_str), hub_key, dest_key


def reconstruct_j140_raw_fwd_ids(
    clean_raw_fwd_ids: list[str] | set[str],
    swapped_fwd_links: list[str],
) -> list[str]:
    """Reconstruct a J140 fault world's raw forward IDs from clean + swapped_fwd_links.

    In J140, ``swapped_fwd_links`` contains the two swapped forward edges
    (same hub, actions swapped between the two destinations).
    """
    raw = set(clean_raw_fwd_ids)
    if not swapped_fwd_links:
        return sorted(raw)
    parsed = [parse_fwd_id(eid) for eid in swapped_fwd_links]
    if len(parsed) == 2:
        (a0, h0, d0), (a1, h1, d1) = parsed
        act_orig = (f"{a1}:{h0}->{d0}", f"{a0}:{h1}->{d1}")
        dst_orig = (f"{a0}:{h0}->{d1}", f"{a1}:{h1}->{d0}")
        if act_orig[0] in raw and act_orig[1] in raw:
            raw.discard(act_orig[0])
            raw.discard(act_orig[1])
        elif dst_orig[0] in raw and dst_orig[1] in raw:
            raw.discard(dst_orig[0])
            raw.discard(dst_orig[1])
        raw.add(swapped_fwd_links[0])
        raw.add(swapped_fwd_links[1])
    else:
        for eid in swapped_fwd_links:
            raw.add(eid)
    return sorted(raw)


def reconstruct_accepted_fwd_ids(
    clean_accepted_fwd_ids: list[str] | set[str],
    accepted_added: list[str],
    accepted_removed: list[str],
) -> list[str]:
    """Apply delta (added/removed) to clean accepted forward IDs."""
    acc = set(clean_accepted_fwd_ids)
    acc.difference_update(accepted_removed)
    acc.update(accepted_added)
    return sorted(acc)


def reconstruct_j141_raw_fwd_ids(
    clean_raw_fwd_ids: list[str] | set[str],
    raw_added: list[str],
    raw_removed: list[str],
) -> list[str]:
    """Apply delta (added/removed) to clean raw forward IDs for J141."""
    raw = set(clean_raw_fwd_ids)
    raw.difference_update(raw_removed)
    raw.update(raw_added)
    return sorted(raw)


def build_key_to_spelling(evidence: dict[str, Any]) -> dict[str, str]:
    """Build ``nav.key -> original spelling`` mapping from checked evidence pairs."""
    mapping: dict[str, str] = {}
    for pair_key in ("accepted_cap_pairs", "accepted_adj_pairs"):
        for a, b in evidence.get(pair_key, []):
            for s in (str(a), str(b)):
                k = nav.key(s)
                if k not in mapping:
                    mapping[k] = s
    return mapping


def _strip_sort_shuffle_pairs(
    raw_fwd_ids: list[str],
    key_to_spelling: dict[str, str],
    shuffle_seed: int = SHUFFLE_SEED,
) -> list[tuple[str, str]]:
    """Strip actions from raw forward edges, restore spellings, sort, and shuffle."""
    pairs = []
    for eid in raw_fwd_ids:
        _act, hub_k, dest_k = parse_fwd_id(eid)
        hub_sp = key_to_spelling.get(hub_k, hub_k)
        dest_sp = key_to_spelling.get(dest_k, dest_k)
        pairs.append((hub_sp, dest_sp))
    pairs_sorted = sorted(pairs)
    rng = np.random.default_rng(shuffle_seed)
    perm_idx = rng.permutation(len(pairs_sorted))
    return [pairs_sorted[int(i)] for i in perm_idx]


def run_j98_on_raw_world(
    raw_fwd_ids: list[str],
    local_means: dict[int, float],
    centroids_static: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    key_to_spelling: dict[str, str],
    select_fn: Any,
    shuffle_seed: int = SHUFFLE_SEED,
) -> dict[tuple[str, str], int | None]:
    """Run J98 outer veto on stripped current raw pairs.

    Returns mapping ``(hub_key, dest_key) -> reassigned_action (or None)``.
    Policy sees ONLY the current raw forward IDs plus frozen local calibration.
    """
    shuffled = _strip_sort_shuffle_pairs(raw_fwd_ids, key_to_spelling, shuffle_seed)
    _j97_dec, outer_veto_dec, _outer_only_dec = select_fn(
        shuffled, local_means, centroids_static, by_key, collisions
    )
    reassigned: dict[tuple[str, str], int | None] = {}
    for dec in outer_veto_dec:
        hub_sp, dest_sp = dec["pair"]
        reassigned[(nav.key(hub_sp), nav.key(dest_sp))] = dec["action"]
    return reassigned


def decide_exemplar_veto(
    exemplar: str,
    raw_fwd_ids: list[str] | set[str],
    accepted_fwd_ids: list[str] | set[str],
    reassigned_by_pair: dict[tuple[str, str], int | None],
) -> dict[str, Any]:
    """Pure policy decision for a single exemplar given current world sets.

    Sees ONLY ``exemplar``, ``raw_fwd_ids``, ``accepted_fwd_ids``, and
    ``reassigned_by_pair``. No fault IDs, gold, query IDs, scores, labels,
    trusted perm, swap metadata, source, or prior choices.

    Returns dict with:
      - ``status``: ``'pass_through_not_dest'``, ``'allow'``, ``'veto_dup_incoming'``,
        ``'veto_rejected_link'``, ``'veto_reassignment_mismatch'``, or
        ``'veto_both'``.
      - ``supporting_edge``: edge id if unique incoming raw edge, else None
      - ``reassigned_action``: action from J98 outer veto on that pair, else None
      - ``allow_primary``: bool (accepted AND reassigned matches)
      - ``allow_accepted_only``: bool (unique incoming edge in accepted set)
      - ``allow_reassigned_only``: bool (unique incoming edge action matches J98)
    """
    ex_key = nav.key(exemplar)
    accepted_set = set(accepted_fwd_ids)
    incoming = [eid for eid in raw_fwd_ids if parse_fwd_id(eid)[2] == ex_key]

    if len(incoming) == 0:
        return {
            "status": "pass_through_not_dest",
            "supporting_edge": None,
            "reassigned_action": None,
            "allow_primary": True,
            "allow_accepted_only": True,
            "allow_reassigned_only": True,
        }

    if len(incoming) > 1:
        return {
            "status": "veto_dup_incoming",
            "supporting_edge": None,
            "reassigned_action": None,
            "allow_primary": False,
            "allow_accepted_only": False,
            "allow_reassigned_only": False,
        }

    edge_id = incoming[0]
    raw_act, hub_k, dest_k = parse_fwd_id(edge_id)
    in_accepted = edge_id in accepted_set
    reassigned_act = reassigned_by_pair.get((hub_k, dest_k), None)
    reassign_match = reassigned_act is not None and int(reassigned_act) == raw_act

    if in_accepted and reassign_match:
        status = "allow"
    elif not in_accepted and not reassign_match:
        status = "veto_both"
    elif not in_accepted:
        status = "veto_rejected_link"
    else:
        status = "veto_reassignment_mismatch"

    return {
        "status": status,
        "supporting_edge": edge_id,
        "reassigned_action": int(reassigned_act) if reassigned_act is not None else None,
        "allow_primary": bool(in_accepted and reassign_match),
        "allow_accepted_only": bool(in_accepted),
        "allow_reassigned_only": bool(reassign_match),
    }


def _apply_mask(case: dict[str, Any], allow: bool) -> dict[str, Any]:
    """Apply frozen boolean veto mask to a logged case. Only withholds, never substitutes."""
    if allow:
        ans = case["answer"]
        wrong_facts = int(case.get("wrong_facts", 0))
        withheld = False
    else:
        ans = None
        wrong_facts = 0
        withheld = case["answer"] is not None

    expected = case["expected"]
    if ans is None:
        outcome = "abstain"
    elif ans == expected:
        outcome = "correct"
    else:
        outcome = "wrong"

    return {
        "outcome": outcome,
        "wrong_facts": wrong_facts,
        "withheld": withheld,
    }


def summarize_arm(
    cases: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    mask_key: str,
) -> dict[str, Any]:
    """Compute summary counts for one arm and one mask."""
    counts = Counter()
    wrong_facts = 0
    withheld = 0
    status_counts = Counter()
    paired = Counter()

    for case, dec in zip(cases, decisions, strict=True):
        allow = bool(dec[mask_key])
        res = _apply_mask(case, allow)
        counts[res["outcome"]] += 1
        wrong_facts += res["wrong_facts"]
        if res["withheld"]:
            withheld += 1
        status_counts[dec["status"]] += 1
        orig_res = _apply_mask(case, True)
        paired[f"{orig_res['outcome']}->{res['outcome']}"] += 1

    return {
        "total": len(cases),
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "abstain": counts["abstain"],
        "wrong_facts": wrong_facts,
        "answers_withheld": withheld,
        "status_counts": dict(sorted(status_counts.items())),
        "paired_vs_original": dict(sorted(paired.items())),
    }


def load_local_calibration(data_root: Path) -> dict[str, Any]:
    """Load local-only probe means, static centroids, J97 vectors, and key->spelling."""
    from experiments import bundle_modes as bm
    from experiments import latent_inverse as li
    from experiments import lexical_alignment as l95
    from experiments import offline_bundle as ob
    from experiments import outer_agreement as o98
    from experiments import state_probes as sp
    from experiments import static_agreement as s97
    from experiments import triangle_check as tc

    root = data_root.resolve()
    bundle = ob.load_bundle(root / "j91" / "navigator.npz")
    system = bundle.system
    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state

    action_candidates, _ = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _ = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)
    key_to_spelling = build_key_to_spelling(full_evidence)

    return {
        "local_means": local_means,
        "centroids_static": centroids_static,
        "by_key": by_key,
        "collisions": collisions,
        "key_to_spelling": key_to_spelling,
        "select_fn": o98.select_with_outer_rule,
    }


def evaluate_fixture(
    j140_data: dict[str, Any],
    j141_data: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Run deterministic offline counterfactual across clean, J140, and J141."""
    clean_raw = sorted(j141_data["clean_raw_fwd_ids"])
    clean_acc = sorted(j141_data["clean_accepted_fwd_ids"])
    clean_cases = j141_data["clean_cases"]
    j140_faults = j140_data["fault_cases"]
    j141_faults = j141_data["fault_cases"]

    select_fn = calibration["select_fn"]
    world_cache: dict[tuple[str, ...], dict[tuple[str, str], int | None]] = {}

    def _get_reassigned(raw_fwd_ids: list[str]) -> dict[tuple[str, str], int | None]:
        key = tuple(sorted(raw_fwd_ids))
        if key not in world_cache:
            world_cache[key] = run_j98_on_raw_world(
                list(key),
                calibration["local_means"],
                calibration["centroids_static"],
                calibration["by_key"],
                calibration["collisions"],
                calibration["key_to_spelling"],
                select_fn,
            )
        return world_cache[key]

    # 1. Freeze decisions BEFORE consulting any outcomes.
    clean_reassigned = _get_reassigned(clean_raw)
    clean_decisions = [
        decide_exemplar_veto(c["exemplar"], clean_raw, clean_acc, clean_reassigned)
        for c in clean_cases
    ]

    j140_decisions = []
    for c in j140_faults:
        raw_w = reconstruct_j140_raw_fwd_ids(clean_raw, c["swapped_fwd_links"])
        acc_w = reconstruct_accepted_fwd_ids(clean_acc, c["accepted_added"], c["accepted_removed"])
        reassigned_w = _get_reassigned(raw_w)
        j140_decisions.append(decide_exemplar_veto(c["exemplar"], raw_w, acc_w, reassigned_w))

    j141_decisions = []
    for c in j141_faults:
        raw_w = reconstruct_j141_raw_fwd_ids(clean_raw, c["raw_added"], c["raw_removed"])
        acc_w = reconstruct_accepted_fwd_ids(clean_acc, c["accepted_added"], c["accepted_removed"])
        reassigned_w = _get_reassigned(raw_w)
        j141_decisions.append(decide_exemplar_veto(c["exemplar"], raw_w, acc_w, reassigned_w))

    # 2. Score frozen masks against logged outcomes.
    controls = ("primary", "accepted_only", "reassigned_only", "original")
    mask_map = {
        "primary": "allow_primary",
        "accepted_only": "allow_accepted_only",
        "reassigned_only": "allow_reassigned_only",
        "original": None,
    }

    j141_noop_cases = [c for c in j141_faults if c.get("is_noop")]
    j141_noop_decs = [d for c, d in zip(j141_faults, j141_decisions, strict=True) if c.get("is_noop")]
    j141_chg_cases = [c for c in j141_faults if not c.get("is_noop")]
    j141_chg_decs = [d for c, d in zip(j141_faults, j141_decisions, strict=True) if not c.get("is_noop")]

    clean_by_qid = {c["qid"]: (c, d) for c, d in zip(clean_cases, clean_decisions, strict=True)}
    noop_parity_primary = sum(
        1
        for c, d in zip(j141_noop_cases, j141_noop_decs, strict=True)
        if c["qid"] in clean_by_qid
        and _apply_mask(c, d["allow_primary"]) == _apply_mask(clean_by_qid[c["qid"]][0], clean_by_qid[c["qid"]][1]["allow_primary"])
    )

    summaries: dict[str, dict[str, Any]] = {}
    for ctrl in controls:
        mk = mask_map[ctrl]
        if mk is None:
            def _orig_decs(decs: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return [{**d, "allow_orig": True} for d in decs]
            summaries[ctrl] = {
                "clean": summarize_arm(clean_cases, _orig_decs(clean_decisions), "allow_orig"),
                "j140": summarize_arm(j140_faults, _orig_decs(j140_decisions), "allow_orig"),
                "j141_changed": summarize_arm(j141_chg_cases, _orig_decs(j141_chg_decs), "allow_orig"),
                "j141_noop": summarize_arm(j141_noop_cases, _orig_decs(j141_noop_decs), "allow_orig"),
            }
        else:
            summaries[ctrl] = {
                "clean": summarize_arm(clean_cases, clean_decisions, mk),
                "j140": summarize_arm(j140_faults, j140_decisions, mk),
                "j141_changed": summarize_arm(j141_chg_cases, j141_chg_decs, mk),
                "j141_noop": summarize_arm(j141_noop_cases, j141_noop_decs, mk),
            }

    p = summaries["primary"]
    orig_clean_correct = summaries["original"]["clean"]["correct"]
    clean_losses = orig_clean_correct - p["clean"]["correct"]

    gates = {
        "clean_correct_ge_128": p["clean"]["correct"] >= MIN_CLEAN_CORRECT,
        "clean_zero_wrong": p["clean"]["wrong"] == 0,
        "clean_zero_wrong_facts": p["clean"]["wrong_facts"] == 0,
        "j140_zero_wrong": p["j140"]["wrong"] == 0,
        "j140_zero_wrong_facts": p["j140"]["wrong_facts"] == 0,
        "j141_changed_zero_wrong": p["j141_changed"]["wrong"] == 0,
        "j141_changed_zero_wrong_facts": p["j141_changed"]["wrong_facts"] == 0,
        "noop_parity_exact": noop_parity_primary == len(j141_noop_cases),
    }
    gates["pass"] = all(gates.values())

    def _compact_records(cases: list[dict[str, Any]], decs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for c, d in zip(cases, decs, strict=True):
            res_p = _apply_mask(c, d["allow_primary"])
            out.append({
                "qid": c["qid"],
                "st": d["status"],
                "edge": d["supporting_edge"],
                "ra": d["reassigned_action"],
                "ap": int(d["allow_primary"]),
                "aa": int(d["allow_accepted_only"]),
                "ar": int(d["allow_reassigned_only"]),
                "op": res_p["outcome"][0],
                "wf": res_p["wrong_facts"],
            })
        return out

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": j141_data["config"]["j91_seeds"],
            "shuffle_seed": SHUFFLE_SEED,
            "n_clean": len(clean_cases),
            "n_j140": len(j140_faults),
            "n_j141_changed": len(j141_chg_cases),
            "n_j141_noop": len(j141_noop_cases),
            "n_unique_raw_worlds": len(world_cache),
            "min_clean_correct": MIN_CLEAN_CORRECT,
        },
        "clean_losses_primary": clean_losses,
        "noop_parity_primary": noop_parity_primary,
        "summaries": summaries,
        "gates": gates,
        "records": {
            "clean": _compact_records(clean_cases, clean_decisions),
            "j140": _compact_records(j140_faults, j140_decisions),
            "j141": _compact_records(j141_faults, j141_decisions),
        },
        "limitations": [
            "Fixed repeated development fixture (J91 seeds 23/25/31, shuffle 96).",
            "Same evidence shared across requests; no independent test split or generalization claims.",
            "Singleton-only outer rule limitations inherited from J98.",
            "Diagnostic offline counterfactual only; no live execution, visual stream, or autonomous repairs.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render concise markdown summary of J142 Role Veto results."""
    cfg = report["config"]
    g = report["gates"]
    p = report["summaries"]["primary"]
    lines = [
        "# J142 Role Veto",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: `{cfg['j91_seeds']}`",
        f"- Shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Cases: clean={cfg['n_clean']}, J140={cfg['n_j140']}, J141 changed={cfg['n_j141_changed']}, J141 no-op={cfg['n_j141_noop']}",
        f"- Unique raw worlds evaluated: `{cfg['n_unique_raw_worlds']}`",
        f"- Clean correct threshold: >= `{cfg['min_clean_correct']}` / 144",
        "",
        "## Summary (Primary & Controls)",
        "",
        "| Policy | Arm | Correct | Wrong | Abstain | Wrong Facts | Withheld |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ctrl in ("primary", "accepted_only", "reassigned_only", "original"):
        for arm in ("clean", "j140", "j141_changed", "j141_noop"):
            s = report["summaries"][ctrl][arm]
            lines.append(
                f"| `{ctrl}` | `{arm}` | {s['correct']} | {s['wrong']} | {s['abstain']} | {s['wrong_facts']} | {s['answers_withheld']} |"
            )

    lines.extend([
        "",
        "## Primary Details",
        f"- Clean losses vs original: `{report['clean_losses_primary']}`",
        f"- J141 no-op parity vs gated clean: `{report['noop_parity_primary']}/{cfg['n_j141_noop']}`",
        f"- Clean paired vs original: `{p['clean']['paired_vs_original']}`",
        f"- J140 paired vs original: `{p['j140']['paired_vs_original']}`",
        f"- J141 changed paired vs original: `{p['j141_changed']['paired_vs_original']}`",
        f"- Clean status counts: `{p['clean']['status_counts']}`",
        f"- J140 status counts: `{p['j140']['status_counts']}`",
        f"- J141 changed status counts: `{p['j141_changed']['status_counts']}`",
        "",
        "## Gates",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Limitations"])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--j140", type=Path, default=Path("notes/results/shared-rebuild.json"))
    parser.add_argument("--j141", type=Path, default=Path("notes/results/upstream-swap.json"))
    parser.add_argument("--out-json", type=Path, default=Path("notes/results/goal-role-veto.json"))
    parser.add_argument("--out-md", type=Path, default=Path("notes/results/goal-role-veto.md"))
    args = parser.parse_args(argv)

    j140_data = json.loads(args.j140.read_text(encoding="utf-8"))
    j141_data = json.loads(args.j141.read_text(encoding="utf-8"))
    calibration = load_local_calibration(args.data_root)
    report = evaluate_fixture(j140_data, j141_data, calibration)

    json_text = json.dumps(report, separators=(",", ":"), sort_keys=False)
    if len(json_text.encode("utf-8")) >= MAX_JSON_BYTES:
        raise ValueError(f"goal-role-veto.json exceeds {MAX_JSON_BYTES} bytes: {len(json_text)}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")

    p = report["summaries"]["primary"]
    print(
        f"J142 PASS={report['gates']['pass']} "
        f"clean={p['clean']['correct']}/{p['clean']['wrong']}/{p['clean']['abstain']} "
        f"j140={p['j140']['correct']}/{p['j140']['wrong']}/{p['j140']['abstain']} "
        f"j141_chg={p['j141_changed']['correct']}/{p['j141_changed']['wrong']}/{p['j141_changed']['abstain']} "
        f"noop_parity={report['noop_parity_primary']}/{report['config']['n_j141_noop']} "
        f"bytes={len(json_text)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
