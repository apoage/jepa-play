"""J147-source-redirect: Does a valid goal expose a swapped fact?

Targets exactly J144's 57 altered directions (`aa == 1`) that passed J102.
For each swapped action `A: hub -> target`, asks from `hub` using a different,
unaffected exemplar (witness) of action `A` that is permitted by the combined
J146 guard in BOTH clean and corrupted worlds.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.source_redirect \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments import goal_presence as gp
from experiments import goal_role_veto as rv
from experiments import lexical_alignment as l95
from experiments import live_role_guard as lrg
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import redirect_impact as ri
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J147-source-redirect"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J144_PATH = REPO_ROOT / "notes" / "results" / "role-sweep.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "source-redirect.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "source-redirect.md"
JSON_SIZE_LIMIT = 500_000


def _no_reply(_prompt: str) -> str:
    return ""


def select_witness(
    action: int,
    affected_hubs: set[str],
    clean_edges_by_action: dict[int, list[tuple[str, str]]],
    corrupt_edges: dict[tuple[int, str], str],
    clean_allowed: frozenset[str],
    corrupt_allowed: frozenset[str],
) -> tuple[str | None, list[str]]:
    """Choose lexicographically first clean destination of `action` whose:
    - hub is neither affected hub
    - edge is unchanged in the corrupted store
    - destination is permitted by the combined guard in BOTH clean and corrupt worlds.

    Returns (chosen_witness_key_or_None, sorted_eligible_witness_keys).
    """
    eligible: list[str] = []
    for hub_k, dest_k in sorted(clean_edges_by_action.get(int(action), []), key=lambda pair: pair[1]):
        if hub_k in affected_hubs:
            continue
        if corrupt_edges.get((int(action), hub_k)) != dest_k:
            continue
        if dest_k in clean_allowed and dest_k in corrupt_allowed:
            eligible.append(dest_k)
    chosen = eligible[0] if eligible else None
    return chosen, eligible


def _summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    wrong_target = 0
    wrong_facts = 0
    callbacks = 0
    conflicts_flagged = 0
    vetoed = 0
    role_checks = 0
    raw_reads = 0
    membership_checks = 0
    visuals_ok = True
    one_role_check_each = True
    one_membership_per_read = True
    for c in cases:
        counts[c["outcome"]] += 1
        if c["outcome"] == "wrong" and c.get("matched_injected_target"):
            wrong_target += 1
        wrong_facts += int(c["wrong_facts"])
        callbacks += int(c["callback_asked"])
        conflicts_flagged += int(c["conflict_flagged"])
        vetoed += int(c["vetoed"])
        role_checks += int(c["role_checks"])
        raw_reads += int(c["raw_reads"])
        membership_checks += int(c["membership_checks"])
        if not c["visuals_ok"]:
            visuals_ok = False
        if int(c["role_checks"]) != 1:
            one_role_check_each = False
        if int(c["membership_checks"]) != int(c["raw_reads"]):
            one_membership_per_read = False
    n = len(cases)
    return {
        "total": n,
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "wrong_matched_target": wrong_target,
        "abstain": counts["abstain"],
        "no_answer_rate": round(counts["abstain"] / n, 6) if n else 0.0,
        "vetoed": vetoed,
        "veto_rate": round(vetoed / n, 6) if n else 0.0,
        "wrong_facts": wrong_facts,
        "callbacks": callbacks,
        "conflicts_flagged": conflicts_flagged,
        "role_checks": role_checks,
        "raw_reads": raw_reads,
        "membership_checks": membership_checks,
        "visuals_ok": visuals_ok,
        "one_role_check_each": one_role_check_each,
        "one_membership_per_read": one_membership_per_read,
    }


def _compact_case(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": c["id"],
        "out": c["outcome"],
        "ans": c["answer"],
        "exp": c["expected"],
        "tgt": c["injected_target"],
        "mt": int(c["matched_injected_target"]),
        "rsn": c["final_reason"],
        "v": int(c["vetoed"]),
        "cb": int(c["callback_asked"]),
        "cf": int(c["conflict_flagged"]),
        "rc": c["role_checks"],
        "rr": c["raw_reads"],
        "mc": c["membership_checks"],
        "wf": c["wrong_facts"],
        "nf": c["n_facts"],
        "vo": int(c["visuals_ok"]),
        "txt": c["seg_texts"],
        "tk": c["tile_keys"],
    }


def _encode_mask(keys_sorted: list[str], allowed: frozenset[str]) -> str:
    return "".join("1" if k in allowed else "0" for k in keys_sorted)


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j144_path: Path = DEFAULT_J144_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    forward_actions = sorted((int(h2l_a), int(h2l_b)))

    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    key_to_spelling = rv.build_key_to_spelling(full_evidence)
    untyped_pairs: list[tuple[str, str]] = [
        (str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]
    ] + [
        (str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]
    ]

    j107_requests = us._load_external_requests(j107_path)
    vocab_set: set[str] = set()
    for a, b in untyped_pairs:
        vocab_set.add(a)
        vocab_set.add(b)
    for r in j107_requests:
        vocab_set.add(r["source"])
        vocab_set.add(r["exemplar"])
    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))
    clean_enumerated_store = sr.enumerate_raw_store(ctx["goal_lookup_raw"], vocab_words, n_actions)

    # Scorer-only clean J102 edges (never passed to guard).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    clean_edges_by_action: dict[int, list[tuple[str, str]]] = {a: [] for a in forward_actions}
    clean_dest_to_hub_act: dict[str, tuple[int, str]] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk
        clean_edges_by_action[act].append((sk, dk))
        clean_dest_to_hub_act[dk] = (act, sk)

    all_dest_keys_sorted = sorted(clean_dest_to_hub_act.keys())

    # Build clean context and combined J146 veto once.
    clean_ctx, clean_accepted_ids, _cfs, _cts = sr.rebuild_context(
        ctx, clean_enumerated_store, forward_actions, by_key, collisions
    )
    clean_presence = gp.live_presence_keys(clean_ctx["tombstone_table"])
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}
    _cj143, _cunion, clean_comb_v, _cud, _cbstats = uh.build_combined_vetoed_dest_keys(
        clean_enumerated_store,
        clean_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )
    clean_allowed = frozenset(k for k in all_dest_keys_sorted if k not in clean_comb_v)
    clean_mask = _encode_mask(all_dest_keys_sorted, clean_allowed)

    # Enumerate J144 aa == 1 directions exactly once.
    j144_ref = json.loads(j144_path.read_text(encoding="utf-8"))
    j144_fwd_ids: list[str] = list(j144_ref["fwd_ids"])
    target_cases: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for w in j144_ref["worlds"]:
        for side in ("da", "db"):
            det = w[side]
            if int(det["aa"]) == 1:
                a_key = str(w["a"])
                b_key = str(w["b"])
                target_key = str(det["dk"])
                partner_key = b_key if side == "da" else a_key
                cid = f"{a_key}|{b_key}|{side}|{target_key}"
                assert cid not in seen_case_ids, f"duplicate case id: {cid}"
                seen_case_ids.add(cid)
                target_cases.append({
                    "id": cid,
                    "a": a_key,
                    "b": b_key,
                    "side": side,
                    "same_hub": bool(w["sh"]),
                    "target": target_key,
                    "partner": partner_key,
                    "j144_ei": int(det["ei"]),
                    "j144_ra": None if det["ra"] is None else int(det["ra"]),
                    "j144_ap": int(det["ap"]),
                    "j144_aa": int(det["aa"]),
                    "j144_st": str(det["st"]),
                })

    # Cache rebuilt corrupted worlds keyed by (a, b).
    world_cache: dict[tuple[str, str], dict[str, Any]] = {}
    cases_clean: list[dict[str, Any]] = []
    cases_corrupt: list[dict[str, Any]] = []
    case_meta: list[dict[str, Any]] = []
    corrupt_masks: dict[str, str] = {}

    all_accepted_retained = True
    all_witnesses_found = True
    all_witnesses_unaffected = True
    all_witnesses_allowed_both = True
    touched_hub_counter: Counter[str] = Counter()

    for tc_item in target_cases:
        wkey = (tc_item["a"], tc_item["b"])
        if wkey not in world_cache:
            a_sp = key_to_spelling.get(tc_item["a"], tc_item["a"])
            b_sp = key_to_spelling.get(tc_item["b"], tc_item["b"])
            swapped_store = sr.relabel_raw_store(clean_enumerated_store, a_sp, b_sp)
            rebuilt_ctx, accepted_ids, _fs, _ts = sr.rebuild_context(
                ctx, swapped_store, forward_actions, by_key, collisions
            )
            rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])
            j143_v, union_v, comb_v, _u_det, _b_st = uh.build_combined_vetoed_dest_keys(
                swapped_store,
                accepted_ids,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
                nearest_cache=nearest_cache,
            )
            corrupt_edges = {
                (int(act), src_k): nav.key(dst_sp)
                for (act, src_k), dst_sp in swapped_store.items()
                if int(act) in forward_actions
            }
            corrupt_allowed = frozenset(k for k in all_dest_keys_sorted if k not in comb_v)
            world_cache[wkey] = {
                "swapped_store": swapped_store,
                "ctx": rebuilt_ctx,
                "presence": rebuilt_presence,
                "accepted_ids": set(accepted_ids),
                "comb_v": comb_v,
                "corrupt_edges": corrupt_edges,
                "corrupt_allowed": corrupt_allowed,
            }
            corrupt_masks[f"{wkey[0]}|{wkey[1]}"] = _encode_mask(all_dest_keys_sorted, corrupt_allowed)

        wc = world_cache[wkey]
        # Target edge in the swapped store is where the partner's original hub points.
        _act_t, hub_a = clean_dest_to_hub_act[tc_item["target"]]
        _act_p, hub_b = clean_dest_to_hub_act[tc_item["partner"]]
        # After reciprocal relabeling (a <-> b), original hub_a now maps to partner,
        # and original hub_b now maps to target.
        # The swapped action for target edge is act_p (which lands on target from hub_b)
        expected_fwd_id = j144_fwd_ids[tc_item["j144_ei"]]
        act_str, src_hub = expected_fwd_id.split(":", 1)[0], expected_fwd_id.split(":", 1)[1].split("->", 1)[0]
        swapped_action = int(act_str)
        source_hub = nav.key(src_hub)
        touched_hub_counter[source_hub] += 1

        accepted_ok = expected_fwd_id in wc["accepted_ids"]
        if not accepted_ok:
            all_accepted_retained = False

        expected_orig_dest = j102_clean_edges[(swapped_action, source_hub)]
        injected_target = tc_item["target"]
        affected_hubs = {hub_a, hub_b}

        witness_key, eligible = select_witness(
            swapped_action,
            affected_hubs,
            clean_edges_by_action,
            wc["corrupt_edges"],
            clean_allowed,
            wc["corrupt_allowed"],
        )
        if witness_key is None:
            all_witnesses_found = False
            witness_sp = ""
            witness_unaffected = False
            witness_allowed_both = False
        else:
            witness_sp = key_to_spelling.get(witness_key, witness_key)
            w_act, w_hub = clean_dest_to_hub_act[witness_key]
            witness_unaffected = (
                w_act == swapped_action
                and w_hub not in affected_hubs
                and wc["corrupt_edges"].get((w_act, w_hub)) == witness_key
            )
            witness_allowed_both = (
                witness_key in clean_allowed and witness_key in wc["corrupt_allowed"]
            )
            if not witness_unaffected:
                all_witnesses_unaffected = False
            if not witness_allowed_both:
                all_witnesses_allowed_both = False

        source_sp = key_to_spelling.get(source_hub, source_hub)

        # Run matched clean control and corrupted case with unchanged J146 policy.
        res_clean = lrg.run_live_role_guarded_demo(
            system,
            source_sp,
            witness_sp,
            clean_ctx,
            presence_keys=clean_presence,
            vetoed_dest_keys=clean_comb_v,
            input_fn=_no_reply,
            plain=True,
        )
        sc_clean = ri.score_case(res_clean, expected_orig_dest, j102_clean_edges)
        cases_clean.append({
            "id": tc_item["id"],
            "answer": res_clean["answer"],
            "expected": expected_orig_dest,
            "injected_target": injected_target,
            "matched_injected_target": (
                res_clean["answer"] is not None and nav.key(str(res_clean["answer"])) == nav.key(injected_target)
            ),
            "final_reason": res_clean["final_reason"],
            "callback_asked": res_clean["callback_asked"],
            "conflict_flagged": res_clean["conflict_flagged"],
            "vetoed": res_clean["vetoed"],
            "role_checks": res_clean["role_checks"],
            "raw_reads": res_clean["raw_reads"],
            "membership_checks": res_clean["membership_checks"],
            "seg_texts": res_clean["seg_texts"],
            "tile_keys": res_clean["tile_keys"],
            **sc_clean,
        })

        res_corrupt = lrg.run_live_role_guarded_demo(
            system,
            source_sp,
            witness_sp,
            wc["ctx"],
            presence_keys=wc["presence"],
            vetoed_dest_keys=wc["comb_v"],
            input_fn=_no_reply,
            plain=True,
        )
        sc_corrupt = ri.score_case(res_corrupt, expected_orig_dest, j102_clean_edges)
        cases_corrupt.append({
            "id": tc_item["id"],
            "answer": res_corrupt["answer"],
            "expected": expected_orig_dest,
            "injected_target": injected_target,
            "matched_injected_target": (
                res_corrupt["answer"] is not None and nav.key(str(res_corrupt["answer"])) == nav.key(injected_target)
            ),
            "final_reason": res_corrupt["final_reason"],
            "callback_asked": res_corrupt["callback_asked"],
            "conflict_flagged": res_corrupt["conflict_flagged"],
            "vetoed": res_corrupt["vetoed"],
            "role_checks": res_corrupt["role_checks"],
            "raw_reads": res_corrupt["raw_reads"],
            "membership_checks": res_corrupt["membership_checks"],
            "seg_texts": res_corrupt["seg_texts"],
            "tile_keys": res_corrupt["tile_keys"],
            **sc_corrupt,
        })

        case_meta.append({
            "id": tc_item["id"],
            "a": tc_item["a"],
            "b": tc_item["b"],
            "side": tc_item["side"],
            "sh": int(tc_item["same_hub"]),
            "act": swapped_action,
            "hub": source_hub,
            "tgt": injected_target,
            "exp": expected_orig_dest,
            "wit": witness_key,
            "n_el": len(eligible),
            "ei": tc_item["j144_ei"],
            "acc": int(accepted_ok),
            "w_ok": int(witness_unaffected and witness_allowed_both),
        })

    # Compute summaries for all, same_hub, diff_hub.
    sh_indices = [i for i, m in enumerate(case_meta) if m["sh"] == 1]
    dh_indices = [i for i, m in enumerate(case_meta) if m["sh"] == 0]

    summaries = {
        "clean": {
            "all": _summarize_cases(cases_clean),
            "same_hub": _summarize_cases([cases_clean[i] for i in sh_indices]),
            "diff_hub": _summarize_cases([cases_clean[i] for i in dh_indices]),
        },
        "corrupt": {
            "all": _summarize_cases(cases_corrupt),
            "same_hub": _summarize_cases([cases_corrupt[i] for i in sh_indices]),
            "diff_hub": _summarize_cases([cases_corrupt[i] for i in dh_indices]),
        },
    }

    # Transition counts (clean_outcome -> corrupt_outcome).
    transitions: Counter[str] = Counter()
    for cc, cr in zip(cases_clean, cases_corrupt, strict=True):
        transitions[f"{cc['outcome']}->{cr['outcome']}"] += 1

    sum_cl = summaries["clean"]["all"]
    sum_cr = summaries["corrupt"]["all"]

    gates = {
        "exact_57_paired_coverage": (
            len(case_meta) == 57 and len(cases_clean) == 57 and len(cases_corrupt) == 57
        ),
        "all_witnesses_found_and_unaffected": all_witnesses_found and all_witnesses_unaffected,
        "all_witnesses_permitted_both_arms": all_witnesses_allowed_both,
        "all_57_altered_edges_accepted": all_accepted_retained,
        "nonzero_correct_clean": sum_cl["correct"] > 0,
        "zero_wrong_answers_both_arms": sum_cl["wrong"] == 0 and sum_cr["wrong"] == 0,
        "zero_wrong_facts_both_arms": sum_cl["wrong_facts"] == 0 and sum_cr["wrong_facts"] == 0,
        "complete_ordered_visuals": sum_cl["visuals_ok"] and sum_cr["visuals_ok"],
        "one_membership_per_goal_read": (
            sum_cl["one_membership_per_read"] and sum_cr["one_membership_per_read"]
        ),
        "one_role_check_per_request": (
            sum_cl["one_role_check_each"] and sum_cr["one_role_check_each"]
        ),
    }
    gates["pass"] = all(gates.values())

    # Pick a few illustrative examples (wrong corrupt first, else first 5).
    example_indices = [i for i, c in enumerate(cases_corrupt) if c["outcome"] == "wrong"][:5]
    if not example_indices:
        example_indices = list(range(min(5, len(case_meta))))
    examples = [
        {
            "meta": case_meta[i],
            "clean_out": cases_clean[i]["outcome"],
            "clean_ans": cases_clean[i]["answer"],
            "corrupt_out": cases_corrupt[i]["outcome"],
            "corrupt_ans": cases_corrupt[i]["answer"],
            "corrupt_matched_target": bool(cases_corrupt[i]["matched_injected_target"]),
        }
        for i in example_indices
    ]

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "n_target_cases": len(case_meta),
            "n_same_hub": len(sh_indices),
            "n_diff_hub": len(dh_indices),
            "n_unique_worlds": len(world_cache),
            "forward_actions": forward_actions,
            "cold_no_reply": True,
        },
        "dest_keys": all_dest_keys_sorted,
        "clean_allowed_mask": clean_mask,
        "corrupt_allowed_masks": corrupt_masks,
        "case_meta": case_meta,
        "records": {
            "clean": [_compact_case(c) for c in cases_clean],
            "corrupt": [_compact_case(c) for c in cases_corrupt],
        },
        "summaries": summaries,
        "transitions": dict(sorted(transitions.items())),
        "touched_hub_breakdown": dict(sorted(touched_hub_counter.items())),
        "examples": examples,
        "gates": gates,
        "disclosures": [
            "Selection on accepted faults: targets exactly J144's 57 aa=1 altered directions, not a population error rate.",
            "Repeated worlds: some (a, b) swapped worlds appear twice if both directions had aa=1.",
            "Post-compilation relabeling only (no upstream re-induction).",
            "No generalization claims beyond this compiled store.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    sc = data["summaries"]["clean"]
    sr_ = data["summaries"]["corrupt"]
    cfg = data["config"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Target cases: `{cfg['n_target_cases']}` (same hub: `{cfg['n_same_hub']}`, diff hub: `{cfg['n_diff_hub']}`)",
        f"- Unique swapped worlds: `{cfg['n_unique_worlds']}`",
        f"- Live policy: unchanged J143 + J146 combined veto, cold no reply",
        "",
        "## Summary (Clean vs Corrupted)",
        "| Arm | Slice | Total | Correct | Wrong | Matched Target | Abstain | No-Ans Rate | Vetoed | Veto Rate | Wrong Facts | Callbacks | Conflicts | Role Checks | Raw Reads | Mem Checks | Visuals OK |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm_name, arm_data in (("clean", sc), ("corrupt", sr_)):
        for sl in ("all", "same_hub", "diff_hub"):
            s = arm_data[sl]
            lines.append(
                f"| `{arm_name}` | `{sl}` | {s['total']} | {s['correct']} | {s['wrong']} | "
                f"{s['wrong_matched_target']} | {s['abstain']} | {s['no_answer_rate']:.4f} | "
                f"{s['vetoed']} | {s['veto_rate']:.4f} | {s['wrong_facts']} | {s['callbacks']} | "
                f"{s['conflicts_flagged']} | {s['role_checks']} | {s['raw_reads']} | "
                f"{s['membership_checks']} | {s['visuals_ok']} |"
            )

    lines.extend([
        "",
        "## Transitions (Clean -> Corrupted)",
    ])
    for k, v in data["transitions"].items():
        lines.append(f"- `{k}`: {v}")

    lines.extend([
        "",
        "## Touched Hub Breakdown",
    ])
    for h, cnt in data["touched_hub_breakdown"].items():
        lines.append(f"- `{h}`: {cnt}")

    lines.extend([
        "",
        "## Examples",
        "| ID | Same Hub | Hub | Act | Witness | Expected | Injected | Clean | Corrupt | Matched Target |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ])
    for ex in data["examples"]:
        m = ex["meta"]
        lines.append(
            f"| `{m['id']}` | {bool(m['sh'])} | `{m['hub']}` | {m['act']} | `{m['wit']}` | "
            f"`{m['exp']}` | `{m['tgt']}` | `{ex['clean_out']}` (`{ex['clean_ans']}`) | "
            f"`{ex['corrupt_out']}` (`{ex['corrupt_ans']}`) | {ex['corrupt_matched_target']} |"
        )

    lines.extend(["", "## Gates"])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Disclosures"])
    for d in data["disclosures"]:
        lines.append(f"- {d}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    result = run_experiment(args.data_root)
    payload = json.dumps(result, separators=(",", ":"))
    assert len(payload.encode("utf-8")) < JSON_SIZE_LIMIT, (
        f"JSON size {len(payload.encode('utf-8'))} exceeds limit {JSON_SIZE_LIMIT}"
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload, encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_md(result), encoding="utf-8")
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"cases={result['config']['n_target_cases']} "
        f"clean_correct={result['summaries']['clean']['all']['correct']} "
        f"corrupt_wrong={result['summaries']['corrupt']['all']['wrong']} "
        f"bytes={len(payload.encode('utf-8'))}"
    )


if __name__ == "__main__":
    main()
