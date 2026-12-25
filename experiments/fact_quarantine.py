"""J148-fact-quarantine: Apply the goal veto to both directions of factual links.

Build-time intervention only: for every current forward link `(act, src_k) -> dst_sp`
in the compiled raw store whose destination key `nav.key(dst_sp)` is in the J146
combined veto set, replace the factual tombstone-table values for BOTH the forward
key `(act, src_k)` and the reciprocal key `(inverse_map[act], dst_k)` by
`(None, True)`. All table keys and all other entries remain unchanged.

The raw goal lookup and the J146 role veto set are unchanged. J139 presence keys
are recomputed from live `quarantined_table.keys()`.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.fact_quarantine \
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
from experiments import source_redirect as sr147
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J148-fact-quarantine"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J144_PATH = REPO_ROOT / "notes" / "results" / "role-sweep.json"
DEFAULT_J146_PATH = REPO_ROOT / "notes" / "results" / "union-hubs.json"
DEFAULT_J147_PATH = REPO_ROOT / "notes" / "results" / "source-redirect.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "fact-quarantine.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "fact-quarantine.md"
JSON_SIZE_LIMIT = 800_000


def _no_reply(_prompt: str) -> str:
    return ""


def quarantine_tombstone_table(
    tombstone_table: dict[tuple[int, str], tuple[str | None, bool]],
    raw_store: dict[tuple[int, str], str],
    forward_actions: list[int] | set[int],
    inverse_map: dict[int, int],
    vetoed_dest_keys: frozenset[str] | set[str],
) -> tuple[dict[tuple[int, str], tuple[str | None, bool]], dict[str, Any]]:
    """Replace factual values for both directions of vetoed forward links with (None, True).

    Retains all existing keys and leaves all other entries unchanged.
    No saved masks, labels, gold, query IDs, pristine comparisons, or fault metadata.
    """
    fwd_set = {int(a) for a in forward_actions}
    if tombstone_table.keys() != raw_store.keys():
        raise ValueError("Factual and raw store keys differ")
    quarantined_table = dict(tombstone_table)
    target_keys: set[tuple[int, str]] = set()
    fwd_hits = 0
    for (act, src_k), dst_sp in sorted(raw_store.items()):
        act_i = int(act)
        if act_i not in fwd_set:
            continue
        dst_k = nav.key(dst_sp)
        if dst_k in vetoed_dest_keys:
            fwd_hits += 1
            fwd_key = (act_i, str(src_k))
            rev_key = (int(inverse_map[act_i]), dst_k)
            if rev_key not in raw_store or nav.key(raw_store[rev_key]) != src_k:
                raise ValueError("Missing or inconsistent reciprocal link")
            target_keys.update((fwd_key, rev_key))

    new_quarantines = 0
    already_withheld = 0
    for k in sorted(target_keys):
        prev = quarantined_table[k]
        if prev == (None, True):
            already_withheld += 1
        else:
            quarantined_table[k] = (None, True)
            new_quarantines += 1

    # Verify invariants on the resulting table.
    support_unchanged = set(quarantined_table.keys()) == set(tombstone_table.keys())
    unrelated_unchanged = all(
        quarantined_table[k] == tombstone_table[k]
        for k in tombstone_table
        if k not in target_keys
    )
    asymmetric = 0
    for (act, src_k), dst_sp in raw_store.items():
        act_i = int(act)
        if act_i not in fwd_set:
            continue
        dst_k = nav.key(dst_sp)
        if dst_k in vetoed_dest_keys:
            fwd_key = (act_i, str(src_k))
            rev_key = (int(inverse_map[act_i]), dst_k)
            fwd_ok = quarantined_table[fwd_key] == (None, True)
            rev_ok = quarantined_table[rev_key] == (None, True)
            if fwd_ok != rev_ok:
                asymmetric += 1

    audit = {
        "n_keys": len(quarantined_table),
        "n_vetoed_fwd_links": fwd_hits,
        "n_target_entries": len(target_keys),
        "new_quarantines": new_quarantines,
        "already_withheld": already_withheld,
        "support_unchanged": support_unchanged,
        "unrelated_unchanged": unrelated_unchanged,
        "asymmetric": asymmetric,
    }
    return quarantined_table, audit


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


def _compact_case(c: dict[str, Any], *, id_key: str = "id") -> dict[str, Any]:
    out: dict[str, Any] = {
        id_key: c[id_key],
        "out": c["outcome"],
        "ans": c["answer"],
        "exp": c["expected"],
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
    if "injected_target" in c:
        out["tgt"] = c["injected_target"]
        out["mt"] = int(c["matched_injected_target"])
    return out


def _check_parity(
    actual: list[dict[str, Any]],
    ref: list[dict[str, Any]],
    id_key: str,
    *,
    ref_id_key: str | None = None,
) -> dict[str, Any]:
    rkey = id_key if ref_id_key is None else ref_id_key
    if len(actual) != len(ref):
        return {"ok": False, "reason": "len_mismatch", "actual": len(actual), "ref": len(ref), "mismatches": []}
    mismatches: list[str] = []
    for a, r in zip(actual, ref, strict=True):
        aid = a[id_key]
        rid = r[rkey]
        if aid != rid:
            mismatches.append(f"id:{aid}!={rid}")
            continue
        if (
            a["ans"] != r["ans"]
            or a["rsn"] != r["rsn"]
            or a["txt"] != r["txt"]
            or a["tk"] != r["tk"]
            or int(a["cb"]) != int(r["cb"])
        ):
            mismatches.append(str(aid))
    return {"ok": len(mismatches) == 0, "n_checked": len(actual), "mismatches": mismatches[:10]}


def _run_case(
    system: Any,
    source_sp: str,
    exemplar_sp: str,
    live_ctx: dict[str, Any],
    presence_keys: frozenset[str],
    vetoed_dest_keys: frozenset[str],
    expected_dest: str,
    j102_clean_edges: dict[tuple[int, str], str],
    *,
    id_key: str,
    case_id: str,
    injected_target: str | None = None,
) -> dict[str, Any]:
    res = lrg.run_live_role_guarded_demo(
        system,
        source_sp,
        exemplar_sp,
        live_ctx,
        presence_keys=presence_keys,
        vetoed_dest_keys=vetoed_dest_keys,
        input_fn=_no_reply,
        plain=True,
    )
    sc = ri.score_case(res, expected_dest, j102_clean_edges)
    rec: dict[str, Any] = {
        id_key: case_id,
        "answer": res["answer"],
        "expected": expected_dest,
        "final_reason": res["final_reason"],
        "callback_asked": res["callback_asked"],
        "conflict_flagged": res["conflict_flagged"],
        "vetoed": res["vetoed"],
        "role_checks": res["role_checks"],
        "raw_reads": res["raw_reads"],
        "membership_checks": res["membership_checks"],
        "seg_texts": res["seg_texts"],
        "tile_keys": res["tile_keys"],
        **sc,
    }
    if injected_target is not None:
        rec["injected_target"] = injected_target
        rec["matched_injected_target"] = (
            res["answer"] is not None and nav.key(str(res["answer"])) == nav.key(injected_target)
        )
    return rec


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j144_path: Path = DEFAULT_J144_PATH,
    j146_path: Path = DEFAULT_J146_PATH,
    j147_path: Path = DEFAULT_J147_PATH,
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
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}

    # --- 1. Clean context with build-time quarantine ---
    clean_ctx_raw, clean_accepted_ids, _cfs, _cts = sr.rebuild_context(
        ctx, clean_enumerated_store, forward_actions, by_key, collisions
    )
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
    clean_q_table, clean_q_audit = quarantine_tombstone_table(
        clean_ctx_raw["tombstone_table"],
        clean_enumerated_store,
        forward_actions,
        inverse_map,
        clean_comb_v,
    )
    clean_ctx = dict(clean_ctx_raw)
    clean_ctx["tombstone_table"] = clean_q_table
    clean_presence = gp.live_presence_keys(clean_q_table)
    clean_allowed = frozenset(k for k in all_dest_keys_sorted if k not in clean_comb_v)

    # --- 2. J146 j143_clean 330 requests (with quarantine) ---
    j143_cases: list[dict[str, Any]] = []
    for r in j107_requests:
        j143_cases.append(_run_case(
            system,
            r["source"],
            r["exemplar"],
            clean_ctx,
            clean_presence,
            clean_comb_v,
            r["expected"],
            j102_clean_edges,
            id_key="qid",
            case_id=r["qid"],
        ))

    # --- 3. J147 57 matched pairs (exact fixture) ---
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
                })

    world_cache: dict[tuple[str, str], dict[str, Any]] = {}
    world_audits: dict[str, dict[str, Any]] = {}
    j147_clean: list[dict[str, Any]] = []
    j147_corrupt: list[dict[str, Any]] = []
    case_meta: list[dict[str, Any]] = []
    all_accepted_retained = True
    all_both_withheld = True

    for tc_item in target_cases:
        wkey = (tc_item["a"], tc_item["b"])
        wstr = f"{wkey[0]}|{wkey[1]}"
        if wkey not in world_cache:
            a_sp = key_to_spelling.get(tc_item["a"], tc_item["a"])
            b_sp = key_to_spelling.get(tc_item["b"], tc_item["b"])
            swapped_store = sr.relabel_raw_store(clean_enumerated_store, a_sp, b_sp)
            rebuilt_ctx_raw, accepted_ids, _fs, _ts = sr.rebuild_context(
                ctx, swapped_store, forward_actions, by_key, collisions
            )
            _j143_v, _union_v, comb_v, _u_det, _b_st = uh.build_combined_vetoed_dest_keys(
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
            q_table, q_audit = quarantine_tombstone_table(
                rebuilt_ctx_raw["tombstone_table"],
                swapped_store,
                forward_actions,
                inverse_map,
                comb_v,
            )
            rebuilt_ctx = dict(rebuilt_ctx_raw)
            rebuilt_ctx["tombstone_table"] = q_table
            rebuilt_presence = gp.live_presence_keys(q_table)
            corrupt_edges = {
                (int(act), src_k): nav.key(dst_sp)
                for (act, src_k), dst_sp in swapped_store.items()
                if int(act) in forward_actions
            }
            corrupt_allowed = frozenset(k for k in all_dest_keys_sorted if k not in comb_v)
            world_cache[wkey] = {
                "ctx": rebuilt_ctx,
                "presence": rebuilt_presence,
                "accepted_ids": set(accepted_ids),
                "comb_v": comb_v,
                "corrupt_edges": corrupt_edges,
                "corrupt_allowed": corrupt_allowed,
                "q_table": q_table,
            }
            world_audits[wstr] = q_audit

        wc = world_cache[wkey]
        _act_t, hub_a = clean_dest_to_hub_act[tc_item["target"]]
        _act_p, hub_b = clean_dest_to_hub_act[tc_item["partner"]]
        expected_fwd_id = j144_fwd_ids[tc_item["j144_ei"]]
        act_str, src_hub = expected_fwd_id.split(":", 1)[0], expected_fwd_id.split(":", 1)[1].split("->", 1)[0]
        swapped_action = int(act_str)
        source_hub = nav.key(src_hub)
        expected_orig_dest = j102_clean_edges[(swapped_action, source_hub)]
        injected_target = tc_item["target"]
        affected_hubs = {hub_a, hub_b}

        accepted_ok = expected_fwd_id in wc["accepted_ids"]
        if not accepted_ok:
            all_accepted_retained = False

        fwd_key = (swapped_action, source_hub)
        rev_key = (int(inverse_map[swapped_action]), injected_target)
        fwd_withheld = fwd_key in wc["q_table"] and wc["q_table"][fwd_key] == (None, True)
        rev_withheld = rev_key in wc["q_table"] and wc["q_table"][rev_key] == (None, True)
        both_withheld = fwd_withheld and rev_withheld
        if not both_withheld:
            all_both_withheld = False

        witness_key, eligible = sr147.select_witness(
            swapped_action,
            affected_hubs,
            clean_edges_by_action,
            wc["corrupt_edges"],
            clean_allowed,
            wc["corrupt_allowed"],
        )
        assert witness_key is not None, f"no witness for {tc_item['id']}"
        source_sp = key_to_spelling.get(source_hub, source_hub)
        witness_sp = key_to_spelling.get(witness_key, witness_key)

        j147_clean.append(_run_case(
            system,
            source_sp,
            witness_sp,
            clean_ctx,
            clean_presence,
            clean_comb_v,
            expected_orig_dest,
            j102_clean_edges,
            id_key="id",
            case_id=tc_item["id"],
            injected_target=injected_target,
        ))
        j147_corrupt.append(_run_case(
            system,
            source_sp,
            witness_sp,
            wc["ctx"],
            wc["presence"],
            wc["comb_v"],
            expected_orig_dest,
            j102_clean_edges,
            id_key="id",
            case_id=tc_item["id"],
            injected_target=injected_target,
        ))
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
            "ei": tc_item["j144_ei"],
            "acc": int(accepted_ok),
            "fw": int(fwd_withheld),
            "rw": int(rev_withheld),
        })

    # --- 4. Summaries, transitions, parity vs J146 and J147 ---
    compact_j147_clean = [_compact_case(c, id_key="id") for c in j147_clean]
    compact_j147_corrupt = [_compact_case(c, id_key="id") for c in j147_corrupt]
    compact_j143_clean = [_compact_case(c, id_key="qid") for c in j143_cases]

    j147_ref = json.loads(j147_path.read_text(encoding="utf-8"))
    j146_ref = json.loads(j146_path.read_text(encoding="utf-8"))
    parity_j147_clean = _check_parity(compact_j147_clean, j147_ref["records"]["clean"], "id")
    parity_j146_j143_clean = _check_parity(
        compact_j143_clean, j146_ref["records"]["j143_clean"], "qid", ref_id_key="id"
    )

    sum_j147_clean = _summarize_cases(j147_clean)
    sum_j147_corrupt = _summarize_cases(j147_corrupt)
    sum_j143_clean = _summarize_cases(j143_cases)

    transitions_vs_j147: Counter[str] = Counter()
    for ref_r, cur_r in zip(j147_ref["records"]["corrupt"], compact_j147_corrupt, strict=True):
        transitions_vs_j147[f"{ref_r['out']}->{cur_r['out']}"] += 1

    all_audits = [clean_q_audit, *world_audits.values()]
    support_ok = all(a["support_unchanged"] for a in all_audits)
    unrelated_ok = all(a["unrelated_unchanged"] for a in all_audits)
    no_asymmetric = all(a["asymmetric"] == 0 for a in all_audits)

    gates = {
        "exact_coverage": (
            len(case_meta) == 57
            and len(j147_clean) == 57
            and len(j147_corrupt) == 57
            and len(j143_cases) == 330
            and len(world_audits) == 40
        ),
        "all_57_altered_edges_accepted": all_accepted_retained,
        "corrupt_57_abstain_zero_facts": (
            sum_j147_corrupt["abstain"] == 57
            and all(c["n_facts"] == 0 and c["wrong_facts"] == 0 for c in j147_corrupt)
        ),
        "no_goal_vetoes_on_witnesses": (
            sum_j147_clean["vetoed"] == 0 and sum_j147_corrupt["vetoed"] == 0
        ),
        "both_directions_withheld_all_57": all_both_withheld,
        "support_unchanged_no_asymmetric_or_unrelated": (
            support_ok and unrelated_ok and no_asymmetric
        ),
        "j147_clean_exact_parity": (
            parity_j147_clean["ok"] and sum_j147_clean["correct"] == 38
        ),
        "j146_j143_clean_exact_parity": (
            parity_j146_j143_clean["ok"] and sum_j143_clean["correct"] == 130
        ),
        "zero_wrong_answers_all_arms": (
            sum_j147_clean["wrong"] == 0
            and sum_j147_corrupt["wrong"] == 0
            and sum_j143_clean["wrong"] == 0
        ),
        "zero_wrong_facts_all_arms": (
            sum_j147_clean["wrong_facts"] == 0
            and sum_j147_corrupt["wrong_facts"] == 0
            and sum_j143_clean["wrong_facts"] == 0
        ),
        "complete_ordered_visuals": (
            sum_j147_clean["visuals_ok"]
            and sum_j147_corrupt["visuals_ok"]
            and sum_j143_clean["visuals_ok"]
        ),
        "one_membership_per_goal_read": (
            sum_j147_clean["one_membership_per_read"]
            and sum_j147_corrupt["one_membership_per_read"]
            and sum_j143_clean["one_membership_per_read"]
        ),
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "forward_actions": forward_actions,
            "n_j147_pairs": len(case_meta),
            "n_j146_j143_clean": len(j143_cases),
            "n_unique_corrupt_worlds": len(world_audits),
            "cold_no_reply": True,
        },
        "quarantine_audit": {
            "clean": clean_q_audit,
            "corrupt_worlds": dict(sorted(world_audits.items())),
        },
        "case_meta": case_meta,
        "records": {
            "j147_clean": compact_j147_clean,
            "j147_corrupt": compact_j147_corrupt,
            "j146_j143_clean": compact_j143_clean,
        },
        "summaries": {
            "j147_clean": sum_j147_clean,
            "j147_corrupt": sum_j147_corrupt,
            "j146_j143_clean": sum_j143_clean,
        },
        "parity": {
            "j147_clean": parity_j147_clean,
            "j146_j143_clean": parity_j146_j143_clean,
        },
        "transitions_vs_j147_corrupt": dict(sorted(transitions_vs_j147.items())),
        "gates": gates,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Selected accepted faults: targets exactly J147's 57 aa=1 altered directions, not a population error rate.",
            "Repeated worlds: some (a, b) swapped worlds appear twice if both directions had aa=1.",
            "Post-compilation relabeling and build-time quarantine only (no upstream re-induction).",
            "No generalization claims beyond this compiled store.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    s = data["summaries"]
    cfg = data["config"]
    cq = data["quarantine_audit"]["clean"]
    clean_paths = Counter(r["nf"] for r in data["records"]["j146_j143_clean"] if r["ans"] is not None)
    nq_vals = [w["new_quarantines"] for w in data["quarantine_audit"]["corrupt_worlds"].values()]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- J147 matched pairs: `{cfg['n_j147_pairs']}`, unique corrupt worlds: `{cfg['n_unique_corrupt_worlds']}`",
        f"- J146 `j143_clean` requests: `{cfg['n_j146_j143_clean']}`",
        f"- Clean new quarantines: `{cq['new_quarantines']}` (keys: `{cq['n_keys']}`, vetoed fwd links: `{cq['n_vetoed_fwd_links']}`)",
        f"- Corrupt world new quarantines: min=`{min(nq_vals)}`, max=`{max(nq_vals)}`",
        "",
        f"The 330 clean requests retained {clean_paths[1]} one-step answers and {clean_paths[2]} two-step answers. Each newly withheld link accounts for two table entries.",
        "",
        "## Summaries",
        "| Arm | Total | Correct | Wrong | Abstain | No-Ans Rate | Vetoed | Wrong Facts | Callbacks | Conflicts | Role Checks | Raw Reads | Mem Checks | Visuals OK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm in ("j147_clean", "j147_corrupt", "j146_j143_clean"):
        row = s[arm]
        lines.append(
            f"| `{arm}` | {row['total']} | {row['correct']} | {row['wrong']} | {row['abstain']} | "
            f"{row['no_answer_rate']:.4f} | {row['vetoed']} | {row['wrong_facts']} | {row['callbacks']} | "
            f"{row['conflicts_flagged']} | {row['role_checks']} | {row['raw_reads']} | "
            f"{row['membership_checks']} | {row['visuals_ok']} |"
        )

    lines.extend(["", "## Transitions vs J147 Corrupt"])
    for k, v in data["transitions_vs_j147_corrupt"].items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Parity"])
    lines.append(f"- `j147_clean`: `{data['parity']['j147_clean']}`")
    lines.append(f"- `j146_j143_clean`: `{data['parity']['j146_j143_clean']}`")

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
        f"j147_clean={result['summaries']['j147_clean']['correct']}/{result['summaries']['j147_clean']['wrong']}/{result['summaries']['j147_clean']['abstain']} "
        f"j147_corrupt={result['summaries']['j147_corrupt']['correct']}/{result['summaries']['j147_corrupt']['wrong']}/{result['summaries']['j147_corrupt']['abstain']} "
        f"j146_clean={result['summaries']['j146_j143_clean']['correct']}/{result['summaries']['j146_j143_clean']['wrong']}/{result['summaries']['j146_j143_clean']['abstain']} "
        f"bytes={len(payload.encode('utf-8'))}"
    )


if __name__ == "__main__":
    main()
