"""J149-quarantine-impact: Measure collateral changes of J148 build-time quarantine.

Runs all 330 J107 requests in a fresh clean store and in EACH of the 40 distinct
J148 corrupt worlds (13,200 corrupt evaluations), rebuilding every world from
current raw data with J148's exact build-time quarantine and live policy.

Scorer-only partitioning marks a request as `touched` if its source OR exemplar
belongs to any atlas triple containing either swapped destination (`nav.key`).
All other requests are `unrelated`.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.quarantine_impact \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments import fact_quarantine as fq
from experiments import goal_presence as gp
from experiments import goal_role_veto as rv
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J149-quarantine-impact"
DEFAULT_ATLAS_PATH = REPO_ROOT / "notes" / "results" / "atlas-facts.json"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J144_PATH = REPO_ROOT / "notes" / "results" / "role-sweep.json"
DEFAULT_J148_PATH = REPO_ROOT / "notes" / "results" / "fact-quarantine.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "quarantine-impact.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "quarantine-impact.md"
JSON_SIZE_LIMIT = 900_000

_OUT_CHAR = {"correct": "c", "wrong": "w", "abstain": "a"}


def touched_entity_keys(triples: list[list[str]], a_key: str, b_key: str) -> frozenset[str]:
    """Return normalized keys of all entities in any atlas triple containing a_key or b_key."""
    targets = {nav.key(a_key), nav.key(b_key)}
    touched: set[str] = set()
    for triple in triples:
        norm = [nav.key(x) for x in triple]
        if any(k in targets for k in norm):
            touched.update(norm)
    return frozenset(touched)


def is_request_touched(source: str, exemplar: str, touched_keys: frozenset[str]) -> bool:
    """True iff source OR exemplar is in touched_keys."""
    return nav.key(source) in touched_keys or nav.key(exemplar) in touched_keys


def responses_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Exact response parity on answer, reason, texts, tile IDs, and callback count."""
    return (
        a["ans"] == b["ans"]
        and a["rsn"] == b["rsn"]
        and a["txt"] == b["txt"]
        and a["tk"] == b["tk"]
        and int(a["cb"]) == int(b["cb"])
    )


def _empty_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "correct": 0,
        "wrong": 0,
        "abstain": 0,
        "changed": 0,
        "lost_1hop": 0,
        "lost_2hop": 0,
        "gained_1hop": 0,
        "gained_2hop": 0,
        "wrong_facts": 0,
        "callbacks": 0,
        "conflicts_flagged": 0,
        "vetoed": 0,
        "role_checks": 0,
        "raw_reads": 0,
        "membership_checks": 0,
        "visuals_ok": True,
        "one_membership_per_read": True,
        "transitions": Counter(),
    }


def _add_to_bucket(
    bucket: dict[str, Any],
    clean_c: dict[str, Any],
    cur_c: dict[str, Any],
    changed: bool,
) -> None:
    bucket["total"] += 1
    bucket[cur_c["out"]] += 1
    if changed:
        bucket["changed"] += 1
    if clean_c["out"] == "correct" and cur_c["out"] != "correct":
        if clean_c["nf"] == 1:
            bucket["lost_1hop"] += 1
        elif clean_c["nf"] == 2:
            bucket["lost_2hop"] += 1
    if clean_c["out"] != "correct" and cur_c["out"] == "correct":
        if cur_c["nf"] == 1:
            bucket["gained_1hop"] += 1
        elif cur_c["nf"] == 2:
            bucket["gained_2hop"] += 1
    bucket["wrong_facts"] += int(cur_c["wf"])
    bucket["callbacks"] += int(cur_c["cb"])
    bucket["conflicts_flagged"] += int(cur_c["cf"])
    bucket["vetoed"] += int(cur_c["v"])
    bucket["role_checks"] += int(cur_c["rc"])
    bucket["raw_reads"] += int(cur_c["rr"])
    bucket["membership_checks"] += int(cur_c["mc"])
    if not int(cur_c["vo"]):
        bucket["visuals_ok"] = False
    if int(cur_c["mc"]) != int(cur_c["rr"]):
        bucket["one_membership_per_read"] = False
    bucket["transitions"][f"{clean_c['out']}->{cur_c['out']}"] += 1


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    out = dict(bucket)
    out["transitions"] = dict(sorted(bucket["transitions"].items()))
    return out


def _merge_buckets(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k in (
        "total",
        "correct",
        "wrong",
        "abstain",
        "changed",
        "lost_1hop",
        "lost_2hop",
        "gained_1hop",
        "gained_2hop",
        "wrong_facts",
        "callbacks",
        "conflicts_flagged",
        "vetoed",
        "role_checks",
        "raw_reads",
        "membership_checks",
    ):
        dst[k] += src[k]
    dst["visuals_ok"] = dst["visuals_ok"] and src["visuals_ok"]
    dst["one_membership_per_read"] = dst["one_membership_per_read"] and src["one_membership_per_read"]
    dst["transitions"].update(src["transitions"])


def _extract_distinct_worlds(j144_ref: dict[str, Any]) -> list[tuple[str, str]]:
    worlds: set[tuple[str, str]] = set()
    for w in j144_ref["worlds"]:
        for side in ("da", "db"):
            if int(w[side]["aa"]) == 1:
                worlds.add((str(w["a"]), str(w["b"])))
    return sorted(worlds)


def run_experiment(
    data_root: Path,
    *,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j144_path: Path = DEFAULT_J144_PATH,
    j148_path: Path = DEFAULT_J148_PATH,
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

    # Scorer-only clean J102 edges and atlas triples (never passed to policy).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk
    atlas_triples: list[list[str]] = json.loads(atlas_path.read_text(encoding="utf-8"))

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}

    # --- 1. Fresh clean context with J148 build-time quarantine ---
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
    clean_q_table, clean_q_audit = fq.quarantine_tombstone_table(
        clean_ctx_raw["tombstone_table"],
        clean_enumerated_store,
        forward_actions,
        inverse_map,
        clean_comb_v,
    )
    clean_ctx = dict(clean_ctx_raw)
    clean_ctx["tombstone_table"] = clean_q_table
    clean_presence = gp.live_presence_keys(clean_q_table)

    clean_cases_raw = [
        fq._run_case(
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
        )
        for r in j107_requests
    ]
    clean_compact = [fq._compact_case(c, id_key="qid") for c in clean_cases_raw]
    clean_summary = fq._summarize_cases(clean_cases_raw)
    clean_out_mask = "".join(_OUT_CHAR[c["out"]] for c in clean_compact)
    clean_hops = [int(c["nf"]) if c["out"] == "correct" else 0 for c in clean_compact]

    j148_ref = json.loads(j148_path.read_text(encoding="utf-8"))
    clean_parity = fq._check_parity(clean_compact, j148_ref["records"]["j146_j143_clean"], "qid")

    # --- 2. All 330 requests in each of the 40 distinct J148 corrupt worlds ---
    j144_ref = json.loads(j144_path.read_text(encoding="utf-8"))
    distinct_worlds = _extract_distinct_worlds(j144_ref)
    assert len(distinct_worlds) == len(set(distinct_worlds))

    agg_touched = _empty_bucket()
    agg_unrelated = _empty_bucket()
    world_results: dict[str, dict[str, Any]] = {}

    for a_key, b_key in distinct_worlds:
        wstr = f"{a_key}|{b_key}"
        a_sp = key_to_spelling.get(a_key, a_key)
        b_sp = key_to_spelling.get(b_key, b_key)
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
        q_table, q_audit = fq.quarantine_tombstone_table(
            rebuilt_ctx_raw["tombstone_table"],
            swapped_store,
            forward_actions,
            inverse_map,
            comb_v,
        )
        rebuilt_ctx = dict(rebuilt_ctx_raw)
        rebuilt_ctx["tombstone_table"] = q_table
        rebuilt_presence = gp.live_presence_keys(q_table)

        t_keys = touched_entity_keys(atlas_triples, a_key, b_key)
        wt = _empty_bucket()
        wu = _empty_bucket()
        t_chars: list[str] = []
        chg_chars: list[str] = []
        out_chars: list[str] = []
        diff_indices: list[int] = []
        overrides: list[dict[str, Any]] = []

        for idx, (r, cc) in enumerate(zip(j107_requests, clean_compact, strict=True)):
            cur_raw = fq._run_case(
                system,
                r["source"],
                r["exemplar"],
                rebuilt_ctx,
                rebuilt_presence,
                comb_v,
                r["expected"],
                j102_clean_edges,
                id_key="qid",
                case_id=r["qid"],
            )
            cur = fq._compact_case(cur_raw, id_key="qid")
            touched = is_request_touched(r["source"], r["exemplar"], t_keys)
            changed = not responses_equal(cc, cur)
            t_chars.append("1" if touched else "0")
            chg_chars.append("1" if changed else "0")
            out_chars.append(_OUT_CHAR[cur["out"]])
            _add_to_bucket(wt if touched else wu, cc, cur, changed)
            if changed:
                diff_indices.append(idx)
            if cur != cc:
                ov = {"i": idx}
                ov.update(cur)
                overrides.append(ov)

        _merge_buckets(agg_touched, wt)
        _merge_buckets(agg_unrelated, wu)
        world_results[wstr] = {
            "audit": q_audit,
            "touched_mask": "".join(t_chars),
            "changed_mask": "".join(chg_chars),
            "out_mask": "".join(out_chars),
            "touched": _finalize_bucket(wt),
            "unrelated": _finalize_bucket(wu),
            "diff_indices": diff_indices,
            "overrides": overrides,
        }

    touched_final = _finalize_bucket(agg_touched)
    unrelated_final = _finalize_bucket(agg_unrelated)
    n_worlds = len(world_results)
    n_reqs = len(j107_requests)
    total_corrupt = sum(w["touched"]["total"] + w["unrelated"]["total"] for w in world_results.values())

    all_audits = [clean_q_audit, *(w["audit"] for w in world_results.values())]
    gates = {
        "complete_distinct_coverage": (
            n_reqs == 330
            and n_worlds == 40
            and total_corrupt == 13200
            and set(world_results.keys()) == set(j148_ref["quarantine_audit"]["corrupt_worlds"].keys())
        ),
        "clean_parity_with_j148": (
            clean_parity["ok"] and clean_summary["correct"] == j148_ref["summaries"]["j146_j143_clean"]["correct"]
        ),
        "nonzero_unrelated_correct_per_world": all(
            w["unrelated"]["correct"] > 0 for w in world_results.values()
        ),
        "exact_unrelated_response_parity": (
            unrelated_final["changed"] == 0
            and all(w["unrelated"]["changed"] == 0 for w in world_results.values())
        ),
        "zero_wrong_answers_everywhere": (
            clean_summary["wrong"] == 0
            and touched_final["wrong"] == 0
            and unrelated_final["wrong"] == 0
        ),
        "zero_wrong_facts_everywhere": (
            clean_summary["wrong_facts"] == 0
            and touched_final["wrong_facts"] == 0
            and unrelated_final["wrong_facts"] == 0
        ),
        "ordered_visual_coverage": (
            clean_summary["visuals_ok"]
            and touched_final["visuals_ok"]
            and unrelated_final["visuals_ok"]
        ),
        "one_membership_per_goal_read": (
            clean_summary["one_membership_per_read"]
            and touched_final["one_membership_per_read"]
            and unrelated_final["one_membership_per_read"]
        ),
        "quarantine_support_invariants": all(
            a["support_unchanged"] and a["unrelated_unchanged"] and a["asymmetric"] == 0
            for a in all_audits
        ),
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "forward_actions": forward_actions,
            "n_requests": n_reqs,
            "n_worlds": n_worlds,
            "n_corrupt_evals": total_corrupt,
            "cold_no_reply": True,
        },
        "request_ids": [r["qid"] for r in j107_requests],
        "clean_records": clean_compact,
        "clean_out_mask": clean_out_mask,
        "clean_hops": clean_hops,
        "clean_audit": clean_q_audit,
        "clean_summary": clean_summary,
        "clean_parity": clean_parity,
        "aggregate": {
            "touched": touched_final,
            "unrelated": unrelated_final,
        },
        "worlds": dict(sorted(world_results.items())),
        "gates": gates,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Selected repeated faults: uses J148's 40 distinct corrupt worlds where at least one swapped direction had aa=1.",
            "Post-compilation relabeling and build-time quarantine only (no upstream re-induction).",
            "Compares damaged-store plus build-time quarantine against live clean; does not isolate quarantine causally from corruption alone (no unquarantined damaged control).",
            "No generalization claims beyond this compiled store.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    cfg = data["config"]
    cs = data["clean_summary"]
    at = data["aggregate"]["touched"]
    au = data["aggregate"]["unrelated"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Requests per world: `{cfg['n_requests']}`, distinct corrupt worlds: `{cfg['n_worlds']}`",
        f"- Total corrupt evaluations: `{cfg['n_corrupt_evals']}`",
        f"- Clean summary: correct=`{cs['correct']}`, wrong=`{cs['wrong']}`, abstain=`{cs['abstain']}`, wrong_facts=`{cs['wrong_facts']}`",
        "",
        "## Aggregate Impact (40 worlds x 330 requests = 13,200)",
        "| Partition | Total | Correct | Wrong | Abstain | Changed | Lost 1h | Lost 2h | Gained 1h | Gained 2h | Wrong Facts | Callbacks | Mem Checks | Raw Reads | Visuals OK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, b in (("touched", at), ("unrelated", au)):
        lines.append(
            f"| `{name}` | {b['total']} | {b['correct']} | {b['wrong']} | {b['abstain']} | "
            f"{b['changed']} | {b['lost_1hop']} | {b['lost_2hop']} | {b['gained_1hop']} | "
            f"{b['gained_2hop']} | {b['wrong_facts']} | {b['callbacks']} | {b['membership_checks']} | "
            f"{b['raw_reads']} | {b['visuals_ok']} |"
        )

    lines.extend(["", "## Transitions (clean -> corrupt)"])
    lines.append(f"- `touched`: `{at['transitions']}`")
    lines.append(f"- `unrelated`: `{au['transitions']}`")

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
    at = result["aggregate"]["touched"]
    au = result["aggregate"]["unrelated"]
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"worlds={result['config']['n_worlds']} evals={result['config']['n_corrupt_evals']} "
        f"touched_chg={at['changed']}/{at['total']} unrelated_chg={au['changed']}/{au['total']} "
        f"bytes={len(payload.encode('utf-8'))}"
    )


if __name__ == "__main__":
    main()
