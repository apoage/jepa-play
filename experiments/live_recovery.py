"""J153-live-recovery: Does restoring compiled links restore live responses?

Goal: R4. Measure paired live effects in every world with unrelated forward loss
under J151.

For all worlds where J151 forward bit falls from clean 1 to 0 at a hub outside
the swapped hubs (expect 111 distinct worlds):
- Run fresh live clean 330 J107 requests and all 330 requests in each selected
  world in BOTH:
  - J150 baseline (`role_pools`)
  - J152 intervention (`foreign_pools`)
- Same J146 combined veto, J148 build-time quarantine, and cold no-reply live
  J149 protocol in both arms.
- No labels, pristine comparisons, fault IDs, stored masks, gold, or qids in
  policy. Prior results are used only for fixture selection and scoring.
- Scorer-only J149 touched partition via source OR exemplar in swapped atlas
  triples; score steps vs J102.

Compact JSON uses INTERNED full compact rows (including instrumentation) and
sparse `[request_idx, pool_idx]` overrides vs clean (including metrics-only
changes).

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.live_recovery \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments import fact_quarantine as fq
from experiments import foreign_pools as fp
from experiments import goal_presence as gp
from experiments import goal_role_veto as rv
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import pool_sweep as ps
from experiments import quarantine_impact as qi
from experiments import role_pools as rp
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J153-live-recovery"
DEFAULT_ATLAS_PATH = qi.DEFAULT_ATLAS_PATH
DEFAULT_J102_PATH = qi.DEFAULT_J102_PATH
DEFAULT_J107_PATH = qi.DEFAULT_J107_PATH
DEFAULT_J148_PATH = qi.DEFAULT_J148_PATH
DEFAULT_J151_PATH = ps.DEFAULT_JSON_OUT
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "live-recovery.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "live-recovery.md"
JSON_SIZE_LIMIT = 900_000


def select_j151_unrelated_fwd_loss_worlds(j151_data: dict[str, Any]) -> list[tuple[str, str]]:
    """Select all distinct worlds where J151 forward bit drops 1->0 at an unrelated hub."""
    clean_fwd = j151_data["clean"]["fwd_mask"]
    pool_a = j151_data["pool_a"]
    pool_b = j151_data["pool_b"]
    link_hubs: list[str] = []
    link_dests: list[str] = []
    for eid in j151_data["orig_fwd_links"]:
        _act, rest = eid.split(":", 1)
        hub_k, dest_k = rest.split("->", 1)
        link_hubs.append(hub_k)
        link_dests.append(dest_k)
    dest_to_hub = dict(zip(link_dests, link_hubs, strict=True))

    selected: set[tuple[str, str]] = set()
    for w in j151_data["worlds"]:
        a_key = str(pool_a[int(w["a"])])
        b_key = str(pool_b[int(w["b"])])
        swapped_hubs = {dest_to_hub[a_key], dest_to_hub[b_key]}
        fwd_mask = w["f"]
        has_loss = False
        for i, hub_k in enumerate(link_hubs):
            if hub_k not in swapped_hubs and clean_fwd[i] == "1" and fwd_mask[i] == "0":
                has_loss = True
                break
        if has_loss:
            selected.add((a_key, b_key))
    return sorted(selected)


def _empty_paired_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "base_correct": 0,
        "base_wrong": 0,
        "base_abstain": 0,
        "base_changed": 0,
        "base_wrong_facts": 0,
        "base_visuals_ok": True,
        "base_one_mc": True,
        "base_lost_1hop": 0,
        "base_lost_2hop": 0,
        "intv_correct": 0,
        "intv_wrong": 0,
        "intv_abstain": 0,
        "intv_changed": 0,
        "intv_wrong_facts": 0,
        "intv_visuals_ok": True,
        "intv_one_mc": True,
        "intv_lost_1hop": 0,
        "intv_lost_2hop": 0,
        "arm_diff": 0,
        "restored_1hop": 0,
        "restored_2hop": 0,
        "still_lost_1hop": 0,
        "still_lost_2hop": 0,
        "new_lost_1hop": 0,
        "new_lost_2hop": 0,
        "base_trans": Counter(),
        "intv_trans": Counter(),
        "paired_trans": Counter(),
    }


def _add_paired(
    b: dict[str, Any],
    clean_c: dict[str, Any],
    base_c: dict[str, Any],
    intv_c: dict[str, Any],
) -> None:
    b["total"] += 1
    b[f"base_{base_c['out']}"] += 1
    b[f"intv_{intv_c['out']}"] += 1
    b["base_wrong_facts"] += int(base_c["wf"])
    b["intv_wrong_facts"] += int(intv_c["wf"])
    if not int(base_c["vo"]):
        b["base_visuals_ok"] = False
    if not int(intv_c["vo"]):
        b["intv_visuals_ok"] = False
    if int(base_c["mc"]) != int(base_c["rr"]):
        b["base_one_mc"] = False
    if int(intv_c["mc"]) != int(intv_c["rr"]):
        b["intv_one_mc"] = False

    b_chg = not qi.responses_equal(clean_c, base_c)
    i_chg = not qi.responses_equal(clean_c, intv_c)
    a_diff = not qi.responses_equal(base_c, intv_c)
    if b_chg:
        b["base_changed"] += 1
    if i_chg:
        b["intv_changed"] += 1
    if a_diff:
        b["arm_diff"] += 1

    c_ok = clean_c["out"] == "correct"
    b_ok = base_c["out"] == "correct"
    i_ok = intv_c["out"] == "correct"
    nf = int(clean_c["nf"])
    if c_ok and not b_ok:
        if nf == 1:
            b["base_lost_1hop"] += 1
        elif nf == 2:
            b["base_lost_2hop"] += 1
    if c_ok and not i_ok:
        if nf == 1:
            b["intv_lost_1hop"] += 1
        elif nf == 2:
            b["intv_lost_2hop"] += 1
    if c_ok and not b_ok and i_ok:
        if nf == 1:
            b["restored_1hop"] += 1
        elif nf == 2:
            b["restored_2hop"] += 1
    elif c_ok and not b_ok and not i_ok:
        if nf == 1:
            b["still_lost_1hop"] += 1
        elif nf == 2:
            b["still_lost_2hop"] += 1
    elif c_ok and b_ok and not i_ok:
        if nf == 1:
            b["new_lost_1hop"] += 1
        elif nf == 2:
            b["new_lost_2hop"] += 1

    b["base_trans"][f"{clean_c['out']}->{base_c['out']}"] += 1
    b["intv_trans"][f"{clean_c['out']}->{intv_c['out']}"] += 1
    b["paired_trans"][f"{clean_c['out']}:{base_c['out']}->{intv_c['out']}"] += 1


def _finalize_paired(b: dict[str, Any]) -> dict[str, Any]:
    out = dict(b)
    out["base_trans"] = dict(sorted(b["base_trans"].items()))
    out["intv_trans"] = dict(sorted(b["intv_trans"].items()))
    out["paired_trans"] = dict(sorted(b["paired_trans"].items()))
    return out


class _RecordInterner:
    """Interns full compact records (including instrumentation) by integer ID."""

    def __init__(self) -> None:
        self._key_to_id: dict[str, int] = {}
        self.pool: list[dict[str, Any]] = []

    def intern(self, rec: dict[str, Any]) -> int:
        key = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        idx = self._key_to_id.get(key)
        if idx is None:
            idx = len(self.pool)
            self._key_to_id[key] = idx
            self.pool.append(rec)
        return idx


def _eval_arm(
    system: Any,
    j107_requests: list[dict[str, Any]],
    ctx: dict[str, Any],
    presence: frozenset[str],
    comb_v: frozenset[str],
    j102_clean_edges: dict[tuple[int, str], str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_cases = [
        fq._run_case(
            system,
            r["source"],
            r["exemplar"],
            ctx,
            presence,
            comb_v,
            r["expected"],
            j102_clean_edges,
            id_key="qid",
            case_id=r["qid"],
        )
        for r in j107_requests
    ]
    compact = [fq._compact_case(c, id_key="qid") for c in raw_cases]
    summary = fq._summarize_cases(raw_cases)
    return compact, summary


def run_experiment(
    data_root: Path,
    *,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j148_path: Path = DEFAULT_J148_PATH,
    j151_path: Path = DEFAULT_J151_PATH,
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

    # Scorer-only references (never passed to policy).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk
    atlas_triples: list[list[str]] = json.loads(atlas_path.read_text(encoding="utf-8"))
    j148_ref = json.loads(j148_path.read_text(encoding="utf-8"))
    j151_ref = json.loads(j151_path.read_text(encoding="utf-8"))

    selected_worlds = select_j151_unrelated_fwd_loss_worlds(j151_ref)
    assert len(selected_worlds) == len(set(selected_worlds))

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}
    interner = _RecordInterner()

    def _build_arm(
        store: dict[tuple[int, str], str],
        use_foreign: bool,
    ) -> tuple[dict[str, Any], frozenset[str], frozenset[str]]:
        if use_foreign:
            ctx_raw, accepted_ids, _pa, _ts = fp.rebuild_context_with_foreign_pools(
                ctx,
                store,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
                nearest_cache=nearest_cache,
            )
        else:
            ctx_raw, accepted_ids, _pa, _ts = rp.rebuild_context_with_role_pools(
                ctx,
                store,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
            )
        _j143, _union, comb_v, _ud, _bs = uh.build_combined_vetoed_dest_keys(
            store,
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
        q_table, _q_audit = fq.quarantine_tombstone_table(
            ctx_raw["tombstone_table"],
            store,
            forward_actions,
            inverse_map,
            comb_v,
        )
        rebuilt = dict(ctx_raw)
        rebuilt["tombstone_table"] = q_table
        presence = gp.live_presence_keys(q_table)
        return rebuilt, presence, comb_v

    # --- 1. Fresh live clean in BOTH arms ---
    bc_ctx, bc_pres, bc_v = _build_arm(clean_enumerated_store, use_foreign=False)
    base_clean_recs, base_clean_sum = _eval_arm(
        system, j107_requests, bc_ctx, bc_pres, bc_v, j102_clean_edges
    )
    ic_ctx, ic_pres, ic_v = _build_arm(clean_enumerated_store, use_foreign=True)
    intv_clean_recs, intv_clean_sum = _eval_arm(
        system, j107_requests, ic_ctx, ic_pres, ic_v, j102_clean_edges
    )

    j148_clean = j148_ref["records"]["j146_j143_clean"]
    base_clean_parity = fq._check_parity(base_clean_recs, j148_clean, "qid")
    intv_clean_parity = fq._check_parity(intv_clean_recs, j148_clean, "qid")

    base_clean_ids = [interner.intern(r) for r in base_clean_recs]
    intv_clean_ids = [interner.intern(r) for r in intv_clean_recs]

    # --- 2. Paired evaluation across all selected worlds ---
    agg_touched = _empty_paired_bucket()
    agg_unrelated = _empty_paired_bucket()
    world_results: dict[str, dict[str, Any]] = {}

    for a_key, b_key in selected_worlds:
        wstr = f"{a_key}|{b_key}"
        a_sp = key_to_spelling.get(a_key, a_key)
        b_sp = key_to_spelling.get(b_key, b_key)
        swapped_store = sr.relabel_raw_store(clean_enumerated_store, a_sp, b_sp)

        b_ctx, b_pres, b_v = _build_arm(swapped_store, use_foreign=False)
        base_recs, _ = _eval_arm(system, j107_requests, b_ctx, b_pres, b_v, j102_clean_edges)

        i_ctx, i_pres, i_v = _build_arm(swapped_store, use_foreign=True)
        intv_recs, _ = _eval_arm(system, j107_requests, i_ctx, i_pres, i_v, j102_clean_edges)

        t_keys = qi.touched_entity_keys(atlas_triples, a_key, b_key)
        t_chars: list[str] = []
        base_ov: list[list[int]] = []
        intv_ov: list[list[int]] = []

        for idx, (r, bc, ic, br, ir) in enumerate(
            zip(j107_requests, base_clean_recs, intv_clean_recs, base_recs, intv_recs, strict=True)
        ):
            touched = qi.is_request_touched(r["source"], r["exemplar"], t_keys)
            t_chars.append("1" if touched else "0")
            _add_paired(agg_touched if touched else agg_unrelated, bc, br, ir)
            if br != bc:
                base_ov.append([idx, interner.intern(br)])
            if ir != ic:
                intv_ov.append([idx, interner.intern(ir)])

        world_results[wstr] = {
            "tm": "".join(t_chars),
            "bo": base_ov,
            "io": intv_ov,
        }

    t_final = _finalize_paired(agg_touched)
    u_final = _finalize_paired(agg_unrelated)
    n_reqs = len(j107_requests)
    n_worlds = len(world_results)
    total_evals_per_arm = n_worlds * n_reqs

    gates = {
        "complete_distinct_coverage": (
            n_reqs == 330
            and n_worlds == 111
            and total_evals_per_arm == 36630
            and (t_final["total"] + u_final["total"]) == total_evals_per_arm
        ),
        "both_clean_arms_equal_j148": (
            base_clean_parity["ok"]
            and intv_clean_parity["ok"]
            and base_clean_sum["correct"] == j148_ref["summaries"]["j146_j143_clean"]["correct"]
            and intv_clean_sum["correct"] == j148_ref["summaries"]["j146_j143_clean"]["correct"]
        ),
        "baseline_unrelated_correct_to_abstain_gt0": (
            u_final["base_trans"].get("correct->abstain", 0) >= 1
        ),
        "j152_unrelated_matches_clean": u_final["intv_changed"] == 0,
        "touched_unchanged_between_arms": t_final["arm_diff"] == 0,
        "zero_wrong_answers_everywhere": (
            base_clean_sum["wrong"] == 0
            and intv_clean_sum["wrong"] == 0
            and t_final["base_wrong"] == 0
            and t_final["intv_wrong"] == 0
            and u_final["base_wrong"] == 0
            and u_final["intv_wrong"] == 0
        ),
        "zero_wrong_facts_everywhere": (
            base_clean_sum["wrong_facts"] == 0
            and intv_clean_sum["wrong_facts"] == 0
            and t_final["base_wrong_facts"] == 0
            and t_final["intv_wrong_facts"] == 0
            and u_final["base_wrong_facts"] == 0
            and u_final["intv_wrong_facts"] == 0
        ),
        "ordered_visual_coverage": (
            base_clean_sum["visuals_ok"]
            and intv_clean_sum["visuals_ok"]
            and t_final["base_visuals_ok"]
            and t_final["intv_visuals_ok"]
            and u_final["base_visuals_ok"]
            and u_final["intv_visuals_ok"]
        ),
        "one_membership_per_goal_read": (
            base_clean_sum["one_membership_per_read"]
            and intv_clean_sum["one_membership_per_read"]
            and t_final["base_one_mc"]
            and t_final["intv_one_mc"]
            and u_final["base_one_mc"]
            and u_final["intv_one_mc"]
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
            "n_evals_per_arm": total_evals_per_arm,
            "cold_no_reply": True,
        },
        "request_ids": [r["qid"] for r in j107_requests],
        "record_pool": interner.pool,
        "base_clean_ids": base_clean_ids,
        "intv_clean_ids": intv_clean_ids,
        "clean_summary": {
            "base": base_clean_sum,
            "intv": intv_clean_sum,
        },
        "clean_parity": {
            "base": base_clean_parity,
            "intv": intv_clean_parity,
        },
        "aggregate": {
            "touched": t_final,
            "unrelated": u_final,
        },
        "worlds": dict(sorted(world_results.items())),
        "gates": gates,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Post-compilation relabeling and build-time role-pool/foreign-pool + quarantine only.",
            "Selected repeated development faults (all 111 worlds with unrelated J151 forward loss).",
            "No generalization claims beyond this compiled store.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    cfg = data["config"]
    at = data["aggregate"]["touched"]
    au = data["aggregate"]["unrelated"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Requests per world: `{cfg['n_requests']}`, selected worlds: `{cfg['n_worlds']}`",
        f"- Evaluations per arm: `{cfg['n_evals_per_arm']}` (paired J150 baseline vs J152 intervention)",
        f"- Interned unique records: `{len(data['record_pool'])}`",
        "",
        "## Aggregate Paired Impact",
        "| Partition | Total | Base Chg | Intv Chg | Arm Diff | Base Lost 1h/2h | Intv Lost 1h/2h | Restored 1h/2h | Still Lost 1h/2h | New Lost 1h/2h | Base Wrong | Intv Wrong | Base WF | Intv WF |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, b in (("touched", at), ("unrelated", au)):
        lines.append(
            f"| `{name}` | {b['total']} | {b['base_changed']} | {b['intv_changed']} | {b['arm_diff']} | "
            f"{b['base_lost_1hop']}/{b['base_lost_2hop']} | {b['intv_lost_1hop']}/{b['intv_lost_2hop']} | "
            f"{b['restored_1hop']}/{b['restored_2hop']} | {b['still_lost_1hop']}/{b['still_lost_2hop']} | "
            f"{b['new_lost_1hop']}/{b['new_lost_2hop']} | "
            f"{b['base_wrong']} | {b['intv_wrong']} | {b['base_wrong_facts']} | {b['intv_wrong_facts']} |"
        )

    lines.extend(["", "## Transitions"])
    lines.append(f"- `touched` base: `{at['base_trans']}`")
    lines.append(f"- `touched` intv: `{at['intv_trans']}`")
    lines.append(f"- `unrelated` base: `{au['base_trans']}`")
    lines.append(f"- `unrelated` intv: `{au['intv_trans']}`")
    lines.append(f"- `unrelated` paired: `{au['paired_trans']}`")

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
    size = len(payload.encode("utf-8"))
    if size >= JSON_SIZE_LIMIT:
        raise ValueError(f"JSON size {size} exceeds limit {JSON_SIZE_LIMIT}")

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload, encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_md(result), encoding="utf-8")

    au = result["aggregate"]["unrelated"]
    at = result["aggregate"]["touched"]
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"worlds={result['config']['n_worlds']} evals_per_arm={result['config']['n_evals_per_arm']} "
        f"unrel_base_chg={au['base_changed']} unrel_intv_chg={au['intv_changed']} "
        f"touched_arm_diff={at['arm_diff']} "
        f"restored={au['restored_1hop']}/{au['restored_2hop']} "
        f"pool={len(result['record_pool'])} bytes={size}"
    )


if __name__ == "__main__":
    main()
