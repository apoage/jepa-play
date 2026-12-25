"""J154-access-split: Separate factual access and goal recognition on changed responses.

Goal: R4 mechanism. Is exactly one channel sufficient to explain each of J153's
549 response changes, including 45 touched?

Fixture: select all J153 world/request pairs where base vs intervention response
differs (answer, reason, texts, ordered tile keys, callbacks). Rebuild both
damaged contexts exactly as J153 per world, and run four cold live no-reply
calls per pair with the same raw lookup:
- BB: base facts+presence + base goal veto (control)
- II: intervention facts+presence + intervention goal veto (control)
- FI: intervention facts+presence + base goal veto (facts channel only)
- GI: base facts+presence + intervention goal veto (goal veto channel only)

Quarantine is never rebuilt with a hybrid veto. Prior results are used only for
fixtures and scoring. Score steps vs J102.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.access_split \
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
from experiments import live_recovery as lr
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import quarantine_impact as qi
from experiments import role_pools as rp
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J154-access-split"
DEFAULT_ATLAS_PATH = qi.DEFAULT_ATLAS_PATH
DEFAULT_J102_PATH = qi.DEFAULT_J102_PATH
DEFAULT_J107_PATH = qi.DEFAULT_J107_PATH
DEFAULT_J153_PATH = lr.DEFAULT_JSON_OUT
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "access-split.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "access-split.md"
JSON_SIZE_LIMIT = 900_000

PATTERNS = ("facts_only", "goal_only", "interaction")


def classify_access_pattern(
    bb: dict[str, Any],
    ii: dict[str, Any],
    fi: dict[str, Any],
    gi: dict[str, Any],
) -> str:
    """Classify a 2x2 response matrix into facts_only, goal_only, or interaction."""
    fi_eq_ii = qi.responses_equal(fi, ii)
    gi_eq_bb = qi.responses_equal(gi, bb)
    if fi_eq_ii and gi_eq_bb:
        return "facts_only"
    gi_eq_ii = qi.responses_equal(gi, ii)
    fi_eq_bb = qi.responses_equal(fi, bb)
    if gi_eq_ii and fi_eq_bb:
        return "goal_only"
    return "interaction"


def select_j153_changed_pairs(j153_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Select all J153 world/request pairs where base vs intervention response differs."""
    pool = j153_data["record_pool"]
    req_ids = j153_data["request_ids"]
    base_clean_ids = j153_data["base_clean_ids"]
    intv_clean_ids = j153_data["intv_clean_ids"]

    selected: list[dict[str, Any]] = []
    for wstr in sorted(j153_data["worlds"].keys()):
        w = j153_data["worlds"][wstr]
        tm = w["tm"]
        base_map = {int(req_idx): int(pid) for req_idx, pid in w["bo"]}
        intv_map = {int(req_idx): int(pid) for req_idx, pid in w["io"]}
        for req_idx, qid in enumerate(req_ids):
            bc = pool[base_clean_ids[req_idx]]
            ic = pool[intv_clean_ids[req_idx]]
            br = pool[base_map.get(req_idx, base_clean_ids[req_idx])]
            ir = pool[intv_map.get(req_idx, intv_clean_ids[req_idx])]
            if not qi.responses_equal(br, ir):
                selected.append(
                    {
                        "world": wstr,
                        "req_idx": req_idx,
                        "qid": int(qid),
                        "touched": tm[req_idx] == "1",
                        "base_clean": bc,
                        "intv_clean": ic,
                        "base_rec": br,
                        "intv_rec": ir,
                    }
                )
    return selected


def _empty_pattern_stats() -> dict[str, Any]:
    return {
        "total": 0,
        "restored_answer": 0,
        "abstain_change": 0,
        "other_change": 0,
        "nonmatching_outputs": 0,
    }


def _update_pattern_stats(
    bucket: dict[str, dict[str, Any]],
    pattern: str,
    bb: dict[str, Any],
    ii: dict[str, Any],
    fi: dict[str, Any],
    gi: dict[str, Any],
) -> None:
    s = bucket[pattern]
    s["total"] += 1
    if bb["out"] != "correct" and ii["out"] == "correct":
        s["restored_answer"] += 1
    elif bb["out"] == "abstain" and ii["out"] == "abstain":
        s["abstain_change"] += 1
    else:
        s["other_change"] += 1
    if pattern == "interaction":
        s["nonmatching_outputs"] += 1
    elif (
        (not qi.responses_equal(fi, ii) and not qi.responses_equal(fi, bb))
        or (not qi.responses_equal(gi, ii) and not qi.responses_equal(gi, bb))
    ):
        s["nonmatching_outputs"] += 1


def _run_compact_case(
    system: Any,
    req: dict[str, Any],
    ctx: dict[str, Any],
    presence: frozenset[str],
    comb_v: frozenset[str],
    j102_clean_edges: dict[tuple[int, str], str],
) -> dict[str, Any]:
    raw = fq._run_case(
        system,
        req["source"],
        req["exemplar"],
        ctx,
        presence,
        comb_v,
        req["expected"],
        j102_clean_edges,
        id_key="qid",
        case_id=req["qid"],
    )
    return fq._compact_case(raw, id_key="qid")


def run_experiment(
    data_root: Path,
    *,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j153_path: Path = DEFAULT_J153_PATH,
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
    req_by_idx = {i: r for i, r in enumerate(j107_requests)}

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
    j153_ref = json.loads(j153_path.read_text(encoding="utf-8"))
    selected_pairs = select_j153_changed_pairs(j153_ref)

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}
    interner = lr._RecordInterner()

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

    # Group selected pairs by world so each world is rebuilt once.
    by_world: dict[str, list[dict[str, Any]]] = {}
    for p in selected_pairs:
        by_world.setdefault(p["world"], []).append(p)

    world_keys = sorted(by_world.keys())
    world_to_idx = {w: i for i, w in enumerate(world_keys)}

    stats_by_part = {
        "touched": {pat: _empty_pattern_stats() for pat in PATTERNS},
        "unrelated": {pat: _empty_pattern_stats() for pat in PATTERNS},
    }
    pattern_counts = Counter()
    touched_abstain_diff_clean: list[dict[str, Any]] = []
    compact_pairs: list[list[int]] = []

    bb_mismatches = 0
    ii_mismatches = 0
    wrong_answers = 0
    wrong_facts = 0
    visuals_ok = True
    one_mc_ok = True

    for wstr in world_keys:
        a_key, b_key = wstr.split("|", 1)
        a_sp = key_to_spelling.get(a_key, a_key)
        b_sp = key_to_spelling.get(b_key, b_key)
        swapped_store = sr.relabel_raw_store(clean_enumerated_store, a_sp, b_sp)

        b_ctx, b_pres, b_v = _build_arm(swapped_store, use_foreign=False)
        i_ctx, i_pres, i_v = _build_arm(swapped_store, use_foreign=True)
        w_idx = world_to_idx[wstr]

        for p in by_world[wstr]:
            req = req_by_idx[p["req_idx"]]
            bb = _run_compact_case(system, req, b_ctx, b_pres, b_v, j102_clean_edges)
            ii = _run_compact_case(system, req, i_ctx, i_pres, i_v, j102_clean_edges)
            fi = _run_compact_case(system, req, i_ctx, i_pres, b_v, j102_clean_edges)
            gi = _run_compact_case(system, req, b_ctx, b_pres, i_v, j102_clean_edges)

            if bb != p["base_rec"]:
                bb_mismatches += 1
            if ii != p["intv_rec"]:
                ii_mismatches += 1

            for rec in (bb, ii, fi, gi):
                if rec["out"] == "wrong":
                    wrong_answers += 1
                wrong_facts += int(rec["wf"])
                if not int(rec["vo"]):
                    visuals_ok = False
                if int(rec["mc"]) != int(rec["rr"]):
                    one_mc_ok = False

            pattern = classify_access_pattern(bb, ii, fi, gi)
            pattern_counts[pattern] += 1
            part = "touched" if p["touched"] else "unrelated"
            _update_pattern_stats(stats_by_part[part], pattern, bb, ii, fi, gi)

            if (
                p["touched"]
                and bb["out"] == "abstain"
                and ii["out"] == "abstain"
                and not qi.responses_equal(ii, p["intv_clean"])
            ):
                touched_abstain_diff_clean.append(
                    {
                        "world": wstr,
                        "req_idx": p["req_idx"],
                        "qid": p["qid"],
                        "pattern": pattern,
                        "clean_rsn": p["intv_clean"]["rsn"],
                        "bb_rsn": bb["rsn"],
                        "ii_rsn": ii["rsn"],
                        "fi_rsn": fi["rsn"],
                        "gi_rsn": gi["rsn"],
                        "transition": f"{bb['rsn']}->{ii['rsn']}",
                    }
                )

            compact_pairs.append(
                [
                    w_idx,
                    p["req_idx"],
                    p["qid"],
                    1 if p["touched"] else 0,
                    interner.intern(bb),
                    interner.intern(ii),
                    interner.intern(fi),
                    interner.intern(gi),
                    PATTERNS.index(pattern),
                ]
            )

    n_pairs = len(compact_pairs)
    n_touched = sum(1 for row in compact_pairs if row[3] == 1)
    n_unrelated = n_pairs - n_touched
    distinct_keys = {(row[0], row[1]) for row in compact_pairs}

    gates = {
        "complete_distinct_549_incl_45_touched": (
            n_pairs == 549
            and len(distinct_keys) == 549
            and n_touched == 45
            and n_unrelated == 504
        ),
        "exact_bb_ii_parity_to_j153": bb_mismatches == 0 and ii_mismatches == 0,
        "single_channel_explains_all_pairs": pattern_counts.get("interaction", 0) == 0,
        "zero_wrong_answers_everywhere": wrong_answers == 0,
        "zero_wrong_facts_everywhere": wrong_facts == 0,
        "ordered_visual_coverage": visuals_ok,
        "one_membership_per_goal_read": one_mc_ok,
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "forward_actions": forward_actions,
            "n_pairs": n_pairs,
            "n_touched": n_touched,
            "n_unrelated": n_unrelated,
            "n_worlds": len(world_keys),
            "n_calls": n_pairs * 4,
            "cold_no_reply": True,
            "hybrid_quarantine_rebuild": False,
        },
        "pattern_codes": list(PATTERNS),
        "world_keys": world_keys,
        "record_pool": interner.pool,
        "pairs": compact_pairs,
        "parity": {
            "bb_mismatches": bb_mismatches,
            "ii_mismatches": ii_mismatches,
        },
        "summary": {
            "pattern_counts": dict(sorted(pattern_counts.items())),
            "by_partition": stats_by_part,
            "wrong_answers": wrong_answers,
            "wrong_facts": wrong_facts,
            "visuals_ok": visuals_ok,
            "one_mc_ok": one_mc_ok,
        },
        "touched_abstain_diff_clean": touched_abstain_diff_clean,
        "gates": gates,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Post-compilation relabeling and build-time role-pool/foreign-pool + quarantine only.",
            "Selected repeated development changes (all 549 J153 changed world/request pairs).",
            "No generalization claims beyond this compiled store.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    cfg = data["config"]
    s = data["summary"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Pairs: `{cfg['n_pairs']}` (`touched={cfg['n_touched']}`, `unrelated={cfg['n_unrelated']}`) across `{cfg['n_worlds']}` worlds",
        f"- Cold live no-reply calls: `{cfg['n_calls']}` (BB/II/FI/GI per pair; no hybrid quarantine rebuild)",
        f"- Interned unique records: `{len(data['record_pool'])}`",
        "",
        "## Pattern Counts",
        f"- Overall: `{s['pattern_counts']}`",
        "",
        "| Partition | Pattern | Total | Restored Ans | Abstain Chg | Other Chg | Nonmatching |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for part in ("touched", "unrelated"):
        for pat in PATTERNS:
            st = s["by_partition"][part][pat]
            lines.append(
                f"| `{part}` | `{pat}` | {st['total']} | {st['restored_answer']} | "
                f"{st['abstain_change']} | {st['other_change']} | {st['nonmatching_outputs']} |"
            )

    lines.extend(["", "## Touched Abstention Changes Still Different From Clean"])
    if data["touched_abstain_diff_clean"]:
        lines.append("| World | QID | Pattern | Clean Rsn | BB Rsn | II Rsn | FI Rsn | GI Rsn | Transition |")
        lines.append("| --- | ---: | --- | --- | --- | --- | --- | --- | --- |")
        for row in data["touched_abstain_diff_clean"]:
            lines.append(
                f"| `{row['world']}` | {row['qid']} | `{row['pattern']}` | "
                f"`{row['clean_rsn']}` | `{row['bb_rsn']}` | `{row['ii_rsn']}` | "
                f"`{row['fi_rsn']}` | `{row['gi_rsn']}` | `{row['transition']}` |"
            )
    else:
        lines.append("- None.")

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

    s = result["summary"]
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"pairs={result['config']['n_pairs']} touched={result['config']['n_touched']} "
        f"patterns={s['pattern_counts']} "
        f"bb_mis={result['parity']['bb_mismatches']} ii_mis={result['parity']['ii_mismatches']} "
        f"pool={len(result['record_pool'])} bytes={size}"
    )


if __name__ == "__main__":
    main()
