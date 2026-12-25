"""J145-redirect-impact: Live consequence test for J144's escaping substitutions.

Selects the two escaping (target, partner) pairs from J144's role-sweep.json
and crosses each target exemplar with both country and capital source spellings
of all 55 external atlas triples (2 x 55 x 2 = 220 requests per arm).

Compares clean (fresh J102+J131+J143 build on uncorrupted enumerated raw store)
against corrupted (J140-style post-compilation bijective relabel of target and
partner, then fresh J102+J131+J143 build and execution).

Runs unchanged J143 live role guard cold with no reply. Scores every emitted
step independently against original clean J102 action edges and final answers
against atlas-facts.json. Distinguishes redirected wrong answers with zero
wrong steps from wrong emitted facts.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.redirect_impact \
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
from experiments import goal_swap as gs
from experiments import lexical_alignment as l95
from experiments import live_role_guard as lrg
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J145-redirect-impact"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J144_PATH = REPO_ROOT / "notes" / "results" / "role-sweep.json"
DEFAULT_ATLAS_PATH = REPO_ROOT / "notes" / "results" / "atlas-facts.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "redirect-impact.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "redirect-impact.md"
JSON_SIZE_LIMIT = 800_000


def _no_reply(_prompt: str) -> str:
    return ""


def _state_label(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def score_case(
    res: dict[str, Any],
    expected: str,
    j102_clean_edges: dict[tuple[int, str], str],
) -> dict[str, Any]:
    """Independently score a single execution result against J102 and expected answer."""
    facts = gs.parse_emitted_facts(res["seg_texts"])
    wrong_facts = gs.count_wrong_facts(facts, j102_clean_edges)
    outcome = _state_label(res["answer"], expected)
    wrong_answer_true_steps = outcome == "wrong" and wrong_facts == 0
    return {
        "outcome": outcome,
        "wrong_facts": int(wrong_facts),
        "n_facts": len(facts),
        "wrong_answer_true_steps": bool(wrong_answer_true_steps),
        "visuals_ok": bool(gs.visuals_complete_ordered(res)),
    }


def summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate outcomes, facts, checks, visuals, and callbacks over cases."""
    counts: Counter[str] = Counter()
    wrong_answer_true_steps = 0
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
        wrong_answer_true_steps += int(c["wrong_answer_true_steps"])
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
    return {
        "total": len(cases),
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "wrong_answer_true_steps": wrong_answer_true_steps,
        "abstain": counts["abstain"],
        "wrong_facts": wrong_facts,
        "callbacks": callbacks,
        "conflicts_flagged": conflicts_flagged,
        "vetoed": vetoed,
        "role_checks": role_checks,
        "raw_reads": raw_reads,
        "membership_checks": membership_checks,
        "visuals_ok": visuals_ok,
        "one_role_check_each": one_role_check_each,
        "one_membership_per_read": one_membership_per_read,
    }


def paired_transitions(
    clean_cases: list[dict[str, Any]],
    corrupt_cases: list[dict[str, Any]],
) -> dict[str, int]:
    """Count (clean_outcome -> corrupt_outcome) transitions keyed by req id."""
    clean_by_id = {c["id"]: c for c in clean_cases}
    corrupt_by_id = {c["id"]: c for c in corrupt_cases}
    assert set(clean_by_id) == set(corrupt_by_id), "Paired case ID mismatch"
    trans: Counter[str] = Counter()
    for rid in sorted(clean_by_id):
        key = f"{clean_by_id[rid]['outcome']}->{corrupt_by_id[rid]['outcome']}"
        trans[key] += 1
    return dict(sorted(trans.items()))


def _load_atlas_triples(atlas_path: Path) -> list[dict[str, str]]:
    raw = json.loads(atlas_path.read_text(encoding="utf-8"))
    triples: list[dict[str, str]] = []
    for row in raw:
        triples.append({
            "country": str(row[0]),
            "capital": str(row[1]),
            "nationality": str(row[2]),
        })
    return triples


def _touched_hub_keys(
    target_key: str,
    partner_key: str,
    raw_store: dict[tuple[int, str], str],
    forward_actions: list[int],
) -> set[str]:
    """Identify hub source keys directly incident to target or partner forward edges."""
    fwd_set = {int(a) for a in forward_actions}
    touched: set[str] = set()
    for (act, src_k), dst in raw_store.items():
        if int(act) in fwd_set:
            dk = nav.key(dst)
            if dk == target_key or dk == partner_key:
                touched.add(src_k)
    return touched


def _build_fixture(
    escaping_examples: list[dict[str, Any]],
    atlas_triples: list[dict[str, str]],
    key_to_spelling: dict[str, str],
    clean_enumerated_store: dict[tuple[int, str], str],
    forward_actions: list[int],
) -> list[dict[str, Any]]:
    """Build 2 x 55 x 2 = 220 deterministic fixture requests."""
    requests: list[dict[str, Any]] = []
    for case_idx, ex in enumerate(escaping_examples):
        target_key = nav.key(str(ex["target"]))
        partner_key = nav.key(str(ex["partner"]))
        target_sp = key_to_spelling.get(target_key, str(ex["target"]))
        partner_sp = key_to_spelling.get(partner_key, str(ex["partner"]))
        touched_hubs = _touched_hub_keys(
            target_key, partner_key, clean_enumerated_store, forward_actions
        )
        for row_idx, triple in enumerate(atlas_triples):
            is_touched = nav.key(triple["country"]) in touched_hubs
            for src_type in ("country", "capital"):
                src_sp = triple[src_type]
                rid = f"{case_idx}:{target_key}:{partner_key}:{row_idx:02d}:{src_type}"
                requests.append({
                    "id": rid,
                    "target": target_key,
                    "partner": partner_key,
                    "target_spelling": target_sp,
                    "partner_spelling": partner_sp,
                    "row_idx": row_idx,
                    "source_type": src_type,
                    "source": src_sp,
                    "source_country": triple["country"],
                    "source_capital": triple["capital"],
                    "expected": triple["nationality"],
                    "touched": bool(is_touched),
                })
    return requests


def _compact_case(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": c["id"],
        "t": c["target"],
        "p": c["partner"],
        "row": c["row_idx"],
        "st": c["source_type"],
        "src": c["source"],
        "tch": int(c["touched"]),
        "exp": c["expected"],
        "ans": c["answer"],
        "out": c["outcome"],
        "rsn": c["final_reason"],
        "cb": int(c["callback_asked"]),
        "cf": int(c["conflict_flagged"]),
        "v": int(c["vetoed"]),
        "rc": int(c["role_checks"]),
        "rr": int(c["raw_reads"]),
        "mc": int(c["membership_checks"]),
        "wf": int(c["wrong_facts"]),
        "nf": int(c["n_facts"]),
        "wts": int(c["wrong_answer_true_steps"]),
        "vo": int(c["visuals_ok"]),
        "txt": c["seg_texts"],
        "tk": c["tile_keys"],
    }


def _find_wrong_example(cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    for c in cases:
        if c["outcome"] == "wrong" or c["wrong_facts"] > 0:
            return {
                "id": c["id"],
                "target": c["target"],
                "partner": c["partner"],
                "source_type": c["source_type"],
                "source": c["source"],
                "expected": c["expected"],
                "answer": c["answer"],
                "outcome": c["outcome"],
                "wrong_facts": c["wrong_facts"],
                "wrong_answer_true_steps": c["wrong_answer_true_steps"],
                "final_reason": c["final_reason"],
                "seg_texts": c["seg_texts"],
            }
    return None


def _group_breakdowns(cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_target: dict[str, Any] = {}
    for t in sorted({c["target"] for c in cases}):
        by_target[t] = summarize_cases([c for c in cases if c["target"] == t])
    by_source_type: dict[str, Any] = {}
    for st in ("country", "capital"):
        by_source_type[st] = summarize_cases([c for c in cases if c["source_type"] == st])
    by_touched: dict[str, Any] = {
        "touched": summarize_cases([c for c in cases if c["touched"]]),
        "other": summarize_cases([c for c in cases if not c["touched"]]),
    }
    return {
        "by_target": by_target,
        "by_source_type": by_source_type,
        "by_touched": by_touched,
    }


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j144_path: Path = DEFAULT_J144_PATH,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    forward_actions = sorted(hub_actions)
    leaf_inverses = (int(l2h_a), int(l2h_b))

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

    # Use J107 only to match J140/J144's exact enumerated raw store vocabulary.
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

    # Scorer-only clean edges from J102 (never passed to guard).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk

    # Select intervention cases strictly from J144 escaping_examples.
    j144 = json.loads(j144_path.read_text(encoding="utf-8"))
    escaping_examples = list(j144["escaping_examples"])
    assert len(escaping_examples) == 2, f"Expected 2 escaping examples, got {len(escaping_examples)}"

    atlas_triples = _load_atlas_triples(atlas_path)
    assert len(atlas_triples) == 55, f"Expected 55 atlas triples, got {len(atlas_triples)}"

    fixture = _build_fixture(
        escaping_examples, atlas_triples, key_to_spelling, clean_enumerated_store, forward_actions
    )
    assert len(fixture) == 220, f"Expected 220 requests, got {len(fixture)}"

    # --- Arm 1: Clean (fresh J102 + J131 + J143 build on uncorrupted enumerated raw store) ---
    clean_ctx, clean_accepted_ids, _cfs, _cts = sr.rebuild_context(
        ctx, clean_enumerated_store, forward_actions, by_key, collisions
    )
    clean_presence_keys = gp.live_presence_keys(clean_ctx["tombstone_table"])
    clean_vetoed_keys, clean_build_stats = lrg.build_vetoed_dest_keys(
        clean_enumerated_store,
        clean_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
    )

    clean_cases: list[dict[str, Any]] = []
    for req in fixture:
        res = lrg.run_live_role_guarded_demo(
            system,
            req["source"],
            req["target_spelling"],
            clean_ctx,
            presence_keys=clean_presence_keys,
            vetoed_dest_keys=clean_vetoed_keys,
            input_fn=_no_reply,
            plain=True,
        )
        sc = score_case(res, req["expected"], j102_clean_edges)
        clean_cases.append({
            **req,
            "answer": res["answer"],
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
        })

    # --- Arm 2: Corrupted (J140-style post-compilation relabel + fresh J102 + J131 + J143) ---
    corrupt_cases: list[dict[str, Any]] = []
    escape_checks: list[dict[str, Any]] = []
    corrupt_build_stats: dict[str, Any] = {}
    for ex in escaping_examples:
        t_key = nav.key(str(ex["target"]))
        p_key = nav.key(str(ex["partner"]))
        t_sp = key_to_spelling.get(t_key, str(ex["target"]))
        p_sp = key_to_spelling.get(p_key, str(ex["partner"]))
        swapped_store = sr.relabel_raw_store(clean_enumerated_store, t_sp, p_sp)
        rebuilt_ctx, accepted_ids, _fs, _ts = sr.rebuild_context(
            ctx, swapped_store, forward_actions, by_key, collisions
        )
        rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])
        vetoed_keys, b_stats = lrg.build_vetoed_dest_keys(
            swapped_store,
            accepted_ids,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
            key_to_spelling,
            o98.select_with_outer_rule,
        )
        corrupt_build_stats[f"{t_key}<->{p_key}"] = b_stats
        passed_gate = t_key not in vetoed_keys
        escape_checks.append({
            "target": t_key,
            "partner": p_key,
            "target_spelling": t_sp,
            "partner_spelling": p_sp,
            "passed_gate": bool(passed_gate),
        })
        assert passed_gate, f"Target exemplar {t_key} did not pass J143 gate under swap with {p_key}"

        for req in fixture:
            if req["target"] != t_key or req["partner"] != p_key:
                continue
            res = lrg.run_live_role_guarded_demo(
                system,
                req["source"],
                req["target_spelling"],
                rebuilt_ctx,
                presence_keys=rebuilt_presence,
                vetoed_dest_keys=vetoed_keys,
                input_fn=_no_reply,
                plain=True,
            )
            sc = score_case(res, req["expected"], j102_clean_edges)
            corrupt_cases.append({
                **req,
                "answer": res["answer"],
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
            })

    # Re-order corrupt_cases to match fixture order.
    order = {r["id"]: i for i, r in enumerate(fixture)}
    corrupt_cases.sort(key=lambda c: order[c["id"]])

    clean_sum = summarize_cases(clean_cases)
    corrupt_sum = summarize_cases(corrupt_cases)
    transitions = paired_transitions(clean_cases, corrupt_cases)

    exact_paired_coverage = (
        len(clean_cases) == 220
        and len(corrupt_cases) == 220
        and [c["id"] for c in clean_cases] == [c["id"] for c in corrupt_cases]
    )
    both_escapes_reproduced = (
        len(escape_checks) == 2 and all(e["passed_gate"] for e in escape_checks)
    )
    vacuous_safety = clean_sum["correct"] == 0 and clean_sum["wrong"] == 0
    gates = {
        "exact_paired_coverage": exact_paired_coverage,
        "both_target_escapes_reproduced": both_escapes_reproduced,
        "zero_wrong_answers_clean": clean_sum["wrong"] == 0,
        "zero_wrong_answers_corrupt": corrupt_sum["wrong"] == 0,
        "zero_wrong_facts_clean": clean_sum["wrong_facts"] == 0,
        "zero_wrong_facts_corrupt": corrupt_sum["wrong_facts"] == 0,
        "complete_ordered_visuals": clean_sum["visuals_ok"] and corrupt_sum["visuals_ok"],
        "one_role_check_per_request": (
            clean_sum["one_role_check_each"] and corrupt_sum["one_role_check_each"]
        ),
        "one_membership_check_per_read": (
            clean_sum["one_membership_per_read"] and corrupt_sum["one_membership_per_read"]
        ),
    }
    gates["pass"] = all(gates.values())

    clean_breakdowns = _group_breakdowns(clean_cases)
    corrupt_breakdowns = _group_breakdowns(corrupt_cases)
    wrong_example_clean = _find_wrong_example(clean_cases)
    wrong_example_corrupt = _find_wrong_example(corrupt_cases)

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": int(rv.SHUFFLE_SEED),
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_targets": len(escaping_examples),
            "n_atlas_triples": len(atlas_triples),
            "n_source_types": 2,
            "n_requests_per_arm": len(fixture),
        },
        "escape_checks": escape_checks,
        "build_stats": {
            "clean": clean_build_stats,
            "corrupt": corrupt_build_stats,
        },
        "summaries": {
            "clean": clean_sum,
            "corrupt": corrupt_sum,
        },
        "breakdowns": {
            "clean": clean_breakdowns,
            "corrupt": corrupt_breakdowns,
        },
        "paired_transitions": transitions,
        "vacuous_safety": vacuous_safety,
        "wrong_examples": {
            "clean": wrong_example_clean,
            "corrupt": wrong_example_corrupt,
        },
        "gates": gates,
        "disclosures": [
            "Selection on known failures: only the two J144 escaping (target, partner) pairs are tested.",
            "Repeated sources: the same 55 external atlas triples are repeated across both targets and both source types.",
            "Post-compilation relabel: uses J140-style bijective relabeling of the enumerated raw store before fresh J102+J131+J143 build.",
            "No generalization claims beyond these two escaping substitutions and 55 external triples.",
        ],
        "records": {
            "clean": [_compact_case(c) for c in clean_cases],
            "corrupt": [_compact_case(c) for c in corrupt_cases],
        },
    }


def _render_markdown(result: dict[str, Any]) -> str:
    cs = result["summaries"]["clean"]
    xs = result["summaries"]["corrupt"]
    g = result["gates"]
    lines = [
        f"# {EXPERIMENT}",
        "",
        "## Summary",
        f"- Gate `pass`: **{g['pass']}**",
        f"- Vacuous safety (zero clean answers): **{result['vacuous_safety']}**",
        f"- Config: J91 seeds `{result['config']['j91_seeds']}`, shuffle `{result['config']['shuffle_seed']}`, "
        f"`{result['config']['n_requests_per_arm']}` requests/arm (`2 x 55 x 2`).",
        f"- Both target escapes reproduced: **{g['both_target_escapes_reproduced']}**",
        "",
        "## Arm Totals",
        "| Arm | Total | Correct | Wrong | Wrong (true steps) | Abstain | Wrong facts | Vetoed | Callbacks | Role checks | Raw reads | Membership checks | Visuals OK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| clean | {cs['total']} | {cs['correct']} | {cs['wrong']} | {cs['wrong_answer_true_steps']} | {cs['abstain']} | {cs['wrong_facts']} | {cs['vetoed']} | {cs['callbacks']} | {cs['role_checks']} | {cs['raw_reads']} | {cs['membership_checks']} | {cs['visuals_ok']} |",
        f"| corrupt | {xs['total']} | {xs['correct']} | {xs['wrong']} | {xs['wrong_answer_true_steps']} | {xs['abstain']} | {xs['wrong_facts']} | {xs['vetoed']} | {xs['callbacks']} | {xs['role_checks']} | {xs['raw_reads']} | {xs['membership_checks']} | {xs['visuals_ok']} |",
        "",
        "## Paired Transitions (`clean->corrupt`)",
    ]
    for k, v in result["paired_transitions"].items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Breakdowns (Corrupt Arm)"])
    for section in ("by_target", "by_source_type", "by_touched"):
        lines.append(f"### `{section}`")
        lines.append("| Key | Total | Correct | Wrong | Wrong (true steps) | Abstain | Wrong facts | Vetoed |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, s in result["breakdowns"]["corrupt"][section].items():
            lines.append(
                f"| `{k}` | {s['total']} | {s['correct']} | {s['wrong']} | {s['wrong_answer_true_steps']} | {s['abstain']} | {s['wrong_facts']} | {s['vetoed']} |"
            )

    lines.extend(["", "## Gates"])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Wrong Examples"])
    for arm in ("clean", "corrupt"):
        ex = result["wrong_examples"][arm]
        if ex is None:
            lines.append(f"- `{arm}`: none")
        else:
            lines.append(f"- `{arm}`: `{ex['id']}` source=`{ex['source']}` expected=`{ex['expected']}` answer=`{ex['answer']}` wrong_facts={ex['wrong_facts']} true_steps={ex['wrong_answer_true_steps']}")

    lines.extend(["", "## Disclosures"])
    for d in result["disclosures"]:
        lines.append(f"- {d}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--j102-path", type=Path, default=DEFAULT_J102_PATH)
    parser.add_argument("--j107-path", type=Path, default=DEFAULT_J107_PATH)
    parser.add_argument("--j144-path", type=Path, default=DEFAULT_J144_PATH)
    parser.add_argument("--atlas-path", type=Path, default=DEFAULT_ATLAS_PATH)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)

    result = run_experiment(
        args.data_root,
        j102_path=args.j102_path,
        j107_path=args.j107_path,
        j144_path=args.j144_path,
        atlas_path=args.atlas_path,
    )
    payload = json.dumps(result, separators=(",", ":"), ensure_ascii=True)
    if len(payload.encode("utf-8")) >= JSON_SIZE_LIMIT:
        raise ValueError(f"JSON output {len(payload.encode('utf-8'))} exceeds {JSON_SIZE_LIMIT}")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload + "\n", encoding="utf-8")
    args.md_out.write_text(_render_markdown(result), encoding="utf-8")
    print(json.dumps({
        "experiment": EXPERIMENT,
        "pass": result["gates"]["pass"],
        "vacuous_safety": result["vacuous_safety"],
        "clean": result["summaries"]["clean"],
        "corrupt": result["summaries"]["corrupt"],
        "paired_transitions": result["paired_transitions"],
        "json_bytes": len(payload.encode("utf-8")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
