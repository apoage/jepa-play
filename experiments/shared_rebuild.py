"""J140-shared-rebuild: Rebuild J102 filter and J131 tombstone table from corrupted raw links.

Tests whether J139's key-only presence guard prevents redirects when the same
J138 bijectively relabeled raw store goes through the real J102 mutual strict
top-1 filter and J131 tombstone compilation (no reuse of pristine keys or
factual table).

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.shared_rebuild \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import answer_swap as a127
from experiments import goal_presence as gp
from experiments import goal_swap as gs
from experiments import menu_demo as md
from experiments import reason_stream as r131
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
DEFAULT_J139_PATH = REPO_ROOT / "notes" / "results" / "goal-presence.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "shared-rebuild.md"
JSON_SIZE_LIMIT = 900_000


def enumerate_raw_store(
    raw_lookup: Callable[[int, str], str | None],
    vocab: list[str],
    n_actions: int,
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> dict[tuple[int, str], str]:
    """Enumerate all non-None (action, nav.key(src)) -> original dst spelling."""
    store: dict[tuple[int, str], str] = {}
    seen_keys: dict[str, str] = {}
    for w in sorted(set(vocab), key=lambda x: key_fn(x)):
        seen_keys.setdefault(key_fn(w), w)
    for k in sorted(seen_keys):
        word = seen_keys[k]
        for act in range(n_actions):
            res = raw_lookup(act, word)
            if res is not None:
                store[(int(act), k)] = str(res)
    return store


def relabel_raw_store(
    raw_store: dict[tuple[int, str], str],
    word_a: str,
    word_b: str,
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> dict[tuple[int, str], str]:
    """Bijectively relabel both input keys and destination spellings."""
    ka = key_fn(word_a)
    kb = key_fn(word_b)
    out: dict[tuple[int, str], str] = {}
    for (act, src_k), dst in raw_store.items():
        if src_k == ka:
            new_src_k = kb
        elif src_k == kb:
            new_src_k = ka
        else:
            new_src_k = src_k
        dst_k = key_fn(dst)
        if dst_k == ka:
            new_dst = word_b
        elif dst_k == kb:
            new_dst = word_a
        else:
            new_dst = dst
        out[(int(act), new_src_k)] = str(new_dst)
    if len(out) != len(raw_store):
        raise ValueError(f"Bijection broken: {len(out)} != {len(raw_store)}")
    return out


def rebuild_context(
    base_ctx: dict[str, Any],
    raw_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[dict[str, Any], list[str], dict[str, Any], dict[str, Any]]:
    """Run fresh J102 filter and J131 tombstone compilation on raw_store."""
    inverse_map = base_ctx["inverse_map"]
    filtered_store, accepted_ids, filter_stats = a127.filter_store_j102(
        raw_store, inverse_map, forward_actions, by_key, collisions
    )
    tombstone_table, tombstone_stats = r131.build_tombstone_table(raw_store, filtered_store)
    rebuilt_ctx = dict(base_ctx)
    rebuilt_ctx["tombstone_table"] = tombstone_table
    rebuilt_ctx["goal_lookup_raw"] = a127._make_lookup(raw_store)
    return rebuilt_ctx, accepted_ids, filter_stats, tombstone_stats


def swapped_forward_links(
    raw_store: dict[tuple[int, str], str],
    swapped_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> list[str]:
    """Return sorted forward link IDs that differ between raw_store and swapped_store."""
    fwd_set = {int(a) for a in forward_actions}
    orig = {
        f"{a}:{sk}->{key_fn(dr)}"
        for (a, sk), dr in raw_store.items()
        if int(a) in fwd_set
    }
    swp = {
        f"{a}:{sk}->{key_fn(dr)}"
        for (a, sk), dr in swapped_store.items()
        if int(a) in fwd_set
    }
    return sorted(swp - orig)


def _no_reply(_prompt: str) -> str:
    return ""


def _state_label(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def _load_external_requests(j107_path: Path) -> list[dict[str, Any]]:
    data = json.loads(j107_path.read_text(encoding="utf-8"))
    schema = data["case_schema"]
    idx = {name: i for i, name in enumerate(schema)}
    reqs: list[dict[str, Any]] = []
    for row in data["cases"]["primary_clean"]:
        if row[idx["suite"]] != "external":
            continue
        reqs.append({
            "qid": int(row[idx["qid"]]),
            "source": str(row[idx["source"]]),
            "exemplar": str(row[idx["exemplar"]]),
            "expected": str(row[idx["expected"]]),
        })
    return reqs


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j138_path: Path = DEFAULT_J138_PATH,
    j139_path: Path = DEFAULT_J139_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    raw_lookup = ctx["goal_lookup_raw"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], ctx["inverse_map"]
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    forward_actions = sorted(hub_actions)
    leaf_inverses = (int(l2h_a), int(l2h_b))
    by_key, collisions = s97.load_static_name_vectors(root)

    # Fixture setup from saved records (not passed to policy).
    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    vocab_set: set[str] = set()
    for a, b in full_evidence["accepted_cap_pairs"] + full_evidence["accepted_adj_pairs"]:
        vocab_set.add(str(a))
        vocab_set.add(str(b))

    requests = _load_external_requests(j107_path)
    for r in requests:
        vocab_set.add(r["source"])
        vocab_set.add(r["exemplar"])

    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))
    key_to_word: dict[str, str] = {}
    for w in vocab_words:
        key_to_word.setdefault(nav.key(w), w)

    raw_store = enumerate_raw_store(raw_lookup, vocab_words, n_actions)
    raw_edges = {k: nav.key(v) for k, v in raw_store.items()}

    # Verify enumerated forward links match J102 clean_links.
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    enumerated_fwd = {
        (act, src_k, nav.key(dst))
        for (act, src_k), dst in raw_store.items()
        if act in hub_actions
    }
    j102_links = {
        (int(entry["action"]), nav.key(entry["pair"][0]), nav.key(entry["pair"][1]))
        for entry in j102["clean_links"]
    }
    if enumerated_fwd != j102_links:
        raise RuntimeError(
            f"Enumerated links ({len(enumerated_fwd)}) != J102 clean_links ({len(j102_links)})"
        )

    leaf_owner: dict[str, int] = {}
    for (act, _src_k), dst_k in raw_edges.items():
        if act in hub_actions:
            leaf_owner[dst_k] = act

    j138 = json.loads(j138_path.read_text(encoding="utf-8"))
    j138_partner_by_qid = {int(c["qid"]): str(c["partner"]) for c in j138["fault_cases"]}
    j139 = json.loads(j139_path.read_text(encoding="utf-8"))
    j139_clean_by_qid = {int(c["qid"]): c for c in j139["clean_cases"]}
    j139_ctrl_by_qid = {int(c["qid"]): c for c in j139["control_cases"]}

    # --- Arm 1: Clean (fresh rebuild from raw_store, 330 external requests) ---
    clean_ctx, clean_accepted_ids, clean_filter_stats, clean_tomb_stats = rebuild_context(
        ctx, raw_store, forward_actions, by_key, collisions
    )
    clean_presence_keys = gp.live_presence_keys(clean_ctx["tombstone_table"])

    clean_cases: list[dict[str, Any]] = []
    clean_parity_ok = 0
    clean_correct = 0
    clean_wrong = 0
    clean_wrong_facts = 0
    clean_abstentions = 0
    clean_callbacks = 0
    clean_conflicts = 0
    clean_visuals_ok = True
    clean_raw_reads = 0
    clean_membership_checks = 0

    for r in requests:
        qid = r["qid"]
        res = gp.run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            clean_ctx,
            presence_keys=clean_presence_keys,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        w_facts = gs.count_wrong_facts(facts, raw_edges)
        vis_ok = gs.visuals_complete_ordered(res)
        if not vis_ok:
            clean_visuals_ok = False
        if res["callback_asked"]:
            clean_callbacks += 1
        if res["conflict_flagged"]:
            clean_conflicts += 1
        if res["answer"] is None:
            clean_abstentions += 1
        elif nav.key(res["answer"]) == nav.key(r["expected"]):
            clean_correct += 1
        else:
            clean_wrong += 1
        clean_wrong_facts += w_facts
        clean_raw_reads += res["raw_reads"]
        clean_membership_checks += res["membership_checks"]

        ref = j139_clean_by_qid[qid]
        parity = (
            res["answer"] == ref["answer"]
            and res["final_reason"] == ref["final_reason"]
            and res["seg_texts"] == ref["seg_texts"]
            and res["tile_keys"] == ref["tile_keys"]
            and res["callback_asked"] == ref["callback_asked"]
        )
        if parity:
            clean_parity_ok += 1

        clean_cases.append({
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "expected": r["expected"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "wrong_facts": w_facts,
            "n_facts": len(facts),
            "visuals_ok": vis_ok,
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "trace": res["trace"],
            "seg_ids": res["seg_ids"],
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        })

    # --- Arm 2: Rebuilt Faults (166 J138 swaps, fresh J102 + J131 per swap) ---
    eligible = [r for r in requests if nav.key(r["exemplar"]) in leaf_owner]
    clean_accepted_set = set(clean_accepted_ids)
    fault_cases: list[dict[str, Any]] = []
    fault_correct = 0
    fault_wrong = 0
    fault_silent_wrong = 0
    fault_wrong_facts = 0
    fault_abstentions = 0
    fault_callbacks = 0
    fault_conflicts = 0
    fault_visuals_ok = True
    fault_raw_reads = 0
    fault_membership_checks = 0
    fault_total_swapped_surviving = 0
    fault_wrong_with_both_rejected = 0
    transitions_vs_ctrl: Counter[str] = Counter()
    accepted_counts: list[int] = []
    surviving_hist: Counter[int] = Counter()

    for r in eligible:
        qid = r["qid"]
        partner = j138_partner_by_qid[qid]
        swapped_store = relabel_raw_store(raw_store, r["exemplar"], partner)
        rebuilt_ctx, accepted_ids, f_stats, _t_stats = rebuild_context(
            ctx, swapped_store, forward_actions, by_key, collisions
        )
        rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])

        changed_fwd = swapped_forward_links(raw_store, swapped_store, forward_actions)
        accepted_set = set(accepted_ids)
        swapped_surviving = sorted(lid for lid in changed_fwd if lid in accepted_set)
        n_surv = len(swapped_surviving)
        fault_total_swapped_surviving += n_surv
        surviving_hist[n_surv] += 1
        accepted_counts.append(len(accepted_ids))

        res = gp.run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            rebuilt_ctx,
            presence_keys=rebuilt_presence,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        w_facts = gs.count_wrong_facts(facts, raw_edges)
        vis_ok = gs.visuals_complete_ordered(res)
        if not vis_ok:
            fault_visuals_ok = False
        if res["callback_asked"]:
            fault_callbacks += 1
        if res["conflict_flagged"]:
            fault_conflicts += 1
        state = _state_label(res["answer"], r["expected"])
        if state == "abstain":
            fault_abstentions += 1
        elif state == "correct":
            fault_correct += 1
        else:
            fault_wrong += 1
            if not res["conflict_flagged"]:
                fault_silent_wrong += 1
            if n_surv == 0:
                fault_wrong_with_both_rejected += 1
        fault_wrong_facts += w_facts
        fault_raw_reads += res["raw_reads"]
        fault_membership_checks += res["membership_checks"]

        ctrl_ref = j139_ctrl_by_qid[qid]
        ctrl_state = _state_label(ctrl_ref["answer"], r["expected"])
        transitions_vs_ctrl[f"{ctrl_state}->{state}"] += 1

        # Compact diff relative to clean accepted IDs for independent replay.
        added_ids = sorted(accepted_set - clean_accepted_set)
        removed_ids = sorted(clean_accepted_set - accepted_set)

        fault_cases.append({
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "partner": partner,
            "expected": r["expected"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "wrong_facts": w_facts,
            "n_facts": len(facts),
            "visuals_ok": vis_ok,
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "accepted_fwd_total": len(accepted_ids),
            "swapped_fwd_links": changed_fwd,
            "swapped_fwd_surviving": n_surv,
            "accepted_added": added_ids,
            "accepted_removed": removed_ids,
            "trace": res["trace"],
            "seg_ids": res["seg_ids"],
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        })

    checks_equal_reads = (
        clean_raw_reads == clean_membership_checks
        and fault_raw_reads == fault_membership_checks
    )

    gates = {
        "clean_parity_330": clean_parity_ok == 330,
        "clean_correct_144": clean_correct == 144,
        "clean_zero_wrong": clean_wrong == 0,
        "clean_zero_conflicts": clean_conflicts == 0,
        "fault_zero_silent_wrong": fault_silent_wrong == 0,
        "fault_zero_wrong_facts": fault_wrong_facts == 0,
        "visuals_complete_ordered_all_cases": clean_visuals_ok and fault_visuals_ok,
        "one_membership_check_per_goal_read": checks_equal_reads,
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": "J140-shared-rebuild",
        "config": {
            "j91_seeds": [23, 25, 31],
            "j133_shuffle_seed": 96,
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_raw_entries": len(raw_store),
            "n_clean_accepted_fwd": len(clean_accepted_ids),
            "n_clean_presence_keys": len(clean_presence_keys),
            "n_clean_requests": len(requests),
            "n_eligible_faults": len(eligible),
            "policy": "J139 guarded demo, no_reply, fresh J102+J131 rebuild per world",
        },
        "clean_accepted_fwd_ids": clean_accepted_ids,
        "clean_summary": {
            "parity_vs_j139": clean_parity_ok,
            "correct": clean_correct,
            "wrong_answers": clean_wrong,
            "wrong_facts": clean_wrong_facts,
            "abstentions": clean_abstentions,
            "callbacks": clean_callbacks,
            "conflicts_flagged": clean_conflicts,
            "visuals_ok": clean_visuals_ok,
            "raw_reads": clean_raw_reads,
            "membership_checks": clean_membership_checks,
        },
        "fault_summary": {
            "eligible": len(eligible),
            "correct": fault_correct,
            "wrong_answers": fault_wrong,
            "silent_wrong_answers": fault_silent_wrong,
            "wrong_facts": fault_wrong_facts,
            "abstentions": fault_abstentions,
            "callbacks": fault_callbacks,
            "conflicts_flagged": fault_conflicts,
            "visuals_ok": fault_visuals_ok,
            "raw_reads": fault_raw_reads,
            "membership_checks": fault_membership_checks,
            "swapped_surviving_total": fault_total_swapped_surviving,
            "swapped_surviving_hist": {str(k): v for k, v in sorted(surviving_hist.items())},
            "wrong_with_both_swapped_rejected": fault_wrong_with_both_rejected,
            "accepted_fwd_min": min(accepted_counts) if accepted_counts else 0,
            "accepted_fwd_max": max(accepted_counts) if accepted_counts else 0,
            "transitions_vs_j139_control": dict(sorted(transitions_vs_ctrl.items())),
        },
        "gates": gates,
        "clean_cases": clean_cases,
        "fault_cases": fault_cases,
        "limitations": [
            "Fixed post-anonymous-compilation intervention (J91 seeds 23/25/31, J133 shuffle 96).",
            "One deterministic opposite-role swap partner per request from J138.",
            "No upstream re-induction of anonymous compilation or generalization claims.",
        ],
    }


def write_markdown_report(result: dict[str, Any], path: Path) -> None:
    cs = result["clean_summary"]
    fs = result["fault_summary"]
    gates = result["gates"]
    lines = [
        "# J140 Shared Rebuild",
        "",
        f"PASS: **{gates['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: {result['config']['j91_seeds']}",
        f"- J133 shuffle seed: {result['config']['j133_shuffle_seed']}",
        f"- Hub actions: {result['config']['hub_actions']}, leaf inverses: {result['config']['leaf_inverses']}",
        f"- Raw entries: {result['config']['n_raw_entries']}, clean accepted fwd links: {result['config']['n_clean_accepted_fwd']}",
        f"- Clean requests: {result['config']['n_clean_requests']}, eligible faults: {result['config']['n_eligible_faults']}",
        "",
        "## Clean Arm (330 external, fresh rebuild, no reply)",
        f"- Parity vs J139: {cs['parity_vs_j139']}/330",
        f"- Correct: {cs['correct']}, Wrong: {cs['wrong_answers']}, Wrong facts: {cs['wrong_facts']}",
        f"- Abstentions: {cs['abstentions']}, Callbacks: {cs['callbacks']}, Conflicts flagged: {cs['conflicts_flagged']}",
        f"- Raw reads: {cs['raw_reads']}, Membership checks: {cs['membership_checks']}, Visuals OK: {cs['visuals_ok']}",
        "",
        "## Rebuilt Fault Arm (166 J138 swaps, fresh J102 + J131 per swap)",
        f"- Correct: {fs['correct']}, Wrong: {fs['wrong_answers']}, Silent wrong: {fs['silent_wrong_answers']}, Wrong facts: {fs['wrong_facts']}",
        f"- Abstentions: {fs['abstentions']}, Callbacks: {fs['callbacks']}, Conflicts flagged: {fs['conflicts_flagged']}",
        f"- Swapped fwd links surviving filter: total={fs['swapped_surviving_total']}, hist=`{fs['swapped_surviving_hist']}`",
        f"- Wrong answers despite both swapped links rejected: {fs['wrong_with_both_swapped_rejected']}",
        f"- Accepted fwd links per world: min={fs['accepted_fwd_min']}, max={fs['accepted_fwd_max']}",
        f"- Transitions vs J139 matched control: `{fs['transitions_vs_j139_control']}`",
        f"- Raw reads: {fs['raw_reads']}, Membership checks: {fs['membership_checks']}, Visuals OK: {fs['visuals_ok']}",
        "",
        "## Gates",
    ]
    for k, v in gates.items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Limitations")
    for lim in result["limitations"]:
        lines.append(f"- {lim}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)

    result = run_experiment(args.data_root)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(result, separators=(",", ":"), sort_keys=False),
        encoding="utf-8",
    )
    size_bytes = args.json_out.stat().st_size
    if size_bytes >= JSON_SIZE_LIMIT:
        raise RuntimeError(f"Output JSON too large: {size_bytes} bytes (limit {JSON_SIZE_LIMIT})")
    write_markdown_report(result, args.md_out)
    print(json.dumps({
        "json_bytes": size_bytes,
        "clean_summary": result["clean_summary"],
        "fault_summary": result["fault_summary"],
        "gates": result["gates"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
