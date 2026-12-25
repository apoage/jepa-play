"""J139-goal-presence: Key-only presence check per raw goal read.

Wraps each raw goal lookup (including inverse reads) with one boolean
membership check of (action, nav.key(entity)) in the pristine J131 factual
tombstone_table keys (including rejected tombstones), without reading values
or paying for a second raw goal probe.

On hit/miss disagreement, raises GoalPresenceConflict immediately before any
response or question is emitted. Outside J134, catches only GoalPresenceConflict
and emits one explicit goal-index conflict abstention with one missing-code
tile through ExpressionStream (text before drain).

Also runs a matched-corruption control on the same 166 J138 swaps where the
membership keys are relabeled identically while factual execution stays
pristine, demonstrating the limitation when support corruption agrees.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.goal_presence \
    --data-root .data
"""
from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from typing import AbstractSet, Any, Callable, Mapping

import numpy as np

from experiments import goal_swap as gs
from experiments import menu_demo as md
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "goal-presence.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "goal-presence.md"
JSON_SIZE_LIMIT = 900_000


class GoalPresenceConflict(RuntimeError):
    """Raised when raw goal lookup hit/miss disagrees with factual table key presence."""

    def __init__(self, action: int, entity_key: str, raw_present: bool, table_present: bool) -> None:
        self.action = int(action)
        self.entity_key = str(entity_key)
        self.raw_present = bool(raw_present)
        self.table_present = bool(table_present)
        super().__init__(
            f"goal-index conflict: action={self.action} entity={self.entity_key} "
            f"raw_present={self.raw_present} table_present={self.table_present}"
        )


def live_presence_keys(table: Mapping[tuple[int, str], Any]) -> AbstractSet[tuple[int, str]]:
    """View J131 normalized keys, including withheld entries, without copying."""
    return table.keys()


def relabel_presence_keys(
    presence_keys: AbstractSet[tuple[int, str]],
    word_a: str,
    word_b: str,
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> frozenset[tuple[int, str]]:
    """Bijectively relabel keys in a presence set (for matched-corruption control)."""
    ka = key_fn(word_a)
    kb = key_fn(word_b)
    out: set[tuple[int, str]] = set()
    for act, ek in presence_keys:
        if ek == ka:
            out.add((int(act), kb))
        elif ek == kb:
            out.add((int(act), ka))
        else:
            out.add((int(act), ek))
    return frozenset(out)


class GuardedGoalLookup:
    """Wrap raw goal lookup with exactly one boolean key-membership check per call."""

    def __init__(
        self,
        raw_lookup: Callable[[int, str], str | None],
        presence_keys: AbstractSet[tuple[int, str]],
        *,
        key_fn: Callable[[str], str] = nav.key,
    ) -> None:
        self._raw_lookup = raw_lookup
        self._presence_keys = presence_keys
        self._key_fn = key_fn
        self.raw_reads = 0
        self.membership_checks = 0
        # Compact trace entries: [action, normalized_entity, raw_present, table_present]
        self.trace: list[list[Any]] = []

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        ek = self._key_fn(entity)
        self.raw_reads += 1
        res = self._raw_lookup(act, entity)
        raw_present = res is not None
        self.membership_checks += 1
        table_present = (act, ek) in self._presence_keys
        self.trace.append([act, ek, raw_present, table_present])
        if raw_present != table_present:
            raise GoalPresenceConflict(act, ek, raw_present, table_present)
        return res


def _no_reply(_prompt: str) -> str:
    return ""


def run_guarded_menu_demo(
    system: Any,
    source_name: str,
    exemplar_name: str,
    connected_ctx: dict[str, Any],
    *,
    presence_keys: AbstractSet[tuple[int, str]],
    input_fn: Callable[[str], str] = _no_reply,
    plain: bool = True,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    out: io.StringIO | None = None,
) -> dict[str, Any]:
    """Run J134 connected menu demo with key-only presence guard outside J134."""
    guarded = GuardedGoalLookup(connected_ctx["goal_lookup_raw"], presence_keys)
    guarded_ctx = dict(connected_ctx)
    guarded_ctx["goal_lookup_raw"] = guarded
    out_buf = out if out is not None else io.StringIO()
    try:
        res = md.run_menu_demo(
            system,
            source_name,
            exemplar_name,
            connected_ctx=guarded_ctx,
            input_fn=input_fn,
            out=out_buf,
            plain=plain,
            render_fn=render_fn,
        )
        return {
            "answer": res["answer"],
            "initial_reason": res["initial_reason"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "seg_ids": [list(x) for x in res["seg_ids"]],
            "seg_texts": list(res["seg_texts"]),
            "tile_keys": [list(x) for x in res["tile_keys"]],
            "conflict_flagged": False,
            "raw_reads": guarded.raw_reads,
            "membership_checks": guarded.membership_checks,
            "trace": guarded.trace,
        }
    except GoalPresenceConflict as exc:
        actual_render = render_fn if render_fn is not None else system.renderer.render
        conflict_text = (
            f"abstained: goal-index conflict (op {exc.action} on {exc.entity_key}: "
            f"raw_present={exc.raw_present} vs table_present={exc.table_present})"
        )
        # Emit text before draining renderer; ensure orderly worker cleanup.
        stream = expr.ExpressionStream(actual_render, keep_tiles=True)
        try:
            out_buf.write(md.ae.sanitize_text(conflict_text) + "\n")
            out_buf.flush()
            stream.submit(0, 0, connected_ctx["missing_code"])
            tiles = stream.drain()
            for tile in tiles:
                out_buf.write(md.ae.format_tile(tile, plain=plain) + "\n")
            out_buf.flush()
        finally:
            stream.close()
        return {
            "answer": None,
            "initial_reason": "goal_index_conflict",
            "final_reason": "goal_index_conflict",
            "callback_asked": False,
            "seg_ids": [[0, 0]],
            "seg_texts": [conflict_text],
            "tile_keys": [[int(t.query_id), int(t.segment_index)] for t in tiles],
            "conflict_flagged": True,
            "raw_reads": guarded.raw_reads,
            "membership_checks": guarded.membership_checks,
            "trace": guarded.trace,
        }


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
) -> dict[str, Any]:
    system, ctx = md.load_connected_context(data_root)
    raw_lookup = ctx["goal_lookup_raw"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], ctx["inverse_map"]
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    leaf_inverses = (int(l2h_a), int(l2h_b))

    presence_keys = live_presence_keys(ctx["tombstone_table"])

    # Scorer-only fixture setup from saved records.
    full_evidence = json.loads((data_root / "checked-evidence.json").read_text(encoding="utf-8"))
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

    raw_edges = gs.enumerate_raw_links(raw_lookup, vocab_words, n_actions)
    leaf_owner: dict[str, int] = {}
    for (act, _src_k), dst_k in raw_edges.items():
        if act in hub_actions:
            leaf_owner[dst_k] = act

    j138 = json.loads(j138_path.read_text(encoding="utf-8"))
    j138_clean_by_qid = {int(c["qid"]): c for c in j138["clean_cases"]}
    j138_fault_by_qid = {int(c["qid"]): c for c in j138["fault_cases"]}

    # --- Arm 1: Clean (330 external requests, no reply) ---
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
        res = run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            ctx,
            presence_keys=presence_keys,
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

        ref = j138_clean_by_qid[qid]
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

    # --- Arm 2: Isolated Faults (166 J138 swaps, pristine presence_keys) ---
    eligible = [r for r in requests if nav.key(r["exemplar"]) in leaf_owner]
    fault_cases: list[dict[str, Any]] = []
    fault_flagged = 0
    fault_wrong = 0
    fault_wrong_facts = 0
    fault_callbacks = 0
    fault_visuals_ok = True
    fault_raw_reads = 0
    fault_membership_checks = 0
    fault_single_visual_all = True

    # --- Arm 3: Matched-Corruption Control (166 J138 swaps, relabeled presence_keys) ---
    ctrl_cases: list[dict[str, Any]] = []
    ctrl_correct = 0
    ctrl_wrong = 0
    ctrl_abstentions = 0
    ctrl_wrong_facts = 0
    ctrl_callbacks = 0
    ctrl_conflicts = 0
    ctrl_visuals_ok = True
    ctrl_raw_reads = 0
    ctrl_membership_checks = 0
    ctrl_parity_ok = 0
    ctrl_transitions: Counter[str] = Counter()

    for r in eligible:
        qid = r["qid"]
        partner = gs.choose_swap_partner(
            r["exemplar"],
            r["source"],
            leaf_owner,
            hub_actions,
            raw_edges,
            key_to_word,
        )
        swapped_lookup = gs.relabel_goal_lookup(raw_lookup, r["exemplar"], partner)
        swapped_ctx = dict(ctx)
        swapped_ctx["goal_lookup_raw"] = swapped_lookup

        # Isolated fault arm (pristine presence_keys).
        f_res = run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            swapped_ctx,
            presence_keys=presence_keys,
            input_fn=_no_reply,
            plain=True,
        )
        f_facts = gs.parse_emitted_facts(f_res["seg_texts"])
        f_w_facts = gs.count_wrong_facts(f_facts, raw_edges)
        f_vis_ok = gs.visuals_complete_ordered(f_res)
        if not f_vis_ok:
            fault_visuals_ok = False
        if len(f_res["tile_keys"]) != 1 or f_res["tile_keys"] != [[0, 0]]:
            fault_single_visual_all = False
        if f_res["conflict_flagged"]:
            fault_flagged += 1
        if f_res["callback_asked"]:
            fault_callbacks += 1
        if f_res["answer"] is not None:
            fault_wrong += 1
        fault_wrong_facts += f_w_facts
        fault_raw_reads += f_res["raw_reads"]
        fault_membership_checks += f_res["membership_checks"]

        fault_cases.append({
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "partner": partner,
            "expected": r["expected"],
            "answer": f_res["answer"],
            "final_reason": f_res["final_reason"],
            "callback_asked": f_res["callback_asked"],
            "conflict_flagged": f_res["conflict_flagged"],
            "wrong_facts": f_w_facts,
            "n_facts": len(f_facts),
            "visuals_ok": f_vis_ok,
            "raw_reads": f_res["raw_reads"],
            "membership_checks": f_res["membership_checks"],
            "trace": f_res["trace"],
            "seg_ids": f_res["seg_ids"],
            "seg_texts": f_res["seg_texts"],
            "tile_keys": f_res["tile_keys"],
        })

        # Matched-corruption control arm (relabeled presence_keys, factual store pristine).
        relabeled_keys = relabel_presence_keys(presence_keys, r["exemplar"], partner)
        k_res = run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            swapped_ctx,
            presence_keys=relabeled_keys,
            input_fn=_no_reply,
            plain=True,
        )
        k_facts = gs.parse_emitted_facts(k_res["seg_texts"])
        k_w_facts = gs.count_wrong_facts(k_facts, raw_edges)
        k_vis_ok = gs.visuals_complete_ordered(k_res)
        if not k_vis_ok:
            ctrl_visuals_ok = False
        if k_res["callback_asked"]:
            ctrl_callbacks += 1
        if k_res["conflict_flagged"]:
            ctrl_conflicts += 1
        if k_res["answer"] is None:
            ctrl_abstentions += 1
            k_state = "abstain"
        elif nav.key(k_res["answer"]) == nav.key(r["expected"]):
            ctrl_correct += 1
            k_state = "correct"
        else:
            ctrl_wrong += 1
            k_state = "wrong"
        ctrl_wrong_facts += k_w_facts
        ctrl_raw_reads += k_res["raw_reads"]
        ctrl_membership_checks += k_res["membership_checks"]

        ref_f = j138_fault_by_qid[qid]
        k_parity = (
            k_res["answer"] == ref_f["fault_answer"]
            and k_res["final_reason"] == ref_f["fault_reason"]
            and k_res["seg_texts"] == ref_f["seg_texts"]
            and k_res["tile_keys"] == ref_f["tile_keys"]
            and k_res["callback_asked"] == ref_f["callback_asked"]
        )
        if k_parity:
            ctrl_parity_ok += 1

        c_ref = j138_clean_by_qid[qid]
        c_state = (
            "abstain" if c_ref["answer"] is None
            else ("correct" if nav.key(c_ref["answer"]) == nav.key(r["expected"]) else "wrong")
        )
        ctrl_transitions[f"{c_state}->{k_state}"] += 1

        ctrl_cases.append({
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "partner": partner,
            "expected": r["expected"],
            "answer": k_res["answer"],
            "final_reason": k_res["final_reason"],
            "callback_asked": k_res["callback_asked"],
            "conflict_flagged": k_res["conflict_flagged"],
            "wrong_facts": k_w_facts,
            "n_facts": len(k_facts),
            "visuals_ok": k_vis_ok,
            "raw_reads": k_res["raw_reads"],
            "membership_checks": k_res["membership_checks"],
            "trace": k_res["trace"],
            "seg_ids": k_res["seg_ids"],
            "seg_texts": k_res["seg_texts"],
            "tile_keys": k_res["tile_keys"],
        })

    checks_equal_reads = (
        clean_raw_reads == clean_membership_checks
        and fault_raw_reads == fault_membership_checks
        and ctrl_raw_reads == ctrl_membership_checks
    )

    gates = {
        "clean_parity_330": clean_parity_ok == 330,
        "clean_correct_144": clean_correct == 144,
        "clean_zero_wrong": clean_wrong == 0,
        "clean_zero_conflicts": clean_conflicts == 0,
        "all_166_faults_flagged": fault_flagged == 166,
        "fault_zero_callbacks": fault_callbacks == 0,
        "fault_zero_facts": fault_wrong_facts == 0 and all(c["n_facts"] == 0 for c in fault_cases),
        "fault_single_visual_each": fault_single_visual_all,
        "ctrl_reproduces_j138_case_by_case": (
            ctrl_parity_ok == 166 and ctrl_wrong == 49 and ctrl_abstentions == 117
        ),
        "visuals_complete_ordered_all_arms": (
            clean_visuals_ok and fault_visuals_ok and ctrl_visuals_ok
        ),
        "one_membership_check_per_goal_read": checks_equal_reads,
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": "J139-goal-presence",
        "config": {
            "j91_seeds": [23, 25, 31],
            "j133_shuffle_seed": 96,
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_presence_keys": len(presence_keys),
            "n_clean_requests": len(requests),
            "n_eligible_faults": len(eligible),
            "policy": "J134 connected, no_reply, key-only presence guard outside J134",
        },
        "clean_summary": {
            "parity_vs_j138": clean_parity_ok,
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
            "conflicts_flagged": fault_flagged,
            "wrong_answers": fault_wrong,
            "wrong_facts": fault_wrong_facts,
            "callbacks": fault_callbacks,
            "single_visual_all": fault_single_visual_all,
            "visuals_ok": fault_visuals_ok,
            "raw_reads": fault_raw_reads,
            "membership_checks": fault_membership_checks,
        },
        "control_summary": {
            "eligible": len(eligible),
            "parity_vs_j138": ctrl_parity_ok,
            "correct": ctrl_correct,
            "wrong_answers": ctrl_wrong,
            "wrong_facts": ctrl_wrong_facts,
            "abstentions": ctrl_abstentions,
            "callbacks": ctrl_callbacks,
            "conflicts_flagged": ctrl_conflicts,
            "visuals_ok": ctrl_visuals_ok,
            "raw_reads": ctrl_raw_reads,
            "membership_checks": ctrl_membership_checks,
            "transitions": dict(sorted(ctrl_transitions.items())),
        },
        "gates": gates,
        "clean_cases": clean_cases,
        "fault_cases": fault_cases,
        "control_cases": ctrl_cases,
        "limitations": [
            "Fixed fixture (J91 seeds 23/25/31, J133 shuffle 96) and one deterministic swap partner per request.",
            "Goal-only corruption; no claim about joint corruption of the factual store.",
            "Clean and isolated requests check the live factual key view once per raw goal read, including misses. Only the matched control constructs a relabeled set during fixture setup.",
            "Cannot detect identical support corruption (demonstrated by matched-corruption control reproducing 49 wrong and 117 abstentions).",
            "Cannot detect within-role changes that preserve key presence in the factual table.",
        ],
    }


def write_markdown_report(result: dict[str, Any], path: Path) -> None:
    cs = result["clean_summary"]
    fs = result["fault_summary"]
    ks = result["control_summary"]
    gates = result["gates"]
    lines = [
        "# J139 Goal Presence",
        "",
        f"PASS: **{gates['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: {result['config']['j91_seeds']}",
        f"- J133 shuffle seed: {result['config']['j133_shuffle_seed']}",
        f"- Hub actions: {result['config']['hub_actions']}, leaf inverses: {result['config']['leaf_inverses']}",
        f"- Pristine presence keys (incl. rejected tombstones): {result['config']['n_presence_keys']}",
        f"- Clean requests: {result['config']['n_clean_requests']}, eligible faults: {result['config']['n_eligible_faults']}",
        "",
        "## Clean Arm (330 external, no reply)",
        f"- Parity vs J138: {cs['parity_vs_j138']}/330",
        f"- Correct: {cs['correct']}, Wrong: {cs['wrong_answers']}, Wrong facts: {cs['wrong_facts']}",
        f"- Abstentions: {cs['abstentions']}, Callbacks: {cs['callbacks']}, Conflicts flagged: {cs['conflicts_flagged']}",
        f"- Raw reads: {cs['raw_reads']}, Membership checks: {cs['membership_checks']}, Visuals OK: {cs['visuals_ok']}",
        "",
        "## Isolated Fault Arm (166 J138 swaps, pristine keys)",
        f"- Conflicts flagged: {fs['conflicts_flagged']}/166",
        f"- Wrong: {fs['wrong_answers']}, Wrong facts: {fs['wrong_facts']}, Callbacks: {fs['callbacks']}",
        f"- Single aligned visual each: {fs['single_visual_all']}, Visuals OK: {fs['visuals_ok']}",
        f"- Raw reads: {fs['raw_reads']}, Membership checks: {fs['membership_checks']}",
        "",
        "## Matched-Corruption Control (166 J138 swaps, relabeled keys)",
        f"- Parity vs J138 fault arm: {ks['parity_vs_j138']}/166",
        f"- Correct: {ks['correct']}, Wrong: {ks['wrong_answers']}, Abstentions: {ks['abstentions']}",
        f"- Wrong facts: {ks['wrong_facts']}, Callbacks: {ks['callbacks']}, Conflicts flagged: {ks['conflicts_flagged']}",
        f"- Raw reads: {ks['raw_reads']}, Membership checks: {ks['membership_checks']}, Visuals OK: {ks['visuals_ok']}",
        f"- Transitions (clean->control): `{ks['transitions']}`",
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
        "control_summary": result["control_summary"],
        "gates": result["gates"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
