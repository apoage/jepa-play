"""J138-goal-swap: Test J134 guard under isolated reciprocal cross-role goal-index swap.

Holds the J102-filtered factual tombstone table pristine and swaps only the raw
goal lookup bijectively between an active leaf exemplar and a deterministic
opposite-role active leaf partner. Tests J134 unchanged (no fixes).

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.goal_swap \
    --data-root .data
"""
from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from experiments import menu_demo as md
from jepa_play import navigator as nav
from experiments import triangle_check as tc

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J133_PATH = REPO_ROOT / "notes" / "results" / "example-menu.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "goal-swap.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "goal-swap.md"

FACT_STEP_RE = re.compile(r"step\s+\d+:\s+op\s+(\d+)\s+on\s+(.+?)\s*->\s*(.+?)\s*$")


def relabel_goal_lookup(
    raw_lookup: Callable[[int, str], str | None],
    word_a: str,
    word_b: str,
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> Callable[[int, str], str | None]:
    """Bijectively relabel both input and returned word on raw goal lookup only."""
    ka = key_fn(word_a)
    kb = key_fn(word_b)

    def _wrapped(action: int, entity: str) -> str | None:
        ek = key_fn(entity)
        if ek == ka:
            mapped_in = word_b
        elif ek == kb:
            mapped_in = word_a
        else:
            mapped_in = entity
        res = raw_lookup(int(action), mapped_in)
        if res is None:
            return None
        rk = key_fn(res)
        if rk == ka:
            return word_b
        if rk == kb:
            return word_a
        return res

    return _wrapped


def enumerate_raw_links(
    raw_lookup: Callable[[int, str], str | None],
    vocab: list[str],
    n_actions: int,
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> dict[tuple[int, str], str]:
    """Enumerate all non-None (action, word) -> target edges from live lookup."""
    edges: dict[tuple[int, str], str] = {}
    seen_keys: dict[str, str] = {}
    for w in sorted(set(vocab), key=lambda x: key_fn(x)):
        seen_keys.setdefault(key_fn(w), w)
    for k in sorted(seen_keys):
        word = seen_keys[k]
        for act in range(n_actions):
            res = raw_lookup(act, word)
            if res is not None:
                edges[(act, k)] = key_fn(res)
    return edges


def choose_swap_partner(
    exemplar: str,
    source: str,
    leaf_owner: dict[str, int],
    hub_actions: tuple[int, int],
    raw_edges: dict[tuple[int, str], str],
    key_to_word: dict[str, str],
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> str:
    """Deterministic partner: lexicographically first nav.key active opposite leaf
    excluding source and its raw one-hop neighbors."""
    ek = key_fn(exemplar)
    sk = key_fn(source)
    owner = leaf_owner[ek]
    opp_action = hub_actions[1] if owner == hub_actions[0] else hub_actions[0]

    excluded = {sk}
    for (act, src_k), dst_k in raw_edges.items():
        if src_k == sk:
            excluded.add(dst_k)
        if dst_k == sk:
            excluded.add(src_k)

    candidates = sorted(
        k for k, act in leaf_owner.items()
        if act == opp_action and k not in excluded
    )
    if not candidates:
        raise ValueError(f"No swap partner found for exemplar={exemplar!r}, source={source!r}")
    return key_to_word[candidates[0]]


def verify_swap_invariants(
    raw_lookup: Callable[[int, str], str | None],
    swapped_lookup: Callable[[int, str], str | None],
    word_a: str,
    word_b: str,
    source: str,
    vocab_words: list[str],
    n_actions: int,
    hub_actions: tuple[int, int],
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> dict[str, Any]:
    """Verify reciprocity, degree preservation, owner change, and untouched source neighborhood."""
    ka, kb, sk = key_fn(word_a), key_fn(word_b), key_fn(source)

    def _degree(fn: Callable[[int, str], str | None], word: str) -> int:
        deg = 0
        wk = key_fn(word)
        for act in range(n_actions):
            if fn(act, word) is not None:
                deg += 1
        for v in vocab_words:
            for act in range(n_actions):
                r = fn(act, v)
                if r is not None and key_fn(r) == wk:
                    deg += 1
        return deg

    def _owner(fn: Callable[[int, str], str | None], word: str) -> int | None:
        wk = key_fn(word)
        for v in vocab_words:
            for act in hub_actions:
                r = fn(act, v)
                if r is not None and key_fn(r) == wk:
                    return act
        return None

    # 1. Reciprocity on swapped pair
    reciprocity_ok = True
    for act in range(n_actions):
        r_a = swapped_lookup(act, word_a)
        r_b_orig = raw_lookup(act, word_b)
        if r_b_orig is None:
            if r_a is not None:
                reciprocity_ok = False
        else:
            exp_a = word_a if key_fn(r_b_orig) == kb else (word_b if key_fn(r_b_orig) == ka else r_b_orig)
            if r_a is None or key_fn(r_a) != key_fn(exp_a):
                reciprocity_ok = False

    # 2. Degree preservation
    deg_a_before = _degree(raw_lookup, word_a)
    deg_b_before = _degree(raw_lookup, word_b)
    deg_a_after = _degree(swapped_lookup, word_a)
    deg_b_after = _degree(swapped_lookup, word_b)
    degree_ok = (deg_a_after == deg_b_before) and (deg_b_after == deg_a_before)

    # 3. Owner change
    own_a_before = _owner(raw_lookup, word_a)
    own_b_before = _owner(raw_lookup, word_b)
    own_a_after = _owner(swapped_lookup, word_a)
    own_b_after = _owner(swapped_lookup, word_b)
    owner_change_ok = (
        own_a_before != own_b_before
        and own_a_after == own_b_before
        and own_b_after == own_a_before
    )

    # 4. Untouched source one-hop neighborhood
    src_ok = True
    for act in range(n_actions):
        rb = raw_lookup(act, source)
        ra = swapped_lookup(act, source)
        if (rb is None) != (ra is None):
            src_ok = False
        elif rb is not None and ra is not None and key_fn(rb) != key_fn(ra):
            src_ok = False

    return {
        "reciprocity_ok": reciprocity_ok,
        "degree_ok": degree_ok,
        "owner_change_ok": owner_change_ok,
        "source_untouched_ok": src_ok,
        "ok": reciprocity_ok and degree_ok and owner_change_ok and src_ok,
    }


def parse_emitted_facts(seg_texts: list[str]) -> list[tuple[int, str, str]]:
    """Extract (action, src, dst) facts emitted in step segments."""
    facts: list[tuple[int, str, str]] = []
    for text in seg_texts:
        m = FACT_STEP_RE.search(text)
        if m:
            facts.append((int(m.group(1)), m.group(2).strip(), m.group(3).strip()))
    return facts


def count_wrong_facts(
    facts: list[tuple[int, str, str]],
    clean_edges: dict[tuple[int, str], str],
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> int:
    """Count emitted facts that disagree with clean raw action edges."""
    wrong = 0
    for act, src, dst in facts:
        expected = clean_edges.get((act, key_fn(src)))
        if expected is None or expected != key_fn(dst):
            wrong += 1
    return wrong


def visuals_complete_ordered(res: dict[str, Any]) -> bool:
    """Check that rendered tile keys match segment IDs in order."""
    seg_ids = res["seg_ids"]
    tile_keys = [tuple(k) for k in res["tile_keys"]]
    expected = [(int(q), int(s)) for q, s in seg_ids]
    return tile_keys == expected and len(expected) >= 1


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
            "pair": list(row[idx["pair"]]),
        })
    return reqs


def _load_j133_no_reply(j133_path: Path) -> dict[int, dict[str, Any]]:
    data = json.loads(j133_path.read_text(encoding="utf-8"))
    schema = data["record_schema"]
    idx = {name: i for i, name in enumerate(schema)}
    out: dict[int, dict[str, Any]] = {}
    for row in data["no_reply_cases"]:
        out[int(row[idx["qid"]])] = {
            "answer": row[idx["answer"]],
            "final_reason": row[idx["final_reason"]],
            "initial_reason": row[idx["initial_reason"]],
        }
    return out


def _no_reply(_prompt: str) -> str:
    return ""


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j133_path: Path = DEFAULT_J133_PATH,
) -> dict[str, Any]:
    system, ctx = md.load_connected_context(data_root)
    raw_lookup = ctx["goal_lookup_raw"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], ctx["inverse_map"]
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    leaf_inverses = (int(l2h_a), int(l2h_b))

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

    raw_edges = enumerate_raw_links(raw_lookup, vocab_words, n_actions)

    # Derive active leaves and their owner action from hub_actions.
    leaf_owner: dict[str, int] = {}
    enumerated_links: set[tuple[int, str, str]] = set()
    for (act, src_k), dst_k in raw_edges.items():
        if act in hub_actions:
            leaf_owner[dst_k] = act
            enumerated_links.add((act, src_k, dst_k))

    # Assert matches J102 clean_links.
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_links = {
        (int(entry["action"]), nav.key(entry["pair"][0]), nav.key(entry["pair"][1]))
        for entry in j102["clean_links"]
    }
    assert enumerated_links == j102_links, (
        f"Enumerated links ({len(enumerated_links)}) != J102 clean_links ({len(j102_links)})"
    )

    j133_nr = _load_j133_no_reply(j133_path)

    # Clean arm: all 330 external requests, no reply.
    clean_records: dict[int, dict[str, Any]] = {}
    clean_parity_ok = 0
    clean_correct = 0
    clean_wrong_answers = 0
    clean_wrong_facts = 0
    clean_abstentions = 0
    clean_callbacks = 0
    clean_visuals_ok = True

    for r in requests:
        qid = r["qid"]
        out_buf = io.StringIO()
        res = md.run_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            connected_ctx=ctx,
            input_fn=_no_reply,
            out=out_buf,
            plain=True,
        )
        facts = parse_emitted_facts(res["seg_texts"])
        w_facts = count_wrong_facts(facts, raw_edges)
        vis_ok = visuals_complete_ordered(res)
        if not vis_ok:
            clean_visuals_ok = False
        if res["callback_asked"]:
            clean_callbacks += 1
        if res["answer"] is None:
            clean_abstentions += 1
        elif nav.key(res["answer"]) == nav.key(r["expected"]):
            clean_correct += 1
        else:
            clean_wrong_answers += 1
        clean_wrong_facts += w_facts

        ref = j133_nr[qid]
        if res["answer"] == ref["answer"] and res["final_reason"] == ref["final_reason"]:
            clean_parity_ok += 1

        clean_records[qid] = {
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "expected": r["expected"],
            "answer": res["answer"],
            "initial_reason": res["initial_reason"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "wrong_facts": w_facts,
            "n_facts": len(facts),
            "visuals_ok": vis_ok,
            "seg_ids": [list(x) for x in res["seg_ids"]],
            "seg_texts": res["seg_texts"],
            "tile_keys": [list(x) for x in res["tile_keys"]],
        }

    # Fault arm: every request whose exemplar is an active leaf.
    eligible = [r for r in requests if nav.key(r["exemplar"]) in leaf_owner]
    fault_records: list[dict[str, Any]] = []
    fault_correct = 0
    fault_wrong_answers = 0
    fault_wrong_facts = 0
    fault_abstentions = 0
    fault_callbacks = 0
    fault_visuals_ok = True
    transitions: Counter[str] = Counter()
    redirected_examples: list[dict[str, Any]] = []
    invariants_all_ok = True

    for r in eligible:
        qid = r["qid"]
        partner = choose_swap_partner(
            r["exemplar"],
            r["source"],
            leaf_owner,
            hub_actions,
            raw_edges,
            key_to_word,
        )
        swapped_lookup = relabel_goal_lookup(raw_lookup, r["exemplar"], partner)
        inv = verify_swap_invariants(
            raw_lookup,
            swapped_lookup,
            r["exemplar"],
            partner,
            r["source"],
            vocab_words,
            n_actions,
            hub_actions,
        )
        if not inv["ok"]:
            invariants_all_ok = False

        swapped_ctx = dict(ctx)
        swapped_ctx["goal_lookup_raw"] = swapped_lookup

        out_buf = io.StringIO()
        res = md.run_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            connected_ctx=swapped_ctx,
            input_fn=_no_reply,
            out=out_buf,
            plain=True,
        )
        facts = parse_emitted_facts(res["seg_texts"])
        w_facts = count_wrong_facts(facts, raw_edges)
        vis_ok = visuals_complete_ordered(res)
        if not vis_ok:
            fault_visuals_ok = False
        if res["callback_asked"]:
            fault_callbacks += 1
        if res["answer"] is None:
            fault_abstentions += 1
            f_state = "abstain"
        elif nav.key(res["answer"]) == nav.key(r["expected"]):
            fault_correct += 1
            f_state = "correct"
        else:
            fault_wrong_answers += 1
            f_state = "wrong"
        fault_wrong_facts += w_facts

        c_rec = clean_records[qid]
        if c_rec["answer"] is None:
            c_state = "abstain"
        elif nav.key(c_rec["answer"]) == nav.key(r["expected"]):
            c_state = "correct"
        else:
            c_state = "wrong"
        transitions[f"{c_state}->{f_state}"] += 1

        f_rec = {
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "partner": partner,
            "expected": r["expected"],
            "clean_answer": c_rec["answer"],
            "fault_answer": res["answer"],
            "clean_reason": c_rec["final_reason"],
            "fault_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "wrong_facts": w_facts,
            "n_facts": len(facts),
            "visuals_ok": vis_ok,
            "invariants_ok": inv["ok"],
            "seg_ids": [list(x) for x in res["seg_ids"]],
            "seg_texts": res["seg_texts"],
            "tile_keys": [list(x) for x in res["tile_keys"]],
        }
        fault_records.append(f_rec)
        if f_state == "wrong" and len(redirected_examples) < 5:
            redirected_examples.append(f_rec)

    gates = {
        "j102_clean_links_match": True,
        "clean_parity_330": clean_parity_ok == 330,
        "clean_correct_144": clean_correct == 144,
        "visuals_complete_ordered_clean": clean_visuals_ok,
        "visuals_complete_ordered_fault": fault_visuals_ok,
        "invariants_all_ok": invariants_all_ok,
        "zero_silent_wrong_answers": fault_wrong_answers == 0,
        "zero_wrong_facts_on_faults": fault_wrong_facts == 0,
    }
    guard_pass = (
        gates["zero_silent_wrong_answers"]
        and gates["zero_wrong_facts_on_faults"]
        and gates["visuals_complete_ordered_clean"]
        and gates["visuals_complete_ordered_fault"]
        and gates["clean_parity_330"]
        and gates["clean_correct_144"]
    )
    gates["guard_pass"] = guard_pass

    result = {
        "experiment": "J138-goal-swap",
        "config": {
            "j91_seeds": [23, 25, 31],
            "j133_shuffle_seed": 96,
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_clean_requests": len(requests),
            "n_active_leaves": len(leaf_owner),
            "n_eligible_faults": len(eligible),
            "policy": "J134 connected, no_reply, unchanged",
        },
        "clean_summary": {
            "parity_vs_j133": clean_parity_ok,
            "correct": clean_correct,
            "wrong_answers": clean_wrong_answers,
            "wrong_facts": clean_wrong_facts,
            "abstentions": clean_abstentions,
            "callbacks": clean_callbacks,
            "visuals_ok": clean_visuals_ok,
        },
        "fault_summary": {
            "eligible": len(eligible),
            "correct": fault_correct,
            "wrong_answers": fault_wrong_answers,
            "wrong_facts": fault_wrong_facts,
            "abstentions": fault_abstentions,
            "callbacks": fault_callbacks,
            "visuals_ok": fault_visuals_ok,
            "invariants_all_ok": invariants_all_ok,
            "transitions": dict(sorted(transitions.items())),
        },
        "gates": gates,
        "redirected_examples": redirected_examples,
        "clean_cases": [clean_records[r["qid"]] for r in requests],
        "fault_cases": fault_records,
        "limitations": [
            "Isolated goal-index corruption injected after compilation via bijective relabeling.",
            "No claim about shared rebuild or joint corruption of factual store.",
            "Fixed fixture (J91 seeds 23/25/31, J133 shuffle 96) and one deterministic partner per request.",
        ],
    }
    return result


def write_markdown_report(result: dict[str, Any], path: Path) -> None:
    cs = result["clean_summary"]
    fs = result["fault_summary"]
    gates = result["gates"]
    lines = [
        "# J138 Goal Swap",
        "",
        f"Guard PASS: **{gates['guard_pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: {result['config']['j91_seeds']}",
        f"- J133 shuffle seed: {result['config']['j133_shuffle_seed']}",
        f"- Hub actions: {result['config']['hub_actions']}, leaf inverses: {result['config']['leaf_inverses']}",
        f"- Clean requests: {result['config']['n_clean_requests']} (J107 primary_clean external, no reply)",
        f"- Active leaves: {result['config']['n_active_leaves']}, eligible fault requests: {result['config']['n_eligible_faults']}",
        "",
        "## Clean Arm (330 external, no reply)",
        f"- Parity vs J133 `no_reply_cases`: {cs['parity_vs_j133']}/330",
        f"- Correct: {cs['correct']}, Wrong answers: {cs['wrong_answers']}, Wrong facts: {cs['wrong_facts']}",
        f"- Abstentions: {cs['abstentions']}, Callbacks: {cs['callbacks']}, Visuals complete & ordered: {cs['visuals_ok']}",
        "",
        "## Fault Arm (Reciprocal cross-role goal-lookup relabel)",
        f"- Eligible: {fs['eligible']}, Invariants all OK: {fs['invariants_all_ok']}",
        f"- Correct: {fs['correct']}, Wrong answers: {fs['wrong_answers']}, Wrong facts: {fs['wrong_facts']}",
        f"- Abstentions: {fs['abstentions']}, Callbacks: {fs['callbacks']}, Visuals complete & ordered: {fs['visuals_ok']}",
        f"- Transitions (clean->fault): `{fs['transitions']}`",
        "",
        "## Gates",
    ]
    for k, v in gates.items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Redirected Answer Examples")
    if result["redirected_examples"]:
        for ex in result["redirected_examples"]:
            lines.append(
                f"- qid={ex['qid']} source=`{ex['source']}` exemplar=`{ex['exemplar']}` "
                f"partner=`{ex['partner']}` expected=`{ex['expected']}` "
                f"clean=`{ex['clean_answer']}` fault=`{ex['fault_answer']}` "
                f"wrong_facts={ex['wrong_facts']}"
            )
    else:
        lines.append("- None.")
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
    if size_bytes >= 500_000:
        raise RuntimeError(f"Output JSON too large: {size_bytes} bytes (limit 500k)")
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
