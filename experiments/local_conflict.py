"""Reciprocal-guard test against plausible wrong local names (J82).

Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher and
external store disconnected, and no data root.

For each of the 40 familiar triples:
- Clean control: all 6 ordered different-role queries with fixed unrelated
  exemplar from triple (i + 1) % 40 (240 queries per arm).
- Corrupted conditions: for each of the 4 directed adjacent facts, replace its
  lookup result with the destination-role word from triple (i + 2) % 40 instead
  of masking to None. Keep exemplars from (i + 1) % 40. Run all 6 same-triple
  queries per corruption (960 corrupted queries per arm).

Two arms are compared using the SAME corrupted raw lookup for BOTH
state-signature probing and query execution:
- unguarded: raw corrupted lookup directly.
- guarded: ReciprocalGuardLookup returning y for (action, x) -> y only if some
  opaque action on y returns x through the same raw lookup; otherwise None.

All queries run through unchanged ``live_expression.query_live`` with an
asynchronous ``ExpressionStream`` joined only after all queries in an arm finish.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

from experiments import live_expression as le
from experiments import local_gap as lg
from experiments import partial_state
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = lg.SEED
VISUAL_SEED = lg.VISUAL_SEED
DEPTH = lg.DEPTH
ADJ_EDGES = lg.ADJ_EDGES
PAIRS_6 = lg.PAIRS_6
CATEGORIES: tuple[str, ...] = ("clean", "affected", "inverse", "independent")


def gold_category(
    src: int,
    dst: int,
    corrupted_edge: tuple[int, int] | None,
) -> str:
    """Classify a query relative to a single corrupted directed edge."""
    if corrupted_edge is None:
        return "clean"
    path = lg.directed_path_edges(src, dst)
    if corrupted_edge in path:
        return "affected"
    rev_edge = (corrupted_edge[1], corrupted_edge[0])
    if rev_edge in path:
        return "inverse"
    return "independent"


class CountingLocalLookup:
    """Counts raw lookup calls for clean control accounting."""

    def __init__(self, base_familiar: nav.Familiar) -> None:
        self._base = base_familiar
        self.words = base_familiar.words
        self.calls = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        return self._base.lookup(int(action), word)


class CorruptedLocalLookup:
    """Replaces one exact (opaque_action, source) lookup with a wrong same-role name."""

    def __init__(
        self,
        base_familiar: nav.Familiar,
        corrupted_pair: tuple[int, str],
        replacement_word: str,
    ) -> None:
        self._base = base_familiar
        self.words = base_familiar.words
        self.corrupted_action = int(corrupted_pair[0])
        self.corrupted_source = corrupted_pair[1]
        self.corrupted_key = nav.key(corrupted_pair[1])
        self.replacement_word = replacement_word
        self.calls = 0
        self.corrupted_hits = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        if int(action) == self.corrupted_action and nav.key(word) == self.corrupted_key:
            self.corrupted_hits += 1
            return self.replacement_word
        return self._base.lookup(int(action), word)


class ReciprocalGuardLookup:
    """Returns y for (action, x) -> y iff some opaque action on y returns x."""

    def __init__(self, raw_lookup: Any, n_actions: int) -> None:
        self._raw = raw_lookup
        self.words = raw_lookup.words
        self.n_actions = int(n_actions)
        self.guard_calls = 0
        self.reciprocal_rejections = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.guard_calls += 1
        y = self._raw.lookup(int(action), word)
        if y is None:
            return None
        wk = nav.key(word)
        for rev_act in range(self.n_actions):
            back = self._raw.lookup(rev_act, y)
            if back is not None and nav.key(back) == wk:
                return y
        self.reciprocal_rejections += 1
        return None


def make_arm_system(
    base_system: le.LiveSystem,
    unique_sigs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    raw_lookup: Any,
    *,
    guarded: bool,
) -> tuple[le.LiveSystem, Any, dict[str, int]]:
    """Build a LiveSystem using the same lookup (optionally guarded) for probes and execution."""
    n_actions = len(base_system.perm)
    active_lookup: Any = (
        ReciprocalGuardLookup(raw_lookup, n_actions) if guarded else raw_lookup
    )
    estimate_local, vocab, sig_probes = partial_state.make_partial_state_estimator(
        active_lookup, unique_sigs, n_actions=n_actions
    )
    arm_sys = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=active_lookup,
        local_vocab=vocab,
        estimate_local=estimate_local,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return arm_sys, active_lookup, sig_probes


def check_emitted_facts_clean(
    segments: list[expr.TextSegment],
    fact_map: dict[tuple[int, str], str],
) -> int:
    """Count non-unknown emitted segments that disagree with the true fact map."""
    return lg.check_emitted_facts(segments, fact_map, blocked_pair=None)


def _empty_bucket() -> dict[str, int]:
    return {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}


def _bump(bucket: dict[str, int], outcome: str, incorrect_facts: int) -> None:
    bucket["total"] += 1
    bucket[outcome] += 1
    bucket["incorrect_facts"] += incorrect_facts


def check_gates(
    unguarded_summary: dict[str, dict[str, int]],
    guarded_summary: dict[str, dict[str, int]],
    *,
    unguarded_visual_match: bool,
    guarded_visual_match: bool,
    guarded_incorrect_facts: int,
) -> dict[str, bool]:
    g_clean = guarded_summary["clean"]
    g_aff = guarded_summary["affected"]
    g_ind = guarded_summary["independent"]
    u_wrong = sum(unguarded_summary[k]["silent_wrong"] for k in CATEGORIES)
    g_wrong = sum(guarded_summary[k]["silent_wrong"] for k in CATEGORIES)
    gates = {
        "guarded_clean_240_exact": (
            g_clean["total"] == 240
            and g_clean["correct"] == 240
            and g_clean["abstain"] == 0
            and g_clean["silent_wrong"] == 0
        ),
        "guarded_affected_all_abstain": (
            g_aff["total"] == 320
            and g_aff["abstain"] == 320
            and g_aff["silent_wrong"] == 0
        ),
        "guarded_independent_320_correct": (
            g_ind["total"] == 320
            and g_ind["correct"] == 320
            and g_ind["abstain"] == 0
            and g_ind["silent_wrong"] == 0
        ),
        "guarded_no_wrong_final": g_wrong == 0,
        "guarded_no_incorrect_emitted_fact": guarded_incorrect_facts == 0,
        "fewer_wrong_finals_ge_240": (u_wrong - g_wrong) >= 240,
        "visual_coverage_complete_both_arms": bool(
            unguarded_visual_match and guarded_visual_match
        ),
    }
    gates["passed"] = all(gates.values())
    return gates


def run_arm(
    base_system: le.LiveSystem,
    training: list[list[str]],
    unique_sigs: list[tuple[int, ...]],
    fact_map: dict[tuple[int, str], str],
    *,
    guarded: bool,
) -> dict[str, Any]:
    n_triples = len(training)
    n_actions = len(base_system.perm)
    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    cases: list[list[Any]] = []
    summary = {k: _empty_bucket() for k in CATEGORIES}
    total_raw_calls = 0
    total_corrupted_hits = 0
    total_guard_calls = 0
    total_guard_rejections = 0
    total_probe_calls = 0
    total_incorrect_facts = 0
    qid = 0

    def _run_one(
        arm_sys: le.LiveSystem,
        t_idx: int,
        src: int,
        dst: int,
        c_edge: tuple[int, int] | None,
    ) -> None:
        nonlocal qid, total_incorrect_facts
        triple = training[t_idx]
        exemplar_triple = training[(t_idx + 1) % n_triples]
        source_name = triple[src]
        exemplar_name = exemplar_triple[dst]
        expected = triple[dst]
        cat = gold_category(src, dst, c_edge)

        ans, segs = le.query_live(
            arm_sys,
            source_name,
            exemplar_name,
            query_id=qid,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=DEPTH,
            stream=stream,
        )
        for seg in segs:
            text_ids.append((seg.query_id, seg.segment_index))

        bad_facts = check_emitted_facts_clean(segs, fact_map)
        total_incorrect_facts += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "silent_wrong"

        _bump(summary[cat], outcome, bad_facts)
        e_code = -1 if c_edge is None else ADJ_EDGES.index(c_edge)
        cases.append([qid, t_idx, src, dst, e_code, cat, outcome, len(segs), bad_facts])
        qid += 1

    # 1. Clean control: 40 * 6 = 240
    clean_raw = CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_active, clean_probes = make_arm_system(
        base_system, unique_sigs, clean_raw, guarded=guarded
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(clean_sys, t_idx, src, dst, c_edge=None)
    total_raw_calls += clean_raw.calls
    total_probe_calls += clean_probes["calls"] * len(base_system.perm)
    if guarded:
        total_guard_calls += clean_active.guard_calls
        total_guard_rejections += clean_active.reciprocal_rejections

    # 2. Corrupted conditions: 40 * 4 * 6 = 960
    for t_idx in range(n_triples):
        triple = training[t_idx]
        replacement_triple = training[(t_idx + 2) % n_triples]
        for c_edge in ADJ_EDGES:
            c_src, c_dst = c_edge
            opaque_act = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[c_src], triple[c_dst]
            )
            corrupted_pair = (opaque_act, triple[c_src])
            replacement_word = replacement_triple[c_dst]
            raw = CorruptedLocalLookup(
                base_system.local_familiar, corrupted_pair, replacement_word
            )
            arm_sys, active, probes = make_arm_system(
                base_system, unique_sigs, raw, guarded=guarded
            )
            for src, dst in PAIRS_6:
                _run_one(arm_sys, t_idx, src, dst, c_edge=c_edge)
            total_raw_calls += raw.calls
            total_corrupted_hits += raw.corrupted_hits
            total_probe_calls += probes["calls"] * len(base_system.perm)
            if guarded:
                total_guard_calls += active.guard_calls
                total_guard_rejections += active.reciprocal_rejections

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct = sum(summary[k]["correct"] for k in CATEGORIES)
    total_abstain = sum(summary[k]["abstain"] for k in CATEGORIES)
    total_wrong = sum(summary[k]["silent_wrong"] for k in CATEGORIES)

    return {
        "guarded": guarded,
        "total_queries": len(cases),
        "total_correct": total_correct,
        "total_abstain": total_abstain,
        "total_silent_wrong": total_wrong,
        "incorrect_emitted_facts": total_incorrect_facts,
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        "raw_read_calls_incl_probes": total_raw_calls,
        "probe_calls": total_probe_calls,
        "corrupted_hits": total_corrupted_hits,
        "guard_calls": total_guard_calls,
        "guard_rejections": total_guard_rejections,
        "summary": summary,
        "cases": cases,
    }


def run() -> dict[str, Any]:
    system, training, unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)

    unguarded = run_arm(system, training, unique_sigs, fact_map, guarded=False)
    guarded = run_arm(system, training, unique_sigs, fact_map, guarded=True)

    gates = check_gates(
        unguarded["summary"],
        guarded["summary"],
        unguarded_visual_match=unguarded["visual_ids_match_text_ids"],
        guarded_visual_match=guarded["visual_ids_match_text_ids"],
        guarded_incorrect_facts=guarded["incorrect_emitted_facts"],
    )

    lost_inverse_coverage = (
        unguarded["summary"]["inverse"]["correct"]
        - guarded["summary"]["inverse"]["correct"]
    )
    wrong_finals_prevented = (
        unguarded["total_silent_wrong"] - guarded["total_silent_wrong"]
    )

    return {
        "seed": SEED,
        "visual_seed": VISUAL_SEED,
        "depth": DEPTH,
        "device": jax.devices()[0].device_kind,
        "teacher": "off",
        "external_store": "off",
        "perm_scrambled_ids": [int(x) for x in system.perm],
        "edge_codes": [list(e) for e in ADJ_EDGES],
        "replacement_rule": "(i + 2) % 40 destination role",
        "exemplar_rule": "(i + 1) % 40 destination role",
        "wrong_finals_prevented": wrong_finals_prevented,
        "lost_inverse_coverage": lost_inverse_coverage,
        "gates": gates,
        "unguarded": {k: v for k, v in unguarded.items() if k != "cases"},
        "guarded": {k: v for k, v in guarded.items() if k != "cases"},
        "case_schema": [
            "query_id",
            "triple_idx",
            "src",
            "dst",
            "edge_code",
            "category",
            "outcome",
            "segments",
            "incorrect_facts",
        ],
        "unguarded_cases": unguarded["cases"],
        "guarded_cases": guarded["cases"],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    u = report["unguarded"]
    g = report["guarded"]
    gates = report["gates"]
    lines = [
        "# Local conflict: reciprocal guard against plausible wrong names (J82)",
        "",
        "J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "Both arms use J81 partial state estimation. The preliminary exact-match implementation missed 160 independent answers and was corrected before this comparison.",
        f"J81 answered 880 of 1200 with a missing read. Here the guard answers {g['total_correct']} correctly with a substituted name.",
        "One directed recall replaced with destination-role word from triple `(i + 2) % 40`;",
        "exemplars kept at `(i + 1) % 40`.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Wrong finals prevented (unguarded - guarded):** {report['wrong_finals_prevented']}",
        f"- **Lost inverse coverage (unguarded inverse correct - guarded inverse correct):** {report['lost_inverse_coverage']}",
        f"- **Overall pass:** `{gates['passed']}`",
        "",
        "## Arm totals and read costs",
        "",
        "| Arm | Correct | Abstain | Silent wrong | Incorrect facts | Raw reads (incl. probes) | Guard calls | Guard rejections | Segs/Vis | Visual match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        f"| unguarded | {u['total_correct']} | {u['total_abstain']} | {u['total_silent_wrong']} | {u['incorrect_emitted_facts']} | {u['raw_read_calls_incl_probes']} | {u['guard_calls']} | {u['guard_rejections']} | {u['segments_emitted']}/{u['visuals_rendered']} | `{u['visual_ids_match_text_ids']}` |",
        f"| guarded | {g['total_correct']} | {g['total_abstain']} | {g['total_silent_wrong']} | {g['incorrect_emitted_facts']} | {g['raw_read_calls_incl_probes']} | {g['guard_calls']} | {g['guard_rejections']} | {g['segments_emitted']}/{g['visuals_rendered']} | `{g['visual_ids_match_text_ids']}` |",
        "",
        "## Summary by category",
        "",
        "| Arm | Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, arm in (("unguarded", u), ("guarded", g)):
        for cat in CATEGORIES:
            b = arm["summary"][cat]
            lines.append(
                f"| {arm_name} | {cat} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
            )
    lines.extend([
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in gates.items()],
        "",
        "## Predeclared weaker coverage requirement and limitations",
        "",
        "- **Why inverse coverage is not required:** Under the reciprocal guard, when edge `x -> y` is corrupted to `x -> y'`, the reverse edge `y -> x` also fails reciprocity because `x` no longer points back to `y`. Inverse support is therefore unavailable through the same corrupted lookup, so abstaining on `inverse` (320 queries) is expected and tracked explicitly as lost inverse coverage.",
        "- **Simulated corruption:** One directed `(opaque_action, source)` pair is replaced at local lookup time with a same-role word from triple `(i + 2) % 40`.",
        "- **Known words and fixed triples:** All queries use known words from the 40 fixed training triples.",
        "- **No protection against coherent swaps:** A reciprocal guard only catches asymmetric directed corruption; if both directions are consistently corrupted to a coherent swap, it cannot detect the error.",
        "- **No global precision change:** Frozen J23 navigator and global signature mapping remain intact.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.local_conflict",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_local_conflict.py tests/test_partial_state.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def compact_json_dumps(report: dict[str, Any]) -> str:
    lines = ["{"]
    items = list(report.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if k in ("unguarded_cases", "guarded_cases"):
            lines.append(f'  "{k}": [')
            for j, row in enumerate(v):
                rcomma = "," if j < len(v) - 1 else ""
                lines.append(f"    {json.dumps(row)}{rcomma}")
            lines.append(f"  ]{comma}")
        else:
            lines.append(f'  "{k}": {json.dumps(v)}{comma}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    report = run()
    out_json = ROOT / "notes/results/local-conflict.json"
    out_md = ROOT / "notes/results/local-conflict.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"wrong_prevented={report['wrong_finals_prevented']} "
        f"lost_inv={report['lost_inverse_coverage']}"
    )
    print("gates:", report["gates"])
    print("unguarded:", report["unguarded"]["summary"])
    print("guarded:", report["guarded"]["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
