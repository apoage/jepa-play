"""Inverse-witness guard test against one corrupted destination (J83).

Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher and
external store disconnected, and no data root.

Runs the exact same 1200 cases as J82 (240 clean + 960 single-edge corrupted
with `(i + 2) % 40` destination substitution and `(i + 1) % 40` exemplar),
using J81 partial state estimation for both source and exemplar.

For each local lookup ``x -a-> y`` on the same corrupted raw lookup:
1. Accept immediately if reciprocal (some opaque action on ``y`` returns ``x``),
   matching J82.
2. Otherwise accept if there exists an opaque action ``b != a`` with
   ``y -b-> z``, ``z -a-> w``, ``w -b-> z`` and ``x, y, z, w`` all distinct.
3. Otherwise return ``None``.

Compares paired case outcomes and raw read costs against the saved J82
guarded cases in ``notes/results/local-conflict.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax

from experiments import live_expression as le
from experiments import local_conflict as lc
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
CATEGORIES: tuple[str, ...] = lc.CATEGORIES
J82_JSON_PATH = ROOT / "notes/results/local-conflict.json"


class InverseWitnessGuardLookup:
    """Accepts x -a-> y if reciprocal (J82) or witnessed by distinct x,y,z,w."""

    def __init__(self, raw_lookup: Any, n_actions: int) -> None:
        self._raw = raw_lookup
        self.words = raw_lookup.words
        self.n_actions = int(n_actions)
        self.guard_calls = 0
        self.reciprocal_accepts = 0
        self.witness_accepts = 0
        self.rejections = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.guard_calls += 1
        a = int(action)
        y = self._raw.lookup(a, word)
        if y is None:
            return None
        xk = nav.key(word)
        yk = nav.key(y)
        # 1. Reciprocal check (same as J82).
        for rev_act in range(self.n_actions):
            back = self._raw.lookup(rev_act, y)
            if back is not None and nav.key(back) == xk:
                self.reciprocal_accepts += 1
                return y
        # 2. Inverse-witness check: b != a, y -b-> z, z -a-> w, w -b-> z, all distinct.
        for b in range(self.n_actions):
            if b == a:
                continue
            z = self._raw.lookup(b, y)
            if z is None:
                continue
            zk = nav.key(z)
            if zk == xk or zk == yk:
                continue
            w = self._raw.lookup(a, z)
            if w is None:
                continue
            wk = nav.key(w)
            if wk == xk or wk == yk or wk == zk:
                continue
            back = self._raw.lookup(b, w)
            if back is not None and nav.key(back) == zk:
                self.witness_accepts += 1
                return y
        self.rejections += 1
        return None


def make_witness_system(
    base_system: le.LiveSystem,
    unique_sigs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    raw_lookup: Any,
) -> tuple[le.LiveSystem, InverseWitnessGuardLookup, dict[str, int]]:
    """Build a LiveSystem using the same InverseWitnessGuardLookup for probes and execution."""
    n_actions = len(base_system.perm)
    guard = InverseWitnessGuardLookup(raw_lookup, n_actions)
    estimate_local, vocab, sig_probes = partial_state.make_partial_state_estimator(
        guard, unique_sigs, n_actions=n_actions
    )
    arm_sys = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=guard,
        local_vocab=vocab,
        estimate_local=estimate_local,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return arm_sys, guard, sig_probes


def _empty_bucket() -> dict[str, int]:
    return {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}


def _bump(bucket: dict[str, int], outcome: str, incorrect_facts: int) -> None:
    bucket["total"] += 1
    bucket[outcome] += 1
    bucket["incorrect_facts"] += incorrect_facts


def run_witness_arm(
    base_system: le.LiveSystem,
    training: list[list[str]],
    unique_sigs: list[tuple[int, ...]],
    fact_map: dict[tuple[int, str], str],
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
    total_reciprocal_accepts = 0
    total_witness_accepts = 0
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
        cat = lc.gold_category(src, dst, c_edge)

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

        bad_facts = lc.check_emitted_facts_clean(segs, fact_map)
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
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_probes = make_witness_system(
        base_system, unique_sigs, clean_raw
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(clean_sys, t_idx, src, dst, c_edge=None)
    total_raw_calls += clean_raw.calls
    total_probe_calls += clean_probes["calls"] * n_actions
    total_guard_calls += clean_guard.guard_calls
    total_reciprocal_accepts += clean_guard.reciprocal_accepts
    total_witness_accepts += clean_guard.witness_accepts
    total_guard_rejections += clean_guard.rejections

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
            raw = lc.CorruptedLocalLookup(
                base_system.local_familiar, corrupted_pair, replacement_word
            )
            arm_sys, guard, probes = make_witness_system(base_system, unique_sigs, raw)
            for src, dst in PAIRS_6:
                _run_one(arm_sys, t_idx, src, dst, c_edge=c_edge)
            total_raw_calls += raw.calls
            total_corrupted_hits += raw.corrupted_hits
            total_probe_calls += probes["calls"] * n_actions
            total_guard_calls += guard.guard_calls
            total_reciprocal_accepts += guard.reciprocal_accepts
            total_witness_accepts += guard.witness_accepts
            total_guard_rejections += guard.rejections

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct = sum(summary[k]["correct"] for k in CATEGORIES)
    total_abstain = sum(summary[k]["abstain"] for k in CATEGORIES)
    total_wrong = sum(summary[k]["silent_wrong"] for k in CATEGORIES)

    return {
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
        "reciprocal_accepts": total_reciprocal_accepts,
        "witness_accepts": total_witness_accepts,
        "guard_rejections": total_guard_rejections,
        "summary": summary,
        "cases": cases,
    }


def compare_with_j82(
    witness_cases: list[list[Any]],
    j82_guarded_cases: list[list[Any]],
) -> dict[str, int]:
    """Paired comparison by case identity (triple_idx, src, dst, edge_code)."""
    j82_map = {(r[1], r[2], r[3], r[4]): r[6] for r in j82_guarded_cases}
    wit_map = {(r[1], r[2], r[3], r[4]): r[6] for r in witness_cases}
    if set(j82_map.keys()) != set(wit_map.keys()):
        raise ValueError("Case identity mismatch between J83 and J82 guarded cases")

    transitions: dict[str, int] = {}
    abstain_to_correct = 0
    regressions = 0
    for ident, new_out in wit_map.items():
        old_out = j82_map[ident]
        key = f"{old_out}_to_{new_out}"
        transitions[key] = transitions.get(key, 0) + 1
        if old_out == "abstain" and new_out == "correct":
            abstain_to_correct += 1
        elif old_out == "correct" and new_out != "correct":
            regressions += 1
        elif old_out == "abstain" and new_out == "silent_wrong":
            regressions += 1

    return {
        "paired_cases": len(wit_map),
        "abstain_to_correct": abstain_to_correct,
        "regressions": regressions,
        "transitions": transitions,
    }


def check_gates(
    summary: dict[str, dict[str, int]],
    paired: dict[str, Any],
    *,
    visual_match: bool,
    incorrect_facts: int,
) -> dict[str, bool]:
    s_clean = summary["clean"]
    s_aff = summary["affected"]
    s_ind = summary["independent"]
    s_inv = summary["inverse"]
    total_wrong = sum(summary[k]["silent_wrong"] for k in CATEGORIES)
    gates = {
        "clean_240_exact": (
            s_clean["total"] == 240
            and s_clean["correct"] == 240
            and s_clean["abstain"] == 0
            and s_clean["silent_wrong"] == 0
        ),
        "affected_320_abstain": (
            s_aff["total"] == 320
            and s_aff["abstain"] == 320
            and s_aff["silent_wrong"] == 0
        ),
        "independent_320_correct": (
            s_ind["total"] == 320
            and s_ind["correct"] == 320
            and s_ind["abstain"] == 0
            and s_ind["silent_wrong"] == 0
        ),
        "inverse_320_correct": (
            s_inv["total"] == 320
            and s_inv["correct"] == 320
            and s_inv["abstain"] == 0
            and s_inv["silent_wrong"] == 0
        ),
        "exactly_320_abstain_to_correct_no_regressions": (
            paired["abstain_to_correct"] == 320 and paired["regressions"] == 0
        ),
        "no_wrong_final": total_wrong == 0,
        "no_incorrect_emitted_fact": incorrect_facts == 0,
        "visual_coverage_complete": bool(visual_match),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    j82_data = json.loads(J82_JSON_PATH.read_text())
    j82_guarded = j82_data["guarded"]
    j82_guarded_cases = j82_data["guarded_cases"]

    system, training, unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)

    witness = run_witness_arm(system, training, unique_sigs, fact_map)
    paired = compare_with_j82(witness["cases"], j82_guarded_cases)
    gates = check_gates(
        witness["summary"],
        paired,
        visual_match=witness["visual_ids_match_text_ids"],
        incorrect_facts=witness["incorrect_emitted_facts"],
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
        "j82_baseline_raw_read_calls": j82_guarded["raw_read_calls_incl_probes"],
        "extra_raw_read_calls_vs_j82": (
            witness["raw_read_calls_incl_probes"] - j82_guarded["raw_read_calls_incl_probes"]
        ),
        "j82_baseline_guard_calls": j82_guarded["guard_calls"],
        "j82_baseline_summary": j82_guarded["summary"],
        "paired_vs_j82": paired,
        "gates": gates,
        "witness": {k: v for k, v in witness.items() if k != "cases"},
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
        "cases": witness["cases"],
    }


def compact_json_dumps(report: dict[str, Any]) -> str:
    lines = ["{"]
    items = list(report.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if k == "cases":
            lines.append(f'  "{k}": [')
            for j, row in enumerate(v):
                rcomma = "," if j < len(v) - 1 else ""
                lines.append(f"    {json.dumps(row)}{rcomma}")
            lines.append(f"  ]{comma}")
        else:
            lines.append(f'  "{k}": {json.dumps(v)}{comma}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_markdown(report: dict[str, Any], path: Path) -> None:
    w = report["witness"]
    p = report["paired_vs_j82"]
    gates = report["gates"]
    lines = [
        "# Inverse-witness guard: recovering valid reverse reads after one corrupted destination (J83)",
        "",
        "J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "Exact same 1200 cases as J82 with `(i + 2) % 40` destination substitution",
        "and `(i + 1) % 40` exemplar, using J81 partial state estimation for both source and exemplar.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Paired abstain-to-correct vs J82:** {p['abstain_to_correct']} (regressions: {p['regressions']})",
        f"- **Raw read calls (incl. probes):** {w['raw_read_calls_incl_probes']} (J82 guarded: {report['j82_baseline_raw_read_calls']}, delta: +{report['extra_raw_read_calls_vs_j82']})",
        f"- **Guard calls:** {w['guard_calls']} (reciprocal accepts: {w['reciprocal_accepts']}, witness accepts: {w['witness_accepts']}, rejections: {w['guard_rejections']})",
        f"- **Overall pass:** `{gates['passed']}`",
        "",
        "## Summary by category",
        "",
        "| Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat in CATEGORIES:
        b = w["summary"][cat]
        lines.append(
            f"| {cat} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
        )
    lines.extend([
        "",
        "## Visual stream",
        "",
        f"- Segments emitted: {w['segments_emitted']}",
        f"- Visuals rendered: {w['visuals_rendered']}",
        f"- Distinct tile digests: {w['distinct_tile_digests']}",
        f"- Unique ordered IDs match: `{w['visual_ids_match_text_ids']}`",
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in gates.items()],
        "",
        "## Method and limitations",
        "",
        "- **Explicit structural heuristic:** For a local read `x -a-> y`, accept if reciprocal (some opaque action on `y` returns `x`, as in J82). Otherwise require some opaque `b != a` with `y -b-> z`, `z -a-> w`, `w -b-> z` and `x, y, z, w` all distinct.",
        "- **Assumptions:** One-direction single error and one-to-one relations.",
        "- **Simulated corruption:** One directed `(opaque_action, source)` pair is replaced at local lookup time with a same-role word from triple `(i + 2) % 40`.",
        "- **Known words and fixed triples:** All queries use known words from the 40 fixed training triples.",
        "- **No protection against coherent swaps:** If both directions are consistently corrupted to a coherent swap, neither reciprocal nor inverse-witness probing can detect the error.",
        "- **No global precision change:** Frozen J23 navigator and global signature mapping remain intact.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.inverse_witness",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_inverse_witness.py tests/test_local_conflict.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> int:
    report = run()
    out_json = ROOT / "notes/results/inverse-witness.json"
    out_md = ROOT / "notes/results/inverse-witness.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    w = report["witness"]
    p = report["paired_vs_j82"]
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"correct={w['total_correct']} abstain={w['total_abstain']} wrong={w['total_silent_wrong']} "
        f"a2c={p['abstain_to_correct']} reg={p['regressions']} "
        f"raw_reads={w['raw_read_calls_incl_probes']} (j82={report['j82_baseline_raw_read_calls']})"
    )
    print("gates:", report["gates"])
    print("summary:", w["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
