"""Latent-inverse guard test: select verification reads from learned maps (J84).

Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher and
external store disconnected, and no data root.

Before any queries, derives a single reverse action ``b`` for each opaque
action ``a`` ONLY from the frozen navigator ``codes``, ``maps``, and
``missing_state`` ID:
- Require exactly one nonmissing code ``s`` predicting a different nonmissing
  code ``t`` via ``s @ map[a]`` within Euclidean distance ``0.1``.
- Require exactly one opaque action ``b != a`` mapping ``t`` back within
  Euclidean distance ``0.1`` of ``s``.
- Otherwise abstain (``None``).

Runs the exact same 1200 cases as J83 (240 clean + 960 single-edge corrupted
with ``(i + 2) % 40`` destination substitution and ``(i + 1) % 40`` exemplar),
using J81 partial state estimation for both source and exemplar.

For each local lookup ``x -a-> y`` on the same corrupted raw lookup, uses only
the chosen ``b`` (no fallback):
1. Look up ``y -b-> z``. Accept immediately if ``z == x`` (reciprocal).
2. Otherwise reuse ``z``, require ``z != y``, look up ``z -a-> w`` and
   ``w -b-> z2``, accepting iff ``x, y, z, w`` are all distinct and ``z2 == z``.
3. Otherwise return ``None``.

Compares paired case outcomes and raw read costs against the saved J83 cases
in ``notes/results/inverse-witness.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

from experiments import inverse_witness as iw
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
J83_JSON_PATH = ROOT / "notes/results/inverse-witness.json"
DEFAULT_TOL = 0.1


def select_latent_inverses(
    codes: np.ndarray,
    maps: np.ndarray,
    missing_state: int,
    tol: float = DEFAULT_TOL,
) -> tuple[dict[int, int | None], list[dict[str, Any]]]:
    """Derive a unique reverse action per opaque action from frozen navigator arrays.

    Uses ONLY ``codes``, ``maps``, and ``missing_state`` ID.
    Returns ``(inverse_map, choice_records)``.
    """
    codes_arr = np.asarray(codes, dtype=np.float64)
    maps_arr = np.asarray(maps, dtype=np.float64)
    n_states = codes_arr.shape[0]
    n_actions = maps_arr.shape[0]
    missing = int(missing_state)
    valid_states = [s for s in range(n_states) if s != missing]

    inverse_map: dict[int, int | None] = {}
    records: list[dict[str, Any]] = []

    for a in range(n_actions):
        fwd_matches: list[tuple[int, int, float]] = []
        for s in valid_states:
            pred_t = codes_arr[s] @ maps_arr[a]
            for t in valid_states:
                if t == s:
                    continue
                dist = float(np.linalg.norm(pred_t - codes_arr[t]))
                if dist <= tol:
                    fwd_matches.append((s, t, dist))

        if len(fwd_matches) != 1:
            reason = "no_forward_match" if len(fwd_matches) == 0 else "ambiguous_forward_match"
            inverse_map[a] = None
            records.append({
                "action": a,
                "chosen_inverse": None,
                "reason": reason,
                "forward_match_count": len(fwd_matches),
                "forward_candidates": [
                    {"s": s, "t": t, "dist": d} for s, t, d in fwd_matches
                ],
                "reverse_match_count": 0,
                "reverse_candidates": [],
            })
            continue

        s, t, fwd_dist = fwd_matches[0]
        rev_matches: list[tuple[int, float]] = []
        for b in range(n_actions):
            if b == a:
                continue
            pred_s = codes_arr[t] @ maps_arr[b]
            dist = float(np.linalg.norm(pred_s - codes_arr[s]))
            if dist <= tol:
                rev_matches.append((b, dist))

        if len(rev_matches) != 1:
            reason = "no_reverse_match" if len(rev_matches) == 0 else "ambiguous_reverse_match"
            inverse_map[a] = None
            records.append({
                "action": a,
                "chosen_inverse": None,
                "reason": reason,
                "src_state": s,
                "dst_state": t,
                "forward_dist": fwd_dist,
                "forward_match_count": 1,
                "reverse_match_count": len(rev_matches),
                "reverse_candidates": [{"b": b, "dist": d} for b, d in rev_matches],
            })
            continue

        b, rev_dist = rev_matches[0]
        inverse_map[a] = b
        records.append({
            "action": a,
            "chosen_inverse": b,
            "reason": "unique",
            "src_state": s,
            "dst_state": t,
            "forward_dist": fwd_dist,
            "reverse_dist": rev_dist,
            "forward_match_count": 1,
            "reverse_match_count": 1,
        })

    return inverse_map, records


class LatentInverseGuardLookup:
    """Accepts x -a-> y using only the pre-selected reverse action b (no fallback)."""

    def __init__(self, raw_lookup: Any, inverse_map: dict[int, int | None]) -> None:
        self._raw = raw_lookup
        self.words = raw_lookup.words
        self.inverse_map = {int(k): (None if v is None else int(v)) for k, v in inverse_map.items()}
        self.guard_calls = 0
        self.reciprocal_accepts = 0
        self.witness_accepts = 0
        self.rejections = 0
        self.abstain_no_inverse = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.guard_calls += 1
        a = int(action)
        b = self.inverse_map.get(a)
        if b is None:
            self.abstain_no_inverse += 1
            self.rejections += 1
            return None

        y = self._raw.lookup(a, word)
        if y is None:
            self.rejections += 1
            return None

        xk = nav.key(word)
        yk = nav.key(y)
        # Single reverse probe: y -b-> z.
        z = self._raw.lookup(b, y)
        if z is None:
            self.rejections += 1
            return None

        zk = nav.key(z)
        # 1. Reciprocal check.
        if zk == xk:
            self.reciprocal_accepts += 1
            return y

        # 2. Inverse-witness check reusing z: four distinct nodes, z -a-> w, w -b-> z.
        if zk == yk:
            self.rejections += 1
            return None
        w = self._raw.lookup(a, z)
        if w is None:
            self.rejections += 1
            return None
        wk = nav.key(w)
        if wk == xk or wk == yk or wk == zk:
            self.rejections += 1
            return None
        back = self._raw.lookup(b, w)
        if back is not None and nav.key(back) == zk:
            self.witness_accepts += 1
            return y

        self.rejections += 1
        return None


def make_latent_inverse_system(
    base_system: le.LiveSystem,
    unique_sigs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
) -> tuple[le.LiveSystem, LatentInverseGuardLookup, dict[str, int]]:
    """Build a LiveSystem using LatentInverseGuardLookup for both probes and execution."""
    n_actions = len(base_system.perm)
    guard = LatentInverseGuardLookup(raw_lookup, inverse_map)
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


def run_latent_inverse_arm(
    base_system: le.LiveSystem,
    training: list[list[str]],
    unique_sigs: list[tuple[int, ...]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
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
    total_abstain_no_inverse = 0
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
    clean_sys, clean_guard, clean_probes = make_latent_inverse_system(
        base_system, unique_sigs, clean_raw, inverse_map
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
    total_abstain_no_inverse += clean_guard.abstain_no_inverse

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
            arm_sys, guard, probes = make_latent_inverse_system(
                base_system, unique_sigs, raw, inverse_map
            )
            for src, dst in PAIRS_6:
                _run_one(arm_sys, t_idx, src, dst, c_edge=c_edge)
            total_raw_calls += raw.calls
            total_corrupted_hits += raw.corrupted_hits
            total_probe_calls += probes["calls"] * n_actions
            total_guard_calls += guard.guard_calls
            total_reciprocal_accepts += guard.reciprocal_accepts
            total_witness_accepts += guard.witness_accepts
            total_guard_rejections += guard.rejections
            total_abstain_no_inverse += guard.abstain_no_inverse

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
        "abstain_no_inverse": total_abstain_no_inverse,
        "summary": summary,
        "cases": cases,
    }


def compare_with_j83(
    new_cases: list[list[Any]],
    j83_cases: list[list[Any]],
) -> dict[str, Any]:
    """Paired comparison by case identity (triple_idx, src, dst, edge_code)."""
    j83_map = {(r[1], r[2], r[3], r[4]): r[6] for r in j83_cases}
    new_map = {(r[1], r[2], r[3], r[4]): r[6] for r in new_cases}
    if set(j83_map.keys()) != set(new_map.keys()):
        raise ValueError("Case identity mismatch between J84 and J83 cases")

    transitions: dict[str, int] = {}
    matches = 0
    mismatches = 0
    for ident, new_out in new_map.items():
        old_out = j83_map[ident]
        key = f"{old_out}_to_{new_out}"
        transitions[key] = transitions.get(key, 0) + 1
        if old_out == new_out:
            matches += 1
        else:
            mismatches += 1

    return {
        "paired_cases": len(new_map),
        "exact_outcome_matches": matches,
        "outcome_mismatches": mismatches,
        "transitions": transitions,
    }


def check_gates(
    summary: dict[str, dict[str, int]],
    paired: dict[str, Any],
    *,
    raw_reads: int,
    j83_raw_reads: int,
    visual_match: bool,
    incorrect_facts: int,
) -> dict[str, bool]:
    s_clean = summary["clean"]
    s_aff = summary["affected"]
    s_ind = summary["independent"]
    s_inv = summary["inverse"]
    total_correct = sum(summary[k]["correct"] for k in CATEGORIES)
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
        "total_880_correct": total_correct == 880,
        "reproduces_all_j83_outcomes": paired["outcome_mismatches"] == 0,
        "no_wrong_final": total_wrong == 0,
        "no_incorrect_emitted_fact": incorrect_facts == 0,
        "raw_reads_le_70pct_j83": raw_reads <= int(0.7 * j83_raw_reads),
        "visual_coverage_complete": bool(visual_match),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    j83_data = json.loads(J83_JSON_PATH.read_text())
    j83_witness = j83_data["witness"]
    j83_cases = j83_data["cases"]
    j83_raw_reads = int(j83_witness["raw_read_calls_incl_probes"])

    system, training, unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)

    # Derive reverse actions ONLY from frozen navigator codes, maps, and missing_state ID.
    inverse_map, choice_records = select_latent_inverses(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )

    arm = run_latent_inverse_arm(system, training, unique_sigs, fact_map, inverse_map)
    paired = compare_with_j83(arm["cases"], j83_cases)
    gates = check_gates(
        arm["summary"],
        paired,
        raw_reads=arm["raw_read_calls_incl_probes"],
        j83_raw_reads=j83_raw_reads,
        visual_match=arm["visual_ids_match_text_ids"],
        incorrect_facts=arm["incorrect_emitted_facts"],
    )

    return {
        "seed": SEED,
        "visual_seed": VISUAL_SEED,
        "depth": DEPTH,
        "device": jax.devices()[0].device_kind,
        "teacher": "off",
        "external_store": "off",
        "tol": DEFAULT_TOL,
        "perm_scrambled_ids": [int(x) for x in system.perm],
        "edge_codes": [list(e) for e in ADJ_EDGES],
        "replacement_rule": "(i + 2) % 40 destination role",
        "exemplar_rule": "(i + 1) % 40 destination role",
        "j83_baseline_raw_read_calls": j83_raw_reads,
        "read_ratio_vs_j83": round(arm["raw_read_calls_incl_probes"] / j83_raw_reads, 4),
        "raw_read_savings_vs_j83": j83_raw_reads - arm["raw_read_calls_incl_probes"],
        "j83_baseline_summary": j83_witness["summary"],
        "latent_inverse_choices": choice_records,
        "paired_vs_j83": paired,
        "gates": gates,
        "latent_inverse": {k: v for k, v in arm.items() if k != "cases"},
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
        "cases": arm["cases"],
    }


def compact_json_dumps(report: dict[str, Any]) -> str:
    return iw.compact_json_dumps(report)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    li = report["latent_inverse"]
    p = report["paired_vs_j83"]
    gates = report["gates"]
    lines = [
        "# Latent-inverse guard: selecting verification reads from learned maps (J84)",
        "",
        "J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "Exact same 1200 cases as J83 with `(i + 2) % 40` destination substitution",
        "and `(i + 1) % 40` exemplar, using J81 partial state estimation for both source and exemplar.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Tolerance:** `{report['tol']}` (Euclidean)",
        f"- **Paired outcome matches vs J83:** {p['exact_outcome_matches']} / {p['paired_cases']} (mismatches: {p['outcome_mismatches']})",
        f"- **Raw read calls (incl. probes):** {li['raw_read_calls_incl_probes']} (J83: {report['j83_baseline_raw_read_calls']}, ratio: {report['read_ratio_vs_j83']}, saved: {report['raw_read_savings_vs_j83']})",
        f"- **Guard calls:** {li['guard_calls']} (reciprocal accepts: {li['reciprocal_accepts']}, witness accepts: {li['witness_accepts']}, rejections: {li['guard_rejections']}, no-inverse abstains: {li['abstain_no_inverse']})",
        f"- **Overall pass:** `{gates['passed']}`",
        "",
        "## Latent inverse choices",
        "",
        "| Opaque action | Chosen inverse | src | dst | fwd dist | rev dist | Reason |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rec in report["latent_inverse_choices"]:
        lines.append(
            f"| {rec['action']} | {rec.get('chosen_inverse')} | {rec.get('src_state', '-')} | "
            f"{rec.get('dst_state', '-')} | "
            f"{rec['forward_dist']:.6f}" if "forward_dist" in rec else
            f"| {rec['action']} | {rec.get('chosen_inverse')} | {rec.get('src_state', '-')} | "
            f"{rec.get('dst_state', '-')} | - | "
            + (f"{rec['reverse_dist']:.6f} | {rec['reason']} |" if "reverse_dist" in rec else f"- | {rec['reason']} |")
        )
    # Fix formatting for rows with forward_dist
    formatted_choices = []
    for rec in report["latent_inverse_choices"]:
        fwd = f"{rec['forward_dist']:.6f}" if "forward_dist" in rec else "-"
        rev = f"{rec['reverse_dist']:.6f}" if "reverse_dist" in rec else "-"
        formatted_choices.append(
            f"| {rec['action']} | {rec.get('chosen_inverse')} | {rec.get('src_state', '-')} | "
            f"{rec.get('dst_state', '-')} | {fwd} | {rev} | {rec['reason']} |"
        )
    lines = lines[:-len(report["latent_inverse_choices"])] + formatted_choices
    lines.extend([
        "",
        "## Summary by category",
        "",
        "| Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cat in CATEGORIES:
        b = li["summary"][cat]
        lines.append(
            f"| {cat} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
        )
    lines.extend([
        "",
        "## Visual stream",
        "",
        f"- Segments emitted: {li['segments_emitted']}",
        f"- Visuals rendered: {li['visuals_rendered']}",
        f"- Distinct tile digests: {li['distinct_tile_digests']}",
        f"- Unique ordered IDs match: `{li['visual_ids_match_text_ids']}`",
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in gates.items()],
        "",
        "## Method and limitations",
        "",
        "- **Explicit structural heuristic:** Before any queries, for each opaque action `a`, select a unique reverse action `b != a` using only frozen navigator `codes`, `maps`, and `missing_state` ID. Require a unique nonmissing `s` predicting a different nonmissing `t` via `s @ map[a]` within Euclidean distance `0.1`, and a unique `b != a` mapping `t` back within `0.1` of `s`. Otherwise abstain with no fallback.",
        "- **Reused verification read:** During each local read `x -a-> y`, probe only `y -b-> z`. Accept immediately if `z == x`. Otherwise reuse `z`, require `x, y, z, w` all distinct, and accept iff `z -a-> w` and `w -b-> z`.",
        "- **Assumptions:** Single-direction single error and one-to-one relations.",
        "- **Simulated corruption:** One directed `(opaque_action, source)` pair is replaced at local lookup time with a same-role word from triple `(i + 2) % 40`.",
        "- **Known words and fixed triples:** All queries use known words from the 40 fixed training triples.",
        "- **No protection against coherent swaps:** If both directions are consistently corrupted to a coherent swap, neither reciprocal nor inverse-witness probing can detect the error.",
        "- **No global precision change:** Frozen J23 navigator and global signature mapping remain intact.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.latent_inverse",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_latent_inverse.py tests/test_inverse_witness.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> int:
    report = run()
    out_json = ROOT / "notes/results/latent-inverse.json"
    out_md = ROOT / "notes/results/latent-inverse.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    li = report["latent_inverse"]
    p = report["paired_vs_j83"]
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"correct={li['total_correct']} abstain={li['total_abstain']} wrong={li['total_silent_wrong']} "
        f"match_j83={p['exact_outcome_matches']}/{p['paired_cases']} "
        f"raw_reads={li['raw_read_calls_incl_probes']} (j83={report['j83_baseline_raw_read_calls']}, "
        f"ratio={report['read_ratio_vs_j83']})"
    )
    print("gates:", report["gates"])
    print("summary:", li["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
