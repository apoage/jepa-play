"""Reciprocal extra-link contradiction challenge for J85 early-exit probes (J86).

Challenges J85 early-exit state probing with reciprocal FALSE ADDITIONS
(not replacements) in otherwise empty slots:

For each of the 40 triples ``i`` and each of the 4 directed adjacent role
transitions ``r -> s`` (``J80 ADJ_EDGES``):
- ``x = triple[i][s]`` (real role ``s`` in triple ``i``)
- ``y = triple[(i + 2) % 40][r]`` (real role ``r`` in triple ``(i + 2) % 40``)
- Insert ``x -action(r->s)-> y`` and ``y -action(s->r)-> x`` into empty slots
  (asserting both slots are ``None`` in the base lookup).
- All original links remain intact.

Because the added pair is reciprocal, the J84 latent inverse guard accepts both
extra edges. For each of the 160 injections, query BOTH endpoints ``x`` and ``y``
toward both roles other than their real role (640 conflict queries per arm),
plus 240 clean J80 queries (880 total per arm).

Compares unchanged J85 ``early`` (primary, ``stop_on_unique=True``) and
``exhaustive`` (``stop_on_unique=False``) state estimators with the same
latent inverse guard and same modified lookup for probing and execution.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax

from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_conflict as lc
from experiments import local_gap as lg
from experiments import state_probes as sp
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = lg.SEED
VISUAL_SEED = lg.VISUAL_SEED
DEPTH = lg.DEPTH
ADJ_EDGES = lg.ADJ_EDGES
PAIRS_6 = lg.PAIRS_6
DEFAULT_TOL = li.DEFAULT_TOL
CATEGORIES: tuple[str, ...] = ("clean", "conflict")


class ExtraLinksLocalLookup:
    """Adds reciprocal extra links in otherwise empty slots without overwriting."""

    def __init__(
        self,
        base_familiar: nav.Familiar,
        additions: dict[tuple[int, str], str],
    ) -> None:
        self._base = base_familiar
        self.words = base_familiar.words
        self._additions: dict[tuple[int, str], str] = {}
        for (act, src_word), dst_word in additions.items():
            act_i = int(act)
            src_k = nav.key(src_word)
            existing = base_familiar.lookup(act_i, src_word)
            if existing is not None:
                raise ValueError(
                    f"refusing to overwrite existing link ({act_i}, {src_word!r}) -> {existing!r}"
                )
            if (act_i, src_k) in self._additions:
                raise ValueError(f"duplicate extra link key ({act_i}, {src_word!r})")
            self._additions[(act_i, src_k)] = dst_word
        self.calls = 0
        self.extra_hits = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        act_i = int(action)
        wk = nav.key(word)
        extra = self._additions.get((act_i, wk))
        if extra is not None:
            self.extra_hits += 1
            return extra
        return self._base.lookup(act_i, word)


def _empty_bucket() -> dict[str, int]:
    return {
        "total": 0,
        "correct": 0,
        "correct_unflagged": 0,
        "abstain": 0,
        "incorrect": 0,
        "incorrect_facts": 0,
    }


def _bump(bucket: dict[str, int], category: str, outcome: str, incorrect_facts: int) -> None:
    bucket["total"] += 1
    if category == "conflict" and outcome == "correct":
        bucket["correct_unflagged"] += 1
    elif outcome == "correct":
        bucket["correct"] += 1
    elif outcome == "abstain":
        bucket["abstain"] += 1
    else:
        bucket["incorrect"] += 1
    bucket["incorrect_facts"] += incorrect_facts


def run_arm(
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    *,
    stop_on_unique: bool,
) -> dict[str, Any]:
    n_triples = len(training)
    n_actions = len(base_system.perm)
    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    cases: list[list[Any]] = []
    summary = {k: _empty_bucket() for k in CATEGORIES}

    total_raw_calls = 0
    total_extra_hits = 0
    total_guard_calls = 0
    total_reciprocal_accepts = 0
    total_witness_accepts = 0
    total_guard_rejections = 0
    total_abstain_no_inverse = 0
    total_estimate_calls = 0
    total_probe_calls = 0
    total_probe_successes = 0
    total_early_exits = 0
    total_empty_intersections = 0
    total_incorrect_facts = 0
    qid = 0

    def _run_one(
        arm_sys: le.LiveSystem,
        inj_triple_idx: int,
        src_triple_idx: int,
        src_role: int,
        dst_role: int,
        e_code: int,
        endpoint_code: int,
        category: str,
    ) -> None:
        nonlocal qid, total_incorrect_facts
        src_triple = training[src_triple_idx]
        exemplar_triple = training[(inj_triple_idx + 1) % n_triples]
        source_name = src_triple[src_role]
        exemplar_name = exemplar_triple[dst_role]
        expected = src_triple[dst_role]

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
            outcome = "correct_unflagged" if category == "conflict" else "correct"
        else:
            outcome = "incorrect"

        _bump(
            summary[category],
            category,
            "correct" if outcome == "correct_unflagged" else outcome,
            bad_facts,
        )
        cases.append([
            qid,
            inj_triple_idx,
            src_triple_idx,
            src_role,
            dst_role,
            e_code,
            endpoint_code,
            category,
            outcome,
            len(segs),
            bad_facts,
        ])
        qid += 1

    def _accum(raw: Any, guard: li.LatentInverseGuardLookup, stats: dict[str, int]) -> None:
        nonlocal total_raw_calls, total_extra_hits, total_guard_calls
        nonlocal total_reciprocal_accepts, total_witness_accepts, total_guard_rejections
        nonlocal total_abstain_no_inverse, total_estimate_calls, total_probe_calls
        nonlocal total_probe_successes, total_early_exits, total_empty_intersections
        total_raw_calls += raw.calls
        total_extra_hits += getattr(raw, "extra_hits", 0)
        total_guard_calls += guard.guard_calls
        total_reciprocal_accepts += guard.reciprocal_accepts
        total_witness_accepts += guard.witness_accepts
        total_guard_rejections += guard.rejections
        total_abstain_no_inverse += guard.abstain_no_inverse
        total_estimate_calls += stats["calls"]
        total_probe_calls += stats["probes"]
        total_probe_successes += stats["successes"]
        total_early_exits += stats["early_exits"]
        total_empty_intersections += stats["empty_intersection_abstains"]

    # 1. Clean control: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = sp.make_state_probe_system(
        base_system,
        clean_raw,
        inverse_map,
        action_candidates,
        stop_on_unique=stop_on_unique,
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(
                clean_sys,
                inj_triple_idx=t_idx,
                src_triple_idx=t_idx,
                src_role=src,
                dst_role=dst,
                e_code=-1,
                endpoint_code=-1,
                category="clean",
            )
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Reciprocal extra-link injections: 40 * 4 = 160 injections, 4 queries each = 640
    for t_idx in range(n_triples):
        triple = training[t_idx]
        other_idx = (t_idx + 2) % n_triples
        other_triple = training[other_idx]
        for e_code, (r, s) in enumerate(ADJ_EDGES):
            x = triple[s]
            y = other_triple[r]
            act_rs = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[r], triple[s]
            )
            act_sr = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[s], triple[r]
            )
            additions = {
                (act_rs, x): y,
                (act_sr, y): x,
            }
            raw = ExtraLinksLocalLookup(base_system.local_familiar, additions)
            arm_sys, guard, stats = sp.make_state_probe_system(
                base_system,
                raw,
                inverse_map,
                action_candidates,
                stop_on_unique=stop_on_unique,
            )
            # Endpoint 0: x (src_triple=t_idx, real role s) toward both other roles
            for dst in (0, 1, 2):
                if dst != s:
                    _run_one(
                        arm_sys,
                        inj_triple_idx=t_idx,
                        src_triple_idx=t_idx,
                        src_role=s,
                        dst_role=dst,
                        e_code=e_code,
                        endpoint_code=0,
                        category="conflict",
                    )
            # Endpoint 1: y (src_triple=other_idx, real role r) toward both other roles
            for dst in (0, 1, 2):
                if dst != r:
                    _run_one(
                        arm_sys,
                        inj_triple_idx=t_idx,
                        src_triple_idx=other_idx,
                        src_role=r,
                        dst_role=dst,
                        e_code=e_code,
                        endpoint_code=1,
                        category="conflict",
                    )
            _accum(raw, guard, stats)

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct = summary["clean"]["correct"]
    total_correct_unflagged = summary["conflict"]["correct_unflagged"]
    total_abstain = summary["clean"]["abstain"] + summary["conflict"]["abstain"]
    total_incorrect = summary["clean"]["incorrect"] + summary["conflict"]["incorrect"]

    return {
        "stop_on_unique": stop_on_unique,
        "total_queries": len(cases),
        "total_correct_clean": total_correct,
        "total_correct_unflagged": total_correct_unflagged,
        "total_abstain": total_abstain,
        "total_incorrect": total_incorrect,
        "incorrect_emitted_facts": total_incorrect_facts,
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        "raw_read_calls_incl_probes": total_raw_calls,
        "extra_hits": total_extra_hits,
        "estimate_calls": total_estimate_calls,
        "probe_calls": total_probe_calls,
        "probe_successes": total_probe_successes,
        "early_exits": total_early_exits,
        "empty_intersection_abstains": total_empty_intersections,
        "guard_calls": total_guard_calls,
        "reciprocal_accepts": total_reciprocal_accepts,
        "witness_accepts": total_witness_accepts,
        "guard_rejections": total_guard_rejections,
        "abstain_no_inverse": total_abstain_no_inverse,
        "summary": summary,
        "cases": cases,
    }


def compare_arms(
    primary_cases: list[list[Any]],
    exhaustive_cases: list[list[Any]],
) -> dict[str, Any]:
    """Paired comparison by (inj_triple_idx, src_triple_idx, src_role, dst_role, edge_code, endpoint_code)."""
    p_map = {(r[1], r[2], r[3], r[4], r[5], r[6]): r[8] for r in primary_cases}
    e_map = {(r[1], r[2], r[3], r[4], r[5], r[6]): r[8] for r in exhaustive_cases}
    if set(p_map.keys()) != set(e_map.keys()):
        raise ValueError("Case identity mismatch between primary and exhaustive arms")

    transitions: dict[str, int] = {}
    matches = 0
    mismatches = 0
    for ident, p_out in p_map.items():
        e_out = e_map[ident]
        key = f"{p_out}_to_{e_out}"
        transitions[key] = transitions.get(key, 0) + 1
        if p_out == e_out:
            matches += 1
        else:
            mismatches += 1
    return {
        "paired_cases": len(p_map),
        "exact_outcome_matches": matches,
        "outcome_mismatches": mismatches,
        "transitions": transitions,
    }


def check_gates(primary: dict[str, Any]) -> dict[str, bool]:
    clean = primary["summary"]["clean"]
    conflict = primary["summary"]["conflict"]
    gates = {
        "primary_clean_240_exact": (
            clean["total"] == 240
            and clean["correct"] == 240
            and clean["abstain"] == 0
            and clean["incorrect"] == 0
        ),
        "primary_conflict_640_abstain": (
            conflict["total"] == 640
            and conflict["abstain"] == 640
            and conflict["correct_unflagged"] == 0
            and conflict["incorrect"] == 0
        ),
        "primary_no_wrong_final": primary["total_incorrect"] == 0,
        "primary_no_incorrect_emitted_fact": primary["incorrect_emitted_facts"] == 0,
        "primary_visual_coverage_complete": bool(primary["visual_ids_match_text_ids"]),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    system, training, _unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)

    inverse_map, choice_records = li.select_latent_inverses(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )
    action_candidates, candidate_records = sp.derive_action_source_candidates(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )

    primary = run_arm(
        system,
        training,
        fact_map,
        inverse_map,
        action_candidates,
        stop_on_unique=True,
    )
    exhaustive = run_arm(
        system,
        training,
        fact_map,
        inverse_map,
        action_candidates,
        stop_on_unique=False,
    )
    paired = compare_arms(primary["cases"], exhaustive["cases"])
    gates = check_gates(primary)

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
        "injection_rule": "x=triple[i][s], y=triple[(i+2)%40][r]; add x-act(r->s)->y and y-act(s->r)->x in empty slots",
        "exemplar_rule": "(i + 1) % 40 destination role",
        "latent_inverse_choices": choice_records,
        "action_source_candidates": candidate_records,
        "paired_primary_vs_exhaustive": paired,
        "gates": gates,
        "primary": {k: v for k, v in primary.items() if k != "cases"},
        "exhaustive": {k: v for k, v in exhaustive.items() if k != "cases"},
        "case_schema": [
            "query_id",
            "inj_triple_idx",
            "src_triple_idx",
            "src_role",
            "dst_role",
            "edge_code",
            "endpoint_code",
            "category",
            "outcome",
            "segments",
            "incorrect_facts",
        ],
        "primary_cases": primary["cases"],
        "exhaustive_cases": exhaustive["cases"],
    }


def compact_json_dumps(report: dict[str, Any]) -> str:
    return li.compact_json_dumps(report)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    pr = report["primary"]
    ex = report["exhaustive"]
    paired = report["paired_primary_vs_exhaustive"]
    gates = report["gates"]
    lines = [
        "# Reciprocal extra-link contradiction challenge for J85 early-exit probes (J86)",
        "",
        "J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "Tests whether J85 `early` exit hides a contradictory role when reciprocal false",
        "links are **added** in otherwise empty slots without overwriting original links.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Primary (early exit) passed:** `{gates['passed']}`",
        f"- **Paired primary vs exhaustive:** `{paired['exact_outcome_matches']}` / `{paired['paired_cases']}` matches, transitions: `{paired['transitions']}`",
        f"- **Raw reads:** primary `{pr['raw_read_calls_incl_probes']}` (probes `{pr['probe_calls']}`, early exits `{pr['early_exits']}`), exhaustive `{ex['raw_read_calls_incl_probes']}` (probes `{ex['probe_calls']}`)",
        "",
        "## Arm comparison",
        "",
        "| Arm | Clean correct | Conflict abstain | Conflict correct-unflagged | Conflict incorrect | Incorrect facts | Empty-intersection abstains | Visual IDs match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| primary (early) | {pr['summary']['clean']['correct']}/240 | {pr['summary']['conflict']['abstain']}/640 | {pr['summary']['conflict']['correct_unflagged']} | {pr['summary']['conflict']['incorrect']} | {pr['incorrect_emitted_facts']} | {pr['empty_intersection_abstains']} | `{pr['visual_ids_match_text_ids']}` |",
        f"| exhaustive | {ex['summary']['clean']['correct']}/240 | {ex['summary']['conflict']['abstain']}/640 | {ex['summary']['conflict']['correct_unflagged']} | {ex['summary']['conflict']['incorrect']} | {ex['incorrect_emitted_facts']} | {ex['empty_intersection_abstains']} | `{ex['visual_ids_match_text_ids']}` |",
        "",
        "## Gates (primary arm)",
        "",
        *[f"- `{k}`: `{v}`" for k, v in gates.items()],
        "",
        "## Method and limitations",
        "",
        "- **Synthetic reciprocal insertions:** For each triple `i` and directed adjacent edge `r->s` in `ADJ_EDGES`, `x=triple[i][s]` and `y=triple[(i+2)%40][r]` are linked reciprocally (`x -act(r->s)-> y` and `y -act(s->r)-> x`) in empty slots without removing any original link.",
        "- **Fixed roles and ascending probe order:** Probing runs in ascending opaque action ID across the 40 fixed training triples with fixed `(i+1)%40` exemplars. Outcomes depend on which opaque action IDs fire first.",
        "- **Independent of coherent swaps:** This tests additive contradictory roles, not coherent bidirectional swaps of existing triples.",
        "- **No general safety claims:** Results apply only to this synthetic graph corruption and single-seed fit.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.extra_links",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_extra_links.py tests/test_state_probes.py",
        "```",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    report = run()
    out_json = ROOT / "notes/results/extra-links.json"
    out_md = ROOT / "notes/results/extra-links.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    pr = report["primary"]
    ex = report["exhaustive"]
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"primary_conflict_abstain={pr['summary']['conflict']['abstain']}/640 "
        f"primary_unflagged={pr['summary']['conflict']['correct_unflagged']} "
        f"primary_incorrect={pr['summary']['conflict']['incorrect']} "
        f"exhaustive_conflict_abstain={ex['summary']['conflict']['abstain']}/640 "
        f"exhaustive_unflagged={ex['summary']['conflict']['correct_unflagged']} "
        f"exhaustive_incorrect={ex['summary']['conflict']['incorrect']} "
        f"primary_reads={pr['raw_read_calls_incl_probes']} "
        f"exhaustive_reads={ex['raw_read_calls_incl_probes']}"
    )
    print("gates:", report["gates"])
    print("paired:", report["paired_primary_vs_exhaustive"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
