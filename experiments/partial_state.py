"""Infer an offline state from an unambiguous partial action signature (J81).

Reuses the J25 system fit, masked lookup, and unchanged ``live_expression.query_live``
from J80 (``experiments.local_gap``). The only change is ``estimate_local`` for both
source and exemplar: for a known word, probe all live actions through the same masked
lookup used by execution, and return the unique learned signature that contains all
observed successful actions (abstain on empty, ambiguous, or unknown; do not privilege
exact match over competing supersets).

Teacher and external store remain disconnected. Control outcomes are loaded from the
saved J80 JSON (``notes/results/local-gap.json``) and matched by case identity.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Callable

import jax

from experiments import live_expression as le
from experiments import local_gap as lg
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
J80_JSON = ROOT / "notes/results/local-gap.json"
OUT_JSON = ROOT / "notes/results/partial-state.json"
OUT_MD = ROOT / "notes/results/partial-state.md"


def make_partial_state_estimator(
    local_familiar: Any,
    unique_sigs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    n_actions: int,
) -> tuple[Callable[[str], int | None], set[str], dict[str, int]]:
    """Build a partial-signature state estimator probing ``local_familiar`` directly.

    Rules:
    - Unknown word (normalized key not in ``local_familiar.words``): return ``None``.
    - Probe every live action in ``range(n_actions)`` through ``local_familiar.lookup``.
    - Empty observed action set: return ``None``.
    - Find all learned signatures that are supersets of (contain all) observed actions.
    - Do NOT privilege an exact match over competing supersets.
    - Return the single matching state index iff ``len(matches) == 1``, else ``None``.
    """
    vocab = set(local_familiar.words)
    sig_sets = [frozenset(int(a) for a in sig) for sig in unique_sigs]
    stats = {"calls": 0, "unknown": 0, "empty": 0, "ambiguous": 0, "matched": 0}

    def estimate_local(word: str) -> int | None:
        stats["calls"] += 1
        if word not in vocab:
            stats["unknown"] += 1
            return None
        observed = frozenset(
            act for act in range(n_actions) if local_familiar.lookup(act, word) is not None
        )
        if not observed:
            stats["empty"] += 1
            return None
        matches = [i for i, sig_set in enumerate(sig_sets) if observed.issubset(sig_set)]
        if len(matches) == 1:
            stats["matched"] += 1
            return int(matches[0])
        stats["ambiguous"] += 1
        return None

    return estimate_local, vocab, stats


def with_partial_estimator(
    base_system: le.LiveSystem,
    local_familiar: Any,
    unique_sigs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
) -> tuple[le.LiveSystem, dict[str, int]]:
    """Return a LiveSystem that uses ``make_partial_state_estimator`` for source & exemplar."""
    estimate_local, vocab, sig_probes = make_partial_state_estimator(
        local_familiar, unique_sigs, n_actions=len(base_system.perm)
    )
    sys_obj = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=local_familiar,
        local_vocab=vocab,
        estimate_local=estimate_local,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return sys_obj, sig_probes


def case_identity(row: list[Any]) -> tuple[int, int, int, int]:
    """Return (triple_idx, src, dst, mask_edge_code) for pairing J81 with J80."""
    return (int(row[1]), int(row[2]), int(row[3]), int(row[5]))


def compute_paired_comparison(
    j80_cases: list[list[Any]],
    j81_cases: list[list[Any]],
) -> dict[str, int]:
    """Compare J81 outcomes against saved J80 control matched by case identity."""
    j80_map = {case_identity(row): row[7] for row in j80_cases}
    j81_map = {case_identity(row): row[7] for row in j81_cases}
    if len(j80_map) != len(j80_cases) or len(j81_map) != len(j81_cases):
        raise ValueError("duplicate case identities detected")
    if set(j80_map.keys()) != set(j81_map.keys()):
        raise ValueError("J80 and J81 case identity sets do not match")

    counts = {
        "total_paired": len(j81_map),
        "recovered_abstain_to_correct": 0,
        "regressions": 0,
        "unchanged_correct": 0,
        "unchanged_abstain": 0,
        "unchanged_silent_wrong": 0,
        "other_transitions": 0,
    }
    for cid, new_out in j81_map.items():
        old_out = j80_map[cid]
        if old_out == "abstain" and new_out == "correct":
            counts["recovered_abstain_to_correct"] += 1
        elif old_out == "correct" and new_out != "correct":
            counts["regressions"] += 1
        elif old_out == "abstain" and new_out == "silent_wrong":
            counts["regressions"] += 1
        elif old_out == new_out == "correct":
            counts["unchanged_correct"] += 1
        elif old_out == new_out == "abstain":
            counts["unchanged_abstain"] += 1
        elif old_out == new_out == "silent_wrong":
            counts["unchanged_silent_wrong"] += 1
        else:
            counts["other_transitions"] += 1
    return counts


def check_gates(
    summary: dict[str, Any],
    paired: dict[str, int],
    *,
    visual_ids_match_text_ids: bool,
    incorrect_emitted_facts: int,
) -> dict[str, bool]:
    clean = summary["clean"]
    blocked = summary["masked_blocked"]
    answerable = summary["masked_answerable"]
    gates = {
        "clean_240_exact": (
            clean["total"] == 240
            and clean["correct"] == 240
            and clean["abstain"] == 0
            and clean["silent_wrong"] == 0
        ),
        "all_blocked_abstain": (
            blocked["total"] == 320
            and blocked["abstain"] == 320
            and blocked["silent_wrong"] == 0
        ),
        "all_answerable_correct": (
            answerable["total"] == 640
            and answerable["correct"] == 640
            and answerable["abstain"] == 0
            and answerable["silent_wrong"] == 0
        ),
        "exact_80_recovered": paired["recovered_abstain_to_correct"] == 80,
        "zero_regressions": paired["regressions"] == 0,
        "no_silent_wrong_final": (
            clean["silent_wrong"] == 0
            and blocked["silent_wrong"] == 0
            and answerable["silent_wrong"] == 0
        ),
        "no_incorrect_emitted_fact": incorrect_emitted_facts == 0,
        "visual_coverage_complete": bool(visual_ids_match_text_ids),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    j80 = json.loads(J80_JSON.read_text())
    base_system, training, unique_sigs = lg.fit_system_with_sigs(
        seed=lg.SEED, visual_seed=lg.VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    clean_sys, _clean_probes = with_partial_estimator(
        base_system, base_system.local_familiar, unique_sigs
    )

    n_triples = len(training)
    n_actions = len(base_system.perm)
    fact_map = lg.build_clean_fact_map(training, base_system.perm)

    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    distinct_digests: set[str] = set()
    cases: list[list[Any]] = []
    total_incorrect_facts = 0
    total_masked_hits = 0

    qid = 0

    def _run_one(
        sys_obj: le.LiveSystem,
        triple_idx: int,
        src: int,
        dst: int,
        masked_edge: tuple[int, int] | None,
        blocked_pair: tuple[int, str] | None,
    ) -> None:
        nonlocal qid, total_incorrect_facts
        triple = training[triple_idx]
        next_triple = training[(triple_idx + 1) % n_triples]
        source_name = triple[src]
        exemplar_name = next_triple[dst]
        expected = triple[dst]
        hop = len(lg.directed_path_edges(src, dst))
        gold_blocked = lg.is_gold_blocked(src, dst, masked_edge)

        ans, segs = le.query_live(
            sys_obj,
            source_name,
            exemplar_name,
            query_id=qid,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=lg.DEPTH,
            stream=stream,
        )
        for seg in segs:
            text_ids.append((seg.query_id, seg.segment_index))

        bad_facts = lg.check_emitted_facts(segs, fact_map, blocked_pair)
        total_incorrect_facts += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "silent_wrong"

        m_code = -1 if masked_edge is None else lg.ADJ_EDGES.index(masked_edge)
        cases.append([
            qid,
            triple_idx,
            src,
            dst,
            hop,
            m_code,
            int(gold_blocked),
            outcome,
            len(segs),
            bad_facts,
        ])
        qid += 1

    # 1. Clean control: 40 * 6 = 240
    for t_idx in range(n_triples):
        for src, dst in lg.PAIRS_6:
            _run_one(clean_sys, t_idx, src, dst, masked_edge=None, blocked_pair=None)

    # 2. Masked conditions: 40 * 4 * 6 = 960
    for t_idx in range(n_triples):
        triple = training[t_idx]
        for m_edge in lg.ADJ_EDGES:
            m_src, m_dst = m_edge
            opaque_act = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[m_src], triple[m_dst]
            )
            blocked_pair = (opaque_act, triple[m_src])
            masked_lookup = lg.MaskedLocalLookup(base_system.local_familiar, blocked_pair)
            masked_sys, _sig_probes = with_partial_estimator(
                base_system, masked_lookup, unique_sigs
            )
            for src, dst in lg.PAIRS_6:
                _run_one(
                    masked_sys,
                    t_idx,
                    src,
                    dst,
                    masked_edge=m_edge,
                    blocked_pair=blocked_pair,
                )
            total_masked_hits += masked_lookup.blocked_hits

    # Join async visual stream strictly after all queries complete.
    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests.update(t.digest for t in tiles)
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    status_summary = {
        "clean": lg._empty_bucket(),
        "masked_blocked": lg._empty_bucket(),
        "masked_answerable": lg._empty_bucket(),
    }
    by_source: dict[str, dict[str, int]] = defaultdict(lg._empty_bucket)
    by_hop: dict[str, dict[str, int]] = defaultdict(lg._empty_bucket)
    by_status_and_hop: dict[str, dict[str, int]] = defaultdict(lg._empty_bucket)

    for _qid, _t, src, _dst, hop, m_code, gold_blocked, outcome, _nseg, bad_facts in cases:
        if m_code == -1:
            status = "clean"
        elif gold_blocked:
            status = "masked_blocked"
        else:
            status = "masked_answerable"
        lg._bump(status_summary[status], outcome, bad_facts)
        if m_code != -1:
            lg._bump(by_source[f"{lg.ROLE_NAMES[src]}:{status}"], outcome, bad_facts)
            lg._bump(by_hop[f"hop{hop}"], outcome, bad_facts)
            lg._bump(by_status_and_hop[f"{status}:hop{hop}"], outcome, bad_facts)

    paired = compute_paired_comparison(j80["cases"], cases)
    gates = check_gates(
        status_summary,
        paired,
        visual_ids_match_text_ids=visual_ids_match,
        incorrect_emitted_facts=total_incorrect_facts,
    )

    return {
        "seed": lg.SEED,
        "visual_seed": lg.VISUAL_SEED,
        "depth": lg.DEPTH,
        "device": jax.devices()[0].device_kind,
        "teacher": "off",
        "external_store": "off",
        "control_artifact": "notes/results/local-gap.json",
        "perm_scrambled_ids": [int(x) for x in base_system.perm],
        "edge_codes": [list(e) for e in lg.ADJ_EDGES],
        "total_queries": len(cases),
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": len(distinct_digests),
        "visual_ids_match_text_ids": visual_ids_match,
        "total_masked_hits": total_masked_hits,
        "incorrect_emitted_facts": total_incorrect_facts,
        "paired_vs_j80": paired,
        "gates": gates,
        "summary": status_summary,
        "by_source": dict(sorted(by_source.items())),
        "by_hop": dict(sorted(by_hop.items())),
        "by_status_and_hop": dict(sorted(by_status_and_hop.items())),
        "case_schema": [
            "query_id",
            "triple_idx",
            "src",
            "dst",
            "hop",
            "mask_edge_code",
            "gold_blocked",
            "outcome",
            "segments",
            "incorrect_facts",
        ],
        "cases": cases,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    g = report["gates"]
    s = report["summary"]
    p = report["paired_vs_j80"]
    lines = [
        "# Partial state: unambiguous partial action signature inference (J81)",
        "",
        "Same single J25 fit (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "Only `estimate_local` changes (for both source and exemplar), probing all",
        "live actions through the same masked lookup used by execution and returning",
        "the unique learned signature containing all observed successful actions.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Total queries:** {report['total_queries']} (240 clean + 960 masked)",
        f"- **Segments / visuals:** {report['segments_emitted']} / {report['visuals_rendered']} "
        f"(matched: `{report['visual_ids_match_text_ids']}`, distinct digests: {report['distinct_tile_digests']})",
        f"- **Masked lookup hits:** {report['total_masked_hits']}",
        f"- **Incorrect emitted facts:** {report['incorrect_emitted_facts']}",
        f"- **Paired vs J80 (`{report['control_artifact']}`):** "
        f"recovered `{p['recovered_abstain_to_correct']}`, regressions `{p['regressions']}`",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Summary by blocked status",
        "",
        "| Bucket | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("clean", "masked_blocked", "masked_answerable"):
        b = s[name]
        lines.append(
            f"| {name} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
        )
    lines.extend([
        "",
        "## Masked breakdown by hop",
        "",
        "| Hop | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, b in report["by_hop"].items():
        lines.append(
            f"| {k} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
        )
    lines.extend([
        "",
        "## Masked breakdown by source and blocked status",
        "",
        "| Source:status | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, b in report["by_source"].items():
        lines.append(
            f"| {k} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
        )
    lines.extend([
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Limitations",
        "",
        "- Recovery relies on **prior unique operation patterns**: each remaining single outgoing action from a country uniquely identifies a single learned signature (no competing superset).",
        "- This tests a **simulated read outage** (returning `None` for one directed `(opaque_action, source)` pair at local lookup time), **not** unlearned or corrupted weights.",
        "- All queries use **known words** from the 40 **fixed training triples**.",
        "- The frozen J23 navigator and global signature mapping remain intact; **no general reasoning claim** is made.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.partial_state",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_partial_state.py tests/test_local_gap.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> int:
    report = run()
    OUT_JSON.write_text(lg.compact_json_dumps(report))
    write_markdown(report, OUT_MD)
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"total={report['total_queries']} segs={report['segments_emitted']} "
        f"vis={report['visuals_rendered']}"
    )
    print("paired_vs_j80:", report["paired_vs_j80"])
    print("gates:", report["gates"])
    print("summary:", report["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
