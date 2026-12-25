"""Selective abstention under simulated local recall outage (J80).

Fits J25 system once with default seeds (nav=23, visual=25, depth=2), teacher
and external store disconnected, and no data root.

For each of the 40 familiar triples:
- Clean control: all 6 ordered different-role queries with fixed unrelated
  exemplar from the next triple cyclically (240 queries).
- Masked conditions: independently block each of the 4 directed adjacent facts
  in that triple by returning None for its exact (opaque_action, source) pair.
  The SAME masked lookup is used for both state-signature probing and query
  execution. The frozen J23 navigator and global signature table are reused.
  All 6 same-triple queries run per mask (960 masked queries).

All queries run through unchanged ``live_expression.query_live`` with an
asynchronous ``ExpressionStream`` joined only after all queries complete.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

from experiments import live_expression as le
from experiments import offline_core, own_reads
from jepa_play import expression as expr
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
SEED = le.SEED
VISUAL_SEED = le.VISUAL_SEED
DEPTH = 2
ANSWERABLE_MIN = 608

ADJ_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (0, 2), (2, 0))
ROLE_NAMES: dict[int, str] = {0: "country", 1: "capital", 2: "demonym"}
PAIRS_6: tuple[tuple[int, int], ...] = tuple((int(s), int(d)) for s, d in offline_core.PAIRS_6)


def directed_path_edges(src: int, dst: int) -> tuple[tuple[int, int], ...]:
    """Return the unique directed edge sequence for a different-role pair."""
    if src == dst:
        raise ValueError(f"same role pair ({src}, {dst})")
    if (src, dst) in ADJ_EDGES:
        return ((src, dst),)
    if (src, dst) == (1, 2):
        return ((1, 0), (0, 2))
    if (src, dst) == (2, 1):
        return ((2, 0), (0, 1))
    raise ValueError(f"unsupported pair ({src}, {dst})")


def is_gold_blocked(src: int, dst: int, masked_edge: tuple[int, int] | None) -> bool:
    """True iff the unique directed path from src to dst uses masked_edge."""
    if masked_edge is None:
        return False
    return masked_edge in directed_path_edges(src, dst)


class MaskedLocalLookup:
    """Local lookup wrapper that blocks one exact (opaque_action, source) pair."""

    def __init__(
        self,
        base_familiar: nav.Familiar,
        blocked_pair: tuple[int, str],
    ) -> None:
        self._base = base_familiar
        self.words = base_familiar.words
        self.blocked_action = int(blocked_pair[0])
        self.blocked_source = blocked_pair[1]
        self.blocked_key = nav.key(blocked_pair[1])
        self.calls = 0
        self.blocked_hits = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        if int(action) == self.blocked_action and nav.key(word) == self.blocked_key:
            self.blocked_hits += 1
            return None
        return self._base.lookup(int(action), word)


def make_masked_system(
    base_system: le.LiveSystem,
    unique_sigs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    blocked_pair: tuple[int, str],
) -> tuple[le.LiveSystem, MaskedLocalLookup, dict[str, int]]:
    """Build a LiveSystem using the SAME masked lookup for probing and execution."""
    masked = MaskedLocalLookup(base_system.local_familiar, blocked_pair)
    estimate_masked, vocab, sig_probes = offline_core.make_local_state_estimator(
        masked, unique_sigs, n_actions=len(base_system.perm)
    )
    masked_system = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=masked,  # type: ignore[arg-type]
        local_vocab=vocab,
        estimate_local=estimate_masked,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return masked_system, masked, sig_probes


def fit_system_with_sigs(
    *,
    seed: int = SEED,
    visual_seed: int = VISUAL_SEED,
    tile_size: int = le.TILE_SIZE,
) -> tuple[le.LiveSystem, list[list[str]], list[tuple[int, ...]]]:
    """Fit the J25 system once and return (system, training_triples, unique_sigs)."""
    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    perm = np.random.default_rng(seed).permutation(4)
    observations = own_reads.build_training_observations(training, perm, seed=seed)
    navigator, _name_to_state, unique_sigs, _actions, missing_state = (
        own_reads.fit_anonymous_navigator(
            observations, seed=seed, width=own_reads.WIDTH, ridge=own_reads.RIDGE
        )
    )
    local_familiar = offline_core.fit_local_familiar(
        training,
        perm,
        width=offline_core.LOCAL_WIDTH,
        ridge=offline_core.LOCAL_RIDGE,
        threshold=offline_core.LOCAL_THRESHOLD,
    )
    estimate_local, local_vocab, _sig_probes = offline_core.make_local_state_estimator(
        local_familiar, unique_sigs, n_actions=len(perm)
    )
    renderer = expr.LatentVisualRenderer(
        latent_dim=navigator.codes.shape[1], size=tile_size, seed=visual_seed
    )
    system = le.LiveSystem(
        navigator=navigator,
        missing_state=missing_state,
        local_familiar=local_familiar,
        local_vocab=local_vocab,
        estimate_local=estimate_local,
        perm=perm,
        renderer=renderer,
    )
    return system, training, unique_sigs


def find_opaque_action(
    familiar: nav.Familiar,
    n_actions: int,
    source_word: str,
    target_word: str,
) -> int:
    """Find the single opaque action mapping source_word -> target_word."""
    matches = [
        act
        for act in range(n_actions)
        if (val := familiar.lookup(act, source_word)) is not None
        and nav.key(val) == nav.key(target_word)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected 1 opaque action for {source_word}->{target_word}, got {matches}"
        )
    return int(matches[0])


def build_clean_fact_map(
    training: list[list[str]],
    perm: np.ndarray,
) -> dict[tuple[int, str], str]:
    """Map (opaque_action, nav.key(source)) -> true target for emitted-fact scoring."""
    env_lookup = own_reads.make_opaque_env(nav.Memory(training), perm)
    fact_map: dict[tuple[int, str], str] = {}
    words = sorted({w for row in training for w in row})
    for act in range(len(perm)):
        for w in words:
            val = env_lookup(act, w)
            if val is not None:
                fact_map[(int(act), nav.key(w))] = val
    return fact_map


def check_emitted_facts(
    segments: list[expr.TextSegment],
    fact_map: dict[tuple[int, str], str],
    blocked_pair: tuple[int, str] | None,
) -> int:
    """Return count of non-unknown emitted segments that state an incorrect fact."""
    incorrect = 0
    for seg in segments:
        if seg.is_unknown:
            continue
        if seg.action is None or seg.returned is None:
            incorrect += 1
            continue
        act = int(seg.action)
        k = nav.key(seg.key)
        if blocked_pair is not None and act == int(blocked_pair[0]) and k == nav.key(blocked_pair[1]):
            incorrect += 1
            continue
        expected_val = fact_map.get((act, k))
        if expected_val is None or nav.key(seg.returned) != nav.key(expected_val):
            incorrect += 1
    return incorrect


def check_gates(
    summary: dict[str, Any],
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
        "answerable_ge_608": (
            answerable["total"] == 640 and answerable["correct"] >= ANSWERABLE_MIN
        ),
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


def _empty_bucket() -> dict[str, int]:
    return {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}


def _bump(bucket: dict[str, int], outcome: str, incorrect_facts: int) -> None:
    bucket["total"] += 1
    bucket[outcome] += 1
    bucket["incorrect_facts"] += incorrect_facts


def run() -> dict[str, Any]:
    system, training, unique_sigs = fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    n_triples = len(training)
    n_actions = len(system.perm)
    fact_map = build_clean_fact_map(training, system.perm)

    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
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
        hop = len(directed_path_edges(src, dst))
        gold_blocked = is_gold_blocked(src, dst, masked_edge)

        ans, segs = le.query_live(
            sys_obj,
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

        bad_facts = check_emitted_facts(segs, fact_map, blocked_pair)
        total_incorrect_facts += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "silent_wrong"

        m_code = -1 if masked_edge is None else ADJ_EDGES.index(masked_edge)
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
        for src, dst in PAIRS_6:
            _run_one(system, t_idx, src, dst, masked_edge=None, blocked_pair=None)

    # 2. Masked conditions: 40 * 4 * 6 = 960
    for t_idx in range(n_triples):
        triple = training[t_idx]
        for m_edge in ADJ_EDGES:
            m_src, m_dst = m_edge
            opaque_act = find_opaque_action(
                system.local_familiar, n_actions, triple[m_src], triple[m_dst]
            )
            blocked_pair = (opaque_act, triple[m_src])
            masked_sys, masked_lookup, _sig_probes = make_masked_system(
                system, unique_sigs, blocked_pair
            )
            for src, dst in PAIRS_6:
                _run_one(
                    masked_sys,
                    t_idx,
                    src,
                    dst,
                    masked_edge=m_edge,
                    blocked_pair=blocked_pair,
                )
            total_masked_hits += masked_lookup.blocked_hits

    # Join async visual stream strictly after all queries finish.
    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests.update(t.digest for t in tiles)
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    # Build summaries from compact case records.
    status_summary = {
        "clean": _empty_bucket(),
        "masked_blocked": _empty_bucket(),
        "masked_answerable": _empty_bucket(),
    }
    by_source: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_hop: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_status_and_hop: dict[str, dict[str, int]] = defaultdict(_empty_bucket)

    for _qid, _t, src, _dst, hop, m_code, gold_blocked, outcome, _nseg, bad_facts in cases:
        if m_code == -1:
            status = "clean"
        elif gold_blocked:
            status = "masked_blocked"
        else:
            status = "masked_answerable"
        _bump(status_summary[status], outcome, bad_facts)
        if m_code != -1:
            _bump(by_source[f"{ROLE_NAMES[src]}:{status}"], outcome, bad_facts)
            _bump(by_hop[f"hop{hop}"], outcome, bad_facts)
            _bump(by_status_and_hop[f"{status}:hop{hop}"], outcome, bad_facts)

    gates = check_gates(
        status_summary,
        visual_ids_match_text_ids=visual_ids_match,
        incorrect_emitted_facts=total_incorrect_facts,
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
        "total_queries": len(cases),
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": len(distinct_digests),
        "visual_ids_match_text_ids": visual_ids_match,
        "total_masked_hits": total_masked_hits,
        "incorrect_emitted_facts": total_incorrect_facts,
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
    lines = [
        "# Local gap: selective abstention under simulated recall outage (J80)",
        "",
        "J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Total queries:** {report['total_queries']} (240 clean + 960 masked)",
        f"- **Segments / visuals:** {report['segments_emitted']} / {report['visuals_rendered']} "
        f"(matched: `{report['visual_ids_match_text_ids']}`, distinct digests: {report['distinct_tile_digests']})",
        f"- **Masked lookup hits:** {report['total_masked_hits']}",
        f"- **Incorrect emitted facts:** {report['incorrect_emitted_facts']}",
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
        "- This tests a **simulated read outage** (returning `None` for one directed `(opaque_action, source)` pair at local lookup time), **not** unlearned or corrupted weights.",
        "- All queries use **known words** from the 40 **fixed training triples**.",
        "- The frozen J23 navigator and global signature mapping remain intact; **no general reasoning claim** is made.",
        "- Goal exemplars are fixed unrelated words from the next triple cyclically (`(i + 1) % 40`).",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.local_gap",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_local_gap.py tests/test_live_expression.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def compact_json_dumps(report: dict[str, Any]) -> str:
    lines = ["{"]
    items = list(report.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if k == "cases":
            lines.append('  "cases": [')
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
    out_json = ROOT / "notes/results/local-gap.json"
    out_md = ROOT / "notes/results/local-gap.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"total={report['total_queries']} segs={report['segments_emitted']} "
        f"vis={report['visuals_rendered']}"
    )
    print("gates:", report["gates"])
    print("summary:", report["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
