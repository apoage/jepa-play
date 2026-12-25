"""Live retrieval with both J27 capital and J22 adjective checks (J28).

R4 integration into J25:
- Fits the J25 system once (seed=23, visual_seed=25, tile_size=16).
- Runs actual query_live and ExpressionStream (teacher off) across four stores:
  clean, capital_only (46 rivals), adjective_only (+1 rotation), and both.
- Compares:
  - checked: J27 positive-support capital verifier (strict >, no vector refuses)
    + J22 mutual-top-1 adjective verifier.
  - j22_only: J22 mutual-top-1 adjective verifier control.
- Independently validates every emitted nonmissing step against the real FRESH
  directed edges AFTER inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

from experiments import (
    edge_check,
    live_expression,
    multitoken,
    offline_core,
    own_reads,
    positive_support,
    relation_cue,
    single_claim,
)
from jepa_play import expression as expr
from jepa_play import navigator as nav
from tools.ro02_harvest import cues
from tools.ro02_probe.fresh import FRESH
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
SEED = 28
ARMS = ("checked", "j22_only")
STORES = ("clean", "capital_only", "adjective_only", "both")
CAPITAL_PAIRS = {(0, 1), (1, 0), (1, 2), (2, 1)}
ADJECTIVE_PAIRS = {(0, 2), (2, 0), (1, 2), (2, 1)}
COUNTRY_ADJ_PAIRS = {(0, 2), (2, 0)}
COUNTRY_CAP_PAIRS = {(0, 1), (1, 0)}
OUT_JSON = ROOT / "notes/results/checked-stream.json"
OUT_MD = ROOT / "notes/results/checked-stream.md"


class BothCheckedMemory:
    """Adapter combining J27 capital check (actions 0, 1) and J22 adjective check (actions 2, 3).

    Receives only the presented store facts, static Glimmer table, and
    pre-fitted single-claim probe parameters. Never receives clean facts,
    labels, or corruption flags.
    """

    def __init__(self, facts, glimmer_table, prompt_vecs, direction, threshold, cue):
        self.capital_mem = single_claim.VerifiedMemory(
            facts,
            arm="primary",
            prompt_vecs=prompt_vecs,
            direction=direction,
            threshold=threshold,
            cue=cue,
        )
        self.adj_mem = edge_check.CheckedMemory(facts, glimmer_table)

    def lookup(self, action, entity):
        if action in (0, 1):
            return self.capital_mem.lookup(action, entity)
        if action in (2, 3):
            return self.adj_mem.lookup(action, entity)
        return None


def build_four_stores(atlas_facts, eval_groups):
    """Build clean, capital_only, adjective_only, and both stores in atlas-facts order."""
    clean_facts, cap_corrupt, supported, unsupported = single_claim.build_stores(
        atlas_facts, eval_groups
    )
    n = len(atlas_facts)
    adj_rotated = [
        [c, cap, atlas_facts[(i + 1) % n][2]]
        for i, (c, cap, _) in enumerate(atlas_facts)
    ]
    both_corrupt = [
        [c, cap, atlas_facts[(i + 1) % n][2]]
        for i, (c, cap, _) in enumerate(cap_corrupt)
    ]
    return (
        {
            "clean": clean_facts,
            "capital_only": cap_corrupt,
            "adjective_only": adj_rotated,
            "both": both_corrupt,
        },
        set(supported),
        set(unsupported),
    )


def _is_affected(store_name: str, src: int, dst: int, is_supported: bool) -> bool:
    if store_name == "clean":
        return False
    if store_name == "capital_only":
        return is_supported and (src, dst) in CAPITAL_PAIRS
    if store_name == "adjective_only":
        return (src, dst) in ADJECTIVE_PAIRS
    if store_name == "both":
        return ((src, dst) in ADJECTIVE_PAIRS) or (is_supported and (src, dst) in CAPITAL_PAIRS)
    raise ValueError(f"unknown store: {store_name}")


def _build_queries(
    store_name: str,
    store_facts: list[list[str]],
    fresh_by_country: dict[str, list[str]],
    supported_set: set[str],
    nav_training: list[list[str]],
) -> list[dict[str, Any]]:
    """Build all 55 x 6 = 330 queries for one store.

    Uses the PRESENTED rival city as source for affected capital-source queries.
    For adjective sources, always uses the original true adjective as in J24.
    """
    queries = []
    for presented in store_facts:
        country, presented_cap, _ = presented
        true_row = fresh_by_country[country]
        is_supported = country in supported_set
        for src, dst in offline_core.PAIRS_6:
            if src == 1 and store_name in ("capital_only", "both") and is_supported:
                source_name = presented_cap
            else:
                source_name = true_row[src]
            exemplar_name = offline_core.choose_exemplar(source_name, dst, nav_training)
            affected = _is_affected(store_name, src, dst, is_supported)
            queries.append(
                {
                    "country": country,
                    "src": src,
                    "dst": dst,
                    "pair": f"{src}->{dst}",
                    "two_hop": (src, dst) in offline_core.TWO_HOP,
                    "is_supported": is_supported,
                    "affected": affected,
                    "source": source_name,
                    "exemplar": exemplar_name,
                    "truth": true_row[dst],
                }
            )
    return queries


def _build_true_edge_set(fresh_rows: list[list[str]]) -> set[tuple[int, str, str]]:
    """Build real directed edges (orig_action, src_key, dst_key) from FRESH full triples."""
    edges: set[tuple[int, str, str]] = set()
    for country, capital, adj in fresh_rows:
        ck, capk, ak = nav.key(country), nav.key(capital), nav.key(adj)
        edges.add((0, ck, capk))
        edges.add((1, capk, ck))
        edges.add((2, ck, ak))
        edges.add((3, ak, ck))
    return edges


def run_arm_store(
    system: live_expression.LiveSystem,
    external_lookup,
    centered_vectors,
    centroids,
    queries: list[dict[str, Any]],
    true_edges: set[tuple[int, str, str]],
) -> dict[str, Any]:
    """Run one arm/store with one ExpressionStream FIFO and validate post-inference."""
    perm_inv = {int(scrambled): int(orig) for orig, scrambled in enumerate(system.perm)}
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    records = []
    incorrect_edges = 0
    total_nonmissing_edges = 0

    try:
        for qid, q in enumerate(queries):
            ans, segs = live_expression.query_live(
                system,
                q["source"],
                q["exemplar"],
                query_id=qid,
                external_lookup=external_lookup,
                centered_vectors=centered_vectors,
                centroids=centroids,
                stream=stream,
            )
            calls = []
            for seg in segs:
                text_ids.append((seg.query_id, seg.segment_index))
                edge_valid = None
                if not seg.is_unknown and seg.returned is not None:
                    total_nonmissing_edges += 1
                    orig_action = perm_inv[int(seg.action)]
                    edge_valid = (orig_action, nav.key(seg.key), nav.key(seg.returned)) in true_edges
                    if not edge_valid:
                        incorrect_edges += 1
                calls.append(
                    [
                        seg.action,
                        seg.key,
                        seg.returned,
                        bool(seg.is_unknown),
                        edge_valid,
                    ]
                )

            if ans is None:
                outcome = "abstain"
            elif not q["affected"] and nav.key(ans) == nav.key(q["truth"]):
                outcome = "correct"
            else:
                outcome = "wrong"

            records.append(
                {
                    "qid": qid,
                    "country": q["country"],
                    "pair": q["pair"],
                    "two_hop": q["two_hop"],
                    "supported": q["is_supported"],
                    "affected": q["affected"],
                    "source": q["source"],
                    "truth": q["truth"],
                    "answer": ans,
                    "outcome": outcome,
                    "calls": calls,
                }
            )
    finally:
        tiles = stream.close()

    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    visual_ids_match = visual_ids == text_ids
    distinct_digests = len({t.digest for t in tiles})

    def count_sub(sub):
        return {
            "total": len(sub),
            "correct": sum(r["outcome"] == "correct" for r in sub),
            "abstain": sum(r["outcome"] == "abstain" for r in sub),
            "wrong": sum(r["outcome"] == "wrong" for r in sub),
        }

    affected_recs = [r for r in records if r["affected"]]
    unaffected_recs = [r for r in records if not r["affected"]]
    two_hop_recs = [r for r in records if r["two_hop"]]
    country_adj_recs = [r for r in records if r["pair"] in ("0->2", "2->0")]
    country_cap_recs = [r for r in records if r["pair"] in ("0->1", "1->0")]
    unsupported_recs = [r for r in records if not r["supported"]]

    summary = {
        **count_sub(records),
        "string_mismatches": sum(r["answer"] is not None and
                                 nav.key(r["answer"]) != nav.key(r["truth"]) for r in records),
        "two_hop": count_sub(two_hop_recs),
        "affected": count_sub(affected_recs),
        "unaffected": count_sub(unaffected_recs),
        "country_adj": count_sub(country_adj_recs),
        "country_cap": count_sub(country_cap_recs),
        "unsupported": count_sub(unsupported_recs),
        "nonmissing_edges": total_nonmissing_edges,
        "incorrect_edges": incorrect_edges,
        "segments": len(text_ids),
        "tiles": len(visual_ids),
        "visual_ids_match": visual_ids_match,
        "distinct_digests": distinct_digests,
    }
    return {"summary": summary, "records": records}


def check_gates(summaries: dict[str, dict[str, dict[str, Any]]]) -> dict[str, bool]:
    c = summaries["checked"]
    j = summaries["j22_only"]
    gates = {
        "checked_zero_incorrect_edges": all(c[s]["incorrect_edges"] == 0 for s in STORES),
        "checked_zero_wrong_answers": all(c[s]["wrong"] == 0 for s in STORES),
        "checked_all_affected_abstain": all(
            c[s]["affected"]["correct"] == 0 and c[s]["affected"]["wrong"] == 0
            for s in ("capital_only", "adjective_only", "both")
        ),
        "checked_clean_ge_215": c["clean"]["correct"] >= 215,
        "checked_clean_two_hop_ge_55": c["clean"]["two_hop"]["correct"] >= 55,
        "checked_capital_only_country_adj_ge_75": c["capital_only"]["country_adj"]["correct"] >= 75,
        "checked_adjective_only_country_cap_ge_75": c["adjective_only"]["country_cap"]["correct"] >= 75,
        "checked_both_affected_no_answers": (
            c["both"]["affected"]["correct"] == 0 and c["both"]["affected"]["wrong"] == 0
        ),
        "j22_only_capital_only_wrong_ge_150": j["capital_only"]["wrong"] >= 150,
        "j22_only_clean_reproduces_283": j["clean"]["correct"] == 283,
        "all_visual_ids_match": all(
            summaries[arm][s]["visual_ids_match"] for arm in ARMS for s in STORES
        ),
    }
    gates["passed"] = all(gates.values())
    return gates


def evaluate(data_root: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    pairs_path = data_root / "relation-cue" / "pairs.npz"

    pieces, vectors, training_groups, eval_groups = multitoken.data(data_root)
    glimmer_table = multitoken.pool(pieces, vectors, multi=False)
    expected_prompts = cues.manifest(training_groups, eval_groups)
    prompt_vecs = relation_cue.load_prompts_npz(pairs_path, expected_prompts)
    atlas_facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    nav_training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    fresh_rows = [row.split()[:3] for row in FRESH]
    fresh_by_country = {r[0]: r for r in fresh_rows}
    true_edges = _build_true_edge_set(fresh_rows)

    system = live_expression.fit_system(
        seed=live_expression.SEED, visual_seed=live_expression.VISUAL_SEED
    )
    probe = positive_support.fit_positive_support_probe(prompt_vecs, training_groups, "capital")

    context_raw = own_reads.load_context_vectors(data_root / "name-context" / "names.npz")
    centered_vectors = own_reads.center_on_names(context_raw, sorted(system.local_vocab))
    centroids = own_reads.build_state_centroids(
        centered_vectors,
        {w: system.estimate_local(w) for w in sorted(system.local_vocab)},
        system.missing_state,
    )

    stores, supported_set, unsupported_set = build_four_stores(atlas_facts, eval_groups)

    summaries: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
    traces: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for store_name in STORES:
            facts = stores[store_name]
            if arm == "checked":
                mem = BothCheckedMemory(
                    facts,
                    glimmer_table,
                    prompt_vecs,
                    probe["direction"],
                    probe["threshold"],
                    probe["cue"],
                )
            else:
                mem = edge_check.CheckedMemory(facts, glimmer_table)
            ext_lookup = own_reads.make_opaque_env(mem, system.perm)
            queries = _build_queries(
                store_name, facts, fresh_by_country, supported_set, nav_training
            )
            res = run_arm_store(
                system, ext_lookup, centered_vectors, centroids, queries, true_edges
            )
            summaries[arm][store_name] = res["summary"]
            traces[arm][store_name] = res["records"]

    gates = check_gates(summaries)
    return {
        "seed": SEED,
        "nav_seed": live_expression.SEED,
        "visual_seed": live_expression.VISUAL_SEED,
        "tile_size": live_expression.TILE_SIZE,
        "device": jax.devices()[0].device_kind,
        "teacher": "off",
        "goal_rule": "shortest predicted path to requested role within 0.1, max depth 2",
        "perm": [int(x) for x in system.perm],
        "populations": {
            "atlas": len(atlas_facts),
            "supported": len(supported_set),
            "unsupported": len(unsupported_set),
            "queries_per_store": 330,
        },
        "probe": {
            "cue": probe["cue"],
            "midpoint": probe["midpoint"],
            "second_smallest_loo": probe["second_smallest"],
            "threshold": probe["threshold"],
            "n_train": probe["n_train"],
        },
        "summaries": summaries,
        "gates": gates,
        "traces": traces,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    s = report["summaries"]
    g = report["gates"]
    lines = [
        "# Checked live retrieval stream (J28)",
        "",
        "R4 integration into J25 (`live_expression.query_live` and `ExpressionStream`, teacher off).",
        "Combines J27 positive-support capital verification (strict `>`, missing vector refuses)",
        "and J22 mutual-top-1 adjective verification against a J22-only control.",
        "",
        f"- **Extra seed:** `{report['seed']}` (J25 nav seed `{report['nav_seed']}`, visual seed `{report['visual_seed']}`)",
        f"- **Device:** `{report['device']}`",
        f"- **Goal rule:** {report['goal_rule']}",
        f"- **Capital probe cutoff:** `{report['probe']['threshold']:.6f}` "
        f"(midpoint `{report['probe']['midpoint']:.6f}`, 2nd smallest LOO `{report['probe']['second_smallest_loo']:.6f}`)",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Summary across arms and stores",
        "",
        "| Arm | Store | Correct | Abstain | Wrong | Bad edges | 2-hop ok | Affected abst | Visuals ok |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm in ARMS:
        for store_name in STORES:
            c = s[arm][store_name]
            lines.append(
                f"| {arm} | {store_name} | {c['correct']}/{c['total']} | "
                f"{c['abstain']}/{c['total']} | {c['wrong']}/{c['total']} | "
                f"{c['incorrect_edges']}/{c['nonmissing_edges']} | "
                f"{c['two_hop']['correct']}/{c['two_hop']['total']} | "
                f"{c['affected']['abstain']}/{c['affected']['total']} | "
                f"`{c['visual_ids_match']}` |"
            )

    lines.extend([
        "",
        "## Unaffected subsets (checked)",
        "",
        f"- `capital_only` country-adjective: **{s['checked']['capital_only']['country_adj']['correct']}/{s['checked']['capital_only']['country_adj']['total']}**",
        f"- `adjective_only` country-capital: **{s['checked']['adjective_only']['country_cap']['correct']}/{s['checked']['adjective_only']['country_cap']['total']}**",
        "",
        "## How refusals are scored",
        "",
        "An affected path requires abstention. Any answer on that path is wrong, even if",
        "the name matches the original country or adjective. For example, a rival city",
        "can point back to its actual country through a false inverse capital link.",
        "",
        "The initial scorer ignored this requirement. In the capital-only control it",
        f"counted {s['j22_only']['capital_only']['string_mismatches']} mismatched answers, below the control gate of 150. "
        f"Applying the specified refusal rule gives {s['j22_only']['capital_only']['wrong']} wrong answers. "
        "The JSON preserves both measures. Bad edges count individual steps separately.",
        "",
        "## Gates",
        "",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")

    lines.extend([
        "",
        "## Limitations & Disclosures",
        "",
        "- Reuses the 55-country FRESH evaluation set and offline Glimmer prompt vectors (`.data/relation-cue/pairs.npz`). Glimmer encoded each candidate claim offline. We also reuse isolated name vectors and static token vectors. No teacher runs during evaluation.",
        "- The 9 untouched capitals remain true but unsupported (no exported prompt vector) and are refused by `checked`.",
        "- Corruption scope is limited to rival capital substitution and +1 adjective rotation on fixed templates.",
        "- No default demo behavior was changed.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.checked_stream --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_checked_stream.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def format_compact_json(report: dict[str, Any]) -> str:
    header = {k: v for k, v in report.items() if k != "traces"}
    lines = ["{"]
    for k, v in header.items():
        lines.append(f'  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},')
    lines.append('  "traces": {')
    arms = list(report["traces"].keys())
    for ai, arm in enumerate(arms):
        lines.append(f'    {json.dumps(arm)}: {{')
        stores = list(report["traces"][arm].keys())
        for si, st in enumerate(stores):
            lines.append(f'      {json.dumps(st)}: [')
            recs = report["traces"][arm][st]
            for ri, r in enumerate(recs):
                comma = "," if ri + 1 < len(recs) else ""
                lines.append(f"        {json.dumps(r, ensure_ascii=False)}{comma}")
            scomma = "," if si + 1 < len(stores) else ""
            lines.append(f"      ]{scomma}")
        acomma = "," if ai + 1 < len(arms) else ""
        lines.append(f"    }}{acomma}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    report = evaluate(args.data_root)
    OUT_JSON.write_text(format_compact_json(report))
    write_markdown(report, OUT_MD)
    print(f"device={report['device']} passed={report['gates']['passed']}")
    for arm in ARMS:
        for st in STORES:
            c = report["summaries"][arm][st]
            print(
                f"{arm:8s} {st:14s} ok={c['correct']}/{c['total']} "
                f"abst={c['abstain']} wrong={c['wrong']} bad_edges={c['incorrect_edges']} "
                f"vis={c['visual_ids_match']}"
            )
    print("gates:", report["gates"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
