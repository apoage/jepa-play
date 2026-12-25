"""J157-goal-bits: Can the navigator recognize goals using only membership?

Compares cold no-reply full J156 isolated reload against a membership-only
bit adapter (`BitGoalAdapter`) across all 330 J107 requests, with ordered
external probe traces and per-request inverted-membership negative controls.

No fixture, ids, gold, or scorer input enters the policy. The bit adapter
holds only an immutable frozenset of `(action, normalized_source)` keys and
never holds destination strings or a raw lookup function.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.goal_bits \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from experiments import compact_store as cs
from experiments import fact_quarantine as fq
from experiments import live_role_guard as lrg
from experiments import redirect_impact as ri
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J157-goal-bits"
PRESENT_TOKEN = "present"
EXPECTED_TOTAL = 330
JSON_SIZE_LIMIT = 800_000

DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J156_PATH = REPO_ROOT / "notes" / "results" / "compact-store.json"
DEFAULT_COHERENT_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "goal-bits.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "goal-bits.md"


def derive_goal_bit_set(
    snapshot_payload: Any,
    inverse_map: dict[int, int],
    forward_actions: list[int] | set[int],
) -> frozenset[tuple[int, str]]:
    """Independently derive immutable `(action, normalized_source)` set from validated snapshot.

    Distinct from the factual `tombstone_table`; discards all destination strings.
    """
    raw_store, _tombstone_table, _vetoed = cs.validate_snapshot_payload(
        snapshot_payload, inverse_map, forward_actions
    )
    return frozenset((int(act), str(src_k)) for act, src_k in raw_store.keys())


class TracingRawAdapter:
    """Wraps J156 `goal_lookup_raw` to log ordered `(action, key, hit)` traces."""

    def __init__(self, raw_lookup: Callable[[int, str], str | None]) -> None:
        self._raw_lookup = raw_lookup
        self.trace: list[list[Any]] = []
        self.hits = 0
        self.misses = 0

    def reset(self) -> None:
        self.trace = []
        self.hits = 0
        self.misses = 0

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        key = nav.key(entity)
        val = self._raw_lookup(act, entity)
        hit = val is not None
        self.trace.append([act, key, hit])
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        return val


class BitGoalAdapter:
    """Membership-only adapter: returns `'present'` on hit, `None` on miss.

    Holds NO destination values and NO raw lookup function.
    """

    __slots__ = ("_goal_bits", "trace", "hits", "misses", "dest_reads")

    def __init__(self, goal_bits: frozenset[tuple[int, str]]) -> None:
        if not isinstance(goal_bits, frozenset):
            goal_bits = frozenset((int(a), str(k)) for a, k in goal_bits)
        self._goal_bits = goal_bits
        self.trace: list[list[Any]] = []
        self.hits = 0
        self.misses = 0
        self.dest_reads = 0

    def reset(self) -> None:
        self.trace = []
        self.hits = 0
        self.misses = 0
        self.dest_reads = 0

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        key = nav.key(entity)
        hit = (act, key) in self._goal_bits
        self.trace.append([act, key, hit])
        if hit:
            self.hits += 1
            return PRESENT_TOKEN
        self.misses += 1
        return None


def make_inverted_goal_bits(
    goal_bits: frozenset[tuple[int, str]],
    flip_pair: tuple[int, str],
) -> frozenset[tuple[int, str]]:
    """Return a new immutable membership set with a single `(action, key)` inverted."""
    act, key = int(flip_pair[0]), nav.key(flip_pair[1])
    if (act, key) in goal_bits:
        return goal_bits - {(act, key)}
    return goal_bits | {(act, key)}


def _load_j102_edges(coherent_path: Path, inverse_map: dict[int, int]) -> dict[tuple[int, str], str]:
    edges: dict[tuple[int, str], str] = {}
    for link in json.loads(coherent_path.read_text(encoding="utf-8"))["clean_links"]:
        act = int(link["action"])
        src, dst = map(nav.key, link["pair"])
        edges[act, src] = dst
        edges[int(inverse_map[act]), dst] = src
    return edges


def _run_one(
    system: Any,
    bundle: dict[str, Any],
    adapter: Any,
    req: dict[str, Any],
    edges: dict[tuple[int, str], str],
) -> tuple[dict[str, Any], list[list[Any]], dict[str, int]]:
    adapter.reset()
    ctx = dict(bundle["ctx"])
    ctx["goal_lookup_raw"] = adapter
    res = lrg.run_live_role_guarded_demo(
        system,
        req["source"],
        req["exemplar"],
        ctx,
        presence_keys=bundle["presence_keys"],
        vetoed_dest_keys=bundle["vetoed_dest_keys"],
        input_fn=cs._no_reply,
        plain=True,
    )
    sc = ri.score_case(res, req["expected"], edges)
    rec: dict[str, Any] = {
        "qid": req["qid"],
        "answer": res["answer"],
        "expected": req["expected"],
        "final_reason": res["final_reason"],
        "callback_asked": res["callback_asked"],
        "conflict_flagged": res["conflict_flagged"],
        "vetoed": res["vetoed"],
        "role_checks": res["role_checks"],
        "raw_reads": res["raw_reads"],
        "membership_checks": res["membership_checks"],
        "seg_texts": res["seg_texts"],
        "tile_keys": res["tile_keys"],
        **sc,
    }
    compact = fq._compact_case(rec, id_key="qid")
    stats = {
        "hits": int(adapter.hits),
        "misses": int(adapter.misses),
        "dest_reads": int(getattr(adapter, "dest_reads", 0)),
    }
    return compact, [list(t) for t in adapter.trace], stats


def _summarize(records: list[dict[str, Any]], stats_list: list[dict[str, int]]) -> dict[str, Any]:
    counts = Counter(r["out"] for r in records)
    return {
        "total": len(records),
        "correct": counts["correct"],
        "abstain": counts["abstain"],
        "wrong": counts["wrong"],
        "wrong_facts": sum(int(r["wf"]) for r in records),
        "vetoed": sum(int(r["v"]) for r in records),
        "callbacks": sum(int(r["cb"]) for r in records),
        "conflicts_flagged": sum(int(r["cf"]) for r in records),
        "role_checks": sum(int(r["rc"]) for r in records),
        "raw_reads": sum(int(r["rr"]) for r in records),
        "membership_checks": sum(int(r["mc"]) for r in records),
        "probe_hits": sum(int(s["hits"]) for s in stats_list),
        "probe_misses": sum(int(s["misses"]) for s in stats_list),
        "dest_reads": sum(int(s["dest_reads"]) for s in stats_list),
        "visuals_ok": all(bool(r["vo"]) for r in records),
    }


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j156_path: Path = DEFAULT_J156_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j157-iso-") as tmp_str:
        tmp_dir = Path(tmp_str)
        snap_path = tmp_dir / "snapshot.json"
        snap_meta = cs.compile_snapshot(root, snap_path)

        iso_root = tmp_dir / "iso_root"
        (iso_root / "j91").mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "j91" / "navigator.npz", iso_root / "j91" / "navigator.npz")
        iso_snap = iso_root / "snapshot.json"
        shutil.copy2(snap_path, iso_snap)

        system, iso_bundle = cs.load_isolated_bundle(iso_root, iso_snap)
        ctx = iso_bundle["ctx"]
        inverse_map = ctx["inverse_map"]
        from experiments import triangle_check as tc

        h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
            ctx["action_candidates"], inverse_map
        )
        forward_actions = sorted((int(h2l_a), int(h2l_b)))

        # Independently derive immutable goal-bit set from validated snapshot entries.
        snap_payload = json.loads(iso_snap.read_text(encoding="utf-8"))
        goal_bits = derive_goal_bit_set(snap_payload, inverse_map, forward_actions)

        reqs = cs._load_external_requests(j107_path)
        edges = _load_j102_edges(coherent_path, inverse_map)
        assert len(edges) == 166

        # Arm 1: full J156 isolated reload with ordered trace wrapper.
        full_adapter = TracingRawAdapter(ctx["goal_lookup_raw"])
        full_records: list[dict[str, Any]] = []
        full_traces: list[list[list[Any]]] = []
        full_stats: list[dict[str, int]] = []
        for req in reqs:
            rec, tr, st = _run_one(system, iso_bundle, full_adapter, req, edges)
            full_records.append(rec)
            full_traces.append(tr)
            full_stats.append(st)

        # Arm 2: membership-only bit adapter (no destination values, no raw lookup).
        bit_adapter = BitGoalAdapter(goal_bits)
        bit_records: list[dict[str, Any]] = []
        bit_traces: list[list[list[Any]]] = []
        bit_stats: list[dict[str, int]] = []
        for req in reqs:
            rec, tr, st = _run_one(system, iso_bundle, bit_adapter, req, edges)
            bit_records.append(rec)
            bit_traces.append(tr)
            bit_stats.append(st)

        # Negative control: invert membership at first actually probed key per eligible request.
        inv_records: list[dict[str, Any]] = []
        inv_traces: list[list[list[Any]]] = []
        inv_stats: list[dict[str, int]] = []
        inv_flipped: list[list[Any]] = []
        for req, base_tr in zip(reqs, full_traces):
            if not base_tr:
                continue
            first_act, first_key, first_hit = base_tr[0]
            flipped_bits = make_inverted_goal_bits(goal_bits, (first_act, first_key))
            inv_adapter = BitGoalAdapter(flipped_bits)
            rec, tr, st = _run_one(system, iso_bundle, inv_adapter, req, edges)
            inv_records.append(rec)
            inv_traces.append(tr)
            inv_stats.append(st)
            inv_flipped.append([int(first_act), str(first_key), bool(first_hit)])

    full_summary = _summarize(full_records, full_stats)
    bit_summary = _summarize(bit_records, bit_stats)
    inv_summary = _summarize(inv_records, inv_stats)

    # Compare full vs J156 saved replay.
    j156_data = json.loads(j156_path.read_text(encoding="utf-8"))
    j156_rows = j156_data["isolated_records"]
    j156_mismatches = sum(1 for a, b in zip(full_records, j156_rows) if a != b)

    # Compare full vs bit compact rows and ordered traces.
    row_mismatches = [i for i, (a, b) in enumerate(zip(full_records, bit_records)) if a != b]
    trace_mismatches = [i for i, (a, b) in enumerate(zip(full_traces, bit_traces)) if a != b]

    # One membership check per goal probe (rr == mc and len(trace) == rr).
    one_check_full = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(full_records, full_traces)
    )
    one_check_bit = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(bit_records, bit_traces)
    )
    one_check_inv = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(inv_records, inv_traces)
    )

    inv_all_conflict_abstain = (
        len(inv_records) > 0
        and all(
            r["cf"] == 1
            and r["out"] == "abstain"
            and r["ans"] is None
            and r["vo"] == 1
            and r["nf"] == 0
            and r["rsn"] == "goal_index_conflict"
            and len(r["txt"]) == 1
            and r["txt"][0].startswith("abstained: goal-index conflict")
            for r in inv_records
        )
    )

    gates = {
        "complete_coverage_330": (
            len(full_records) == len(bit_records) == EXPECTED_TOTAL
        ),
        "full_matches_j156": (
            len(full_records) == len(j156_rows) == EXPECTED_TOTAL and j156_mismatches == 0
        ),
        "bit_row_parity": len(row_mismatches) == 0,
        "bit_trace_parity": len(trace_mismatches) == 0,
        "positive_hits_and_misses": (
            bit_summary["probe_hits"] > 0 and bit_summary["probe_misses"] > 0
        ),
        "zero_bit_dest_reads": bit_summary["dest_reads"] == 0 and inv_summary["dest_reads"] == 0,
        "inverted_controls_conflict_and_abstain": inv_all_conflict_abstain,
        "zero_wrong_answers_and_facts": (
            full_summary["wrong"] == 0
            and full_summary["wrong_facts"] == 0
            and bit_summary["wrong"] == 0
            and bit_summary["wrong_facts"] == 0
            and inv_summary["wrong"] == 0
            and inv_summary["wrong_facts"] == 0
        ),
        "visuals_complete": (
            full_summary["visuals_ok"] and bit_summary["visuals_ok"] and inv_summary["visuals_ok"]
        ),
        "one_membership_check_per_probe": one_check_full and one_check_bit and one_check_inv,
    }
    all_pass = all(gates.values())

    # Intern probe tuples to keep JSON compact and well under 800 KB.
    probe_vocab: list[list[Any]] = []
    probe_index: dict[tuple[int, str, bool], int] = {}

    def _intern(tr: list[list[Any]]) -> list[int]:
        out: list[int] = []
        for act, key, hit in tr:
            tup = (int(act), str(key), bool(hit))
            idx = probe_index.get(tup)
            if idx is None:
                idx = len(probe_vocab)
                probe_index[tup] = idx
                probe_vocab.append([tup[0], tup[1], tup[2]])
            out.append(idx)
        return out

    full_traces_interned = [_intern(t) for t in full_traces]
    bit_traces_interned = [_intern(t) for t in bit_traces]
    inv_traces_interned = [_intern(t) for t in inv_traces]
    inv_flipped_interned = _intern(inv_flipped)

    report = {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "present_token": PRESENT_TOKEN,
            "query_mode": "cold_no_reply",
            "n_goal_bit_keys": len(goal_bits),
            "snapshot_bytes": snap_meta["bytes"],
            "snapshot_sha256": snap_meta["sha256"],
        },
        "summaries": {
            "full": full_summary,
            "bit": bit_summary,
            "inverted_control": inv_summary,
        },
        "parity": {
            "j156_mismatches": j156_mismatches,
            "full_vs_bit_row_mismatches": len(row_mismatches),
            "full_vs_bit_trace_mismatches": len(trace_mismatches),
            "n_inverted_eligible": len(inv_records),
        },
        "gates": gates,
        "all_pass": all_pass,
        "probe_vocab": probe_vocab,
        "records": {
            "full": full_records,
            "bit_overrides": [{"index": i, "bit": bit_records[i]} for i in row_mismatches],
            "inverted_control": inv_records,
        },
        "traces": {
            "full": full_traces_interned,
            "bit_overrides": [{"index": i, "bit": bit_traces_interned[i]} for i in trace_mismatches],
            "inverted_control": inv_traces_interned,
            "inverted_flipped": inv_flipped_interned,
        },
    }

    raw_report = json.dumps(report, separators=(",", ":"), ensure_ascii=True)
    if len(raw_report.encode("utf-8")) > JSON_SIZE_LIMIT:
        raise RuntimeError(f"Results JSON exceeds {JSON_SIZE_LIMIT} bytes: {len(raw_report)}")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(raw_report + "\n", encoding="utf-8")

    md_lines = [
        f"# {EXPERIMENT}",
        "",
        "Tests whether external goal probes require destination strings by replacing only",
        "`goal_lookup_raw` with a membership-only `BitGoalAdapter` (returning `\"present\"` on",
        "hit and `None` on miss) while keeping the factual table, presence checks, veto, and",
        "live policy unchanged.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Goal bit keys derived from snapshot: **{len(goal_bits)}**",
        f"- Full vs J156 mismatches: **{j156_mismatches}** / {EXPECTED_TOTAL}",
        f"- Full vs bit row mismatches: **{len(row_mismatches)}** / {EXPECTED_TOTAL}",
        f"- Full vs bit trace mismatches: **{len(trace_mismatches)}** / {EXPECTED_TOTAL}",
        f"- Bit arm probes: **{bit_summary['probe_hits']}** hits, **{bit_summary['probe_misses']}** misses, **{bit_summary['dest_reads']}** external goal destination reads",
        f"- Full arm score: **{full_summary['correct']}** correct, **{full_summary['abstain']}** abstain, **{full_summary['wrong']}** wrong, **{full_summary['wrong_facts']}** wrong facts",
        f"- Bit arm score: **{bit_summary['correct']}** correct, **{bit_summary['abstain']}** abstain, **{bit_summary['wrong']}** wrong, **{bit_summary['wrong_facts']}** wrong facts",
        f"- Inverted controls: **{len(inv_records)}** eligible, **{inv_summary['conflicts_flagged']}** conflicts flagged, **{inv_summary['abstain']}** abstain, **{inv_summary['wrong']}** wrong, **{inv_summary['wrong_facts']}** wrong facts",
        f"- Visuals complete: **{gates['visuals_complete']}**",
        f"- One membership check per probe: **{gates['one_membership_check_per_probe']}**",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "## Disclosures",
        "",
        "- Fixed development suite only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.",
        "- Trusted local store assumed.",
        "- Independent factual destination reads remain enabled for factual support checks.",
        "- Local lookups are unchanged.",
        "- No storage or latency claim is made.",
        "",
    ]
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args(argv)
    report = evaluate(args.data_root)
    print(
        json.dumps(
            {
                "all_pass": report["all_pass"],
                "gates": report["gates"],
                "parity": report["parity"],
                "bit_summary": report["summaries"]["bit"],
                "inverted_summary": report["summaries"]["inverted_control"],
            },
            indent=2,
        )
    )
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
