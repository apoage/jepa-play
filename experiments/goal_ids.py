"""J158-goal-ids: Retain identity without destination spellings in external goal probes.

Compares cold no-reply full J156 isolated reload against two independent seeded
bijective opaque-ID goal adapters (permutations 158 and 159) across all 330 J107
requests, with ordered external probe traces normalized back to names only in
the scorer, plus per-request inverted-membership negative controls on seed 158.

No fixture, request IDs, gold, or scorer input enters the policy. The opaque-ID
adapter holds NO destination spellings, NO raw lookup callable, and NO
ID-to-name lookup.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.goal_ids \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from experiments import compact_store as cs
from experiments import fact_quarantine as fq
from experiments import goal_bits as gb
from experiments import live_role_guard as lrg
from experiments import redirect_impact as ri
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J158-goal-ids"
EXPECTED_TOTAL = 330
JSON_SIZE_LIMIT = 800_000
PERM_SEEDS = (158, 159)
OPAQUE_PREFIX = "gid"

DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J156_PATH = REPO_ROOT / "notes" / "results" / "compact-store.json"
DEFAULT_J157_PATH = REPO_ROOT / "notes" / "results" / "goal-bits.json"
DEFAULT_COHERENT_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "goal-ids.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "goal-ids.md"


def opaque_token(entity_id: int) -> str:
    """Collision-free, nav.key-stable opaque string for an integer entity ID."""
    tok = f"{OPAQUE_PREFIX}{int(entity_id)}"
    assert nav.key(tok) == tok
    return tok


def parse_opaque_token(key: str) -> int | None:
    """Return integer entity ID if `key` is an opaque token, else None."""
    if key.startswith(OPAQUE_PREFIX):
        rest = key[len(OPAQUE_PREFIX) :]
        if rest.isdigit():
            return int(rest)
    return None


def _check_name(name: str) -> None:
    key = nav.key(name)
    if key.startswith(OPAQUE_PREFIX) and key[len(OPAQUE_PREFIX):].isdigit():
        raise ValueError("Reserved goal alias in external name")


def build_opaque_id_map(
    snapshot_payload: Any,
    inverse_map: dict[int, int],
    forward_actions: list[int] | set[int],
    seed: int,
) -> tuple[dict[str, int], dict[tuple[int, int], int], dict[int, str]]:
    """Build bijective opaque IDs from validated snapshot and seeded permutation.

    Returns `(name_to_id, id_goal_map, id_to_name)`.
    `id_to_name` is ONLY for scorer-side trace normalization and must never be
    passed into the adapter or policy.
    """
    raw_store, tombstone_table, _vetoed = cs.validate_snapshot_payload(
        snapshot_payload, inverse_map, forward_actions
    )
    vocab_set: set[str] = set()
    for _act, src_k in raw_store.keys():
        vocab_set.add(nav.key(src_k))
    for dst in raw_store.values():
        vocab_set.add(nav.key(dst))
    for _act, src_k in tombstone_table.keys():
        vocab_set.add(nav.key(src_k))
    for dst, _w in tombstone_table.values():
        if dst is not None:
            vocab_set.add(nav.key(dst))

    for name in vocab_set:
        _check_name(name)
    vocab = sorted(vocab_set)
    perm_ids = list(range(len(vocab)))
    rng = random.Random(int(seed))
    rng.shuffle(perm_ids)

    name_to_id = {name: eid for name, eid in zip(vocab, perm_ids)}
    id_to_name = {eid: name for name, eid in name_to_id.items()}

    id_goal_map: dict[tuple[int, int], int] = {}
    for (act, src_k), dst in raw_store.items():
        id_goal_map[(int(act), name_to_id[nav.key(src_k)])] = name_to_id[nav.key(dst)]

    return name_to_id, id_goal_map, id_to_name


def build_dual_presence_keys(
    tombstone_table: Mapping[tuple[int, str], Any],
    name_to_id: Mapping[str, int],
) -> frozenset[tuple[int, str]]:
    """Independently encode factual table keys as presence for both original name and opaque alias."""
    out: set[tuple[int, str]] = set()
    for act, src_k in tombstone_table.keys():
        a = int(act)
        _check_name(src_k)
        nk = nav.key(src_k)
        out.add((a, nk))
        eid = name_to_id.get(nk)
        if eid is not None:
            out.add((a, opaque_token(eid)))
    return frozenset(out)


def make_inverted_id_goal_map(
    id_goal_map: Mapping[tuple[int, int], int],
    flip_pair: tuple[int, int],
    *,
    sentinel_id: int = 0,
) -> dict[tuple[int, int], int]:
    """Return a copy of `id_goal_map` with membership inverted at a single `(action, src_id)`."""
    act, src_id = int(flip_pair[0]), int(flip_pair[1])
    out = dict(id_goal_map)
    if (act, src_id) in out:
        del out[(act, src_id)]
    else:
        out[(act, src_id)] = int(sentinel_id)
    return out


class OpaqueGoalIdAdapter:
    """Opaque-ID external goal adapter.

    Holds NO destination spellings, NO raw lookup callable, and NO ID-to-name map.
    On hit, returns a collision-free nav.key-stable opaque string, except when the
    returned ID equals the encoded original exemplar ID, in which case it returns
    the normalized input exemplar itself so the real inverse check can compare.
    Never echoes without a matching returned ID. On miss, returns `None`.
    """

    __slots__ = (
        "_id_goal_map",
        "_name_to_id",
        "_exemplar_key",
        "_exemplar_id",
        "trace",
        "hits",
        "misses",
        "opaque_returns",
        "matched_inverse_returns",
        "dest_reads",
    )

    def __init__(
        self,
        id_goal_map: Mapping[tuple[int, int], int],
        name_to_id: Mapping[str, int],
        exemplar: str,
    ) -> None:
        _check_name(exemplar)
        for name in name_to_id:
            _check_name(name)
        self._id_goal_map = dict(id_goal_map)
        self._name_to_id = dict(name_to_id)
        self._exemplar_key = nav.key(exemplar)
        self._exemplar_id = self._name_to_id.get(self._exemplar_key)
        self.trace: list[list[Any]] = []
        self.hits = 0
        self.misses = 0
        self.opaque_returns = 0
        self.matched_inverse_returns = 0
        self.dest_reads = 0

    def reset(self) -> None:
        self.trace = []
        self.hits = 0
        self.misses = 0
        self.opaque_returns = 0
        self.matched_inverse_returns = 0
        self.dest_reads = 0

    def _encode_entity(self, entity_key: str) -> int | None:
        parsed = parse_opaque_token(entity_key)
        if parsed is not None:
            return parsed
        return self._name_to_id.get(entity_key)

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        ent_k = nav.key(entity)
        src_id = self._encode_entity(ent_k)
        dst_id = self._id_goal_map.get((act, src_id)) if src_id is not None else None
        hit = dst_id is not None
        self.trace.append([act, ent_k, hit])
        if not hit:
            self.misses += 1
            return None
        self.hits += 1
        if self._exemplar_id is not None and dst_id == self._exemplar_id:
            self.matched_inverse_returns += 1
            return self._exemplar_key
        self.opaque_returns += 1
        return opaque_token(dst_id)


def normalize_trace(
    trace: list[list[Any]],
    id_to_name: Mapping[int, str],
) -> list[list[Any]]:
    """Scorer-only helper: map opaque tokens in probe trace back to normalized names."""
    for name in id_to_name.values():
        _check_name(name)
    out: list[list[Any]] = []
    for act, key, hit in trace:
        parsed = parse_opaque_token(str(key))
        norm_key = id_to_name[parsed] if parsed is not None and parsed in id_to_name else str(key)
        out.append([int(act), norm_key, bool(hit)])
    return out


def _run_one_id(
    system: Any,
    bundle: dict[str, Any],
    presence_keys: frozenset[tuple[int, str]],
    id_goal_map: Mapping[tuple[int, int], int],
    name_to_id: Mapping[str, int],
    req: dict[str, Any],
    edges: dict[tuple[int, str], str],
    id_to_name: Mapping[int, str],
) -> tuple[dict[str, Any], list[list[Any]], dict[str, int]]:
    adapter = OpaqueGoalIdAdapter(id_goal_map, name_to_id, req["exemplar"])
    ctx = dict(bundle["ctx"])
    ctx["goal_lookup_raw"] = adapter
    res = lrg.run_live_role_guarded_demo(
        system,
        req["source"],
        req["exemplar"],
        ctx,
        presence_keys=presence_keys,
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
        "opaque_returns": int(adapter.opaque_returns),
        "matched_inverse_returns": int(adapter.matched_inverse_returns),
        "dest_reads": int(adapter.dest_reads),
    }
    return compact, normalize_trace(adapter.trace, id_to_name), stats


def _summarize_id(records: list[dict[str, Any]], stats_list: list[dict[str, int]]) -> dict[str, Any]:
    base = gb._summarize(records, stats_list)
    base["opaque_returns"] = sum(int(s["opaque_returns"]) for s in stats_list)
    base["matched_inverse_returns"] = sum(int(s["matched_inverse_returns"]) for s in stats_list)
    return base


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j156_path: Path = DEFAULT_J156_PATH,
    j157_path: Path = DEFAULT_J157_PATH,
    coherent_path: Path = DEFAULT_COHERENT_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j158-iso-") as tmp_str:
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
        h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
            ctx["action_candidates"], inverse_map
        )
        forward_actions = sorted((int(h2l_a), int(h2l_b)))

        snap_payload = json.loads(iso_snap.read_text(encoding="utf-8"))
        _raw_store, tombstone_table, _vetoed = cs.validate_snapshot_payload(
            snap_payload, inverse_map, forward_actions
        )

        reqs = cs._load_external_requests(j107_path)
        edges = gb._load_j102_edges(coherent_path, inverse_map)
        assert len(edges) == 166

        # Arm 1: full J156 isolated reload with ordered trace wrapper.
        full_adapter = gb.TracingRawAdapter(ctx["goal_lookup_raw"])
        full_records: list[dict[str, Any]] = []
        full_traces: list[list[list[Any]]] = []
        full_stats: list[dict[str, int]] = []
        for req in reqs:
            rec, tr, st = gb._run_one(system, iso_bundle, full_adapter, req, edges)
            full_records.append(rec)
            full_traces.append(tr)
            full_stats.append(st)

        # Arms 2 & 3: opaque ID permutations 158 and 159.
        id_arms: dict[int, dict[str, Any]] = {}
        for seed in PERM_SEEDS:
            name_to_id, id_goal_map, id_to_name = build_opaque_id_map(
                snap_payload, inverse_map, forward_actions, seed
            )
            presence_keys = build_dual_presence_keys(tombstone_table, name_to_id)
            recs: list[dict[str, Any]] = []
            trs: list[list[list[Any]]] = []
            sts: list[dict[str, int]] = []
            for req in reqs:
                rec, tr, st = _run_one_id(
                    system, iso_bundle, presence_keys, id_goal_map, name_to_id, req, edges, id_to_name
                )
                recs.append(rec)
                trs.append(tr)
                sts.append(st)
            id_arms[seed] = {
                "name_to_id": name_to_id,
                "id_goal_map": id_goal_map,
                "id_to_name": id_to_name,
                "presence_keys": presence_keys,
                "records": recs,
                "traces": trs,
                "stats": sts,
            }

        # Negative control: invert membership at first actually probed key for seed 158.
        arm158 = id_arms[158]
        inv_records: list[dict[str, Any]] = []
        inv_traces: list[list[list[Any]]] = []
        inv_stats: list[dict[str, int]] = []
        inv_flipped: list[list[Any]] = []
        for req, base_tr in zip(reqs, full_traces):
            if not base_tr:
                continue
            first_act, first_key, first_hit = base_tr[0]
            local_name_to_id = arm158["name_to_id"]
            if first_key in local_name_to_id:
                first_id = local_name_to_id[first_key]
            else:
                first_id = len(local_name_to_id)
                local_name_to_id = dict(local_name_to_id)
                local_name_to_id[first_key] = first_id
            flipped_map = make_inverted_id_goal_map(
                arm158["id_goal_map"], (first_act, first_id)
            )
            rec, tr, st = _run_one_id(
                system,
                iso_bundle,
                arm158["presence_keys"],
                flipped_map,
                local_name_to_id,
                req,
                edges,
                arm158["id_to_name"],
            )
            inv_records.append(rec)
            inv_traces.append(tr)
            inv_stats.append(st)
            inv_flipped.append([int(first_act), str(first_key), bool(first_hit)])

    full_summary = gb._summarize(full_records, full_stats)
    id158_summary = _summarize_id(id_arms[158]["records"], id_arms[158]["stats"])
    id159_summary = _summarize_id(id_arms[159]["records"], id_arms[159]["stats"])
    inv_summary = _summarize_id(inv_records, inv_stats)

    # Compare full vs J157 saved replay.
    j157_data = json.loads(j157_path.read_text(encoding="utf-8"))
    j157_rows = j157_data["records"]["full"]
    j157_mismatches = sum(1 for a, b in zip(full_records, j157_rows) if a != b)

    # Compare both ID arms vs full compact rows and ordered normalized traces.
    row_mismatches_158 = [
        i for i, (a, b) in enumerate(zip(full_records, id_arms[158]["records"])) if a != b
    ]
    trace_mismatches_158 = [
        i for i, (a, b) in enumerate(zip(full_traces, id_arms[158]["traces"])) if a != b
    ]
    row_mismatches_159 = [
        i for i, (a, b) in enumerate(zip(full_records, id_arms[159]["records"])) if a != b
    ]
    trace_mismatches_159 = [
        i for i, (a, b) in enumerate(zip(full_traces, id_arms[159]["traces"])) if a != b
    ]

    one_check_full = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(full_records, full_traces)
    )
    one_check_158 = all(
        r["rr"] == r["mc"] == len(tr)
        for r, tr in zip(id_arms[158]["records"], id_arms[158]["traces"])
    )
    one_check_159 = all(
        r["rr"] == r["mc"] == len(tr)
        for r, tr in zip(id_arms[159]["records"], id_arms[159]["traces"])
    )
    one_check_inv = all(
        r["rr"] == r["mc"] == len(tr) for r, tr in zip(inv_records, inv_traces)
    )

    inv_all_conflict_abstain = (
        len(inv_records) == 292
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
            len(full_records)
            == len(id_arms[158]["records"])
            == len(id_arms[159]["records"])
            == EXPECTED_TOTAL
        ),
        "full_matches_j157": (
            len(full_records) == len(j157_rows) == EXPECTED_TOTAL and j157_mismatches == 0
        ),
        "id158_row_parity": len(row_mismatches_158) == 0,
        "id158_trace_parity": len(trace_mismatches_158) == 0,
        "id159_row_parity": len(row_mismatches_159) == 0,
        "id159_trace_parity": len(trace_mismatches_159) == 0,
        "positive_opaque_and_matched_inverse": (
            id158_summary["opaque_returns"] > 0
            and id158_summary["matched_inverse_returns"] > 0
            and id159_summary["opaque_returns"] > 0
            and id159_summary["matched_inverse_returns"] > 0
        ),
        "zero_wrong_answers_and_facts": (
            full_summary["wrong"] == 0
            and full_summary["wrong_facts"] == 0
            and id158_summary["wrong"] == 0
            and id158_summary["wrong_facts"] == 0
            and id159_summary["wrong"] == 0
            and id159_summary["wrong_facts"] == 0
            and inv_summary["wrong"] == 0
            and inv_summary["wrong_facts"] == 0
        ),
        "visuals_complete": (
            full_summary["visuals_ok"]
            and id158_summary["visuals_ok"]
            and id159_summary["visuals_ok"]
            and inv_summary["visuals_ok"]
        ),
        "one_membership_check_per_probe": (
            one_check_full and one_check_158 and one_check_159 and one_check_inv
        ),
        "inverted_controls_conflict_and_abstain": inv_all_conflict_abstain,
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
    id158_traces_interned = [_intern(t) for t in id_arms[158]["traces"]]
    id159_traces_interned = [_intern(t) for t in id_arms[159]["traces"]]
    inv_traces_interned = [_intern(t) for t in inv_traces]
    inv_flipped_interned = _intern(inv_flipped)

    report = {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "perm_seeds": list(PERM_SEEDS),
            "opaque_prefix": OPAQUE_PREFIX,
            "query_mode": "cold_no_reply",
            "n_vocab": len(id_arms[158]["name_to_id"]),
            "n_goal_map_keys": len(id_arms[158]["id_goal_map"]),
            "n_dual_presence_keys": len(id_arms[158]["presence_keys"]),
            "snapshot_bytes": snap_meta["bytes"],
            "snapshot_sha256": snap_meta["sha256"],
        },
        "return_counts": {
            key: [[st["opaque_returns"], st["matched_inverse_returns"]] for st in stats]
            for key, stats in (("id_158", id_arms[158]["stats"]), ("id_159", id_arms[159]["stats"]),
                               ("inverted_control", inv_stats))
        },
        "summaries": {
            "full": full_summary,
            "id_158": id158_summary,
            "id_159": id159_summary,
            "inverted_control": inv_summary,
        },
        "parity": {
            "j157_mismatches": j157_mismatches,
            "full_vs_id158_row_mismatches": len(row_mismatches_158),
            "full_vs_id158_trace_mismatches": len(trace_mismatches_158),
            "full_vs_id159_row_mismatches": len(row_mismatches_159),
            "full_vs_id159_trace_mismatches": len(trace_mismatches_159),
            "n_inverted_eligible": len(inv_records),
        },
        "gates": gates,
        "all_pass": all_pass,
        "probe_vocab": probe_vocab,
        "records": {
            "full": full_records,
            "id158_overrides": [
                {"index": i, "row": id_arms[158]["records"][i]} for i in row_mismatches_158
            ],
            "id159_overrides": [
                {"index": i, "row": id_arms[159]["records"][i]} for i in row_mismatches_159
            ],
            "inverted_control": inv_records,
        },
        "traces": {
            "full": full_traces_interned,
            "id158_overrides": [
                {"index": i, "trace": id158_traces_interned[i]} for i in trace_mismatches_158
            ],
            "id159_overrides": [
                {"index": i, "trace": id159_traces_interned[i]} for i in trace_mismatches_159
            ],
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
        "Tests whether opaque integer identity (without destination spellings in the",
        "external goal adapter) suffices to match full J156 live behavior under the",
        "unchanged live policy, factual table, veto, and J139 guard.",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Vocabulary size: **{len(id_arms[158]['name_to_id'])}**",
        f"- Goal map keys: **{len(id_arms[158]['id_goal_map'])}**",
        f"- Dual presence keys: **{len(id_arms[158]['presence_keys'])}**",
        f"- Full vs J157 mismatches: **{j157_mismatches}** / {EXPECTED_TOTAL}",
        f"- Full vs ID-158 row/trace mismatches: **{len(row_mismatches_158)}** / **{len(trace_mismatches_158)}**",
        f"- Full vs ID-159 row/trace mismatches: **{len(row_mismatches_159)}** / **{len(trace_mismatches_159)}**",
        f"- ID-158 returns: **{id158_summary['opaque_returns']}** opaque, **{id158_summary['matched_inverse_returns']}** matched inverse, **{id158_summary['misses']}** misses" if "misses" in id158_summary else f"- ID-158 returns: **{id158_summary['opaque_returns']}** opaque, **{id158_summary['matched_inverse_returns']}** matched inverse, **{id158_summary['probe_misses']}** misses",
        f"- ID-159 returns: **{id159_summary['opaque_returns']}** opaque, **{id159_summary['matched_inverse_returns']}** matched inverse, **{id159_summary['probe_misses']}** misses",
        f"- Full arm score: **{full_summary['correct']}** correct, **{full_summary['abstain']}** abstain, **{full_summary['wrong']}** wrong, **{full_summary['wrong_facts']}** wrong facts",
        f"- ID-158 arm score: **{id158_summary['correct']}** correct, **{id158_summary['abstain']}** abstain, **{id158_summary['wrong']}** wrong, **{id158_summary['wrong_facts']}** wrong facts",
        f"- ID-159 arm score: **{id159_summary['correct']}** correct, **{id159_summary['abstain']}** abstain, **{id159_summary['wrong']}** wrong, **{id159_summary['wrong_facts']}** wrong facts",
        f"- Inverted controls (seed 158): **{len(inv_records)}** eligible, **{inv_summary['conflicts_flagged']}** conflicts flagged, **{inv_summary['abstain']}** abstain, **{inv_summary['wrong']}** wrong, **{inv_summary['wrong_facts']}** wrong facts",
        f"- Visuals complete: **{gates['visuals_complete']}**",
        f"- One membership check per probe: **{gates['one_membership_check_per_probe']}**",
        f"- JSON report size: **{len(raw_report.encode('utf-8'))}** bytes (limit {JSON_SIZE_LIMIT})",
        "",
        "## Disclosures",
        "",
        "- Fixed development suite only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.",
        "- Trusted local store assumed. External names matching gid followed by digits are reserved and rejected.",
        "- Source vocabulary and factual names remain in the live policy and factual table.",
        "- Local lookups are unchanged.",
        "- No compression or latency claim is made.",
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
                "id_158_summary": report["summaries"]["id_158"],
                "id_159_summary": report["summaries"]["id_159"],
                "inverted_summary": report["summaries"]["inverted_control"],
            },
            indent=2,
        )
    )
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
