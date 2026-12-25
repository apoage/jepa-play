"""J156-compact-store: Detach connected inference from build-time embedding files.

Compiles a deterministic, versioned, plain-JSON evidence snapshot from the
verified J155/J152/J146/J148 pipeline and recreates the full connected runtime
from ONLY J91 ``navigator.npz`` and that snapshot.

No vectors, labels, per-query records, gold, teacher, atlas, or results are
stored in the snapshot or read by the isolated loader. Trusted local snapshot
only (no pickle).

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \\
    compile --data-root .data --snapshot /tmp/j156-snapshot.json
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \\
    query Kabul Albanian --data-root .data --snapshot .data/j156-snapshot.json [--plain]
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \\
    evaluate --data-root .data
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, TextIO

import numpy as np

from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import example_menu as em
from experiments import goal_presence as gp
from experiments import latent_inverse as li
from experiments import live_role_guard as lrg
from experiments import middle_stream as ms
from experiments import offline_bundle as ob
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J156-compact-store"
SNAPSHOT_SCHEMA = "j156-compact-store-v1"
SNAPSHOT_MAX_BYTES = 16_384
JSON_SIZE_LIMIT = 500_000
EXPECTED_KEYS = 166
EXPECTED_TOTAL = 330
EXPECTED_CORRECT = 130
EXPECTED_ABSTAIN = 200

DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J148_PATH = REPO_ROOT / "notes" / "results" / "fact-quarantine.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "compact-store.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "compact-store.md"

_ALLOWED_TOP_KEYS = frozenset({"schema", "entries", "vetoed_dest_keys"})


def _no_reply(_prompt: str) -> str:
    """Connected mode never asks for or accepts interactive clarification."""
    return ""


def _make_raw_lookup(raw_store: dict[tuple[int, str], str]) -> Callable[[int, str], str | None]:
    def _lookup(action: int, entity: str) -> str | None:
        return raw_store.get((int(action), nav.key(entity)))

    return _lookup


def _serialize_snapshot(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def build_snapshot_payload(
    raw_store: dict[tuple[int, str], str],
    tombstone_table: dict[tuple[int, str], tuple[str | None, bool]],
    vetoed_dest_keys: frozenset[str] | set[str],
    inverse_map: dict[int, int],
    forward_actions: list[int] | set[int],
) -> dict[str, Any]:
    """Build deterministic plain-JSON snapshot payload from compiled runtime state."""
    if raw_store.keys() != tombstone_table.keys():
        raise ValueError("raw_store and tombstone_table keys differ")

    entries: list[list[Any]] = []
    for (act, src_k), dst_sp in sorted(raw_store.items(), key=lambda item: (int(item[0][0]), str(item[0][1]))):
        act_i = int(act)
        src_s = str(src_k)
        dst_s = str(dst_sp)
        if nav.key(src_s) != src_s:
            raise ValueError(f"Non-normalized source key: {src_s!r}")
        fact_val, withheld = tombstone_table[(act_i, src_s)]
        if withheld:
            if fact_val is not None:
                raise ValueError(f"Withheld entry {(act_i, src_s)} has non-None value {fact_val!r}")
        else:
            if fact_val != dst_s:
                raise ValueError(
                    f"Live entry {(act_i, src_s)} value mismatch: raw={dst_s!r} fact={fact_val!r}"
                )
        entries.append([act_i, src_s, dst_s, bool(withheld)])

    veto_list = sorted({nav.key(str(k)) for k in vetoed_dest_keys})
    payload = {
        "schema": SNAPSHOT_SCHEMA,
        "entries": entries,
        "vetoed_dest_keys": veto_list,
    }
    # Self-validate before returning.
    validate_snapshot_payload(payload, inverse_map, forward_actions)
    return payload


def validate_snapshot_payload(
    payload: Any,
    inverse_map: dict[int, int],
    forward_actions: list[int] | set[int],
) -> tuple[
    dict[tuple[int, str], str],
    dict[tuple[int, str], tuple[str | None, bool]],
    frozenset[str],
]:
    """Validate schema, unique normalized keys, reciprocal consistency, and withholding."""
    if not isinstance(payload, dict):
        raise ValueError("Snapshot root must be a JSON object")
    extra_keys = set(payload.keys()) - _ALLOWED_TOP_KEYS
    missing_keys = _ALLOWED_TOP_KEYS - set(payload.keys())
    if extra_keys or missing_keys:
        raise ValueError(
            f"Snapshot keys mismatch: missing={sorted(missing_keys)} extra={sorted(extra_keys)}"
        )
    if payload["schema"] != SNAPSHOT_SCHEMA:
        raise ValueError(f"Unsupported snapshot schema: {payload['schema']!r}")

    raw_entries = payload["entries"]
    raw_veto = payload["vetoed_dest_keys"]
    if not isinstance(raw_entries, list):
        raise ValueError("Snapshot 'entries' must be a list")
    if not isinstance(raw_veto, list):
        raise ValueError("Snapshot 'vetoed_dest_keys' must be a list")

    veto_set: set[str] = set()
    for item in raw_veto:
        if not isinstance(item, str) or not item:
            raise ValueError(f"Invalid veto key: {item!r}")
        nk = nav.key(item)
        if nk != item:
            raise ValueError(f"Non-normalized veto key: {item!r}")
        if nk in veto_set:
            raise ValueError(f"Duplicate veto key: {item!r}")
        veto_set.add(nk)

    raw_store: dict[tuple[int, str], str] = {}
    tombstone_table: dict[tuple[int, str], tuple[str | None, bool]] = {}
    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, list) or len(entry) != 4:
            raise ValueError(f"Malformed entry at index {idx}: expected 4-element list")
        act, src_k, dst_sp, withheld = entry
        if isinstance(act, bool) or not isinstance(act, int):
            raise ValueError(f"Invalid action at index {idx}: {act!r}")
        if act not in inverse_map:
            raise ValueError(f"Unknown action {act} at index {idx}")
        if not isinstance(src_k, str) or not src_k:
            raise ValueError(f"Invalid source key at index {idx}: {src_k!r}")
        if nav.key(src_k) != src_k:
            raise ValueError(f"Non-normalized source key at index {idx}: {src_k!r}")
        if not isinstance(dst_sp, str) or not dst_sp:
            raise ValueError(f"Invalid destination spelling at index {idx}: {dst_sp!r}")
        if not isinstance(withheld, bool):
            raise ValueError(f"Invalid withheld flag at index {idx}: {withheld!r}")
        key = (act, src_k)
        if key in raw_store:
            raise ValueError(f"Duplicate normalized entry key: {key!r}")
        raw_store[key] = dst_sp
        tombstone_table[key] = (None, True) if withheld else (dst_sp, False)

    # Reciprocal consistency check against navigator inverse_map.
    for (act, src_k), dst_sp in raw_store.items():
        inv_a = int(inverse_map[act])
        dst_k = nav.key(dst_sp)
        rev_key = (inv_a, dst_k)
        if rev_key not in raw_store:
            raise ValueError(
                f"Missing reciprocal entry for {(act, src_k)} -> {dst_sp!r}: expected {rev_key!r}"
            )
        rev_dst_k = nav.key(raw_store[rev_key])
        if rev_dst_k != src_k:
            raise ValueError(
                f"Inconsistent reciprocal entry for {(act, src_k)} -> {dst_sp!r}: "
                f"{rev_key!r} -> {raw_store[rev_key]!r}"
            )

    # Withholding consistency: vetoed forward links must be withheld in both directions.
    fwd_set = {int(a) for a in forward_actions}
    for (act, src_k), dst_sp in raw_store.items():
        if act not in fwd_set:
            continue
        dst_k = nav.key(dst_sp)
        if dst_k in veto_set:
            inv_a = int(inverse_map[act])
            fwd_key = (act, src_k)
            rev_key = (inv_a, dst_k)
            if tombstone_table[fwd_key] != (None, True):
                raise ValueError(f"Vetoed forward entry not withheld: {fwd_key!r}")
            if tombstone_table[rev_key] != (None, True):
                raise ValueError(f"Vetoed reciprocal entry not withheld: {rev_key!r}")

        elif tombstone_table[act, src_k][1] != tombstone_table[inverse_map[act], dst_k][1]:
            raise ValueError("Asymmetric withholding")
    if not veto_set <= {nav.key(dst) for (a, _), dst in raw_store.items() if a in fwd_set}:
        raise ValueError("Unknown veto destination")
    return raw_store, tombstone_table, frozenset(veto_set)


def compile_snapshot(data_root: Path, snapshot_path: Path) -> dict[str, Any]:
    """Compile deterministic J156 snapshot via J155 build pipeline from local files."""
    from experiments import guarded_demo as gd

    _, bundle = gd.load_guarded_context(data_root)
    ctx = bundle["ctx"]
    inverse_map = ctx["inverse_map"]
    actions = tc.identify_hub_and_leaf_actions(ctx["action_candidates"], inverse_map)
    forward_actions = sorted(map(int, actions[:2]))
    table = ctx["tombstone_table"]
    raw = {key: ctx["goal_lookup_raw"](*key) for key in table}
    payload = build_snapshot_payload(raw, table, bundle["vetoed_dest_keys"], inverse_map, forward_actions)
    validate_snapshot_payload(payload, inverse_map, forward_actions)
    raw_bytes = _serialize_snapshot(payload)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_bytes(raw_bytes)
    return {
        "schema": SNAPSHOT_SCHEMA,
        "bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "n_keys": len(payload["entries"]),
        "n_withheld": sum(1 for e in payload["entries"] if e[3]),
        "n_vetoed_dest_keys": len(payload["vetoed_dest_keys"]),
    }


def load_isolated_bundle(data_root: Path, snapshot_path: Path) -> tuple[Any, dict[str, Any]]:
    """Recreate J155 guarded runtime from ONLY J91 navigator.npz and snapshot JSON.

    Never reads checked-evidence.json, static vectors, teacher, atlas, or results.
    """
    root = data_root.resolve()
    bundle = ob.load_bundle(root / "j91" / "navigator.npz")
    system = bundle.system

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state
    n_states = int(codes.shape[0])
    n_actions = int(maps.shape[0])

    action_candidates, _ = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _ = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    forward_actions = sorted((int(h2l_a), int(h2l_b)))

    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    raw_store, tombstone_table, vetoed_dest_keys = validate_snapshot_payload(
        payload, inverse_map, forward_actions
    )
    presence_keys = gp.live_presence_keys(tombstone_table)

    suffix_index, _ = so.build_local_suffix_index(system, missing_state)
    local_reps, _ = em.build_local_goal_representatives(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=bm.DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)

    mid_guard = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)
    ans_guard = _make_answer_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)
    missing_code = np.asarray(system.navigator.codes[missing_state], dtype=np.float32)

    ctx = {
        "tombstone_table": tombstone_table,
        "goal_lookup_raw": _make_raw_lookup(raw_store),
        "local_goal_lookup_raw": system.local_familiar.lookup,
        "local_reps": local_reps,
        "inverse_map": inverse_map,
        "base_plans_by_goal": base_plans_by_goal,
        "action_candidates": action_candidates,
        "suffix_index": suffix_index,
        "basis": basis,
        "n_actions": n_actions,
        "mid_guard": mid_guard,
        "ans_guard": ans_guard,
        "missing_code": missing_code,
        "depth": bm.DEPTH,
    }
    return system, {
        "ctx": ctx,
        "presence_keys": presence_keys,
        "vetoed_dest_keys": vetoed_dest_keys,
    }


def _make_answer_guard(
    base_plans_by_goal: Any,
    inverse_map: dict[int, int],
    action_candidates: Any,
    n_actions: int,
) -> Any:
    from experiments import answer_stream as a126

    return a126.make_answer_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)


def _load_external_requests(j107_path: Path) -> list[dict[str, Any]]:
    data = json.loads(j107_path.read_text(encoding="utf-8"))
    schema = data["case_schema"]
    idx = {name: i for i, name in enumerate(schema)}
    reqs: list[dict[str, Any]] = []
    for row in data["cases"]["primary_empty"]:
        reqs.append(
            {
                "qid": int(row[idx["qid"]]),
                "source": str(row[idx["source"]]),
                "exemplar": str(row[idx["exemplar"]]),
                "expected": str(row[idx["expected"]]),
            }
        )
    return reqs


def _run_requests(
    system: Any,
    bundle: dict[str, Any],
    reqs: list[dict[str, Any]],
    edges: dict[tuple[int, str], str],
) -> list[dict[str, Any]]:
    from experiments import fact_quarantine as fq

    rows = []
    for req in reqs:
        result = fq._run_case(
            system, req["source"], req["exemplar"], bundle["ctx"],
            bundle["presence_keys"], bundle["vetoed_dest_keys"],
            req["expected"], edges, id_key="qid", case_id=req["qid"],
        )
        rows.append(fq._compact_case(result, id_key="qid"))
    return rows


def _isolated_replay(root, snapshot, reqs, edges):
    """Observe Python file reads during the single-process evaluation only."""
    from unittest.mock import patch

    seen = set()
    original = io.open

    def observe(path, *args, **kwargs):
        if not isinstance(path, int):
            file = Path(path).resolve()
            if file.name == "entry_points.txt" and file.parent.name.endswith(".dist-info"):
                return original(path, *args, **kwargs)
            if file.name != f"python{sys.version_info.major}{sys.version_info.minor}.zip":
                seen.add(file)
        return original(path, *args, **kwargs)

    with patch("builtins.open", observe), patch("io.open", observe):
        system, bundle = load_isolated_bundle(root, snapshot)
        rows = _run_requests(system, bundle, reqs, edges)
    return bundle, rows, seen == {snapshot.resolve(), (root / "j91/navigator.npz").resolve()}


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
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
        "visuals_ok": all(bool(r["vo"]) for r in records),
    }


def evaluate(
    data_root: Path,
    *,
    j107_path: Path = DEFAULT_J107_PATH,
    j148_path: Path = DEFAULT_J148_PATH,
    json_out: Path = DEFAULT_JSON_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    from experiments import guarded_demo as gd

    root = data_root.resolve()
    with tempfile.TemporaryDirectory(prefix="j156-iso-") as tmp_str:
        tmp_dir = Path(tmp_str)
        snap1 = tmp_dir / "snap1.json"
        snap2 = tmp_dir / "snap2.json"
        meta1 = compile_snapshot(root, snap1)
        meta2 = compile_snapshot(root, snap2)
        bytes1 = snap1.read_bytes()
        bytes2 = snap2.read_bytes()
        deterministic = bytes1 == bytes2
        size_ok = len(bytes1) <= SNAPSHOT_MAX_BYTES

        iso_root = tmp_dir / "iso_root"
        (iso_root / "j91").mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "j91" / "navigator.npz", iso_root / "j91" / "navigator.npz")
        iso_snap = iso_root / "snapshot.json"
        shutil.copy2(snap1, iso_snap)

        # Full J155 bundle
        full_sys, full_bundle = gd.load_guarded_context(root)
        # Isolated J156 bundle (only J91 navigator.npz + snapshot.json exist in iso_root)
        reqs = _load_external_requests(j107_path)
        edges = {}
        inverse = full_bundle["ctx"]["inverse_map"]
        for link in json.loads((DEFAULT_J148_PATH.parent / "coherent-store.json").read_text())["clean_links"]:
            act = link["action"]
            src, dst = map(nav.key, link["pair"])
            edges[act, src] = dst
            edges[inverse[act], dst] = src
        assert len(edges) == 166
        iso_bundle, iso_records, isolated_reads = _isolated_replay(iso_root, iso_snap, reqs, edges)

        # Independent structural parity checks.
        full_tt = full_bundle["ctx"]["tombstone_table"]
        iso_tt = iso_bundle["ctx"]["tombstone_table"]
        tombstone_parity = full_tt == iso_tt
        presence_parity = set(full_bundle["presence_keys"]) == set(iso_bundle["presence_keys"])
        veto_parity = set(full_bundle["vetoed_dest_keys"]) == set(iso_bundle["vetoed_dest_keys"])
        raw_lookup_parity = all(
            full_bundle["ctx"]["goal_lookup_raw"](act, ek)
            == iso_bundle["ctx"]["goal_lookup_raw"](act, ek)
            for act, ek in full_tt.keys()
        )
        n_keys = len(iso_tt)
        structural_parity = (
            tombstone_parity and presence_parity and veto_parity and raw_lookup_parity
        )

        # Run all 330 J107 requests on both arms.
        full_records = _run_requests(full_sys, full_bundle, reqs, edges)

        full_summary = _summarize(full_records)
        iso_summary = _summarize(iso_records)

        record_mismatches = [
            i for i, (a, b) in enumerate(zip(full_records, iso_records)) if a != b
        ]
        full_reload_parity = (len(full_records) == len(iso_records) == EXPECTED_TOTAL) and (
            len(record_mismatches) == 0
        )

        # Independent replay parity vs J148 compact rows.
        j148_data = json.loads(j148_path.read_text(encoding="utf-8"))
        j148_rows = j148_data["records"]["j146_j143_clean"]
        j148_compare_fields = (
            "qid", "out", "ans", "exp", "rsn", "v", "cb", "cf", "rc", "rr", "mc", "wf", "nf", "vo", "txt", "tk"
        )
        j148_mismatches = 0
        for rec, ref in zip(iso_records, j148_rows):
            if any(rec[f] != ref[f] for f in j148_compare_fields):
                j148_mismatches += 1
        j148_replay_parity = (len(iso_records) == len(j148_rows) == EXPECTED_TOTAL) and (
            j148_mismatches == 0
        )

    gates = {
        "snapshot_size_ok": size_ok,
        "deterministic_across_two_builds": deterministic,
        "expected_166_keys": n_keys == EXPECTED_KEYS,
        "structural_parity": structural_parity,
        "full_reload_record_parity": full_reload_parity,
        "j148_replay_parity": j148_replay_parity,
        "score_130_correct_200_abstain_0_wrong": (
            iso_summary["correct"] == EXPECTED_CORRECT
            and iso_summary["abstain"] == EXPECTED_ABSTAIN
            and iso_summary["wrong"] == 0
            and iso_summary["wrong_facts"] == 0
        ),
        "visuals_complete": iso_summary["visuals_ok"] and full_summary["visuals_ok"],
        "no_query_time_evidence_or_vector_reads": isolated_reads,
    }
    all_pass = all(gates.values())

    # Store clean isolated records + sparse full overrides (always tiny).
    sparse_full_overrides = [
        {"index": i, "full": full_records[i]} for i in record_mismatches
    ]
    report = {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "snapshot_schema": SNAPSHOT_SCHEMA,
            "snapshot_max_bytes": SNAPSHOT_MAX_BYTES,
            "isolated_root_contents": ["j91/navigator.npz", "snapshot.json"],
            "query_mode": "cold_no_reply",
        },
        "snapshot_meta": {
            "bytes": meta1["bytes"],
            "sha256": meta1["sha256"],
            "sha256_build2": meta2["sha256"],
            "deterministic": deterministic,
            "n_keys": meta1["n_keys"],
            "n_withheld": meta1["n_withheld"],
            "n_vetoed_dest_keys": meta1["n_vetoed_dest_keys"],
        },
        "structural_parity": {
            "n_keys": n_keys,
            "raw_lookup_parity": raw_lookup_parity,
            "tombstone_parity": tombstone_parity,
            "presence_parity": presence_parity,
            "veto_parity": veto_parity,
        },
        "summaries": {
            "full": full_summary,
            "isolated": iso_summary,
        },
        "parity": {
            "full_vs_isolated_mismatches": len(record_mismatches),
            "j148_mismatches": j148_mismatches,
        },
        "gates": gates,
        "all_pass": all_pass,
        "isolated_records": iso_records,
        "sparse_full_overrides": sparse_full_overrides,
    }

    raw_report = json.dumps(report, indent=2, ensure_ascii=True)
    if len(raw_report.encode("utf-8")) > JSON_SIZE_LIMIT:
        raise RuntimeError(f"Results JSON exceeds {JSON_SIZE_LIMIT} bytes")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(raw_report + "\n", encoding="utf-8")

    md_lines = [
        f"# {EXPERIMENT}",
        "",
        "Detaches J155 connected inference from build-time embedding and evidence files using a",
        f"deterministic, versioned plain-JSON snapshot (`{SNAPSHOT_SCHEMA}`).",
        "",
        "## Prerequisites",
        "",
        "- Python environment with JAX (CPU), numpy, and repo dependencies.",
        "- Compile: `.data/j91/navigator.npz`, `.data/checked-evidence.json`, and static name vectors.",
        "- Isolated query: ONLY `j91/navigator.npz` and the compiled `snapshot.json`.",
        "",
        "## CLI",
        "",
        "```bash",
        "JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \\",
        "  compile --data-root .data --snapshot .data/j156-snapshot.json",
        "JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \\",
        "  query Kabul Albanian --data-root .data --snapshot .data/j156-snapshot.json --plain",
        "JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \\",
        "  evaluate --data-root .data",
        "```",
        "",
        "## Results",
        "",
        f"- Result: **{'PASS' if all_pass else 'FAIL'}**",
        f"- Snapshot size: **{meta1['bytes']}** bytes (limit {SNAPSHOT_MAX_BYTES})",
        f"- Snapshot SHA-256: `{meta1['sha256']}` (deterministic: {deterministic})",
        f"- Keys: **{n_keys}** (withheld: {meta1['n_withheld']}, vetoed dest keys: {meta1['n_vetoed_dest_keys']})",
        f"- Structural parity: raw={raw_lookup_parity}, tombstones={tombstone_parity}, presence={presence_parity}, veto={veto_parity}",
        f"- Full vs isolated mismatches: **{len(record_mismatches)}** / {EXPECTED_TOTAL}",
        f"- J148 replay mismatches: **{j148_mismatches}** / {EXPECTED_TOTAL}",
        f"- Isolated score: **{iso_summary['correct']}** correct, **{iso_summary['abstain']}** abstain, **{iso_summary['wrong']}** wrong, **{iso_summary['wrong_facts']}** wrong facts",
        f"- Visuals complete: **{gates['visuals_complete']}**",
        "",
        "## Trust limits & disclosures",
        "",
        "- Use a trusted local snapshot. Withheld values remain in plain JSON.",
        "- Evaluation observes Python open and io.open calls during isolated load and replay. It does not trace native file access.",
        "- Snapshot contains raw goal entries, withheld flags, and vetoed destination keys only (no vectors, labels, per-query records, gold, teacher, atlas, or results).",
        "- Fixed development store only (J91 seeds 23/25/31, shuffle 96); no tuning, no training, no network access.",
        "",
    ]
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_compile = sub.add_parser("compile", help="Compile deterministic plain-JSON snapshot")
    p_compile.add_argument("--data-root", type=Path, default=Path(".data"))
    p_compile.add_argument("--snapshot", type=Path, required=True)

    p_query = sub.add_parser("query", help="Run cold no-reply connected query from isolated snapshot")
    p_query.add_argument("source", help="Source entity spelling")
    p_query.add_argument("exemplar", help="Exemplar entity spelling")
    p_query.add_argument("--data-root", type=Path, default=Path(".data"))
    p_query.add_argument("--snapshot", type=Path, required=True)
    p_query.add_argument("--plain", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Compare full J155 vs isolated J156 reload on 330 J107 requests")
    p_eval.add_argument("--data-root", type=Path, default=Path(".data"))

    args = parser.parse_args(argv)
    if args.cmd == "compile":
        meta = compile_snapshot(args.data_root, args.snapshot)
        print(json.dumps(meta, indent=2))
        return 0
    if args.cmd == "query":
        system, bundle = load_isolated_bundle(args.data_root, args.snapshot)
        lrg.run_live_role_guarded_demo(
            system,
            args.source,
            args.exemplar,
            bundle["ctx"],
            presence_keys=bundle["presence_keys"],
            vetoed_dest_keys=bundle["vetoed_dest_keys"],
            input_fn=_no_reply,
            plain=args.plain,
            out=sys.stdout,
        )
        return 0
    if args.cmd == "evaluate":
        report = evaluate(args.data_root)
        print(json.dumps(
            {
                "all_pass": report["all_pass"],
                "snapshot_bytes": report["snapshot_meta"]["bytes"],
                "gates": report["gates"],
                "parity": report["parity"],
                "isolated_summary": report["summaries"]["isolated"],
            },
            indent=2,
        ))
        return 0 if report["all_pass"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
