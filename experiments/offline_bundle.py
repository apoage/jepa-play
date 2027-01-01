"""Offline bundle: save, load, and stream the J90 guarded navigator without refitting (J91).

Saves a versioned, non-pickle NPZ bundle containing only local weights (including
the 8192-byte J89/J90 hub->leaf sign-agreement maps), sorted decoder vocabulary,
missing state ID, and config. On load, validates schema/dimensions/finiteness,
recomputes decoder vectors from the vocabulary, infers opaque action topology
and inverses from the saved latent maps, and runs J90 sign guard + J87 estimator
+ J25 query_live with asynchronous visual streaming.

No raw training rows, labels, fact tables, clean signatures, role permutation,
or per-word states are stored in the bundle.

Usage:
  Build a bundle:
    orch-res run gpu -- .venv/bin/python -m experiments.offline_bundle --build /tmp/bundle.npz
  Run a single demo from a saved bundle:
    python -m experiments.offline_bundle --load /tmp/bundle.npz --demo Paris German --output-dir /tmp/tiles
  Run default benchmark (single fit, temp bundle, fresh CPU subprocess):
    orch-res run gpu -- .venv/bin/python -m experiments.offline_bundle
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

from experiments import defer_check as dc
from experiments import hub_leaf_check as hlc
from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_gap as lg
from experiments import sign_agreement as sa
from experiments import state_probes as sp
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play.response import DecisionStream
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = hlc.SEED
VISUAL_SEED = hlc.VISUAL_SEED
DEPTH = hlc.DEPTH
PAIRS_6 = hlc.PAIRS_6
DEFAULT_TOL = hlc.DEFAULT_TOL
HUB_WIDTH = hlc.HUB_WIDTH
LEAF_WIDTH = hlc.LEAF_WIDTH
AUX_RIDGE = hlc.AUX_RIDGE

SCHEMA_VERSION = 1
MAX_BUNDLE_BYTES = int(1.2 * 1024 * 1024)  # 1.2 MiB = 1,258,291 bytes
REQUIRED_KEYS = frozenset({
    "schema_version",
    "nav_codes",
    "nav_maps",
    "missing_state",
    "local_weights",
    "local_threshold",
    "local_words",
    "aux_actions",
    "aux_map_0",
    "aux_map_1",
    "visual_seed",
    "tile_size",
    "depth",
    "tol",
    "hub_width",
    "leaf_width",
})

OUT_JSON_PATH = ROOT / "notes/results/offline-bundle.json"
OUT_MD_PATH = ROOT / "notes/results/offline-bundle.md"


@dataclass(frozen=True)
class LoadedBundle:
    system: le.LiveSystem
    guard: sa.SignAgreementGuardLookup
    inverse_map: dict[int, int | None]
    action_candidates: dict[int, frozenset[int]]
    topology: tuple[int, int, int, int]
    aux_bytes: int
    depth: int
    config: dict[str, Any]


def save_bundle(
    path: Path,
    system: le.LiveSystem,
    aux_maps: dict[int, np.ndarray],
    *,
    visual_seed: int = VISUAL_SEED,
    tile_size: int = le.TILE_SIZE,
    depth: int = DEPTH,
    tol: float = DEFAULT_TOL,
    hub_width: int = HUB_WIDTH,
    leaf_width: int = LEAF_WIDTH,
) -> dict[str, int]:
    """Save local weights, sorted decoder vocabulary, and config to a non-pickle NPZ."""
    sorted_words = sorted(str(w) for w in system.local_familiar.words)
    if len(sorted_words) != len(set(sorted_words)):
        raise ValueError("Decoder vocabulary contains duplicate words")
    if list(system.local_familiar.words) != sorted_words:
        raise ValueError("Local familiar vocabulary must be sorted before saving")

    aux_actions = sorted(int(k) for k in aux_maps.keys())
    if len(aux_actions) != 2:
        raise ValueError(f"Expected exactly 2 aux maps, got {len(aux_actions)}")

    nav_codes = np.asarray(system.navigator.codes, dtype=np.float32)
    nav_maps = np.asarray(system.navigator.maps, dtype=np.float32)
    local_weights = np.asarray(system.local_familiar.weights, dtype=np.float32)
    aux_0 = np.asarray(aux_maps[aux_actions[0]], dtype=np.float32)
    aux_1 = np.asarray(aux_maps[aux_actions[1]], dtype=np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.asarray(SCHEMA_VERSION, dtype=np.int32),
        nav_codes=nav_codes,
        nav_maps=nav_maps,
        missing_state=np.asarray(int(system.missing_state), dtype=np.int32),
        local_weights=local_weights,
        local_threshold=np.asarray(float(system.local_familiar.threshold), dtype=np.float32),
        local_words=np.asarray(sorted_words, dtype=str),
        aux_actions=np.asarray(aux_actions, dtype=np.int32),
        aux_map_0=aux_0,
        aux_map_1=aux_1,
        visual_seed=np.asarray(int(visual_seed), dtype=np.int32),
        tile_size=np.asarray(int(tile_size), dtype=np.int32),
        depth=np.asarray(int(depth), dtype=np.int32),
        tol=np.asarray(float(tol), dtype=np.float32),
        hub_width=np.asarray(int(hub_width), dtype=np.int32),
        leaf_width=np.asarray(int(leaf_width), dtype=np.int32),
    )

    return {
        "bundle_file_bytes": int(path.stat().st_size),
        "nav_codes_bytes": int(nav_codes.nbytes),
        "nav_maps_bytes": int(nav_maps.nbytes),
        "local_weights_bytes": int(local_weights.nbytes),
        "aux_maps_bytes": int(aux_0.nbytes + aux_1.nbytes),
        "vocab_count": len(sorted_words),
    }


def _require_scalar_int(data: Any, key: str) -> int:
    arr = np.asarray(data[key])
    if arr.shape != () or arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"{key} must be a scalar integer, got shape={arr.shape} dtype={arr.dtype}")
    return int(arr.item())


def _require_scalar_float(data: Any, key: str) -> float:
    arr = np.asarray(data[key])
    if arr.shape != () or arr.dtype.kind != "f":
        raise ValueError(f"{key} must be a scalar float, got shape={arr.shape} dtype={arr.dtype}")
    val = float(arr.item())
    if not np.isfinite(val):
        raise ValueError(f"{key} must be finite, got {val}")
    return val


def _require_finite_float_array(data: Any, key: str, ndim: int) -> np.ndarray:
    arr = np.asarray(data[key], dtype=np.float32)
    if arr.ndim != ndim:
        raise ValueError(f"{key} must have ndim={ndim}, got shape={arr.shape}")
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{key} must be non-empty and finite")
    return arr


def load_bundle(path: Path) -> LoadedBundle:
    """Load and validate a non-pickle NPZ bundle with zero fitting or data reads."""
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if keys != REQUIRED_KEYS:
            missing = sorted(REQUIRED_KEYS - keys)
            extra = sorted(keys - REQUIRED_KEYS)
            raise ValueError(f"Bundle schema mismatch: missing={missing} extra={extra}")

        version = _require_scalar_int(data, "schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version={version}, expected {SCHEMA_VERSION}")

        nav_codes = _require_finite_float_array(data, "nav_codes", 2)
        nav_maps = _require_finite_float_array(data, "nav_maps", 3)
        n_states, latent_dim = nav_codes.shape
        n_actions = nav_maps.shape[0]
        if nav_maps.shape != (n_actions, latent_dim, latent_dim):
            raise ValueError(
                f"nav_maps shape {nav_maps.shape} incompatible with nav_codes {nav_codes.shape}"
            )

        missing_state = _require_scalar_int(data, "missing_state")
        if not (0 <= missing_state < n_states):
            raise ValueError(f"missing_state={missing_state} out of bounds for n_states={n_states}")

        local_weights = _require_finite_float_array(data, "local_weights", 3)
        if local_weights.shape[0] != n_actions or local_weights.shape[1] != local_weights.shape[2]:
            raise ValueError(
                f"local_weights shape {local_weights.shape} incompatible with n_actions={n_actions}"
            )
        local_width = int(local_weights.shape[1])

        local_threshold = _require_scalar_float(data, "local_threshold")
        if local_threshold <= 0.0:
            raise ValueError(f"local_threshold must be > 0, got {local_threshold}")

        words_arr = np.asarray(data["local_words"])
        if words_arr.ndim != 1 or words_arr.size == 0 or words_arr.dtype.kind != "U":
            raise ValueError(
                f"local_words must be non-empty 1D unicode array, got shape={words_arr.shape} dtype={words_arr.dtype}"
            )
        local_words = [str(w) for w in words_arr.tolist()]
        if local_words != sorted(local_words) or len(local_words) != len(set(local_words)):
            raise ValueError("local_words must be strictly sorted and unique")

        aux_actions_arr = np.asarray(data["aux_actions"])
        if aux_actions_arr.shape != (2,) or aux_actions_arr.dtype.kind not in ("i", "u"):
            raise ValueError(
                f"aux_actions must be shape (2,) integer array, got {aux_actions_arr.shape} {aux_actions_arr.dtype}"
            )
        aux_actions = [int(a) for a in aux_actions_arr.tolist()]
        if len(set(aux_actions)) != 2 or any(not (0 <= a < n_actions) for a in aux_actions):
            raise ValueError(f"Invalid aux_actions={aux_actions} for n_actions={n_actions}")

        hub_width = _require_scalar_int(data, "hub_width")
        leaf_width = _require_scalar_int(data, "leaf_width")
        if hub_width <= 0 or leaf_width <= 0:
            raise ValueError(f"hub_width/leaf_width must be positive, got {hub_width}/{leaf_width}")

        aux_0 = _require_finite_float_array(data, "aux_map_0", 2)
        aux_1 = _require_finite_float_array(data, "aux_map_1", 2)
        if aux_0.shape != (hub_width, leaf_width) or aux_1.shape != (hub_width, leaf_width):
            raise ValueError(
                f"aux map shapes {aux_0.shape}, {aux_1.shape} do not match ({hub_width}, {leaf_width})"
            )

        visual_seed = _require_scalar_int(data, "visual_seed")
        tile_size = _require_scalar_int(data, "tile_size")
        depth = _require_scalar_int(data, "depth")
        tol = _require_scalar_float(data, "tol")
        if tile_size < 16:
            raise ValueError(f"tile_size must be >= 16, got {tile_size}")
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth}")
        if tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol}")

    # Recompute decoder vectors from sorted vocabulary (not stored in bundle).
    vectors = np.stack([nav.name_code(w, width=local_width) for w in local_words])
    local_familiar = nav.Familiar(
        weights=local_weights,
        words=local_words,
        vectors=vectors,
        threshold=local_threshold,
    )
    navigator = nav.Navigator(codes=nav_codes, maps=nav_maps)

    # Infer opaque inverses and hub/leaf topology solely from saved latent maps.
    inverse_map, _ = li.select_latent_inverses(nav_codes, nav_maps, missing_state, tol=tol)
    action_candidates, _ = sp.derive_action_source_candidates(
        nav_codes, nav_maps, missing_state, tol=tol
    )
    topology = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    if set(aux_actions) != {topology[0], topology[1]}:
        raise ValueError(
            f"aux_actions={aux_actions} do not match inferred h2l topology={topology[:2]}"
        )

    aux_maps = {aux_actions[0]: aux_0, aux_actions[1]: aux_1}
    guard = li.LatentInverseGuardLookup(local_familiar, inverse_map)
    s_guard = sa.SignAgreementGuardLookup(
        guard,
        aux_maps,
        topology,
        hub_width=hub_width,
        leaf_width=leaf_width,
    )
    estimate_local, local_vocab, _ = dc.make_deferred_state_estimator(
        local_familiar, action_candidates, n_actions=n_actions
    )
    renderer = expr.LatentVisualRenderer(latent_dim=latent_dim, size=tile_size, seed=visual_seed)

    system = le.LiveSystem(
        navigator=navigator,
        missing_state=missing_state,
        local_familiar=s_guard,  # type: ignore[arg-type]
        local_vocab=local_vocab,
        estimate_local=estimate_local,
        perm=np.arange(n_actions),  # Opaque placeholder; role permutation is not stored.
        renderer=renderer,
    )
    return LoadedBundle(
        system=system,
        guard=s_guard,
        inverse_map=inverse_map,
        action_candidates=action_candidates,
        topology=topology,
        aux_bytes=int(aux_0.nbytes + aux_1.nbytes),
        depth=depth,
        config={
            "schema_version": version,
            "n_states": n_states,
            "n_actions": n_actions,
            "latent_dim": latent_dim,
            "local_width": local_width,
            "hub_width": hub_width,
            "leaf_width": leaf_width,
            "visual_seed": visual_seed,
            "tile_size": tile_size,
            "depth": depth,
            "tol": tol,
            "vocab_count": len(local_words),
            "aux_bytes": int(aux_0.nbytes + aux_1.nbytes),
        },
    )


def _run_queries(
    system: le.LiveSystem,
    pairs: list[tuple[str, str]],
    *,
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    results: list[dict[str, Any]] = []
    for qid, (src, ex) in enumerate(pairs):
        ans, segs = le.query_live(
            system,
            src,
            ex,
            query_id=qid,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=depth,
            stream=stream,
        )
        results.append({
            "query_id": qid,
            "answer": ans,
            "segments": [
                {
                    "query_id": s.query_id,
                    "segment_index": s.segment_index,
                    "text": s.text,
                    "is_unknown": bool(s.is_unknown),
                }
                for s in segs
            ],
        })
    tiles = stream.close()
    tiles_by_q: dict[int, list[dict[str, Any]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append({
            "query_id": t.query_id,
            "segment_index": t.segment_index,
            "digest": t.digest,
        })
    for row in results:
        row["tiles"] = tiles_by_q.get(row["query_id"], [])
    return results


def run_demo_from_bundle(path: Path, source: str, exemplar: str, output_dir: Path | None) -> int:
    bundle = load_bundle(path)
    stream = DecisionStream(bundle.system.renderer.render, keep_tiles=output_dir is not None)
    try:
        answer, segments = le.query_live(
            bundle.system,
            source,
            exemplar,
            query_id=stream.query_id,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=bundle.depth,
            stream=stream,
            emit_text=lambda seg: print(f"[{seg.query_id}:{seg.segment_index}] {seg.text}", flush=True),
        )
        stream.say(f"answer={answer}", lambda line: print(line, flush=True))
    finally:
        tiles = stream.close()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for tile in tiles:
            if tile.rgb is not None:
                le.save_ppm(
                    tile.rgb,
                    output_dir / f"q{tile.query_id}_s{tile.segment_index}_{tile.digest}.ppm",
                )
    print(f"visuals={len(tiles)} segments={len(segments) + 1}", flush=True)
    return 0


def _run_stdin_jsonl(path: Path) -> int:
    bundle = load_bundle(path)
    pairs: list[tuple[str, str]] = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        pairs.append((str(item["source"]), str(item["exemplar"])))
    outputs = _run_queries(bundle.system, pairs, depth=bundle.depth)
    for row in outputs:
        print(json.dumps(row, separators=(",", ":")))
    return 0


def run_benchmark() -> dict[str, Any]:
    # Single J90 fit (nav_seed=23, visual_seed=25, depth=2).
    base_system, training, _ = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    inverse_map, _ = li.select_latent_inverses(
        base_system.navigator.codes, base_system.navigator.maps, base_system.missing_state, tol=DEFAULT_TOL
    )
    action_candidates, _ = sp.derive_action_source_candidates(
        base_system.navigator.codes, base_system.navigator.maps, base_system.missing_state, tol=DEFAULT_TOL
    )
    aux_maps, topology, aux_bytes = hlc.fit_hub_leaf_maps(
        training,
        base_system.local_familiar,
        action_candidates,
        inverse_map,
        hub_width=HUB_WIDTH,
        leaf_width=LEAF_WIDTH,
        ridge=AUX_RIDGE,
    )
    parent_sys, _parent_guard, _ = sa.make_arm_system(
        "sign_j90",
        base_system,
        base_system.local_familiar,
        inverse_map,
        action_candidates,
        aux_maps,
        topology,
    )

    # Build query suite: 240 clean + 40 unknown source + 40 unknown exemplar = 320.
    n = len(training)
    pairs: list[tuple[str, str]] = []
    meta: list[tuple[str, str | None]] = []  # (category, expected_answer)
    for t_idx in range(n):
        ex_idx = (t_idx + 1) % n
        for src, dst in PAIRS_6:
            pairs.append((training[t_idx][src], training[ex_idx][dst]))
            meta.append(("clean", training[t_idx][dst]))
    for i in range(40):
        pairs.append((f"UnknownSrc{i:02d}", training[i][1]))
        meta.append(("unknown_source", None))
    for i in range(40):
        pairs.append((training[i][0], f"UnknownEx{i:02d}"))
        meta.append(("unknown_exemplar", None))

    parent_outputs = _run_queries(parent_sys, pairs, depth=DEPTH)

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir) / "j90_bundle.npz"
        size_info = save_bundle(
            bundle_path,
            base_system,
            aux_maps,
            visual_seed=VISUAL_SEED,
            tile_size=le.TILE_SIZE,
            depth=DEPTH,
            tol=DEFAULT_TOL,
            hub_width=HUB_WIDTH,
            leaf_width=LEAF_WIDTH,
        )

        # Spawn fresh CPU subprocess with ONLY source/exemplar pairs via stdin.
        stdin_payload = "\n".join(
            json.dumps({"source": s, "exemplar": e}, separators=(",", ":"))
            for s, e in pairs
        ) + "\n"
        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"
        env["OPENBLAS_NUM_THREADS"] = "1"
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.offline_bundle", "--load", str(bundle_path), "--stdin-jsonl"],
            input=stdin_payload,
            text=True,
            capture_output=True,
            cwd=str(ROOT),
            env=env,
            check=True,
        )
        child_outputs = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]

    if len(child_outputs) != len(parent_outputs):
        raise RuntimeError(f"Output count mismatch: parent={len(parent_outputs)} child={len(child_outputs)}")

    summary: dict[str, dict[str, int]] = {
        "clean": {"total": 0, "correct": 0, "abstain": 0, "wrong": 0},
        "unknown_source": {"total": 0, "correct": 0, "abstain": 0, "wrong": 0},
        "unknown_exemplar": {"total": 0, "correct": 0, "abstain": 0, "wrong": 0},
    }
    cases: list[list[Any]] = []
    exact_match_all = True
    all_segments_paired = True
    for qid, ((cat, expected), p_row, c_row) in enumerate(zip(meta, parent_outputs, child_outputs, strict=True)):
        ans_match = p_row["answer"] == c_row["answer"]
        p_texts = [s["text"] for s in p_row["segments"]]
        c_texts = [s["text"] for s in c_row["segments"]]
        txt_match = p_texts == c_texts
        p_tiles = [(t["query_id"], t["segment_index"], t["digest"]) for t in p_row["tiles"]]
        c_tiles = [(t["query_id"], t["segment_index"], t["digest"]) for t in c_row["tiles"]]
        tile_match = p_tiles == c_tiles
        seg_ids = [(s["query_id"], s["segment_index"]) for s in c_row["segments"]]
        tile_ids = [(t["query_id"], t["segment_index"]) for t in c_row["tiles"]]
        paired = (seg_ids == tile_ids) and (len(seg_ids) > 0)
        if not (ans_match and txt_match and tile_match):
            exact_match_all = False
        if not paired:
            all_segments_paired = False

        c_ans = c_row["answer"]
        if expected is None:
            outcome = "abstain" if c_ans is None else "wrong"
        elif c_ans is None:
            outcome = "abstain"
        elif nav.key(c_ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "wrong"
        summary[cat]["total"] += 1
        summary[cat][outcome] += 1
        cases.append([
            qid,
            cat,
            outcome,
            int(ans_match),
            int(txt_match),
            int(tile_match),
            int(paired),
            len(seg_ids),
        ])

    gates = {
        "bundle_under_1_2_mib": size_info["bundle_file_bytes"] < MAX_BUNDLE_BYTES,
        "child_matches_parent_exact": exact_match_all,
        "clean_240_correct": (
            summary["clean"]["total"] == 240
            and summary["clean"]["correct"] == 240
            and summary["clean"]["wrong"] == 0
            and summary["clean"]["abstain"] == 0
        ),
        "unknown_80_abstain": (
            summary["unknown_source"]["total"] == 40
            and summary["unknown_source"]["abstain"] == 40
            and summary["unknown_exemplar"]["total"] == 40
            and summary["unknown_exemplar"]["abstain"] == 40
        ),
        "every_segment_paired": all_segments_paired,
    }
    gates["passed"] = all(gates.values())

    return {
        "experiment": "J91-offline-bundle",
        "config": {
            "nav_seed": SEED,
            "visual_seed": VISUAL_SEED,
            "depth": DEPTH,
            "tile_size": le.TILE_SIZE,
            "tol": DEFAULT_TOL,
            "hub_width": HUB_WIDTH,
            "leaf_width": LEAF_WIDTH,
            "aux_bytes": aux_bytes,
            "schema_version": SCHEMA_VERSION,
            "max_bundle_bytes": MAX_BUNDLE_BYTES,
        },
        "weights": size_info,
        "summary": summary,
        "gates": gates,
        "cases": cases,
        "disclosures": [
            "Installed repository imports may include unused training constants; load_bundle does not read training rows, labels, or reports.",
            "Scope covers familiar names from the 40-triple pool plus synthetic unknown strings with intact weights.",
            "No general safety or out-of-distribution robustness claims are made.",
        ],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    w = report["weights"]
    s = report["summary"]
    g = report["gates"]
    lines = [
        "# Offline bundle: load and stream the J90 guarded navigator without refitting (J91)",
        "",
        f"Single J90 fit (`nav_seed={cfg['nav_seed']}`, `visual_seed={cfg['visual_seed']}`, `depth={cfg['depth']}`),",
        f"saved as versioned non-pickle NPZ (`schema_version={cfg['schema_version']}`), loaded in a fresh CPU subprocess",
        "with only source/exemplar pairs passed on stdin.",
        "",
        f"- **All gates passed:** `{g['passed']}`",
        f"- **Bundle file bytes:** `{w['bundle_file_bytes']}` (limit `< {cfg['max_bundle_bytes']}`)",
        f"- **Aux sign-map bytes:** `{w['aux_maps_bytes']}`",
        f"- **Local weights bytes:** `{w['local_weights_bytes']}`",
        f"- **Vocab count:** `{w['vocab_count']}`",
        "",
        "## Summary",
        "",
        "| Category | Total | Correct | Abstain | Wrong |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[
            f"| {cat} | {s[cat]['total']} | {s[cat]['correct']} | {s[cat]['abstain']} | {s[cat]['wrong']} |"
            for cat in ("clean", "unknown_source", "unknown_exemplar")
        ],
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosures",
        "",
        *[f"- {d}" for d in report["disclosures"]],
        "",
        "## Commands",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_bundle",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_bundle --build /tmp/j90_bundle.npz",
        "JAX_PLATFORMS=cpu .venv/bin/python -m experiments.offline_bundle --load /tmp/j90_bundle.npz --demo Paris German --output-dir /tmp/j91_tiles",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_offline_bundle.py tests/test_sign_agreement.py",
        "```",
        "",
    ]
    path.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=None, help="Build and save a bundle NPZ.")
    parser.add_argument("--load", type=Path, default=None, help="Load a bundle NPZ.")
    parser.add_argument("--demo", nargs=2, metavar=("SOURCE", "EXEMPLAR"), default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--stdin-jsonl", action="store_true", help="Read source/exemplar JSONL from stdin.")
    args = parser.parse_args(argv)

    if args.build is not None:
        base_system, training, _ = lg.fit_system_with_sigs(
            seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
        )
        inverse_map, _ = li.select_latent_inverses(
            base_system.navigator.codes, base_system.navigator.maps, base_system.missing_state, tol=DEFAULT_TOL
        )
        action_candidates, _ = sp.derive_action_source_candidates(
            base_system.navigator.codes, base_system.navigator.maps, base_system.missing_state, tol=DEFAULT_TOL
        )
        aux_maps, _topology, _aux_bytes = hlc.fit_hub_leaf_maps(
            training,
            base_system.local_familiar,
            action_candidates,
            inverse_map,
            hub_width=HUB_WIDTH,
            leaf_width=LEAF_WIDTH,
            ridge=AUX_RIDGE,
        )
        info = save_bundle(args.build, base_system, aux_maps)
        print(f"saved bundle_file_bytes={info['bundle_file_bytes']} vocab={info['vocab_count']}")
        return 0

    if args.load is not None:
        if args.stdin_jsonl:
            return _run_stdin_jsonl(args.load)
        if args.demo is not None:
            return run_demo_from_bundle(args.load, args.demo[0], args.demo[1], args.output_dir)
        raise SystemExit("--load requires either --demo SOURCE EXEMPLAR or --stdin-jsonl")

    report = run_benchmark()
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, separators=(",", ":")))
    write_markdown(report, OUT_MD_PATH)
    g = report["gates"]
    w = report["weights"]
    print(
        f"J91 passed={g['passed']} "
        f"bytes={w['bundle_file_bytes']} "
        f"clean={report['summary']['clean']['correct']}/{report['summary']['clean']['total']} "
        f"unk_src_abs={report['summary']['unknown_source']['abstain']}/{report['summary']['unknown_source']['total']} "
        f"unk_ex_abs={report['summary']['unknown_exemplar']['abstain']}/{report['summary']['unknown_exemplar']['total']} "
        f"exact={g['child_matches_parent_exact']} paired={g['every_segment_paired']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
