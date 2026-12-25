"""Live terminal demo for J133 two-option clarification menu (J134).

Offline mode (default) loads only J91 ``navigator.npz`` and uses J110 offline
query logic without reading external evidence, labels, perm, atlas, or test
results.

Connected mode (``--connected``) recomputes J133's raw anonymous goal store,
J102-filtered factual tombstone table, and local-only retry context (seeds
23/25/31, shuffle 96) with no hidden oracle, perm, atlas, or scoring inputs.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.menu_demo \\
    SOURCE EXEMPLAR [--connected] [--data-root .data] [--plain]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

import numpy as np

from experiments import ask_example as ae
from jepa_play import expression as expr

RETRY_STREAM_OFFSET = 1000


def load_offline_system(data_root: Path) -> Any:
    """Load only J91 navigator.npz for offline queries."""
    return ae.load_offline_system(data_root)


def load_connected_context(data_root: Path) -> tuple[Any, dict[str, Any]]:
    """Build J133 connected runtime context without perm, atlas, or scoring inputs."""
    from experiments import anonymous_store as a100
    from experiments import answer_stream as a126
    from experiments import answer_swap as a127
    from experiments import blind_reads as br
    from experiments import bundle_modes as bm
    from experiments import example_menu as em
    from experiments import latent_inverse as li
    from experiments import lexical_alignment as l95
    from experiments import middle_stream as ms
    from experiments import offline_bundle as ob
    from experiments import outer_agreement as o98
    from experiments import reason_stream as r131
    from experiments import spelling_order as so
    from experiments import state_probes as sp
    from experiments import static_agreement as s97
    from experiments import triangle_check as tc

    root = data_root.resolve()
    bundle = ob.load_bundle(root / "j91" / "navigator.npz")
    system = bundle.system
    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))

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
    forward_actions = sorted([int(h2l_a), int(h2l_b)])
    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    perm_idx = np.random.default_rng(o98.SHUFFLE_SEED).permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    clean_store, _spellings, _compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    clean_filtered_store, _accepted_ids, _clean_filter_stats = a127.filter_store_j102(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    tombstone_table, _tombstone_stats = r131.build_tombstone_table(
        clean_store, clean_filtered_store
    )

    suffix_index, _ = so.build_local_suffix_index(system, missing_state)
    local_reps, _ = em.build_local_goal_representatives(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=bm.DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)

    mid_guard = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)
    ans_guard = a126.make_answer_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)
    missing_code = np.asarray(system.navigator.codes[missing_state], dtype=np.float32)

    ctx = {
        "tombstone_table": tombstone_table,
        "goal_lookup_raw": a127._make_lookup(clean_store),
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
    return system, ctx


def _parse_menu_choice(raw: str) -> int | None:
    """Allow only '0' or '1'; anything else abstains."""
    cleaned = raw
    if cleaned in ("0", "1"):
        return int(cleaned)
    return None


def run_menu_demo(
    system: Any,
    source_name: str,
    exemplar_name: str,
    *,
    connected_ctx: dict[str, Any] | None = None,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
    plain: bool = False,
    depth: int = 2,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run one terminal menu-demo exchange (offline by default)."""
    if connected_ctx is None:
        return ae.run_ask_example(
            system,
            source_name,
            exemplar_name,
            connected_ctx=None,
            input_fn=input_fn,
            out=out,
            plain=plain,
            depth=depth,
            render_fn=render_fn,
        )

    from experiments import example_menu as em

    safe_source = ae.sanitize_text(source_name)
    safe_exemplar = ae.sanitize_text(exemplar_name)
    out.write(f"menu-demo (connected): source={safe_source} exemplar={safe_exemplar}\n")
    out.flush()

    actual_render = render_fn if render_fn is not None else system.renderer.render
    stream = expr.ExpressionStream(actual_render, keep_tiles=True)
    printed_keys: set[tuple[int, int]] = set()
    printed_tiles: list[expr.RenderedTile] = []
    question_shown = False

    def _emit_tile(tile: expr.RenderedTile) -> None:
        key = (tile.query_id, tile.segment_index)
        if key in printed_keys:
            return
        printed_keys.add(key)
        printed_tiles.append(tile)
        out.write(ae.format_tile(tile, plain=plain) + "\n")
        out.flush()

    def _on_text(seg: expr.TextSegment) -> None:
        out.write(ae.sanitize_text(seg.text) + "\n")
        out.flush()

    def _on_question(seg: expr.TextSegment, tile: expr.RenderedTile) -> None:
        nonlocal question_shown
        question_shown = True
        _emit_tile(tile)
        out.flush()

    input_status: str | None = None

    def _clarify(menu: tuple[str, ...]) -> int | None:
        nonlocal input_status
        try:
            raw = input_fn("Choose 0 or 1 (blank/other to abstain): ")
        except EOFError:
            input_status = "eof"
            out.write("choice abstained (EOF).\n")
            out.flush()
            return None
        cleaned = raw.strip()
        if not cleaned:
            input_status = "blank"
            out.write("choice abstained (blank).\n")
            out.flush()
            return None
        idx = _parse_menu_choice(raw)
        if idx is None or idx >= len(menu):
            input_status = "invalid"
            out.write("choice abstained (invalid).\n")
            out.flush()
            return None
        input_status = "selected"
        return idx

    try:
        rec = em.run_example_menu_exchange(
            system,
            source_name,
            exemplar_name,
            stream_id=0,
            retry_stream_id=RETRY_STREAM_OFFSET,
            tombstone_table=connected_ctx["tombstone_table"],
            goal_lookup_raw=connected_ctx["goal_lookup_raw"],
            local_goal_lookup_raw=connected_ctx["local_goal_lookup_raw"],
            local_reps=connected_ctx["local_reps"],
            clarify=_clarify,
            inverse_map=connected_ctx["inverse_map"],
            base_plans_by_goal=connected_ctx["base_plans_by_goal"],
            action_candidates=connected_ctx["action_candidates"],
            suffix_index=connected_ctx["suffix_index"],
            basis=connected_ctx["basis"],
            n_actions=connected_ctx["n_actions"],
            mid_guard=connected_ctx["mid_guard"],
            ans_guard=connected_ctx["ans_guard"],
            missing_code=connected_ctx["missing_code"],
            stream=stream,
            on_question=_on_question,
            on_text=_on_text,
            depth=connected_ctx.get("depth", depth),
        )
        final_tiles = stream.close()
    except Exception:
        stream.close()
        raise

    for tile in final_tiles:
        _emit_tile(tile)

    if rec["answer"] is not None:
        out.write(f"result: {ae.sanitize_text(rec['answer'])}\n")
    else:
        out.write(f"result: unknown ({rec['final_reason']})\n")
    out.flush()

    return {
        "mode": "connected",
        "source": safe_source,
        "exemplar": safe_exemplar,
        "answer": rec["answer"],
        "initial_reason": rec["initial_reason"],
        "final_reason": rec["final_reason"],
        "callback_asked": rec["callback_asked"],
        "menu": rec["menu"],
        "selected_idx": rec["selected_idx"],
        "callback_exemplar": rec["callback_exemplar"],
        "retried": rec["retried"],
        "input_status": input_status,
        "question_shown": question_shown,
        "seg_ids": rec["seg_ids"],
        "seg_texts": rec["seg_texts"],
        "n_tiles": len(printed_tiles),
        "tile_keys": [(t.query_id, t.segment_index) for t in printed_tiles],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Source entity spelling")
    parser.add_argument("exemplar", help="Exemplar entity spelling")
    parser.add_argument(
        "--connected",
        action="store_true",
        help="Enable J133 filtered external store and two-option clarification menu",
    )
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--plain", action="store_true", help="ASCII luminance fallback without ANSI codes")
    args = parser.parse_args(argv)

    if args.connected:
        system, connected_ctx = load_connected_context(args.data_root)
    else:
        system = load_offline_system(args.data_root)
        connected_ctx = None

    run_menu_demo(
        system,
        args.source,
        args.exemplar,
        connected_ctx=connected_ctx,
        plain=args.plain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
