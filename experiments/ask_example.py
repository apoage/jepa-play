"""Stream a real clarification exchange in the terminal (J110).

Offline mode loads only J91 ``navigator.npz`` and never reads external
evidence, atlas, static vectors, labels, or benchmark results.

Connected mode explicitly recomputes J100's 83 clean anonymous links as an
opaque lookup (seeds 23/25/31, shuffle 96, 240 probes) without role, perm, or
atlas access.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.ask_example \\
    SOURCE EXEMPLAR [--connected] [--data-root .data] [--plain]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

import numpy as np

from jepa_play import expression as expr

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LUM_RAMP = " .:-=+*#%@"
RETRY_STREAM_OFFSET = 100_000


def sanitize_text(text: str) -> str:
    """Remove ANSI escape sequences and C0/C1 control characters."""
    cleaned = _ANSI_RE.sub("", text)
    return "".join(ch for ch in cleaned if ch == "\t" or (32 <= ord(ch) < 127) or ord(ch) >= 160)


def _downsample_grid(rgb: np.ndarray, rows: int, cols: int) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)
    out = np.zeros((rows, cols, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            patch = arr[row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]]
            out[r, c] = np.clip(np.round(patch.mean(axis=(0, 1))), 0, 255).astype(np.uint8)
    return out


def format_tile_ansi(tile: expr.RenderedTile, *, cols: int = 8) -> str:
    """Compact ANSI truecolor half-block preview for a rendered RGB tile."""
    header = f"  [tile q={tile.query_id} s={tile.segment_index} digest={tile.digest}]"
    if tile.rgb is None:
        return header
    grid = _downsample_grid(tile.rgb, 4, cols)
    lines = [header]
    for r in range(0, 4, 2):
        parts = ["  "]
        for c in range(cols):
            tr, tg, tb = (int(v) for v in grid[r, c])
            br, bg, bb = (int(v) for v in grid[r + 1, c])
            parts.append(f"\x1b[38;2;{tr};{tg};{tb}m\x1b[48;2;{br};{bg};{bb}m\u2580")
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)


def format_tile_plain(tile: expr.RenderedTile, *, rows: int = 2, cols: int = 8) -> str:
    """Deterministic ASCII luminance fallback with digest and no ANSI codes."""
    header = f"  [tile q={tile.query_id} s={tile.segment_index} digest={tile.digest}]"
    if tile.rgb is None:
        return header
    grid = _downsample_grid(tile.rgb, rows, cols).astype(np.float32)
    lum = 0.299 * grid[:, :, 0] + 0.587 * grid[:, :, 1] + 0.114 * grid[:, :, 2]
    lines = [header]
    for r in range(rows):
        chars = []
        for c in range(cols):
            idx = int(round((float(lum[r, c]) / 255.0) * (len(_LUM_RAMP) - 1)))
            chars.append(_LUM_RAMP[max(0, min(len(_LUM_RAMP) - 1, idx))])
        lines.append("  |" + "".join(chars) + "|")
    return "\n".join(lines)


def format_tile(tile: expr.RenderedTile, *, plain: bool) -> str:
    return format_tile_plain(tile) if plain else format_tile_ansi(tile)


class _TilePrinter:
    def __init__(self, out: TextIO, *, plain: bool) -> None:
        self._out = out
        self._plain = plain
        self._seen: set[tuple[int, int]] = set()
        self.printed: list[expr.RenderedTile] = []

    def drain_and_print(self, stream: expr.ExpressionStream) -> list[expr.RenderedTile]:
        tiles = stream.drain()
        newly_printed: list[expr.RenderedTile] = []
        for tile in tiles:
            key = (tile.query_id, tile.segment_index)
            if key in self._seen:
                continue
            self._seen.add(key)
            self.printed.append(tile)
            newly_printed.append(tile)
            self._out.write(format_tile(tile, plain=self._plain) + "\n")
        if newly_printed:
            self._out.flush()
        return newly_printed


def load_offline_system(data_root: Path):
    """Load only J91 navigator.npz for offline queries."""
    from experiments import offline_bundle as ob

    bundle = ob.load_bundle(data_root.resolve() / "j91" / "navigator.npz")
    return bundle.system


def load_connected_context(data_root: Path) -> tuple[Any, dict[str, Any]]:
    """Recompute J100 83 clean anonymous links as an opaque lookup only."""
    import json

    from experiments import anonymous_store as a100
    from experiments import blind_reads as br
    from experiments import bundle_modes as bm
    from experiments import latent_inverse as li
    from experiments import lexical_alignment as l95
    from experiments import offline_bundle as ob
    from experiments import outer_agreement as o98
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

    _j97, outer_veto, _outer_only = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    primary_store, _spellings, _stats = a100.compile_anonymous_store(outer_veto, inverse_map)
    plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=bm.DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    ctx = {
        "base_lookup": a100.make_dict_lookup(primary_store),
        "plans_by_goal": plans_by_goal,
        "action_candidates": action_candidates,
        "basis": basis,
        "n_actions": n_actions,
        "depth": bm.DEPTH,
    }
    return system, ctx


def run_ask_example(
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
    """Run one terminal ask-example exchange with immediate text and async tiles."""
    from experiments import live_expression as le
    from experiments import source_witness as sw

    safe_source = sanitize_text(source_name)
    safe_exemplar = sanitize_text(exemplar_name)
    mode = "connected" if connected_ctx is not None else "offline"
    out.write(f"ask-example ({mode}): source={safe_source} exemplar={safe_exemplar}\n")
    out.flush()

    def emit_text(seg: expr.TextSegment) -> None:
        out.write(sanitize_text(seg.text) + "\n")
        out.flush()

    actual_render = render_fn if render_fn is not None else system.renderer.render
    stream = expr.ExpressionStream(actual_render, keep_tiles=True)
    printer = _TilePrinter(out, plain=plain)

    answer: str | None = None
    callback_asked = False
    callback_exemplar: str | None = None
    declined = False

    try:
        src_local = source_name in system.local_vocab
        ex_local = exemplar_name in system.local_vocab

        if connected_ctx is None or (src_local and ex_local):
            answer, _segs = le.query_live(
                system,
                source_name,
                exemplar_name,
                query_id=0,
                depth=depth,
                stream=stream,
                emit_text=emit_text,
            )
            printer.drain_and_print(stream)
        elif (not src_local) and (not ex_local):
            def _clarify() -> str | None:
                nonlocal callback_asked, callback_exemplar, declined
                callback_asked = True
                printer.drain_and_print(stream)
                out.write("source exists in external store, exemplar goal was not found.\n")
                out.flush()
                try:
                    raw = input_fn("Enter another external example (blank to decline): ")
                except EOFError:
                    declined = True
                    out.write("clarification declined (EOF).\n")
                    out.flush()
                    return None
                cleaned = sanitize_text(raw).strip()
                if not cleaned:
                    declined = True
                    out.write("clarification declined.\n")
                    out.flush()
                    return None
                callback_exemplar = cleaned
                return cleaned

            res = sw.run_source_witness_request(
                system,
                source_name,
                exemplar_name,
                query_id=0,
                retry_query_id=RETRY_STREAM_OFFSET,
                base_lookup=connected_ctx["base_lookup"],
                clarify=_clarify,
                plans_by_goal=connected_ctx["plans_by_goal"],
                action_candidates=connected_ctx["action_candidates"],
                basis=connected_ctx["basis"],
                n_actions=connected_ctx["n_actions"],
                depth=connected_ctx.get("depth", depth),
                stream=stream,
                emit_text=emit_text,
            )
            answer = res["answer"]
            printer.drain_and_print(stream)
        else:
            # Only the unfamiliar name needs a state. For a known goal,
            # probe the first actions of J106's shortest candidate plans.
            from experiments.blind_reads import RequestLookupCache

            lookup = RequestLookupCache(connected_ctx["base_lookup"])
            name = exemplar_name if src_local else source_name
            if src_local:
                actions = range(connected_ctx["n_actions"])
            else:
                goal = system.estimate_local(exemplar_name)
                plans = connected_ctx["plans_by_goal"].get(goal, ())
                actions = dict.fromkeys(plan[0] for _, plan, _ in plans)
            vectors = {}
            basis = connected_ctx["basis"]
            for action in actions:
                if lookup(action, name) is not None:
                    candidates = connected_ctx["action_candidates"].get(action, ())
                    if len(candidates) == 1:
                        vectors[name] = basis[next(iter(candidates))]
                    break
            answer, _ = le.query_live(
                system, source_name, exemplar_name, query_id=0,
                external_lookup=lookup, centered_vectors=vectors, centroids=basis,
                depth=depth, stream=stream, emit_text=emit_text,
            )
            printer.drain_and_print(stream)
    finally:
        final_tiles = stream.close()
        for tile in final_tiles:
            key = (tile.query_id, tile.segment_index)
            if key not in printer._seen:
                printer._seen.add(key)
                printer.printed.append(tile)
                out.write(format_tile(tile, plain=plain) + "\n")
                out.flush()

    if answer is not None:
        out.write(f"result: {sanitize_text(answer)}\n")
    else:
        out.write("result: unknown\n")
    out.flush()

    return {
        "mode": mode,
        "source": safe_source,
        "exemplar": safe_exemplar,
        "answer": answer,
        "callback_asked": callback_asked,
        "callback_exemplar": callback_exemplar,
        "declined": declined,
        "n_tiles": len(printer.printed),
        "tile_keys": [(t.query_id, t.segment_index) for t in printer.printed],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Source entity spelling")
    parser.add_argument("exemplar", help="Exemplar entity spelling")
    parser.add_argument("--connected", action="store_true", help="Enable J100 anonymous external store")
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--plain", action="store_true", help="ASCII luminance fallback without ANSI codes")
    args = parser.parse_args(argv)

    if args.connected:
        system, connected_ctx = load_connected_context(args.data_root)
    else:
        system = load_offline_system(args.data_root)
        connected_ctx = None

    run_ask_example(
        system,
        args.source,
        args.exemplar,
        connected_ctx=connected_ctx,
        plain=args.plain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
