"""Terminal demo exposing the verified J152 guarded live paths (J155).

Offline mode (default) loads only the J91 bundle through ``menu_demo`` and
does not read external evidence, teacher outputs, or scoring fixtures.

Connected mode (``--connected``) builds the runtime context once using
``menu_demo.load_connected_context`` and enumerates the current raw lookup
from ``checked-evidence.json`` vocabulary only. It then applies:
1. J152 foreign pools (``foreign_pools.rebuild_context_with_foreign_pools``)
2. J146 combined veto (``union_hubs.build_combined_vetoed_dest_keys``)
3. J148 reciprocal quarantine (``fact_quarantine.quarantine_tombstone_table``)
   and live presence (``goal_presence.live_presence_keys``)
4. J143 live role guard (``live_role_guard.run_live_role_guarded_demo``)

Connected mode is cold and non-interactive (no clarification reply, J153).
No results, atlas, labels, gold, fixture inputs, or teacher are read at runtime.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.guarded_demo \\
    SOURCE EXEMPLAR [--connected] [--data-root .data] [--plain]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

import numpy as np

from experiments import menu_demo as md
from jepa_play import navigator as nav


def _no_reply(_prompt: str) -> str:
    """Connected mode never asks for or accepts interactive clarification."""
    return ""


def load_offline_system(data_root: Path) -> Any:
    """Load only the J91 bundle via menu_demo offline path."""
    return md.load_offline_system(data_root)


def load_guarded_context(data_root: Path) -> tuple[Any, dict[str, Any]]:
    """Build J152 + J146 + J148 guarded connected context once.

    Enumerates raw lookup exclusively from ``checked-evidence.json`` vocabulary.
    """
    from experiments import fact_quarantine as fq
    from experiments import foreign_pools as fp
    from experiments import goal_presence as gp
    from experiments import goal_role_veto as rv
    from experiments import lexical_alignment as l95
    from experiments import outer_agreement as o98
    from experiments import shared_rebuild as sr
    from experiments import static_agreement as s97
    from experiments import triangle_check as tc
    from experiments import union_hubs as uh

    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    forward_actions = sorted((int(h2l_a), int(h2l_b)))

    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    key_to_spelling = rv.build_key_to_spelling(full_evidence)
    vocab_set: set[str] = set()
    for pair in full_evidence["accepted_cap_pairs"]:
        vocab_set.add(str(pair[0]))
        vocab_set.add(str(pair[1]))
    for pair in full_evidence["accepted_adj_pairs"]:
        vocab_set.add(str(pair[0]))
        vocab_set.add(str(pair[1]))
    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))

    enumerated_store = sr.enumerate_raw_store(ctx["goal_lookup_raw"], vocab_words, n_actions)
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}

    ctx_raw, accepted_ids, _pa, _ts = fp.rebuild_context_with_foreign_pools(
        ctx,
        enumerated_store,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )
    _j143_v, _union_v, comb_v, _ud, _bs = uh.build_combined_vetoed_dest_keys(
        enumerated_store,
        accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )
    q_table, _q_audit = fq.quarantine_tombstone_table(
        ctx_raw["tombstone_table"],
        enumerated_store,
        forward_actions,
        inverse_map,
        comb_v,
    )
    rebuilt = dict(ctx_raw)
    rebuilt["tombstone_table"] = q_table
    presence = gp.live_presence_keys(q_table)

    return system, {
        "ctx": rebuilt,
        "presence_keys": presence,
        "vetoed_dest_keys": comb_v,
    }


def run_guarded_demo(
    system: Any,
    source_name: str,
    exemplar_name: str,
    *,
    connected_bundle: dict[str, Any] | None = None,
    input_fn: Callable[[str], str] = _no_reply,
    out: TextIO = sys.stdout,
    plain: bool = False,
    depth: int = 2,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run one guarded-demo exchange (offline by default)."""
    if connected_bundle is None:
        return md.run_menu_demo(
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

    from experiments import live_role_guard as lrg

    return lrg.run_live_role_guarded_demo(
        system,
        source_name,
        exemplar_name,
        connected_bundle["ctx"],
        presence_keys=connected_bundle["presence_keys"],
        vetoed_dest_keys=connected_bundle["vetoed_dest_keys"],
        input_fn=_no_reply,
        plain=plain,
        render_fn=render_fn,
        out=out,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Source entity spelling")
    parser.add_argument("exemplar", help="Exemplar entity spelling")
    parser.add_argument(
        "--connected",
        action="store_true",
        help="Enable J152 foreign pools + J146 combined veto + J148 quarantine + J143 live role guard",
    )
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument(
        "--plain",
        action="store_true",
        help="ASCII luminance fallback without ANSI codes",
    )
    args = parser.parse_args(argv)

    if args.connected:
        system, connected_bundle = load_guarded_context(args.data_root)
    else:
        system = load_offline_system(args.data_root)
        connected_bundle = None

    run_guarded_demo(
        system,
        args.source,
        args.exemplar,
        connected_bundle=connected_bundle,
        plain=args.plain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
