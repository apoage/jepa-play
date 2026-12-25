"""Close both directions of a disputed claim in compilation (J101).

Isolates compilation only (post-selection). Loads J91 once (seeds 23/25/31,
shuffle 96, 240 probes), recomputes J100 anonymous accepted decisions via J98
``outer_veto``, and evaluates:
- Clean baseline (166 directed entries from 83 accepted links).
- 166 independent one-sided conflict trials: for each accepted link ``(a, x, y)``,
  inject ``(a, x, z)`` then separately ``(a, z, y)`` with a fresh synthetic name
  ``z`` absent from all spellings.
- 83 independent duplicate controls: duplicate each exact clean link ``(a, x, y)``.

Compares unmodified J100 compilation (``anonymous_store.compile_anonymous_store``)
against primary reciprocal compilation, which keeps ``(a, x) -> y`` iff lookup
``(inverse[a], y)`` returns normalized ``x`` in the same original compilation.
Recomputes active spellings from surviving keys only. No injected marker, clean
reference, roles, state_ids, perm, gold, query, or atlas enter the filter.
Checks input-order invariance on every trial and control.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.reciprocal_store \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import anonymous_store as a100
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/reciprocal-store.json"
OUT_MD_PATH = ROOT / "notes/results/reciprocal-store.md"
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_CLEAN_ENTRIES = 166
REQUIRED_ACCEPTED_LINKS = 83
REQUIRED_CONFLICT_TRIALS = 166
REQUIRED_DUPLICATE_CONTROLS = 83
REQUIRED_UNRELATED_ENTRIES = 164


def compile_reciprocal_store(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
) -> tuple[dict[tuple[int, str], str], list[str], dict[str, Any]]:
    """Compile a reciprocal store from ``decisions`` and ``inverse_map`` only.

    First runs unmodified J100 compilation to obtain ``raw_store``. Then keeps
    ``(a, src_k) -> dst_raw`` iff ``(inverse_map[a], nav.key(dst_raw))`` exists
    in ``raw_store`` and maps back to normalized ``src_k``.
    Active spellings are recomputed from surviving keys only.
    """
    raw_store, _raw_spellings, raw_stats = a100.compile_anonymous_store(
        decisions, inverse_map
    )

    spellings: set[str] = set()
    for d in decisions:
        act = d.get("action")
        if act is None or int(act) not in inverse_map:
            continue
        spellings.add(str(d["pair"][0]))
        spellings.add(str(d["pair"][1]))

    store: dict[tuple[int, str], str] = {}
    dropped_non_reciprocal = 0
    for (act_i, src_k), dst_raw in raw_store.items():
        inv_i = inverse_map.get(act_i)
        if inv_i is None:
            dropped_non_reciprocal += 1
            continue
        dst_k = nav.key(dst_raw)
        back = raw_store.get((int(inv_i), dst_k))
        if back is not None and nav.key(back) == src_k:
            store[(act_i, src_k)] = dst_raw
        else:
            dropped_non_reciprocal += 1

    active_keys = {k for (_a, k) in store} | {nav.key(v) for v in store.values()}
    active_spellings = sorted(s for s in spellings if nav.key(s) in active_keys)

    stats = {
        "total_decisions": raw_stats["total_decisions"],
        "accepted_decisions": raw_stats["accepted_decisions"],
        "refused_decisions": raw_stats["refused_decisions"],
        "missing_inverse": raw_stats["missing_inverse"],
        "raw_conflict_count": raw_stats["conflict_count"],
        "raw_compiled_entries": len(raw_store),
        "dropped_non_reciprocal": dropped_non_reciprocal,
        "compiled_entries": len(store),
        "active_spellings": len(active_spellings),
    }
    return store, active_spellings, stats


def make_synthetic_name(existing_keys: set[str], index: int) -> str:
    """Create a fresh synthetic spelling absent from all normalized keys."""
    candidate = f"SynthConflict{index:03d}"
    suffix = 0
    while nav.key(candidate) in existing_keys:
        suffix += 1
        candidate = f"SynthConflict{index:03d}x{suffix}"
    return candidate


def _evaluate_conflict_store(
    store: dict[tuple[int, str], str],
    clean_store: dict[tuple[int, str], str],
    *,
    orig_keys: list[tuple[int, str]],
    extra_keys: list[tuple[int, str]],
) -> dict[str, Any]:
    disputed_orig_survivors = sum(1 for k in orig_keys if k in store)
    extra_false_survivors = sum(1 for k in extra_keys if k in store)
    unrelated_expected = {k: v for k, v in clean_store.items() if k not in set(orig_keys)}
    unrelated_retained = sum(1 for k, v in unrelated_expected.items() if store.get(k) == v)
    unexpected_entries = sum(
        1
        for k, v in store.items()
        if k not in unrelated_expected or unrelated_expected[k] != v
    )
    return {
        "entries": len(store),
        "disputed_orig_survivors": disputed_orig_survivors,
        "extra_false_survivors": extra_false_survivors,
        "unrelated_retained": unrelated_retained,
        "unrelated_expected": len(unrelated_expected),
        "unexpected_entries": unexpected_entries,
    }


def evaluate_suite(
    decisions: list[dict[str, Any]],
    inverse_map: dict[int, int],
) -> dict[str, Any]:
    """Run clean, 166 conflict trials, and 83 duplicate controls."""
    # Freeze clean baselines first.
    clean_raw, clean_raw_spellings, clean_raw_stats = a100.compile_anonymous_store(
        decisions, inverse_map
    )
    clean_raw_rev, clean_raw_spellings_rev, _ = a100.compile_anonymous_store(
        list(reversed(decisions)), inverse_map
    )
    clean_prim, clean_prim_spellings, clean_prim_stats = compile_reciprocal_store(
        decisions, inverse_map
    )
    clean_prim_rev, clean_prim_spellings_rev, _ = compile_reciprocal_store(
        list(reversed(decisions)), inverse_map
    )

    clean_order_invariant = (
        clean_raw == clean_raw_rev
        and clean_raw_spellings == clean_raw_spellings_rev
        and clean_prim == clean_prim_rev
        and clean_prim_spellings == clean_prim_spellings_rev
    )

    # Collect accepted links with valid inverses.
    accepted_links: list[tuple[int, str, str]] = []
    all_keys: set[str] = set()
    for d in decisions:
        src_raw, dst_raw = str(d["pair"][0]), str(d["pair"][1])
        all_keys.add(nav.key(src_raw))
        all_keys.add(nav.key(dst_raw))
        act = d.get("action")
        if act is None:
            continue
        act_i = int(act)
        if act_i not in inverse_map:
            continue
        accepted_links.append((act_i, src_raw, dst_raw))

    conflict_trials: list[dict[str, Any]] = []
    trial_idx = 0
    for link_idx, (act_i, x_raw, y_raw) in enumerate(accepted_links):
        inv_i = int(inverse_map[act_i])
        x_k = nav.key(x_raw)
        y_k = nav.key(y_raw)
        orig_keys = [(act_i, x_k), (inv_i, y_k)]

        for kind in ("same_source", "same_target"):
            z_raw = make_synthetic_name(all_keys, trial_idx)
            z_k = nav.key(z_raw)
            if kind == "same_source":
                injected = {"pair": [x_raw, z_raw], "action": act_i}
                extra_keys = [(act_i, x_k), (inv_i, z_k)]
                # Only the newly added reverse key is uniquely an injected false direction.
                extra_unique_keys = [(inv_i, z_k)]
            else:
                injected = {"pair": [z_raw, y_raw], "action": act_i}
                extra_keys = [(act_i, z_k), (inv_i, y_k)]
                extra_unique_keys = [(act_i, z_k)]

            trial_decisions = [*decisions, injected]
            trial_decisions_rev = list(reversed(trial_decisions))

            raw_s, raw_sp, _ = a100.compile_anonymous_store(trial_decisions, inverse_map)
            raw_s_rev, raw_sp_rev, _ = a100.compile_anonymous_store(
                trial_decisions_rev, inverse_map
            )
            prim_s, prim_sp, _ = compile_reciprocal_store(trial_decisions, inverse_map)
            prim_s_rev, prim_sp_rev, _ = compile_reciprocal_store(
                trial_decisions_rev, inverse_map
            )

            raw_eval = _evaluate_conflict_store(
                raw_s, clean_raw, orig_keys=orig_keys, extra_keys=extra_unique_keys
            )
            prim_eval = _evaluate_conflict_store(
                prim_s, clean_prim, orig_keys=orig_keys, extra_keys=extra_unique_keys
            )
            # Also confirm neither extra key (including shared key) survives in primary.
            prim_any_extra_present = any(k in prim_s for k in extra_keys)
            order_inv = (
                raw_s == raw_s_rev
                and raw_sp == raw_sp_rev
                and prim_s == prim_s_rev
                and prim_sp == prim_sp_rev
            )

            conflict_trials.append({
                "id": trial_idx,
                "link_id": link_idx,
                "kind": kind,
                "action": act_i,
                "inverse_action": inv_i,
                "orig_pair": [x_raw, y_raw],
                "synthetic": z_raw,
                "raw": raw_eval,
                "primary": prim_eval,
                "primary_any_extra_present": prim_any_extra_present,
                "order_invariant": order_inv,
            })
            trial_idx += 1

    duplicate_controls: list[dict[str, Any]] = []
    for link_idx, (act_i, x_raw, y_raw) in enumerate(accepted_links):
        dup = {"pair": [x_raw, y_raw], "action": act_i}
        dup_decisions = [*decisions, dup]
        dup_decisions_rev = list(reversed(dup_decisions))

        raw_s, raw_sp, _ = a100.compile_anonymous_store(dup_decisions, inverse_map)
        raw_s_rev, raw_sp_rev, _ = a100.compile_anonymous_store(
            dup_decisions_rev, inverse_map
        )
        prim_s, prim_sp, _ = compile_reciprocal_store(dup_decisions, inverse_map)
        prim_s_rev, prim_sp_rev, _ = compile_reciprocal_store(
            dup_decisions_rev, inverse_map
        )

        duplicate_controls.append({
            "id": link_idx,
            "action": act_i,
            "pair": [x_raw, y_raw],
            "raw_unchanged": raw_s == clean_raw and raw_sp == clean_raw_spellings,
            "primary_unchanged": prim_s == clean_prim and prim_sp == clean_prim_spellings,
            "raw_entries": len(raw_s),
            "primary_entries": len(prim_s),
            "order_invariant": (
                raw_s == raw_s_rev
                and raw_sp == raw_sp_rev
                and prim_s == prim_s_rev
                and prim_sp == prim_sp_rev
            ),
        })

    summary = {
        "accepted_links": len(accepted_links),
        "clean_raw_entries": len(clean_raw),
        "clean_primary_entries": len(clean_prim),
        "conflict_trials": len(conflict_trials),
        "duplicate_controls": len(duplicate_controls),
        "raw_total_disputed_orig_survivors": sum(
            t["raw"]["disputed_orig_survivors"] for t in conflict_trials
        ),
        "raw_total_extra_false_survivors": sum(
            t["raw"]["extra_false_survivors"] for t in conflict_trials
        ),
        "raw_trials_exposing_false_dir": sum(
            1 for t in conflict_trials if t["raw"]["extra_false_survivors"] > 0
        ),
        "primary_total_disputed_orig_survivors": sum(
            t["primary"]["disputed_orig_survivors"] for t in conflict_trials
        ),
        "primary_total_extra_false_survivors": sum(
            t["primary"]["extra_false_survivors"] for t in conflict_trials
        ),
        "primary_trials_all_unrelated_164_retained": sum(
            1
            for t in conflict_trials
            if t["primary"]["unrelated_retained"] == REQUIRED_UNRELATED_ENTRIES
            and t["primary"]["unexpected_entries"] == 0
        ),
        "duplicate_primary_unchanged": sum(
            1 for c in duplicate_controls if c["primary_unchanged"]
        ),
        "duplicate_raw_unchanged": sum(
            1 for c in duplicate_controls if c["raw_unchanged"]
        ),
        "all_order_invariant": (
            clean_order_invariant
            and all(t["order_invariant"] for t in conflict_trials)
            and all(c["order_invariant"] for c in duplicate_controls)
        ),
    }

    gates = {
        "primary_clean_166_unchanged": (
            clean_prim == clean_raw
            and clean_prim_spellings == clean_raw_spellings
            and len(clean_prim) == REQUIRED_CLEAN_ENTRIES
        ),
        "duplicates_83_unchanged": (
            len(duplicate_controls) == REQUIRED_DUPLICATE_CONTROLS
            and all(c["primary_unchanged"] for c in duplicate_controls)
        ),
        "conflict_disputed_and_extra_absent_both_dirs": (
            len(conflict_trials) == REQUIRED_CONFLICT_TRIALS
            and all(
                t["primary"]["disputed_orig_survivors"] == 0
                and t["primary"]["extra_false_survivors"] == 0
                and not t["primary_any_extra_present"]
                for t in conflict_trials
            )
        ),
        "conflict_unrelated_164_retained_no_extras": (
            len(conflict_trials) == REQUIRED_CONFLICT_TRIALS
            and all(
                t["primary"]["unrelated_retained"] == REQUIRED_UNRELATED_ENTRIES
                and t["primary"]["unexpected_entries"] == 0
                and t["primary"]["entries"] == REQUIRED_UNRELATED_ENTRIES
                for t in conflict_trials
            )
        ),
        "order_invariant": summary["all_order_invariant"],
        "j100_raw_exposes_false_direction": summary["raw_trials_exposing_false_dir"] >= 1,
    }
    gates["passed"] = all(gates.values())

    return {
        "clean_stats": {
            "raw": clean_raw_stats,
            "primary": clean_prim_stats,
            "order_invariant": clean_order_invariant,
        },
        "summary": summary,
        "gates": gates,
        "conflict_trials": conflict_trials,
        "duplicate_controls": duplicate_controls,
    }


def run_benchmark(data_root: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    # Load J91 once (seeds 23/25/31).
    bundle = ob.load_bundle(bundle_path)
    system = bundle.system
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state

    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        action_candidates, inverse_map
    )
    local_bags, startup_lookups = l95.probe_local_hub_bags(
        system.local_familiar, h2l_a, h2l_b
    )

    local_bags_by_action: dict[int, list[tuple[str, str]]] = {
        int(h2l_a): local_bags[0],
        int(h2l_b): local_bags[1],
    }
    local_means: dict[int, float] = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(data_root)
    centroids_static, _local_cov = s97.build_local_centroids(
        local_bags_by_action, by_key, collisions
    )

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = rng.permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    # Recompute J98 outer_veto decisions (exact same inputs as J100).
    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )

    suite = evaluate_suite(outer_veto_dec, inverse_map)

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "transition_tol": bm.TRANSITION_TOL,
            "n_local_probes": 240,
            "compilation_only": True,
        },
        "topology": {
            "hub_actions": [int(h2l_a), int(h2l_b)],
            "leaf_inverses": [int(l2h_a), int(l2h_b)],
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
        },
        "decisions": outer_veto_dec,
        "clean_stats": suite["clean_stats"],
        "summary": suite["summary"],
        "gates": suite["gates"],
        "conflict_trials": suite["conflict_trials"],
        "duplicate_controls": suite["duplicate_controls"],
        "limitations": (
            "Synthetic one-sided conflict injected after action selection; "
            "assumes functional one-to-one prior; isolates compilation only; "
            "no claim about coherent substitutions or truth."
        ),
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size_bytes = len(raw.encode("utf-8"))
    if size_bytes > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size_bytes}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    g = report["gates"]
    lines = [
        "# J101 Reciprocal Store (Close Both Directions of a Disputed Claim)",
        "",
        "Compilation-only experiment post-selection. Compares unmodified J100 `compile_anonymous_store` against primary `compile_reciprocal_store`, which keeps `(a, x) -> y` iff `(inverse[a], y)` returns normalized `x` in the same original compilation.",
        "",
        "## Summary",
        f"- Accepted links: `{s['accepted_links']}` (clean raw entries: `{s['clean_raw_entries']}`, clean primary entries: `{s['clean_primary_entries']}`)",
        f"- Conflict trials: `{s['conflict_trials']}` (`same_source` + `same_target`)",
        f"- Duplicate controls: `{s['duplicate_controls']}` (primary unchanged: `{s['duplicate_primary_unchanged']}`, raw unchanged: `{s['duplicate_raw_unchanged']}`)",
        f"- J100 raw disputed original survivors: `{s['raw_total_disputed_orig_survivors']}`",
        f"- J100 raw injected false direction survivors: `{s['raw_total_extra_false_survivors']}` (in `{s['raw_trials_exposing_false_dir']}/{s['conflict_trials']}` trials)",
        f"- Primary disputed original survivors: `{s['primary_total_disputed_orig_survivors']}`",
        f"- Primary injected false direction survivors: `{s['primary_total_extra_false_survivors']}`",
        f"- Primary trials retaining all 164 unrelated entries with no extras: `{s['primary_trials_all_unrelated_164_retained']}/{s['conflict_trials']}`",
        f"- Order invariant across clean, conflicts, and duplicates: `{s['all_order_invariant']}`",
        f"- JSON size: `{size_bytes}` bytes",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Limitations",
        report["limitations"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args()

    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
