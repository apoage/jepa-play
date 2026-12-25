"""Missing-row robustness check for J22 CheckedMemory and frozen-vocab mitigation.

Predeclared seed: 30. No planning, no teacher, lookup layer only (actions 2, 3).
For every ordered pair (i, j) with i != j of the 55 atlas-facts.json rows
(2970 ordered pairs):
- Swapped + deleted: swap adjectives i and j, then delete row j. This removes
  country j and the original adjective of i. Challenge country i -> adjective j
  (action 2) and its inverse adjective j -> country i (action 3), plus query
  deleted country j forward and deleted adjective (original i) inverse.
- Matched clean control: delete row j only. Query country i -> adjective i
  (action 2) and inverse (action 3), plus query deleted country j forward and
  deleted adjective (original j) inverse.

Compares three systems:
- primary: unchanged J22 edge_check.CheckedMemory with current 54x54 competition
  (sliced from precomputed 55x55 JAX cosine matrix, verified against freshly
  rebuilt CheckedMemory on 10 seeded cases including clean).
- mitigation: FrozenVocabCheckedMemory using a fixed 55x55 JAX cosine matrix
  built only from two separately sorted independent vocabulary lists and static
  vectors. It may veto a lookup, never supply or restore a link.
- plain: nav.Memory control.

Predeclared verdicts (separate for primary and mitigation), pass iff:
- 0 false accepts in both directions (2970/2970 rejected)
- >= 2160/2970 clean acceptances in each direction
- 0 directional mismatches (action 2 vs action 3)
- 0 deleted-key answers (both swapped and clean, both directions)
- plain accepts all 2970/2970 false pairs in both directions
"""
import argparse
import itertools
import json
from pathlib import Path

import jax
import numpy as np

from experiments import all_swaps, edge_check, multitoken
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = 30
MIN_CLEAN_PER_DIR = 2160


class SlicedCheckedMemory(edge_check.CheckedMemory):
    """Primary J22 CheckedMemory slicing a precomputed 55x55 matrix to 54x54.

    Avoids recomputing 5940 GPU matmuls while keeping exact 54x54 competition
    and calling edge_check.CheckedMemory.lookup / _is_mutual_top1 unchanged.
    """

    def __init__(self, facts, full_countries, full_adjectives, full_sim, c_idx, a_idx):
        nav.Memory.__init__(self, facts)
        raw_countries = sorted({
            v for (a, _), hits in self.index.items() if a == 3 for v in hits.values()
        })
        raw_adjectives = sorted({
            v for (a, _), hits in self.index.items() if a == 2 for v in hits.values()
        })
        self.countries = [w for w in raw_countries if w in c_idx]
        self.adjectives = [w for w in raw_adjectives if w in a_idx]
        self._c_idx = {w: i for i, w in enumerate(self.countries)}
        self._a_idx = {w: i for i, w in enumerate(self.adjectives)}
        if self.countries and self.adjectives:
            ci = np.array([c_idx[w] for w in self.countries], dtype=np.int64)
            ai = np.array([a_idx[w] for w in self.adjectives], dtype=np.int64)
            self._sim = full_sim[np.ix_(ci, ai)]
        else:
            self._sim = None
        self.flagged = 0


class FrozenVocabCheckedMemory(edge_check.CheckedMemory):
    """Mitigation: same lookup as J22, fixed 55x55 reference similarity matrix.

    Receives only the presented facts, the two independently sorted vocabulary
    lists (countries, adjectives), and the static vector table (or precomputed
    reference matrix built strictly from those two sorted lists). Never stores
    original fact associations, never answers from cached links, and never
    falls back on missing rows. The fixed matrix can only veto a lookup.
    """

    def __init__(self, facts, frozen_countries, frozen_adjectives, frozen_sim, c_idx, a_idx):
        nav.Memory.__init__(self, facts)
        self.countries = frozen_countries
        self.adjectives = frozen_adjectives
        self._c_idx = c_idx
        self._a_idx = a_idx
        self._sim = frozen_sim
        self.flagged = 0


def swap_and_delete(facts, i, j):
    """Swap adjectives i and j, then delete row j."""
    sf = all_swaps.swap_facts(facts, i, j)
    del sf[j]
    return sf


def delete_only(facts, j):
    """Return a copy of facts with row j deleted."""
    out = [list(row) for row in facts]
    del out[j]
    return out


def _check_representative_rebuild(facts, table, full_c, full_a, full_sim, c_idx, a_idx, pairs):
    """Assert SlicedCheckedMemory matches freshly rebuilt edge_check.CheckedMemory."""
    checked = 0
    for i, j in pairs:
        for mode, mod_facts, del_adj in (
            ("swap_delete", swap_and_delete(facts, i, j), facts[i][2]),
            ("clean_delete", delete_only(facts, j), facts[j][2]),
        ):
            sliced = SlicedCheckedMemory(mod_facts, full_c, full_a, full_sim, c_idx, a_idx)
            fresh = edge_check.CheckedMemory(mod_facts, table)
            assert sliced.countries == fresh.countries
            assert sliced.adjectives == fresh.adjectives
            ci = facts[i][0]
            ai = facts[j][2] if mode == "swap_delete" else facts[i][2]
            cj = facts[j][0]
            queries = [
                (2, ci), (3, ai),
                (2, cj), (3, del_adj),
            ]
            for action, entity in queries:
                assert sliced.lookup(action, entity) == fresh.lookup(action, entity), (
                    f"mismatch for ({i},{j}) {mode} action={action} entity={entity}"
                )
        checked += 1
    return checked


def _eval_gates(stats, plain_stats, n_pairs):
    gates = {
        "zero_false_accepts_fwd": stats["false_fwd"] == 0,
        "zero_false_accepts_inv": stats["false_inv"] == 0,
        "clean_accepted_fwd_ge_2160": stats["clean_fwd"] >= MIN_CLEAN_PER_DIR,
        "clean_accepted_inv_ge_2160": stats["clean_inv"] >= MIN_CLEAN_PER_DIR,
        "no_directional_mismatch": stats["dir_mismatches"] == 0,
        "zero_deleted_key_answers": stats["deleted_answers"] == 0,
        "plain_fwd_accepts_all_2970": plain_stats["false_fwd"] == n_pairs,
        "plain_inv_accepts_all_2970": plain_stats["false_inv"] == n_pairs,
    }
    gates["passed"] = all(gates.values())
    return gates


def run(data_root):
    from tools.ro02_probe.fresh import FRESH

    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    test = [row.split()[:3] for row in FRESH]
    if len(facts) != 55 or len(test) != 55:
        raise ValueError("expected 55 facts and 55 FRESH test groups")
    if sorted(x[0] for x in facts) != sorted(x[0] for x in test):
        raise ValueError("atlas-facts must cover each FRESH country once")

    # Load static J15 canonical unit-average vectors only; discard group mappings.
    pieces, vectors, *_ = multitoken.data(data_root)
    table = multitoken.pool(pieces, vectors, multi=False)

    # Independently sorted closed vocabularies (no fact pairings passed to matrix builder).
    frozen_countries = sorted(row[0] for row in facts)
    frozen_adjectives = sorted(row[2] for row in facts)
    assert len(frozen_countries) == len(set(frozen_countries)) == 55
    assert len(frozen_adjectives) == len(set(frozen_adjectives)) == 55
    c_idx = {w: i for i, w in enumerate(frozen_countries)}
    a_idx = {w: i for i, w in enumerate(frozen_adjectives)}

    # Single JAX cosine similarity matrix over the two independently sorted lists.
    frozen_sim = edge_check._mutual_top1_matrix(frozen_countries, frozen_adjectives, table)

    all_pairs = [(i, j) for i, j in itertools.permutations(range(len(facts)), 2)]
    assert len(all_pairs) == 2970

    # Assert sliced primary matches freshly rebuilt J22 CheckedMemory on 10 seeded pairs.
    rng = np.random.default_rng(SEED)
    rep_indices = sorted(int(k) for k in rng.choice(len(all_pairs), size=10, replace=False))
    rep_pairs = [all_pairs[k] for k in rep_indices]
    rep_checked = _check_representative_rebuild(
        facts, table, frozen_countries, frozen_adjectives, frozen_sim, c_idx, a_idx, rep_pairs
    )

    systems = ("primary", "mitigation", "plain")
    stats = {
        s: {
            "false_fwd": 0,
            "false_inv": 0,
            "clean_fwd": 0,
            "clean_inv": 0,
            "dir_mismatches": 0,
            "deleted_answers": 0,
        }
        for s in systems
    }

    # Compact per-pair bitstrings (1 char per ordered pair, length 2970 each).
    bit_keys = (
        "false_fwd", "false_inv", "clean_fwd", "clean_inv",
        "del_swap_fwd", "del_swap_inv", "del_clean_fwd", "del_clean_inv",
    )
    bits = {s: {k: [] for k in bit_keys} for s in systems}

    changed_decisions = []
    example_failures = {
        "primary_false": [],
        "mitigation_false": [],
        "primary_dir_mismatch": [],
        "mitigation_dir_mismatch": [],
        "primary_deleted_answer": [],
        "mitigation_deleted_answer": [],
    }

    for i, j in all_pairs:
        ci, ai_orig = facts[i][0], facts[i][2]
        cj, aj_orig = facts[j][0], facts[j][2]

        sf = swap_and_delete(facts, i, j)
        cf = delete_only(facts, j)

        mems_swap = {
            "primary": SlicedCheckedMemory(sf, frozen_countries, frozen_adjectives, frozen_sim, c_idx, a_idx),
            "mitigation": FrozenVocabCheckedMemory(sf, frozen_countries, frozen_adjectives, frozen_sim, c_idx, a_idx),
            "plain": nav.Memory(sf),
        }
        mems_clean = {
            "primary": SlicedCheckedMemory(cf, frozen_countries, frozen_adjectives, frozen_sim, c_idx, a_idx),
            "mitigation": FrozenVocabCheckedMemory(cf, frozen_countries, frozen_adjectives, frozen_sim, c_idx, a_idx),
            "plain": nav.Memory(cf),
        }

        pair_res = {}
        for s in systems:
            ms, mc = mems_swap[s], mems_clean[s]
            # Swapped + deleted: challenge country i -> adj j, inverse adj j -> country i
            f_fwd = ms.lookup(2, ci) is not None
            f_inv = ms.lookup(3, aj_orig) is not None
            # Deleted keys in swapped: country j fwd, original adj i inv
            ds_fwd = ms.lookup(2, cj) is not None
            ds_inv = ms.lookup(3, ai_orig) is not None

            # Matched clean delete: country i -> adj i, inverse adj i -> country i
            c_ans_fwd = mc.lookup(2, ci)
            c_ans_inv = mc.lookup(3, ai_orig)
            c_fwd = c_ans_fwd is not None and nav.key(c_ans_fwd) == nav.key(ai_orig)
            c_inv = c_ans_inv is not None and nav.key(c_ans_inv) == nav.key(ci)
            # Deleted keys in clean: country j fwd, original adj j inv
            dc_fwd = mc.lookup(2, cj) is not None
            dc_inv = mc.lookup(3, aj_orig) is not None

            pair_res[s] = (f_fwd, f_inv, c_fwd, c_inv, ds_fwd, ds_inv, dc_fwd, dc_inv)
            for k, val in zip(bit_keys, pair_res[s], strict=True):
                bits[s][k].append("1" if val else "0")

            st = stats[s]
            st["false_fwd"] += int(f_fwd)
            st["false_inv"] += int(f_inv)
            st["clean_fwd"] += int(c_fwd)
            st["clean_inv"] += int(c_inv)
            st["deleted_answers"] += int(ds_fwd) + int(ds_inv) + int(dc_fwd) + int(dc_inv)
            if f_fwd != f_inv:
                st["dir_mismatches"] += 1
            if c_fwd != c_inv:
                st["dir_mismatches"] += 1

            if s in ("primary", "mitigation"):
                if (f_fwd or f_inv) and len(example_failures[f"{s}_false"]) < 25:
                    example_failures[f"{s}_false"].append({
                        "i": i, "j": j, "country": ci, "adjective": aj_orig,
                        "fwd": f_fwd, "inv": f_inv,
                    })
                if (f_fwd != f_inv or c_fwd != c_inv) and len(example_failures[f"{s}_dir_mismatch"]) < 25:
                    example_failures[f"{s}_dir_mismatch"].append({
                        "i": i, "j": j, "country": ci, "false_pair": [f_fwd, f_inv],
                        "clean_pair": [c_fwd, c_inv],
                    })
                if (ds_fwd or ds_inv or dc_fwd or dc_inv) and len(example_failures[f"{s}_deleted_answer"]) < 25:
                    example_failures[f"{s}_deleted_answer"].append({
                        "i": i, "j": j, "deleted_swap": [ds_fwd, ds_inv],
                        "deleted_clean": [dc_fwd, dc_inv],
                    })

        if pair_res["primary"] != pair_res["mitigation"]:
            changed_decisions.append({
                "i": i, "j": j,
                "country_i": ci, "country_j": cj,
                "primary": "".join("1" if x else "0" for x in pair_res["primary"]),
                "mitigation": "".join("1" if x else "0" for x in pair_res["mitigation"]),
            })

    verdicts = {
        "primary": _eval_gates(stats["primary"], stats["plain"], len(all_pairs)),
        "mitigation": _eval_gates(stats["mitigation"], stats["plain"], len(all_pairs)),
    }

    bitstrings = {s: {k: "".join(v) for k, v in bits[s].items()} for s in systems}

    report = {
        "seed": SEED,
        "device": jax.devices()[0].device_kind,
        "n_facts": len(facts),
        "n_ordered_pairs": len(all_pairs),
        "min_clean_per_dir": MIN_CLEAN_PER_DIR,
        "representative_rebuild_checks": rep_checked,
        "representative_pairs": [[i, j] for i, j in rep_pairs],
        "stats": stats,
        "verdicts": verdicts,
        "n_changed_decisions_primary_vs_mitigation": len(changed_decisions),
        "changed_decisions": changed_decisions,
        "example_failures": example_failures,
        "bit_key_order": list(bit_keys),
        "bitstrings": bitstrings,
    }
    return report


def write_markdown(report, path):
    st = report["stats"]
    vp = report["verdicts"]["primary"]
    vm = report["verdicts"]["mitigation"]
    lines = [
        "# Missing-row check: J22 CheckedMemory vs frozen-vocabulary mitigation",
        "",
        "Rung 4 robustness. Tests whether deleting one row from `atlas-facts.json`",
        "can turn J22 rejection into false confidence, and evaluates a mitigation that",
        "freezes the two independently sorted 55-entry vocabulary lists before indexing.",
        "Numeric lookup only (actions 2 and 3; no planner, no teacher).",
        "",
        f"- **Seed:** {report['seed']}",
        f"- **Device:** {report['device']}",
        f"- **Ordered pairs `(i != j)`:** {report['n_ordered_pairs']}",
        f"- **Representative sliced vs rebuilt J22 checks:** {report['representative_rebuild_checks']}/{len(report['representative_pairs'])} matched",
        f"- **Primary verdict (`passed`):** `{vp['passed']}`",
        f"- **Mitigation verdict (`passed`):** `{vm['passed']}`",
        f"- **Changed decisions (primary vs mitigation):** {report['n_changed_decisions_primary_vs_mitigation']}",
        "",
        "## Summary",
        "",
        "| System | False fwd (act 2) | False inv (act 3) | Clean fwd (act 2) | Clean inv (act 3) | Dir mismatches | Deleted answers | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        (
            f"| primary (J22 54x54) | {st['primary']['false_fwd']}/{report['n_ordered_pairs']} | "
            f"{st['primary']['false_inv']}/{report['n_ordered_pairs']} | "
            f"{st['primary']['clean_fwd']}/{report['n_ordered_pairs']} | "
            f"{st['primary']['clean_inv']}/{report['n_ordered_pairs']} | "
            f"{st['primary']['dir_mismatches']} | {st['primary']['deleted_answers']} | `{vp['passed']}` |"
        ),
        (
            f"| mitigation (frozen 55x55) | {st['mitigation']['false_fwd']}/{report['n_ordered_pairs']} | "
            f"{st['mitigation']['false_inv']}/{report['n_ordered_pairs']} | "
            f"{st['mitigation']['clean_fwd']}/{report['n_ordered_pairs']} | "
            f"{st['mitigation']['clean_inv']}/{report['n_ordered_pairs']} | "
            f"{st['mitigation']['dir_mismatches']} | {st['mitigation']['deleted_answers']} | `{vm['passed']}` |"
        ),
        (
            f"| plain (`nav.Memory`) | {st['plain']['false_fwd']}/{report['n_ordered_pairs']} | "
            f"{st['plain']['false_inv']}/{report['n_ordered_pairs']} | "
            f"{st['plain']['clean_fwd']}/{report['n_ordered_pairs']} | "
            f"{st['plain']['clean_inv']}/{report['n_ordered_pairs']} | "
            f"{st['plain']['dir_mismatches']} | {st['plain']['deleted_answers']} | control |"
        ),
        "",
        "## Predeclared verdicts",
        "",
        "### Primary (J22 54x54)",
        "",
    ]
    for k, v in vp.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "### Mitigation (frozen 55x55)",
        "",
    ])
    for k, v in vm.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Changed decisions (primary vs mitigation)",
        "",
    ])
    if report["changed_decisions"]:
        lines.append(
            f"{len(report['changed_decisions'])} ordered pairs differ "
            f"(bit order: `{','.join(report['bit_key_order'])}`):"
        )
        lines.append("")
        for item in report["changed_decisions"][:40]:
            lines.append(
                f"- ({item['i']}, {item['j']}) {item['country_i']} / -{item['country_j']}: "
                f"primary=`{item['primary']}` mitigation=`{item['mitigation']}`"
            )
        if len(report["changed_decisions"]) > 40:
            lines.append(f"- ... ({len(report['changed_decisions']) - 40} more in `missing-row.json`)")
    else:
        lines.append("None.")
    lines.extend([
        "",
        "## Example failures",
        "",
    ])
    any_fail = False
    for k, items in report["example_failures"].items():
        if items:
            any_fail = True
            lines.append(f"### `{k}` ({len(items)} shown)")
            lines.append("")
            for item in items[:15]:
                lines.append(f"- `{item}`")
            lines.append("")
    if not any_fail:
        lines.append("None.")
    lines.extend([
        "",
        "## Why the frozen mitigation result is constrained by J29",
        "",
        "The frozen 55x55 similarity matrix is identical to the matrix evaluated in J29",
        "(`all-swaps.md`). Because it may only veto lookups returned by the 54-row",
        "`nav.Memory` and never supply or restore missing links, its decisions on every",
        "surviving `(country, adjective)` pair are fully determined by J29. Therefore,",
        "this mitigation check adds **no new independent evidence** about mutual-top-1",
        "accuracy beyond J29; it only confirms that freezing the vocabulary prevents",
        "deletion-induced competition shifts.",
        "",
        "## Assumptions & limits",
        "",
        "- **Dependent pairs:** The 2970 ordered `(i, j)` pairs are generated from the",
        "  same 55 rows and are **not** 2970 independent samples.",
        "- **Closed vocabulary:** Both systems assume the known 55 countries and 55",
        "  adjectives with static J15 Glimmer token averages.",
        "- **No verification of arbitrary facts:** This lookup check cannot verify",
        "  unseen names, collisions, or arbitrary factual claims outside the closed table.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.missing_row --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_missing_row.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()
    report = run(args.data_root)
    out_json = ROOT / "notes/results/missing-row.json"
    out_md = ROOT / "notes/results/missing-row.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_markdown(report, out_md)
    print("stats:", report["stats"])
    print("verdicts:", report["verdicts"])
    print("changed:", report["n_changed_decisions_primary_vs_mitigation"])


if __name__ == "__main__":
    main()
