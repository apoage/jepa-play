"""Exhaustive pairwise adjective-swap test of J22 CheckedMemory.

Predeclared seed: 29. No planning, no teacher, lookup layer only (actions 2, 3).
Enumerates all C(55, 2) = 1485 transpositions of the atlas-facts.json adjective
column and tests both modified links in both directions (action 2: country ->
adjective, action 3: adjective -> country), plus all 55 clean links in both
directions.

Reuses the unchanged J22 mutual-unique cosine rule (edge_check.CheckedMemory)
with J15 static canonical Glimmer token averages. Because sorted vocabularies
are invariant under transpositions of the adjective column, the similarity
matrix is computed once and reused after explicit vocabulary-equality assertions.

Pass criteria (iff):
- 0 false accepts in either direction (primary)
- >= 40/55 true links retained each way (primary clean)
- 2970/2970 wrong accepted each way (plain nav.Memory control)
- no directional discrepancy between action 2 and action 3
"""
import argparse
import itertools
import json
from pathlib import Path

import jax
import numpy as np

from experiments import edge_check, multitoken
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = 29


class CachedCheckedMemory(edge_check.CheckedMemory):
    """CheckedMemory reusing a precomputed similarity matrix after vocab checks.

    Calls edge_check.CheckedMemory.lookup and _is_mutual_top1 unchanged.
    """

    def __init__(self, facts, template):
        nav.Memory.__init__(self, facts)
        raw_countries = sorted({
            v for (a, _), hits in self.index.items() if a == 3 for v in hits.values()
        })
        raw_adjectives = sorted({
            v for (a, _), hits in self.index.items() if a == 2 for v in hits.values()
        })
        self.countries = [w for w in raw_countries if w in template._c_idx]
        self.adjectives = [w for w in raw_adjectives if w in template._a_idx]
        assert self.countries == template.countries, "country vocabulary changed"
        assert self.adjectives == template.adjectives, "adjective vocabulary changed"
        assert len(raw_countries) == len(self.countries), "unknown country in facts"
        assert len(raw_adjectives) == len(self.adjectives), "unknown adjective in facts"
        self._c_idx = template._c_idx
        self._a_idx = template._a_idx
        self._sim = template._sim
        self.flagged = 0


def swap_facts(facts, i, j):
    """Return a copy of facts with only the adjective column swapped at (i, j)."""
    out = [list(row) for row in facts]
    out[i][2], out[j][2] = out[j][2], out[i][2]
    return out


def _string_prefix4_accept(country, adjective):
    """Trivial descriptive string-only baseline: 4-char lowercase prefix match."""
    return len(country) >= 4 and len(adjective) >= 4 and country[:4].lower() == adjective[:4].lower()


def _check_representative_rebuild(facts, table, template, pairs):
    """Verify CachedCheckedMemory matches freshly rebuilt CheckedMemory."""
    checked = 0
    for i, j in pairs:
        sf = swap_facts(facts, i, j)
        cached = CachedCheckedMemory(sf, template)
        fresh = edge_check.CheckedMemory(sf, table)
        assert cached.countries == fresh.countries
        assert cached.adjectives == fresh.adjectives
        queries = [
            (2, sf[i][0]), (3, sf[i][2]),
            (2, sf[j][0]), (3, sf[j][2]),
        ]
        for action, entity in queries:
            assert cached.lookup(action, entity) == fresh.lookup(action, entity)
        checked += 1
    return checked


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

    template = edge_check.CheckedMemory(facts, table)
    plain_clean_mem = nav.Memory(facts)

    # Clean checks in both directions.
    clean_fwd_bits = []
    clean_inv_bits = []
    clean_losses = []
    prefix_clean_fwd = 0
    plain_clean_fwd = 0
    plain_clean_inv = 0
    for idx, (country, _cap, adj) in enumerate(facts):
        ans_fwd = template.lookup(2, country)
        ans_inv = template.lookup(3, adj)
        ok_fwd = ans_fwd is not None and nav.key(ans_fwd) == nav.key(adj)
        ok_inv = ans_inv is not None and nav.key(ans_inv) == nav.key(country)
        clean_fwd_bits.append(int(ok_fwd))
        clean_inv_bits.append(int(ok_inv))
        if not ok_fwd or not ok_inv:
            clean_losses.append({
                "idx": idx,
                "country": country,
                "adjective": adj,
                "fwd_accepted": bool(ok_fwd),
                "inv_accepted": bool(ok_inv),
            })
        p_fwd = plain_clean_mem.lookup(2, country)
        p_inv = plain_clean_mem.lookup(3, adj)
        plain_clean_fwd += int(p_fwd is not None and nav.key(p_fwd) == nav.key(adj))
        plain_clean_inv += int(p_inv is not None and nav.key(p_inv) == nav.key(country))
        prefix_clean_fwd += int(_string_prefix4_accept(country, adj))

    # All C(55, 2) = 1485 swaps.
    all_pairs = list(itertools.combinations(range(len(facts)), 2))
    assert len(all_pairs) == 1485

    # Representative rebuild agreement check (first, middle, last + 5 seeded swaps).
    rng = np.random.default_rng(SEED)
    rep_indices = sorted({0, len(all_pairs) // 2, len(all_pairs) - 1} | {
        int(k) for k in rng.choice(len(all_pairs), size=5, replace=False)
    })
    rep_pairs = [all_pairs[k] for k in rep_indices]
    rep_checked = _check_representative_rebuild(facts, table, template, rep_pairs)

    swap_records = []
    false_accepts = []
    swaps_with_any_wrong = 0
    primary_fwd_false = 0
    primary_inv_false = 0
    plain_fwd_false = 0
    plain_inv_false = 0
    directional_mismatches = 0
    prefix_false = 0

    for i, j in all_pairs:
        sf = swap_facts(facts, i, j)
        ci, ai = sf[i][0], sf[i][2]  # modified link: country i -> adj j
        cj, aj = sf[j][0], sf[j][2]  # modified link: country j -> adj i

        cmem = CachedCheckedMemory(sf, template)
        pmem = nav.Memory(sf)

        c_i_fwd = cmem.lookup(2, ci) is not None
        c_i_inv = cmem.lookup(3, ai) is not None
        c_j_fwd = cmem.lookup(2, cj) is not None
        c_j_inv = cmem.lookup(3, aj) is not None

        p_i_fwd = pmem.lookup(2, ci) is not None
        p_i_inv = pmem.lookup(3, ai) is not None
        p_j_fwd = pmem.lookup(2, cj) is not None
        p_j_inv = pmem.lookup(3, aj) is not None

        bits = [int(c_i_fwd), int(c_i_inv), int(c_j_fwd), int(c_j_inv)]
        swap_records.append({"i": i, "j": j, "bits": bits})

        primary_fwd_false += int(c_i_fwd) + int(c_j_fwd)
        primary_inv_false += int(c_i_inv) + int(c_j_inv)
        plain_fwd_false += int(p_i_fwd) + int(p_j_fwd)
        plain_inv_false += int(p_i_inv) + int(p_j_inv)

        if c_i_fwd != c_i_inv:
            directional_mismatches += 1
        if c_j_fwd != c_j_inv:
            directional_mismatches += 1

        if any(bits):
            swaps_with_any_wrong += 1
            if c_i_fwd or c_i_inv:
                false_accepts.append({
                    "swap": [i, j],
                    "country": ci,
                    "adjective": ai,
                    "fwd_accepted": c_i_fwd,
                    "inv_accepted": c_i_inv,
                })
            if c_j_fwd or c_j_inv:
                false_accepts.append({
                    "swap": [i, j],
                    "country": cj,
                    "adjective": aj,
                    "fwd_accepted": c_j_fwd,
                    "inv_accepted": c_j_inv,
                })

        prefix_false += int(_string_prefix4_accept(ci, ai)) + int(_string_prefix4_accept(cj, aj))

    clean_fwd_retained = sum(clean_fwd_bits)
    clean_inv_retained = sum(clean_inv_bits)
    clean_dir_mismatches = sum(
        int(a != b) for a, b in zip(clean_fwd_bits, clean_inv_bits, strict=True)
    )
    total_dir_mismatches = directional_mismatches + clean_dir_mismatches

    gates = {
        "zero_false_accepts_fwd": primary_fwd_false == 0,
        "zero_false_accepts_inv": primary_inv_false == 0,
        "clean_retained_fwd_ge_40": clean_fwd_retained >= 40,
        "clean_retained_inv_ge_40": clean_inv_retained >= 40,
        "plain_fwd_accepts_all_2970": plain_fwd_false == 2970,
        "plain_inv_accepts_all_2970": plain_inv_false == 2970,
        "no_directional_discrepancy": total_dir_mismatches == 0,
    }
    gates["passed"] = all(gates.values())

    report = {
        "seed": SEED,
        "device": jax.devices()[0].device_kind,
        "n_facts": len(facts),
        "n_swaps": len(all_pairs),
        "n_distinct_false_pairs": 2 * len(all_pairs),
        "representative_rebuild_checks": rep_checked,
        "representative_swap_pairs": [[i, j] for i, j in rep_pairs],
        "clean": {
            "total": len(facts),
            "primary_fwd_retained": clean_fwd_retained,
            "primary_inv_retained": clean_inv_retained,
            "plain_fwd_retained": plain_clean_fwd,
            "plain_inv_retained": plain_clean_inv,
            "fwd_bits": clean_fwd_bits,
            "inv_bits": clean_inv_bits,
            "losses": clean_losses,
        },
        "swaps_summary": {
            "primary_fwd_false_accepts": primary_fwd_false,
            "primary_inv_false_accepts": primary_inv_false,
            "plain_fwd_false_accepts": plain_fwd_false,
            "plain_inv_false_accepts": plain_inv_false,
            "swaps_with_any_wrong_accept": swaps_with_any_wrong,
            "directional_mismatches": total_dir_mismatches,
        },
        "false_accepts": false_accepts,
        "descriptive_prefix4_baseline": {
            "clean_fwd_retained": prefix_clean_fwd,
            "false_pair_accepts": prefix_false,
        },
        "gates": gates,
        "swaps": swap_records,
    }
    return report


def write_markdown(report, path):
    cl = report["clean"]
    sw = report["swaps_summary"]
    g = report["gates"]
    p4 = report["descriptive_prefix4_baseline"]
    lines = [
        "# All-swaps check: exhaustive pairwise adjective transpositions",
        "",
        "Rung 4 broader adjective conflict test. Reuses unchanged J22",
        "`edge_check.CheckedMemory` mutual-unique cosine rule with J15 static",
        "canonical unit-average Glimmer token vectors across all",
        f"C({report['n_facts']}, 2) = {report['n_swaps']} transpositions of the",
        "`atlas-facts.json` adjective column (only that column).",
        "",
        f"- **Seed:** {report['seed']} (lookup layer only, actions 2 and 3; no planning, no teacher)",
        f"- **Device:** {report['device']}",
        f"- **Representative cached vs rebuilt checks:** {report['representative_rebuild_checks']}/{len(report['representative_swap_pairs'])} matched",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Summary",
        "",
        "| System | Clean fwd (act 2) | Clean inv (act 3) | False fwd (act 2) | False inv (act 3) | Swaps w/ any wrong | Dir mismatches |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| primary (J22) | {cl['primary_fwd_retained']}/{cl['total']} | "
            f"{cl['primary_inv_retained']}/{cl['total']} | "
            f"{sw['primary_fwd_false_accepts']}/{report['n_distinct_false_pairs']} | "
            f"{sw['primary_inv_false_accepts']}/{report['n_distinct_false_pairs']} | "
            f"{sw['swaps_with_any_wrong_accept']}/{report['n_swaps']} | "
            f"{sw['directional_mismatches']} |"
        ),
        (
            f"| plain (`nav.Memory`) | {cl['plain_fwd_retained']}/{cl['total']} | "
            f"{cl['plain_inv_retained']}/{cl['total']} | "
            f"{sw['plain_fwd_false_accepts']}/{report['n_distinct_false_pairs']} | "
            f"{sw['plain_inv_false_accepts']}/{report['n_distinct_false_pairs']} | "
            f"- | - |"
        ),
        "",
        "Descriptive string-only baseline (`prefix4`: 4-char lowercase prefix match, not gated):",
        f"- clean retained: {p4['clean_fwd_retained']}/{cl['total']}",
        f"- false pairs accepted: {p4['false_pair_accepts']}/{report['n_distinct_false_pairs']}",
        "",
        "## Clean losses",
        "",
    ]
    if cl["losses"]:
        lines.append(f"{len(cl['losses'])} clean pairs abstained by primary:")
        lines.append("")
        for item in cl["losses"]:
            lines.append(
                f"- [{item['idx']}] {item['country']} / {item['adjective']} "
                f"(fwd={item['fwd_accepted']}, inv={item['inv_accepted']})"
            )
    else:
        lines.append("None.")
    lines.extend([
        "",
        "## False acceptances",
        "",
    ])
    if report["false_accepts"]:
        for item in report["false_accepts"]:
            lines.append(
                f"- swap {item['swap']}: {item['country']} / {item['adjective']} "
                f"(fwd={item['fwd_accepted']}, inv={item['inv_accepted']})"
            )
    else:
        lines.append("None (0/2970 in both directions).")
    lines.extend([
        "",
        "## Gates",
        "",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Assumptions & limits",
        "",
        "- **One-to-one & fixed vocabulary:** Every transposition preserves the",
        "  55-to-55 bijection and sorted country/adjective vocabularies, which is why",
        "  the similarity matrix can be precomputed once and reused after explicit",
        "  vocabulary-equality assertions.",
        "- **Dependent pairs:** The 2970 distinct directed false `(country, adjective)`",
        "  pairs come from all C(55, 2) = 1485 swaps tested in both directions. They",
        "  are **not** 2970 (or 5940) independent samples.",
        "- **No extrapolation:** Results apply only to these 55 known names and static",
        "  J15 Glimmer vectors, not to new names, collisions, or non-bijective edits.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.all_swaps --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_all_swaps.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()
    report = run(args.data_root)
    out_json = ROOT / "notes/results/all-swaps.json"
    out_md = ROOT / "notes/results/all-swaps.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_markdown(report, out_md)
    print("clean:", {k: report["clean"][k] for k in ("total", "primary_fwd_retained", "primary_inv_retained")})
    print("swaps:", report["swaps_summary"])
    print("prefix4:", report["descriptive_prefix4_baseline"])
    print("gates:", report["gates"])


if __name__ == "__main__":
    main()
