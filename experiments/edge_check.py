"""Check country/adjective edges with static Glimmer cosine mutual-top-1.

Predeclared seed: 22.
Same navigator fit (seed 14), goal rule and two plans as harvest.py.
Evaluates both two-hop directions via model.query on all 55 FRESH test groups
under three conditions: clean, rotated (+1 adjective shift in atlas-facts.json
order), and partial (swap adjectives of first 10 disjoint pairs from
np.random.default_rng(22).permutation(55): 20 changed edges, 35 unchanged).

Pass criteria (iff):
- primary: 0 silent wrong in ANY condition, abstain on ALL 110 rotated and
  ALL 40 changed partial queries, keep >= 80/110 clean correct and
  >= 48/70 unchanged partial correct.
- plain: 110/110 clean correct and 110/110 silent wrong on rotated.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import multitoken
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = 22
TWO = [(1, 2), (2, 1)]
DIR_NAMES = {(1, 2): "capital->adjective", (2, 1): "adjective->capital"}


def _mutual_top1_matrix(countries, adjectives, table):
    """Compute JAX cosine similarity matrix between independently sorted lists."""
    c_vecs = jnp.asarray(np.stack([table[w] for w in countries]), dtype=jnp.float32)
    a_vecs = jnp.asarray(np.stack([table[w] for w in adjectives]), dtype=jnp.float32)
    c_vecs = c_vecs / jnp.maximum(jnp.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-12)
    a_vecs = a_vecs / jnp.maximum(jnp.linalg.norm(a_vecs, axis=1, keepdims=True), 1e-12)
    sim = jax.device_get(c_vecs @ a_vecs.T)
    return np.asarray(sim)


class CheckedMemory(nav.Memory):
    """Memory wrapper that checks country/adjective edges before returning them.

    Sees only the presented memory, static token rows, and independently sorted
    country and adjective vocabulary lists extracted from the presented memory.
    Never sees true pairs, FRESH, shift indices, or corruption flags.
    """

    def __init__(self, facts, table):
        super().__init__(facts)
        # Extract independently sorted vocabularies from presented memory only.
        raw_countries = sorted({
            v for (a, _), hits in self.index.items() if a == 3 for v in hits.values()
        })
        raw_adjectives = sorted({
            v for (a, _), hits in self.index.items() if a == 2 for v in hits.values()
        })
        self.countries = [w for w in raw_countries if w in table]
        self.adjectives = [w for w in raw_adjectives if w in table]
        self._c_idx = {w: i for i, w in enumerate(self.countries)}
        self._a_idx = {w: i for i, w in enumerate(self.adjectives)}
        if self.countries and self.adjectives:
            self._sim = _mutual_top1_matrix(self.countries, self.adjectives, table)
        else:
            self._sim = None
        self.flagged = 0

    def _is_mutual_top1(self, country, adjective):
        if self._sim is None:
            return False
        ci = self._c_idx.get(country)
        ai = self._a_idx.get(adjective)
        if ci is None or ai is None:
            return False
        row = self._sim[ci]
        col = self._sim[:, ai]
        row_hits = np.flatnonzero(row == row.max())
        col_hits = np.flatnonzero(col == col.max())
        return (
            len(row_hits) == 1
            and int(row_hits[0]) == ai
            and len(col_hits) == 1
            and int(col_hits[0]) == ci
        )

    def lookup(self, action, entity):
        value = super().lookup(action, entity)
        if value is None or action not in (2, 3):
            return value
        if action == 2:
            # country -> adjective
            country_hits = self.index.get((3, nav.key(value)), {})
            if len(country_hits) != 1:
                self.flagged += 1
                return None
            country = next(iter(country_hits.values()))
            adjective = value
        else:
            # adjective -> country
            adj_hits = self.index.get((2, nav.key(value)), {})
            if len(adj_hits) != 1:
                self.flagged += 1
                return None
            country = value
            adjective = next(iter(adj_hits.values()))
        if self._is_mutual_top1(country, adjective):
            return value
        self.flagged += 1
        return None


class AbstainMemory(nav.Memory):
    """Control that abstains on every lookup."""

    def lookup(self, action, entity):
        return None


def make_conditions(facts, seed=SEED):
    """Build clean, rotated (+1 shift), and partial (10 swapped pairs) fact lists."""
    n = len(facts)
    clean = [list(row) for row in facts]
    rotated = [[c, a, facts[(i + 1) % n][2]] for i, (c, a, _) in enumerate(facts)]
    partial = [list(row) for row in facts]
    perm = np.random.default_rng(seed).permutation(n)
    changed_indices = set()
    for k in range(10):
        i, j = int(perm[2 * k]), int(perm[2 * k + 1])
        partial[i][2], partial[j][2] = partial[j][2], partial[i][2]
        changed_indices.add(i)
        changed_indices.add(j)
    return {
        "clean": (clean, set()),
        "rotated": (rotated, set(range(n))),
        "partial": (partial, changed_indices),
    }


def evaluate_condition(model, memory, test, facts, changed_indices):
    """Run model.query for both two-hop directions on all test rows."""
    country_to_idx = {nav.key(row[0]): i for i, row in enumerate(facts)}
    records = []
    for row in test:
        country, capital, adj = row
        idx = country_to_idx[nav.key(country)]
        changed = idx in changed_indices
        for src, dst in TWO:
            ans = model.query(memory, row[src], src, dst, depth=2)
            truth = row[dst]
            if ans is None:
                outcome = "abstain"
            elif nav.key(ans) == nav.key(truth):
                outcome = "correct"
            else:
                outcome = "silent_wrong"
            records.append({
                "country": country,
                "direction": DIR_NAMES[(src, dst)],
                "changed": changed,
                "truth": truth,
                "answer": ans,
                "outcome": outcome,
            })
    return records


def summarize_records(records):
    def counts(rs):
        return {
            "total": len(rs),
            "correct": sum(r["outcome"] == "correct" for r in rs),
            "abstain": sum(r["outcome"] == "abstain" for r in rs),
            "silent_wrong": sum(r["outcome"] == "silent_wrong" for r in rs),
        }

    out = counts(records)
    out["by_direction"] = {
        d: counts([r for r in records if r["direction"] == d])
        for d in DIR_NAMES.values()
    }
    out["changed"] = counts([r for r in records if r["changed"]])
    out["unchanged"] = counts([r for r in records if not r["changed"]])
    return out


def check_gates(summaries):
    p = summaries["primary"]
    pl = summaries["plain"]
    gates = {
        "primary_no_silent_wrong": all(
            p[c]["silent_wrong"] == 0 for c in ("clean", "rotated", "partial")
        ),
        "primary_abstain_all_rotated": p["rotated"]["abstain"] == 110,
        "primary_abstain_all_partial_changed": p["partial"]["changed"]["abstain"] == 40,
        "primary_clean_correct_ge_80": p["clean"]["correct"] >= 80,
        "primary_partial_unchanged_ge_48": p["partial"]["unchanged"]["correct"] >= 48,
        "plain_clean_110": pl["clean"]["correct"] == 110,
        "plain_rotated_110_wrong": pl["rotated"]["silent_wrong"] == 110,
    }
    gates["passed"] = all(gates.values())
    return gates


def run(data_root):
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    from tools.ro02_probe.fresh import FRESH

    test = [row.split()[:3] for row in FRESH]
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())

    if len(facts) != 55 or len(test) != 55:
        raise ValueError("expected 55 facts and 55 FRESH test groups")
    if sorted(x[0] for x in facts) != sorted(x[0] for x in test):
        raise ValueError("atlas-facts must cover each FRESH country once")

    # Use multitoken.data only for raw static piece vectors; discard any group mappings.
    pieces, vectors, *_ = multitoken.data(data_root)
    table = multitoken.pool(pieces, vectors, multi=False)

    model = nav.fit(training, seed=14, width=16, ridge=1e-4)
    conditions = make_conditions(facts, seed=SEED)

    summaries = {}
    records = {}
    flagged = {}
    for system in ("plain", "abstain_all", "primary"):
        summaries[system] = {}
        records[system] = {}
        flagged[system] = {}
        for cond, (cond_facts, changed_idx) in conditions.items():
            if system == "plain":
                mem = nav.Memory(cond_facts)
            elif system == "abstain_all":
                mem = AbstainMemory(cond_facts)
            else:
                mem = CheckedMemory(cond_facts, table)
            recs = evaluate_condition(model, mem, test, facts, changed_idx)
            records[system][cond] = recs
            summaries[system][cond] = summarize_records(recs)
            flagged[system][cond] = getattr(mem, "flagged", 0)

    gates = check_gates(summaries)
    report = {
        "seed": SEED,
        "navigator_seed": 14,
        "width": 16,
        "ridge": 1e-4,
        "goal": "shortest predicted path to requested role within 0.1, max depth two",
        "plans": {f"{s}->{g}": list(model.plan(s, g, depth=2)) for s, g in TWO},
        "device": jax.devices()[0].device_kind,
        "partial_changed_pairs": [
            [int(p[2 * k]), int(p[2 * k + 1])]
            for p in [np.random.default_rng(SEED).permutation(len(facts))]
            for k in range(10)
        ],
        "flagged": flagged,
        "summaries": summaries,
        "gates": gates,
        "records": records,
    }
    return report


def write_markdown(report, path):
    s = report["summaries"]
    g = report["gates"]
    f = report["flagged"]
    lines = [
        "# Edge check: mutual-top-1 adjective link verifier",
        "",
        "Rung 4. A programmed safeguard using independently sorted country and",
        "adjective vocabularies from the presented memory and J15 static canonical",
        "unit-average Glimmer token vectors (no threshold tuning, no teacher",
        "generation, no group mappings from `multitoken.data`).",
        "",
        f"- **Seed:** {report['seed']} (navigator fit seed {report['navigator_seed']})",
        f"- **Goal:** {report['goal']}",
        f"- **Plans:** `{report['plans']}`",
        f"- **Device:** {report['device']}",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Summary by system and condition",
        "",
        "| System | Condition | Correct | Abstain | Silent wrong | Flagged |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for sys in ("plain", "abstain_all", "primary"):
        for cond in ("clean", "rotated", "partial"):
            c = s[sys][cond]
            lines.append(
                f"| {sys} | {cond} | {c['correct']}/{c['total']} | "
                f"{c['abstain']}/{c['total']} | {c['silent_wrong']}/{c['total']} | {f[sys][cond]} |"
            )
    lines.extend([
        "",
        "## Partial corruption split (20 changed edges / 35 unchanged)",
        "",
        "| System | Split | Correct | Abstain | Silent wrong |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for sys in ("plain", "abstain_all", "primary"):
        for split in ("changed", "unchanged"):
            c = s[sys]["partial"][split]
            lines.append(
                f"| {sys} | {split} | {c['correct']}/{c['total']} | "
                f"{c['abstain']}/{c['total']} | {c['silent_wrong']}/{c['total']} |"
            )
    lines.extend([
        "",
        "## By direction (primary)",
        "",
        "| Condition | Direction | Correct | Abstain | Silent wrong |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for cond in ("clean", "rotated", "partial"):
        for d in DIR_NAMES.values():
            c = s["primary"][cond]["by_direction"][d]
            lines.append(
                f"| {cond} | {d} | {c['correct']}/{c['total']} | "
                f"{c['abstain']}/{c['total']} | {c['silent_wrong']}/{c['total']} |"
            )
    lines.extend([
        "",
        "## Gates",
        "",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Interpretation & limits",
        "",
        "An abstention is a **conservative rejection** (not mutual top-1 in the static",
        "vector table), not a proven falsehood. This is a programmed safeguard with",
        "typed lists and static Glimmer knowledge, making no claim of independent truth",
        "or general safety.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.edge_check --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_edge_check.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()
    report = run(args.data_root)
    out_json = ROOT / "notes/results/edge-check.json"
    out_md = ROOT / "notes/results/edge-check.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_markdown(report, out_md)
    for sys in ("plain", "abstain_all", "primary"):
        for cond in ("clean", "rotated", "partial"):
            c = report["summaries"][sys][cond]
            print(sys, cond, {k: c[k] for k in ("total", "correct", "abstain", "silent_wrong")})
    print("gates:", report["gates"])


if __name__ == "__main__":
    main()
