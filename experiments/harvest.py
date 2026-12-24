"""One-time Glimmer facts and disconnected retrieval.

Direct: >=90/110 accent-folded matches on the full test population.
Two-hop: >=85/110 correct in both directions combined and equal to the
symbolic join. The plan gets typed entities and target types. Scoring
does not teach the planner any entity names. Strict spelling also reported.
"""
import argparse
import json
from pathlib import Path

from jepa_play import navigator as nav
from tools.ro02_probe.fresh import FRESH

ROOT = Path(__file__).resolve().parents[1]


def parse(line):
    country = line["country"]
    fields = [s.strip() for s in line["completion"].strip().strip("|").split("|")]
    if len(fields) != 2 or any(not s or len(s)>60 or "\n" in s for s in fields):
        return country, None, None
    return country, *fields


DIRECT = [(0, 1), (0, 2)]
TWO = [(1, 2), (2, 1)]


def measure(query, facts, tasks):
    total = strict = folded = missing = 0
    errors = []
    for row in facts:
        for src, dst in tasks:
            answer = query(row[src], src, dst)
            total += 1
            strict += answer == row[dst]
            missing += answer is None
            if answer is not None and nav.key(answer) == nav.key(row[dst]):
                folded += 1
            else:
                errors.append([row[src], row[dst], answer])
    return dict(total=total, strict=strict, folded=folded, missing=missing, errors=errors)


def evaluate(model, training, facts, test):
    book = nav.Memory(facts)
    def score(memory, tasks, depth=2, rows=test):
        return measure(lambda x, s, g: model.query(memory, x, s, g, depth), rows, tasks)

    def symbolic(x, source, goal):
        country = book.lookup({1: 1, 2: 3}[source], x)
        return book.lookup({1: 0, 2: 2}[goal], country) if country else None

    wrong = nav.Memory([(c, a, facts[(i+1) % len(facts)][2]) for i,(c,a,_) in enumerate(facts)])
    familiar = nav.fit_familiar(training)
    local = nav.Combined(familiar)
    connected = nav.Combined(familiar, book)
    results = dict(standalone_seen=score(local, DIRECT+TWO, rows=training),
                   standalone_new=score(local, DIRECT+TWO),
                   connected_seen=score(connected, DIRECT+TWO, rows=training),
                   connected_new=score(connected, DIRECT+TWO),
                   direct=score(book, DIRECT), two_hop=score(book, TWO),
                   symbolic=measure(symbolic, test, TWO), one_step=score(book, TWO, depth=1),
                   disconnected=score(nav.Memory(), DIRECT+TWO),
                   shuffled=score(wrong, TWO), familiar=score(nav.Memory(training), TWO, rows=training))
    result = dict(seed=14, width=16, ridge=1e-4, fit_triples=len(training),
                  distinct_training_transitions=len(nav.observations(training)),
                  weights=model.maps.size, associative_weights=familiar.weights.size,
                  name_width=256, minimum_score=familiar.threshold, goal="shortest predicted path to requested role within 0.1, max depth two",
                  plans={f"{s}->{g}": model.plan(s, g) for s, g in DIRECT+TWO},
                  results=results, direct_pass=results["direct"]["folded"] >= 90,
                  two_hop_pass=results["two_hop"]["folded"] >= 85 and results["two_hop"] == results["symbolic"])
    for entry in results.values():
        entry["errors"] = entry["errors"][:10]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", action="store_true", help="reuse the published demo facts without teacher access")
    args = parser.parse_args()
    # Read the original names directly, with no access to the Glimmer vectors.
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    demo = ROOT / "demos/atlas-data.js"
    archive = ROOT / "notes/results/atlas-facts.json"
    if args.saved:
        facts = json.loads(archive.read_text())
    else:
        lines = (ROOT / ".data/glimmer-harvest/facts.jsonl").read_text().splitlines()
        facts = [parse(json.loads(line)) for line in lines]
    test = [row.split()[:3] for row in FRESH]
    if sorted(x[0] for x in facts) != sorted(x[0] for x in test):
        raise ValueError("teacher output must cover each country once")
    model = nav.fit(training)
    report = evaluate(model, training, facts, test)
    for k, v in report["results"].items():
        print(k, {name: n for name, n in v.items() if name != "errors"})
    (ROOT / "notes/results/harvest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    names = sorted({w for row in facts for w in row if w})
    offline = dict(codes=model.codes.tolist(), maps=model.maps.tolist(), facts=facts,
                   features={w: nav.name_code(w, 16).tolist() for w in names})
    if not args.saved:
        archive.write_text(json.dumps(facts, ensure_ascii=False, indent=2)+"\n")
    demo.write_text("const atlas = " + json.dumps(offline) + "\n")


if __name__ == "__main__":
    main()
