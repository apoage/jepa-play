"""Test whether adaptive decisions and changed strategies matter before fitting."""
from fractions import Fraction
from itertools import combinations, product
from experiments import exchangeable as model, bag_enumeration


def check(price):
    policy, values = bag_enumeration.solve(price)
    expected = {b: model.optimal(b, price) for n in range(9)
                for b in product((0, 1), repeat=n)}
    if policy != expected or values != tuple(model.fixed(n, price) for n in range(9)):
        raise ValueError("Independent solutions disagree")
    reached = {}
    stops = set()
    for prefix, (_, choices) in expected.items():
        if prefix and (prefix[:-1] not in reached or reached[prefix[:-1]][0] != model.INSPECT):
            continue
        reached[prefix] = choices
        if choices[0] != model.INSPECT:
            stops.add(len(prefix))
    witness = next(((a, b) for a, b in combinations(reached, 2)
                    if len(a) == len(b) and a[-1:] == b[-1:]
                    and set(reached[a]).isdisjoint(reached[b])), None)
    gap = expected[()][0] - max(values)
    print(price, "gap", gap, float(gap), "depths", sorted(stops), "witness", witness)
    return reached, gap >= Fraction(1, 200) and len(stops) >= 2 and witness is not None


def audit():
    results = {p: check(p) for p in model.TRAIN_PRICES + model.HELD_PRICES}
    passed = all(ok for _, ok in results.values())
    for held, train in product(model.HELD_PRICES, model.TRAIN_PRICES):
        a, b = results[held][0], results[train][0]
        if not any(set(a[key]).isdisjoint(b[key]) for key in a.keys() & b.keys()):
            print("No disjoint choice at shared reachable prefix", held, train)
            passed = False
    return passed


if __name__ == "__main__":
    print("All gates passed", audit())
