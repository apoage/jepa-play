"""Cross-check causal search value, fixed policies and observable histories."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import isclose

from experiments.inspection_control import best
from experiments.inspection_oracle import optimal, fixed
from experiments.inspection_world import play


def audit(price):
    """Use only the frame to update the observer's history during replay."""
    value, _ = optimal((), price)
    if value != best(price):
        raise ValueError("Independent enumeration disagrees")
    depths = Counter()
    seen = {}
    total = Fraction()
    for bits in product((0, 1), repeat=4):
        history = []

        def choose(obs):
            if obs[68]:
                history.append(int(obs[68] > 0))
            prefix = tuple(history)
            actions = optimal(prefix, float(obs[69]))[1]
            seen[prefix] = (obs.tobytes(), set(actions))
            return actions[0]

        result = play(bits, price, choose)
        depth = result["depth"]
        if result["illegal"] or tuple(history) != bits[:depth]:
            raise ValueError("Noncausal history or illegal action")
        net = -Fraction(depth, 100)
        if result["actions"][-1] == 6:
            net += Fraction(sum(bits), 4) - Fraction(price)
        if not isclose(result["utility"], float(net), abs_tol=1e-10):
            raise ValueError("Incorrect utility")
        depths[depth] += 1
        total += net
    if total != 16 * value:
        raise ValueError("Live policy differs from oracle")
    witness = next(((a, b) for a, b in combinations(seen, 2)
                    if len(a) == len(b) and seen[a][0] == seen[b][0] and seen[a][1].isdisjoint(seen[b][1])), None)
    baseline = max(fixed(d, price) for d in range(5))
    return dict(value=value, baseline=baseline, gap=value-baseline, depths=dict(depths),
                witness=witness, passed=value > baseline and len(depths) > 1 and witness is not None)


if __name__ == "__main__":
    for p in (7/16, 9/16, 13/32, 19/32):
        print(p, audit(p))
