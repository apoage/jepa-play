"""Post hoc comparison of J529 trajectories with clock-aware reactive policies."""
import argparse
import json
from pathlib import Path

from experiments.clock_optimum import best
from experiments.clock_witness import summarize, best_clock_rule
from experiments.inspection_oracle import optimal

PRICES = (7/16, 9/16, 13/32, 19/32)


def compare(paths):
    limits = {p: (best(p), optimal((), p)[0]) for p in PRICES}
    for price, (clock, _) in limits.items():
        if best_clock_rule(price)[0] != clock:
            raise ValueError("Independent clock bounds disagree")
    if len(paths) != 2 or paths[0].resolve() == paths[1].resolve():
        raise ValueError("Require two separate action archives")
    passed = True
    for path in paths:
        archive = json.loads(path.read_text())
        if set(archive) != {f"rotated_{i}" for i in range(2901, 2904)}:
            raise ValueError("Unexpected policy set")
        for name, arms in sorted(archive.items()):
            if len(arms["tuned"]) != 64:
                raise ValueError("Incomplete price sweep")
            for p, (clock, full) in limits.items():
                rows = [r for r in arms["tuned"] if r["price"] == p]
                stats = summarize(rows)
                if stats["mean"] > full or clock > full:
                    raise ValueError("History upper bound violated")
                ok = stats["mean"] > clock and not stats["illegal"] and stats["witness"] is not None
                if name == "rotated_2901":
                    passed &= ok
                print(path, name, p, clock, full, stats, ok)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=2)
    print("Selected pair passed", compare(parser.parse_args().paths))
