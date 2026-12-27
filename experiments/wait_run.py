"""Evaluate the same frozen recurrent policies on two matched wait conditions."""
import argparse
from functools import partial
import json
from pathlib import Path

from experiments import investigate_fit, matched_wait, revisit_run, wait_stream


def run(policies, root: Path, *, seed=482000, n=32):
    root.mkdir(parents=True, exist_ok=False)
    for name in ("natural", "repeat"):
        count = revisit_run.run_eval(
            policies, root / f"{name}.jsonl", seed=seed, n=n, delays=(1, 6),
            cases_fn=partial(matched_wait.cases, repeat=name == "repeat"),
        )
        if count != 16 * n * (len(policies) + 2):
            raise ValueError(f"Incomplete {name} archive: {count}")
    report = wait_stream.run_stream(policies, root, seed=seed, n=n)
    with (root / "stream.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(investigate_fit.load_all(args.fit), args.out)
