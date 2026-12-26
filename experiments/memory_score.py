"""Score frozen J295 fits. Run with --data-dir and a fresh --output directory."""
import argparse
import json
from itertools import product
from pathlib import Path

from experiments.memory_eval import evaluate
from experiments.memory_fit import load_frozen
from experiments.memory_integration import legacy, stream_case
from experiments.memory_world import MODES, make_world
from jepa_play.read_action import param_fingerprint


def score(data_dir: Path, output: Path):
    fits = load_frozen(data_dir)
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    seeds = range(296000, 296032)
    for seed, params in fits.items():
        before = param_fingerprint(params)
        trace = output / f"s{seed}.jsonl"
        result = evaluate(params, seeds, trace)
        result["legacy"] = legacy(params, 297000, 32)
        result["streams"] = []
        sample = {}
        with trace.open() as rows:
            for row in map(json.loads, rows):
                if row["variant"] == "main" and row["seed"] == seeds.start and row["delay"] == 3:
                    sample[row["order"], row["goal"], row["mode"]] = row["actions"]
        for i, key in enumerate(product(range(2), range(2), MODES)):
            world = make_world(seeds.start, 3, *key)
            segment = stream_case(params, world, seed * 100 + i)
            if segment["actions"] != sample[key]:
                raise AssertionError("stream differs from primary trace")
            result["streams"].append(dict(case=key, **segment))
        if before != param_fingerprint(params):
            raise AssertionError("controller changed during evaluation")
        result["fingerprint"] = before
        result["pass"] = result["verdict"]["pass"] and result["legacy"]["all_eight"] >= 29
        report[seed] = result
        print(seed, result["verdict"], result["legacy"]["all_eight"], flush=True)
    with (output / "report.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.data_dir, args.output)
