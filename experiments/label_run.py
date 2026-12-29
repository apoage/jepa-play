"""Measure frozen write/read transfer on variable-length literal label streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments import label_panel as panel
from experiments.label_stream import Register


def play(case, params):
    if params == "exact":
        return panel.exact_writes(case), panel.exact_reads(case)
    if params == "last":
        return ([True] * len(case["pairs"]),
                [q == case["pairs"][-1][1] for q in case["queries"]])
    reg = Register(params, case["cue"])
    writes = [reg.write(k, v)[0] for k, v in case["pairs"]]
    reads = [reg.read(q)[0] for q in case["queries"]]
    return writes, reads


def evaluate(fits, out, seeds):
    out.mkdir(parents=True, exist_ok=False)
    arms = {"exact": "exact", "last": "last",
            "cosine": dict(gate_w=np.ones(32, np.float32), gate_b=np.float32(-.5))}
    for seed in (11, 12, 13):
        name = f"raw-{seed}"
        with np.load(fits / f"{name}.npz") as f:
            arms[name] = {k: f["p_" + k] for k in ("gate_w", "gate_b")}
    results = {}
    failed = []
    with (out / "traces.jsonl").open("x") as stream:
        for length in (3, 8, 16):
            results[length] = {}
            for arm, params in arms.items():
                groups = unsafe = missed = wrong = missing = 0
                for seed in seeds:
                    won = True
                    for case in panel.cases(seed, length):
                        writes, reads = play(case, params)
                        score = panel.score(case, writes, reads)
                        won &= score["won"]
                        unsafe += score["unsafe"]
                        missed += score["missed"]
                        wrong += score["wrong_writes"]
                        if case["kind"] == "missing":
                            missing += sum(writes)
                        record = dict(seed=seed, length=length, arm=arm, case=case, writes=writes, reads=reads)
                        stream.write(json.dumps(record) + "\n")
                    groups += int(won)
                results[length][arm] = dict(groups=groups, unsafe=unsafe, missed=missed,
                                            wrong_writes=wrong, missing_writes=missing)
                if arm == "exact" and groups != len(seeds):
                    raise ValueError("Broken reference")
                if arm.startswith("raw-") and len(seeds) == 64 and (groups < 58 or unsafe or missing):
                    failed.append(f"{length}/{arm}")
    (out / "results.json").write_text(json.dumps(dict(results=results, failed=failed), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    evaluate(args.fits, args.out, [11] if args.dev else range(776500, 776564))
