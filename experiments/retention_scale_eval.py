"""Evaluate the locked two-by-two width and world experiment."""
import argparse
import json
from pathlib import Path
import jax
from experiments.joint_retention_eval import evaluate, FITS, GAP_KEYS


def decision(reports):
    wide = reports["w124-n16"]
    if not wide["passed"]:
        return False
    for s in FITS:
        key = f"policy-{s}"
        for g in GAP_KEYS:
            count = wide["joint"][key][g]
            if count < reports["w38-n128"]["joint"][key][g]:
                return False
            if count < reports["w38-n16"]["joint"][key][g] + (5 if g == "4" else 0):
                return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    with jax.default_matmul_precision("highest"):
        for width in (38, 124):
            for count in (16, 128):
                name = f"w{width}-n{count}"
                # Use no extra historical checkpoint for this matched factorial.
                results[name] = evaluate(args.fits / name, args.out / "no-reference", args.out / name,
                                         args.dev, primary_seeds=range(821500, 821564))
    if not args.dev:
        (args.out / "decision.json").write_text(json.dumps({"passed": decision(results)}))
