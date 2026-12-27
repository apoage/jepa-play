"""Cross-task intervention on the frozen opposite-first fits."""
import argparse
import json
from pathlib import Path

import jax

from experiments import reverse_fit, side_edit, side_score
from jepa_play import policy_step


validate_shared = side_score.validate_shared


def run(policies, path, **kwargs):
    for params in policies.values():
        policy_step.validate_alignment(params)
    rows = side_edit.run(policies, path, step_fn=jax.jit(policy_step.step), **kwargs)
    validate_shared(rows, policies)
    return side_score.score(path, policies=tuple(policies), n=kwargs.get("n", 32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    report = run(reverse_fit.load_all(args.fit), args.out / "rows.jsonl")
    with (args.out / "report.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
