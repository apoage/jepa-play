"""Measure necessary action-score offsets on scripted recurrent histories."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from jepa_play import policy_step

FAMILIES = ("old", "offline", "connected", "memory")


def record(params, episodes, step):
    """Reset on each supplied history and preserve every unmasked score."""
    policy_step.validate_alignment(params)
    scores, labels, index = [], [], []
    seen = set()
    for family, key, obs, targets in episodes:
        if family not in FAMILIES or (family, key) in seen:
            raise ValueError("Unexpected or duplicate trajectory")
        seen.add((family, key))
        if (targets.ndim != 1 or len(targets) == 0 or obs.shape != (len(targets), 78)
                or obs.dtype != np.float32 or not np.isfinite(obs).all()
                or not np.issubdtype(targets.dtype, np.integer)
                or np.any((targets < 0) | (targets >= 7))):
            raise ValueError("Malformed trajectory")
        index.append([family, key, len(scores), len(targets)])
        state = params["h0"]
        for x in obs:
            out = step(params, x, state)
            state = out.state
            scores.append(np.asarray(out.logits))
        labels.extend(targets)
    return np.stack(scores), np.asarray(labels, dtype=np.int32), index


def evaluate(logits, labels, index):
    from experiments.bias_proof import analyze

    family_ids = np.repeat([f for f, _, _, _ in index], [n for _, _, _, n in index])
    results = {}
    for family in (*FAMILIES, "joint"):
        active = family_ids == family if family != "joint" else np.ones(len(labels), bool)
        x, y = logits[active], labels[active]
        results[family] = dict(
            steps=len(y), errors=int(np.sum(x.argmax(axis=1) != y)),
            strict=analyze(x, y, margin=0.001), weak=analyze(x, y, margin=0),
        )
    return results


def main():
    from experiments import bias_paths, reverse_fit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    episodes = list(bias_paths.paths())
    counts = [sum(ep[0] == f for ep in episodes) for f in FAMILIES]
    if counts != [384, 512, 512, 1344]:
        raise ValueError(f"Unexpected reference counts {counts}")
    step = jax.jit(policy_step.step)
    reports = {}
    with jax.default_matmul_precision("highest"):
        for name, params in reverse_fit.load_all(args.fit).items():
            x, y, index = record(params, episodes, step)
            np.savez(args.out / (name + ".npz"), logits=x, targets=y)
            with (args.out / (name + ".json")).open("x") as f:
                json.dump(index, f, allow_nan=False)
            reports[name] = evaluate(x, y, index)
    with (args.out / "report.json").open("x") as f:
        json.dump(reports, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
